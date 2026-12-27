"""WS-13.F6: a change of a crisis alert that may be stored without an answer names who made it and for whom."""
from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI

sys.path.insert(0, str(Path(__file__).parent))  # the shared helpers, also under the repository's importlib import mode

import notification_repo_contract as contract
from notification_fakes import FixedClock
from solace_security import audit_runtime
from solace_security.audit import AuditEventType, AuditOutcome
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user
from src import api
from src.infrastructure.crisis_alert_repository import InMemoryCrisisAlertRepository

CLINICIAN = str(uuid4())
ALERTS = "/api/v1/notifications/crisis-alerts"
# The way of each change: the store's method, the action of its row, who acts, and the answer when the store fails.
WAYS = {
    "acknowledge": ("acknowledge", "acknowledge", ("user", CLINICIAN), 500),
    "resolve": ("resolve", "resolve", ("user", CLINICIAN), 500),
    "link": ("acknowledge_with_token", "acknowledge", ("system", "ack_link"), 503),
}


@pytest.fixture
def h(monkeypatch):
    clock, repo, calls = FixedClock(), InMemoryCrisisAlertRepository(), []
    app = FastAPI()
    app.include_router(api.crisis_router)
    app.state.crisis_alerts, app.state.clock = repo, clock
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=CLINICIAN, roles=["clinician"], permissions=[], mfa=True, token_type=TokenType.ACCESS)

    async def record(event_type, **kw):
        calls.append((event_type, kw))

    for module in (api, audit_runtime):
        monkeypatch.setattr(module, "audit", record)
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    return SimpleNamespace(app=app, repo=repo, clock=clock, calls=calls,
                           client=httpx.AsyncClient(transport=transport, base_url="http://test"))


async def _alert(h, way: str) -> tuple:
    """An open alert, and the path that changes it."""
    episode = await contract.open_episode(h.repo, h.clock)
    if way != "link":
        return episode, f"{ALERTS}/{episode.alert_id}/{way}"
    token = await h.repo.issue_ack_token(episode.alert_id, recipient_hash="a" * 64, now=h.clock(), ttl_seconds=86_400)
    return episode, f"{ALERTS}/ack/{token}"


def _loses_the_answer(monkeypatch, repo, method: str, *, stores: bool = True) -> None:
    """The next call of ``method`` makes the change, and then the connection is lost: what an error at COMMIT leaves."""
    original = getattr(repo, method)

    async def lost(*args, **kw):
        monkeypatch.setattr(repo, method, original)
        if stores:
            await original(*args, **kw)
        raise ConnectionError("synthetic")

    monkeypatch.setattr(repo, method, lost)


@pytest.mark.parametrize("way", WAYS)
async def test_a_change_without_an_answer_leaves_one_error_row(h, monkeypatch, way) -> None:
    method, action, actor, status = WAYS[way]
    episode, path = await _alert(h, way)
    _loses_the_answer(monkeypatch, h.repo, method)
    assert (await h.client.post(path)).status_code == status
    assert (await h.repo.get(episode.alert_id)).status == ("resolved" if way == "resolve" else "acknowledged")
    [(event_type, kw)] = h.calls
    # A write and not an acknowledgement: only confirmed ones count.
    assert (event_type, kw["outcome"], kw["action"]) == (AuditEventType.PHI_WRITE, AuditOutcome.ERROR, action)
    assert (kw["actor_type"], kw["actor_id"]) == actor
    assert (kw["resource_type"], kw["resource_id"], kw["subject_user_id"]) == (
        "crisis_alert", str(episode.alert_id), str(episode.user_id))
    assert audit_runtime.sanitize_details(kw["details"]) == kw["details"] == {"reason_code": "change_unconfirmed"}
    assert path.rsplit("/", 1)[1] not in repr(h.calls) or way != "link"

    h.calls.clear()  # the repeat finds the alert taken over, and has no row of a change (WS-13.15)
    assert (await h.client.post(path)).status_code == 200
    # The clinician who has the alert is told the patient again, which is a read (WS-13.16).
    assert [(event_type, kw["action"], kw["subject_user_id"]) for event_type, kw in h.calls] == (
        [(AuditEventType.PHI_READ, "acknowledge_repeat", str(episode.user_id))] if way == "acknowledge" else [])


@pytest.mark.parametrize("way", WAYS)
async def test_a_confirmed_change_still_has_its_one_row(h, way) -> None:
    episode, path = await _alert(h, way)
    assert (await h.client.post(path)).status_code == 200
    [(event_type, kw)] = h.calls
    assert (event_type, kw["outcome"]) == (AuditEventType.CRISIS_ALERT_ACKNOWLEDGED, AuditOutcome.SUCCESS)
    assert kw["subject_user_id"] == str(episode.user_id)


async def test_without_the_patient_the_error_row_still_names_the_alert_and_the_clinician(h, monkeypatch) -> None:
    episode, path = await _alert(h, "acknowledge")
    _loses_the_answer(monkeypatch, h.repo, "acknowledge")

    async def down(alert_id):
        raise ConnectionError("synthetic")

    monkeypatch.setattr(h.repo, "get", down)
    assert (await h.client.post(path)).status_code == 500
    [(_, kw)] = h.calls
    assert (kw["actor_id"], kw["resource_id"], kw["subject_user_id"], kw["outcome"]) == (
        CLINICIAN, str(episode.alert_id), None, AuditOutcome.ERROR)


@pytest.mark.parametrize("way", WAYS)
async def test_a_trail_that_hangs_holds_the_error_answer_back_a_second_at_most(h, monkeypatch, way) -> None:
    method, _, _, status = WAYS[way]
    _, path = await _alert(h, way)
    _loses_the_answer(monkeypatch, h.repo, method)
    release, written = asyncio.Event(), []

    async def hangs(event_type, **kw):
        await release.wait()
        written.append(kw["outcome"])

    monkeypatch.setattr(api, "audit", hangs)
    started = time.monotonic()
    assert (await asyncio.wait_for(h.client.post(path), 10)).status_code == status
    assert time.monotonic() - started < 1.8
    release.set()
    await asyncio.sleep(0.05)
    assert written == [AuditOutcome.ERROR]


@pytest.mark.parametrize("way", WAYS)
async def test_a_request_that_is_cancelled_during_the_change_leaves_the_error_row(h, monkeypatch, way) -> None:
    method, action, actor, _ = WAYS[way]
    episode, path = await _alert(h, way)
    original, stored = getattr(h.repo, method), asyncio.Event()

    async def stored_but_slow(*args, **kw):
        await original(*args, **kw)
        stored.set()
        await asyncio.sleep(30)

    monkeypatch.setattr(h.repo, method, stored_but_slow)
    request = asyncio.create_task(h.client.post(path))
    await stored.wait()
    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request
    [(event_type, kw)] = h.calls
    assert (event_type, kw["outcome"], kw["action"], kw["actor_id"], kw["subject_user_id"]) == (
        AuditEventType.PHI_WRITE, AuditOutcome.ERROR, action, actor[1], str(episode.user_id))


async def test_a_link_that_cannot_be_read_has_no_row_because_nothing_was_changed(h, monkeypatch) -> None:
    _, path = await _alert(h, "link")
    _loses_the_answer(monkeypatch, h.repo, "peek_ack_token", stores=False)
    assert (await h.client.post(path)).status_code == 503
    assert h.calls == []
