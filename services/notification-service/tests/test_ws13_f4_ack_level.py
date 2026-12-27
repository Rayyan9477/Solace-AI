"""WS-13.F4: an acknowledgement by id confirms the level that the clinician saw.

Hand-off 382: the link form sends the shown level, the route by id did not, so a clinician could acknowledge a level
that rose after they opened the list and silence the new page.
"""
from __future__ import annotations

import asyncio
import sys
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

CLINICIAN, OTHER = str(uuid4()), str(uuid4())
ALERTS = "/api/v1/notifications/crisis-alerts"
ROUTE = ALERTS + "/{alert_id}/acknowledge"


@pytest.fixture
def h(monkeypatch):
    clock, repo, calls = FixedClock(), InMemoryCrisisAlertRepository(), []
    app = FastAPI()
    app.include_router(api.crisis_router)
    app.state.crisis_alerts, app.state.clock = repo, clock
    caller = {"user_id": CLINICIAN, "roles": ["clinician"], "mfa": True}
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        token_type=TokenType.ACCESS, permissions=[], **caller)

    async def record(event_type, **kw):
        calls.append((event_type, kw))

    for module in (api, audit_runtime):
        monkeypatch.setattr(module, "audit", record)
    return SimpleNamespace(app=app, repo=repo, clock=clock, calls=calls, caller=caller,
                           client=httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test"))


async def _open(h, level: str = "HIGH"):
    return await contract.open_episode(h.repo, h.clock, level=level)


async def _ack(h, episode, **request):
    return await h.client.post(f"{ALERTS}/{episode.alert_id}/acknowledge", **request)


def _changed(level: str) -> tuple[int, dict]:
    return 409, {"detail": {"code": "ALERT_LEVEL_CHANGED", "level": level}}


async def test_a_level_that_rose_after_the_list_is_not_acknowledged(h) -> None:
    ep = await _open(h)
    [listed] = (await h.client.get(f"{ALERTS}?status=open")).json()["alerts"]
    await contract.raise_level(h.repo, h.clock, ep)
    before = await h.repo.get(ep.alert_id)
    h.calls.clear()
    refused = await _ack(h, ep, json={"level": listed["max_level"]})
    assert (refused.status_code, refused.json()) == _changed("CRITICAL")
    assert await h.repo.get(ep.alert_id) == before and before.status == "open"
    # One DENIED row, as the other refusals of this route; it names the patient whose level the answer told.
    assert h.calls == [(AuditEventType.PHI_WRITE, {
        "actor_id": CLINICIAN, "actor_type": "user", "action": f"POST {ROUTE}", "outcome": AuditOutcome.DENIED,
        "resource_type": "crisis_alert", "resource_id": str(ep.alert_id), "subject_user_id": str(ep.user_id),
        "details": {"method": "POST", "route": ROUTE, "status_code": 409}})]
    assert audit_runtime.sanitize_details(h.calls[0][1]["details"]) == h.calls[0][1]["details"]


async def _no_answer(alert_id):
    raise ConnectionError("the pool is gone")


async def _no_end(alert_id):
    await asyncio.Event().wait()


async def _nothing(alert_id):
    return None


@pytest.mark.parametrize("read", [_no_answer, _no_end, _nothing], ids=["fails", "hangs", "finds nothing"])
@pytest.mark.parametrize("current,shown", [("CRITICAL", "HIGH"), ("HIGH", "CRITICAL")])
async def test_a_refusal_needs_no_second_read_of_the_store(h, monkeypatch, read, current: str, shown: str) -> None:
    """The answer and the row come from the episode that was refused under the lock."""
    ep = await _open(h, current)
    with monkeypatch.context() as broken:
        broken.setattr(h.repo, "get", read)
        async with asyncio.timeout(5):
            refused = await _ack(h, ep, json={"level": shown})
    assert (refused.status_code, refused.json()) == _changed(current)
    assert [(kw["outcome"], kw["resource_id"], kw["subject_user_id"]) for _, kw in h.calls] == [
        (AuditOutcome.DENIED, str(ep.alert_id), str(ep.user_id))]
    assert (await h.repo.get(ep.alert_id)).status == "open"


async def test_the_level_of_the_answer_can_be_confirmed(h) -> None:
    ep = await _open(h)
    await contract.raise_level(h.repo, h.clock, ep)
    level = (await _ack(h, ep, json={"level": "HIGH"})).json()["detail"]["level"]
    h.calls.clear()
    done = await _ack(h, ep, json={"level": level})
    assert (done.status_code, set(done.json())) == (200, {"alert_id", "status", "acknowledged_at", "user_id"})
    assert done.json()["user_id"] == str(ep.user_id)
    assert (await h.repo.get(ep.alert_id)).status == "acknowledged"
    assert [(kw["action"], kw["outcome"]) for _, kw in h.calls] == [("acknowledge", AuditOutcome.SUCCESS)]
    assert "x-advice" not in done.headers


@pytest.mark.parametrize("current,shown", [
    ("CRITICAL", "HIGH"), ("HIGH", "CRITICAL"), ("HIGH", "ELEVATED"), ("HIGH", "NONE")])
async def test_only_the_current_level_acknowledges(h, current: str, shown: str) -> None:
    ep = await _open(h, current)
    refused = await _ack(h, ep, json={"level": shown})
    assert (refused.status_code, refused.json()) == _changed(current)
    assert (await h.repo.get(ep.alert_id)).status == "open"
    assert [kw["outcome"] for _, kw in h.calls] == [AuditOutcome.DENIED]


@pytest.mark.parametrize("request_", [
    {}, {"json": {}}, {"content": b"null", "headers": {"content-type": "application/json"}}],
    ids=["no body", "empty object", "null body"])
async def test_without_a_level_it_works_as_before_and_says_to_send_it(h, request_) -> None:
    ep = await _open(h)
    await contract.raise_level(h.repo, h.clock, ep)
    done = await _ack(h, ep, **request_)
    assert (done.status_code, done.json()["status"]) == (200, "acknowledged")
    assert set(done.json()) == {"alert_id", "status", "acknowledged_at", "user_id"}  # the body of before
    assert done.json()["user_id"] == str(ep.user_id)
    assert "level" in done.headers["x-advice"]
    assert (await h.repo.get(ep.alert_id)).status == "acknowledged"


@pytest.mark.parametrize("request_", [
    {"json": {"level": "SEVERE"}}, {"json": {"level": "high"}}, {"json": {"level": ""}}, {"json": {"level": None}},
    {"json": {"level": 3}}, {"json": {"level": ["HIGH"]}}, {"json": {"Level": "HIGH"}}, {"json": {"shown_level": "HIGH"}},
    {"json": ["HIGH"]}, {"json": "HIGH"}, {"data": {"level": "HIGH"}},
    {"content": b'{"level":"HIGH"}', "headers": {"content-type": "text/plain"}},
    {"content": b'{"level":', "headers": {"content-type": "application/json"}}],
    ids=["unknown word", "lower case", "empty", "null", "number", "list", "other case of the field", "other field",
         "list body", "string body", "form", "not declared as JSON", "cut off"])
async def test_an_unreadable_level_is_a_422_and_never_an_acknowledgement(h, request_) -> None:
    ep = await _open(h)
    assert (await _ack(h, ep, **request_)).status_code == 422
    assert (await h.repo.get(ep.alert_id)).status == "open"
    assert not [kw for _, kw in h.calls if kw["outcome"] is AuditOutcome.SUCCESS]


@pytest.mark.parametrize("second", [CLINICIAN, OTHER], ids=["the same clinician", "another one"])
async def test_a_repeated_acknowledgement_with_the_level_changes_nothing(h, second: str) -> None:
    ep = await _open(h)
    first = await _ack(h, ep, json={"level": "HIGH"})
    h.clock.advance(60)
    h.caller["user_id"] = second
    h.calls.clear()
    again = await _ack(h, ep, json={"level": "HIGH"})
    # Only the clinician who has the alert is told the patient again, and that is a read (WS-13.16).
    told = str(ep.user_id) if second == CLINICIAN else None
    assert (again.status_code, again.json()) == (200, first.json() | {"user_id": told})
    assert str((await h.repo.get(ep.alert_id)).acknowledged_by) == CLINICIAN
    assert [(event_type, kw["action"], kw["subject_user_id"]) for event_type, kw in h.calls] == (
        [(AuditEventType.PHI_READ, "acknowledge_repeat", told)] if told else [])


@pytest.mark.parametrize("second", [CLINICIAN, OTHER], ids=["the same clinician", "another one"])
async def test_a_repeat_after_a_rise_does_not_silence_the_new_page(h, second: str) -> None:
    ep = await _open(h)
    assert (await _ack(h, ep, json={"level": "HIGH"})).status_code == 200
    await contract.raise_level(h.repo, h.clock, ep)
    h.caller["user_id"] = second
    refused = await _ack(h, ep, json={"level": "HIGH"})
    assert (refused.status_code, refused.json()) == _changed("CRITICAL")
    assert (await h.repo.get(ep.alert_id)).status == "open"


async def test_a_resolved_or_unknown_alert_answers_as_before(h) -> None:
    ep = await _open(h)
    await h.repo.resolve(ep.alert_id, clinician_id=uuid4(), now=h.clock())
    resolved = await _ack(h, ep, json={"level": "CRITICAL"})
    assert (resolved.status_code, resolved.json()) == (409, {"detail": "ALERT_RESOLVED"})
    unknown = await h.client.post(f"{ALERTS}/{uuid4()}/acknowledge", json={"level": "HIGH"})
    assert (unknown.status_code, unknown.json()) == (404, {"detail": "ALERT_NOT_FOUND"})
    assert h.calls == []


async def test_a_refused_role_learns_no_level(h) -> None:
    ep = await _open(h, "CRITICAL")
    h.caller["roles"] = ["user"]
    refused = await _ack(h, ep, json={"level": "HIGH"})
    assert refused.status_code == 403 and "CRITICAL" not in refused.text
    [(_, kw)] = h.calls
    assert (kw["outcome"], kw["subject_user_id"]) == (AuditOutcome.DENIED, None)


def test_the_api_document_names_the_level(h) -> None:
    schema = h.app.openapi()
    operation = schema["paths"][ROUTE]["post"]
    assert "should send" in operation["description"] and "ALERT_LEVEL_CHANGED" in operation["description"]
    assert "level" in schema["components"]["schemas"]["AcknowledgeRequest"]["properties"]
    assert not operation["requestBody"].get("required", False)
