"""WS-13.F9 (W45-crisis-2): an admin's acknowledgement ends the re-pages and leaves the place that opens the record."""
from __future__ import annotations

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
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user
from src import api
from src.infrastructure.crisis_alert_repository import InMemoryCrisisAlertRepository

ALERTS = "/api/v1/notifications/crisis-alerts"
ADMIN, CLINICIAN = str(uuid4()), str(uuid4())
RUNBOOK = Path(__file__).resolve().parents[3] / "docs/runbooks/crisis-escalation.md"


@pytest.fixture
def h(monkeypatch):
    clock, repo, rows = FixedClock(), InMemoryCrisisAlertRepository(), []

    async def audit(event_type, **fields):
        rows.append((event_type.value, fields["action"], fields["actor_id"], fields["subject_user_id"]))

    monkeypatch.setattr(api, "audit", audit)
    app = FastAPI()
    app.include_router(api.crisis_router)
    app.state.crisis_alerts, app.state.clock = repo, clock
    who = {}
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        token_type=TokenType.ACCESS, permissions=[], mfa=True, **who)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")

    async def acknowledge(ep, user_id, *roles):
        who.update(user_id=user_id, roles=list(roles))
        answer = await client.post(f"{ALERTS}/{ep.alert_id}/acknowledge", json={"level": ep.max_level})
        assert (answer.status_code, answer.json()["status"]) == (200, "acknowledged")
        return answer.json()["user_id"]

    return SimpleNamespace(repo=repo, clock=clock, client=client, rows=rows, acknowledge=acknowledge)


@pytest.mark.parametrize("by_link_first", [False, True], ids=["open", "after-a-link"])
async def test_a_clinician_is_recorded_after_an_admin(h, by_link_first) -> None:
    ep = await contract.open_episode(h.repo, h.clock)
    if by_link_first:
        token = await h.repo.issue_ack_token(ep.alert_id, recipient_hash="a" * 64, now=h.clock(), ttl_seconds=86_400)
        assert (await h.client.post(f"{ALERTS}/ack/{token}", data={"level": ep.max_level})).status_code == 200
        h.rows.clear()
    acked_at = h.clock()
    assert await h.acknowledge(ep, ADMIN, "admin") is None
    stored = await h.repo.get(ep.alert_id)
    assert (stored.status, stored.acknowledged_by, stored.acknowledged_at) == ("acknowledged", None, acked_at)
    h.clock.advance(300)
    # the patient is named, which is what opens the record (D-21)
    assert await h.acknowledge(ep, CLINICIAN, "clinician") == str(ep.user_id)
    stored = await h.repo.get(ep.alert_id)
    assert (str(stored.acknowledged_by), stored.acknowledged_at) == (CLINICIAN, acked_at)
    # who acknowledged is in the trail; an admin after the link changed nothing
    done = [("crisis_alert_acknowledged", "acknowledge", who, str(ep.user_id)) for who in (ADMIN, CLINICIAN)]
    assert h.rows == (done[1:] if by_link_first else done)


async def test_an_admin_who_is_a_clinician_too_takes_the_place(h) -> None:
    ep = await contract.open_episode(h.repo, h.clock)
    assert await h.acknowledge(ep, CLINICIAN, "admin", "clinician") == str(ep.user_id)
    assert str((await h.repo.get(ep.alert_id)).acknowledged_by) == CLINICIAN


async def test_after_a_rise_and_an_admin_the_clinician_who_had_the_alert_gets_the_record_again(h) -> None:
    ep = await contract.open_episode(h.repo, h.clock, level="HIGH")
    assert await h.acknowledge(ep, CLINICIAN, "clinician") == str(ep.user_id)
    await contract.raise_level(h.repo, h.clock, ep)
    ep = await h.repo.get(ep.alert_id)
    assert await h.acknowledge(ep, ADMIN, "admin") is None
    assert (await h.repo.get(ep.alert_id)).acknowledged_by is None  # so that any clinician can take over (ruling 3)
    assert await h.acknowledge(ep, CLINICIAN, "clinician") == str(ep.user_id)
    assert str((await h.repo.get(ep.alert_id)).acknowledged_by) == CLINICIAN


def test_the_runbook_says_that_a_rise_asks_for_step_3_again() -> None:
    section = RUNBOOK.read_text(encoding="utf-8").split("## Acknowledging a crisis alert\n", 1)[1].split("\n## ", 1)[0]
    (line,) = (line for line in section.splitlines() if "**After a rise, do step 3 again" in line)
    for needle in ("also when you did it before", "by link or by an admin", "names nobody", "your access", "ends"):
        assert needle in line, needle
    # "somebody was faster" is one reason of a closed record only, and the last one to think of
    (line,) = (line for line in section.splitlines() if "another clinician was first" in line)
    assert line.index("do step 3 again") < line.index("another clinician was first")
    (line,) = (line for line in section.splitlines() if "admin's acknowledgement" in line)
    assert "takes off the name" in line and "tell that clinician" in line


def test_the_runbook_says_that_an_admin_does_not_take_the_place() -> None:
    section = RUNBOOK.read_text(encoding="utf-8").split("## Acknowledging a crisis alert\n", 1)[1].split("\n## ", 1)[0]
    (line,) = (line for line in section.splitlines() if "admin's acknowledgement" in line)
    for needle in ("ends the re-pages", "opens no record", "clinician still has to do step 3"):
        assert needle in line, needle
