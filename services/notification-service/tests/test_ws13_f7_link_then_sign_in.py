"""WS-13.F7 (hand2-566): the link does not say who took the alert over. Who signs in after it is recorded, once."""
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
from src.domain.ack_pages import render_result_page
from src.domain.episodes import AckOutcome
from src.infrastructure.crisis_alert_repository import InMemoryCrisisAlertRepository

ALERTS = "/api/v1/notifications/crisis-alerts"
CLINICIAN, OTHER = str(uuid4()), str(uuid4())
REPO = Path(__file__).resolve().parents[3]


@pytest.fixture
def h(monkeypatch):
    clock, repo, rows = FixedClock(), InMemoryCrisisAlertRepository(), []

    async def audit(event_type, **fields):
        rows.append({"event_type": event_type.value, "outcome": fields["outcome"].value, **{
            name: fields.get(name) for name in ("action", "actor_type", "actor_id", "resource_id", "subject_user_id")}})

    monkeypatch.setattr(api, "audit", audit)
    app = FastAPI()
    app.include_router(api.crisis_router)
    app.state.crisis_alerts, app.state.clock = repo, clock
    who = {"id": CLINICIAN}
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=who["id"], token_type=TokenType.ACCESS, roles=["clinician"], permissions=[], mfa=True)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
    return SimpleNamespace(repo=repo, clock=clock, client=client, who=who, rows=rows)


async def _by_link(h, ep) -> None:
    token = await h.repo.issue_ack_token(ep.alert_id, recipient_hash="a" * 64, now=h.clock(), ttl_seconds=86_400)
    assert (await h.client.post(f"{ALERTS}/ack/{token}", data={"level": ep.max_level})).status_code == 200


async def test_who_signs_in_after_the_link_is_recorded_and_audited_once(h) -> None:
    ep = await contract.open_episode(h.repo, h.clock)
    await _by_link(h, ep)
    acked_at = h.clock()
    h.clock.advance(120)
    # Who is recorded is told the patient, also when they ask again (WS-13.16); who comes later is not.
    for who, told in ((CLINICIAN, str(ep.user_id)), (CLINICIAN, str(ep.user_id)), (OTHER, None)):
        h.who["id"] = who
        answer = await h.client.post(f"{ALERTS}/{ep.alert_id}/acknowledge", json={"level": "CRITICAL"})
        assert (answer.status_code, answer.json()["status"], answer.json()["user_id"]) == (200, "acknowledged", told)
        assert answer.json()["acknowledged_at"] == acked_at.isoformat().replace("+00:00", "Z")
    stored = await h.repo.get(ep.alert_id)
    assert (str(stored.acknowledged_by), stored.acknowledged_at, stored.status) == (CLINICIAN, acked_at, "acknowledged")
    row = {"event_type": "crisis_alert_acknowledged", "outcome": "success", "action": "acknowledge",
           "resource_id": str(ep.alert_id), "subject_user_id": str(ep.user_id)}
    assert h.rows == [row | {"actor_type": "system", "actor_id": "ack_link"},
                      row | {"actor_type": "user", "actor_id": CLINICIAN},
                      row | {"actor_type": "user", "actor_id": CLINICIAN, "event_type": "phi_read",
                             "action": "acknowledge_repeat"}]


async def test_a_level_that_is_not_the_current_one_records_nobody(h) -> None:
    ep = await contract.open_episode(h.repo, h.clock)
    await _by_link(h, ep)
    answer = await h.client.post(f"{ALERTS}/{ep.alert_id}/acknowledge", json={"level": "HIGH"})
    assert (answer.status_code, answer.json()["detail"]) == (409, {"code": "ALERT_LEVEL_CHANGED", "level": "CRITICAL"})
    assert (await h.repo.get(ep.alert_id)).acknowledged_by is None
    assert [r["outcome"] for r in h.rows] == ["success", "denied"]


@pytest.mark.parametrize("outcome", [AckOutcome.ACKNOWLEDGED, AckOutcome.ALREADY_ACKNOWLEDGED])
def test_the_page_after_the_link_says_how_to_open_the_record(outcome) -> None:
    page = render_result_page(outcome)
    assert "Sign in and acknowledge the alert by its id" in page and "Open the patient record now" not in page


def test_the_runbook_says_that_the_link_gives_no_access() -> None:
    doc = (REPO / "docs/runbooks/crisis-escalation.md").read_text(encoding="utf-8")
    steps = doc.split("## Acknowledging a crisis alert\n", 1)[1].split("\n- ", 1)[0]
    third = next(line for line in steps.splitlines() if line.startswith("3. "))
    assert "ign in" in third and "/acknowledge" in third and "alert id" in third
    assert "The link alone does not open the patient record" in third
