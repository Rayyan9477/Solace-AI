"""WS-13.F5 on Postgres: the audit trail names every patient a clinician was shown, and it verifies.

A private database: other suites write to the shared one with their own keys, and this chain must verify as a whole.
"""
from __future__ import annotations

import json
from uuid import uuid4

import asyncpg
import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI

import notification_repo_contract as contract
from notification_fakes import FixedClock
from solace_security import audit_runtime
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user
from src import api
from src.infrastructure.crisis_alert_repository import PostgresCrisisAlertRepository

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]
ALERTS = "/api/v1/notifications/crisis-alerts"
CLINICIAN = str(uuid4())


@pytest_asyncio.fixture(loop_scope="session")
async def db(pg_migrated, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # the audit settings read a .env from the working directory
    monkeypatch.setenv("AUDIT_HMAC_KEY", "k" * 40)
    monkeypatch.setenv("AUDIT_HMAC_RETIRED_KEYS_JSON", "[]")
    db = await pg_migrated.create_database(f"audit13f5_{uuid4().hex[:8]}")
    audit_runtime.reset_audit_runtime()
    await audit_runtime.configure_service_audit("notification-service", db.app_pool)
    yield db
    audit_runtime.reset_audit_runtime()


async def test_ws13_f5_the_list_a_repeat_and_a_refusal_are_in_a_trail_that_verifies(db) -> None:
    repo, clock, roles = PostgresCrisisAlertRepository(db.app_pool), FixedClock(), ["clinician"]
    app = FastAPI()
    app.include_router(api.crisis_router)
    app.state.crisis_alerts, app.state.clock = repo, clock
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=CLINICIAN, token_type=TokenType.ACCESS, roles=list(roles), permissions=[], mfa=True)
    first, second, third = [await contract.open_episode(repo, clock) for _ in range(3)]

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        assert len((await client.get(f"{ALERTS}?status=open")).json()["alerts"]) == 3
        for _ in range(2):
            assert (await client.post(f"{ALERTS}/{first.alert_id}/acknowledge")).json()["user_id"] == str(first.user_id)
        roles[:] = ["user"]
        assert (await client.get(f"{ALERTS}?status=open")).status_code == 403
        assert (await client.post(f"{ALERTS}/{second.alert_id}/resolve")).status_code == 403

    conn = await asyncpg.connect(db.dsn_superuser, timeout=30)
    try:
        rows = await conn.fetch(
            "SELECT event_type, outcome, action, actor_id, resource_id, subject_user_id::text AS subject,"
            " details::text AS details FROM audit_events ORDER BY chain_seq")
    finally:
        await conn.close()
    stored = [(r["event_type"], r["outcome"], r["action"], r["resource_id"], r["subject"]) for r in rows]
    alert, patient = str(first.alert_id), str(first.user_id)
    assert stored[0] == ("phi_read", "success", f"GET {ALERTS}", None, None)
    assert sorted(stored[1:4]) == sorted(
        ("phi_read", "success", "list", str(e.alert_id), str(e.user_id)) for e in (first, second, third))
    assert stored[4:] == [
        ("crisis_alert_acknowledged", "success", "acknowledge", alert, patient),
        ("phi_read", "success", "acknowledge_repeat", alert, patient),
        ("phi_read", "denied", f"GET {ALERTS}", None, None),
        ("phi_write", "denied", f"POST {ALERTS}/{{alert_id}}/resolve", str(second.alert_id), None),
    ]
    assert {r["actor_id"] for r in rows} == {CLINICIAN}
    assert json.loads(rows[-1]["details"])["status_code"] == 403
    assert "suicidal_ideation" not in repr([dict(r) for r in rows])
    result = await audit_runtime.verify_chain()
    assert result.ok is True and result.checked == len(rows)
