"""WS-13.F5 on Postgres: a crisis check, an escalation and a refusal are rows of a trail that verifies.

A private database: other suites write to the shared one with their own keys, and this chain must verify as a whole.
"""
from __future__ import annotations

import json
from decimal import Decimal
from uuid import uuid4

import asyncpg
import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI

from services.safety_service.src.api import router
from services.safety_service.src.domain.crisis_detector import CrisisDetector, DetectionResult
from services.safety_service.src.domain.escalation import EscalationManager, PostgresEscalationRepository
from services.safety_service.src.domain.service import SafetyService, SafetyServiceSettings
from services.safety_service.src.events import SafetyEventPublisher
from solace_common.enums import CrisisLevel
from solace_events.service_plane import shutdown_service_event_plane, start_service_event_plane
from solace_security import audit_runtime
from solace_security.middleware import AuthenticatedService, get_current_service
from solace_security.phi_codec import reset_phi_codec

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]
SERVICE, PREFIX = "safety-service", "/api/v1/safety"


class _Detector(CrisisDetector):
    """The lexicon takes too long to load here."""

    async def detect(self, content, **kwargs):
        return DetectionResult(crisis_detected=True, crisis_level=CrisisLevel.CRITICAL, risk_score=Decimal("0.9"),
                               categories=["suicidal_ideation"], trigger_indicators=["suicidal_ideation"],
                               detection_layers_triggered=[1])


@pytest_asyncio.fixture(loop_scope="session")
async def db(pg_migrated, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # the audit settings read a .env from the working directory
    monkeypatch.setenv("AUDIT_HMAC_KEY", "k" * 40)
    monkeypatch.setenv("AUDIT_HMAC_RETIRED_KEYS_JSON", "[]")
    monkeypatch.setenv("ENCRYPTION_MASTER_KEY", "ab" * 32)
    monkeypatch.setenv("ENCRYPTION_KEY_ID", "test-k1")
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", "synthetic-search-salt-for-tests")
    reset_phi_codec()
    db = await pg_migrated.create_database(f"audit13f5s_{uuid4().hex[:8]}")
    audit_runtime.reset_audit_runtime()
    await audit_runtime.configure_service_audit(SERVICE, db.app_pool)
    yield db
    audit_runtime.reset_audit_runtime()
    reset_phi_codec()


async def test_ws13_f5_the_readings_of_a_person_are_in_a_trail_that_verifies(db) -> None:
    patient, caller = str(uuid4()), {"service_name": "orchestrator-service", "permissions": ["service:read:safety"]}
    plane = await start_service_event_plane(SERVICE, pool=db.app_pool, strict=False, use_mock=True)
    try:
        service = SafetyService(SafetyServiceSettings(), _Detector(),
                                EscalationManager(repository=PostgresEscalationRepository(db.app_pool)),
                                SafetyEventPublisher(plane=plane))
        service._record_timeout_seconds = 20.0  # a loaded machine
        app = FastAPI()
        app.include_router(router, prefix=PREFIX)
        app.state.safety_service = service
        app.dependency_overrides[get_current_service] = lambda: AuthenticatedService(**caller)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            checked = await client.post(f"{PREFIX}/check", json={"user_id": patient, "content": "synthetic"})
            assert (checked.status_code, checked.json()["crisis_level"]) == (200, "CRITICAL")
            escalation = {"user_id": patient, "crisis_level": "HIGH", "reason": "synthetic"}
            assert (await client.post(f"{PREFIX}/escalate", json=escalation)).status_code == 403
            caller.update(service_name=SERVICE, permissions=["service:escalate"])
            assert (await client.post(f"{PREFIX}/escalate", json=escalation)).status_code == 201
    finally:
        await shutdown_service_event_plane(SERVICE)

    conn = await asyncpg.connect(db.dsn_superuser, timeout=30)
    try:
        rows = await conn.fetch(
            "SELECT event_type, outcome, action, actor_type, actor_id, subject_user_id::text AS subject,"
            " details::text AS details FROM audit_events ORDER BY chain_seq")
    finally:
        await conn.close()
    assert [(r["event_type"], r["outcome"], r["action"], r["actor_id"], r["subject"]) for r in rows] == [
        ("phi_write", "success", f"POST {PREFIX}/check", "orchestrator-service", patient),
        ("phi_write", "denied", f"POST {PREFIX}/escalate", "orchestrator-service", None),
        ("phi_write", "success", f"POST {PREFIX}/escalate", SERVICE, patient),
    ]
    assert {r["actor_type"] for r in rows} == {"service"}
    assert [json.loads(r["details"])["status_code"] for r in rows] == [200, 403, 201]
    assert "CRITICAL" not in repr([dict(r) for r in rows])
    result = await audit_runtime.verify_chain()
    assert result.ok is True and result.checked == len(rows)
