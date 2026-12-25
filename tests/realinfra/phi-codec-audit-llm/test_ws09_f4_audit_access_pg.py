"""WS-09.F4: the stored row of a read by POST and of a service request, on the real slot 011 table."""
from __future__ import annotations

import json
import uuid

import asyncpg
import pytest
import pytest_asyncio
from fastapi import Depends, FastAPI, Request
from httpx import ASGITransport, AsyncClient

from solace_security import audit_runtime as ar
from solace_security.audit import AuditEventType
from solace_security.auth import TokenType
from solace_security.middleware import (
    AuthenticatedService,
    AuthenticatedUser,
    get_current_service,
    get_current_user,
)

pytestmark = [pytest.mark.realinfra, pytest.mark.asyncio(loop_scope="session")]
KEY = "audit-key-A-" + "a" * 32
CALLER = "99999999-2222-4333-8444-555555555555"
LETTERS = "abcdefab-2222-4333-8444-5555555abcde"
TEXT = "zzsynthetic private words"


@pytest_asyncio.fixture(scope="module", loop_scope="session")
async def db(pg_migrated):
    return await pg_migrated.create_database(f"audit09f4_{uuid.uuid4().hex[:8]}")


@pytest_asyncio.fixture(loop_scope="session")
async def configured(db, monkeypatch):
    monkeypatch.setenv("AUDIT_HMAC_KEY", KEY)
    monkeypatch.setenv("AUDIT_HMAC_RETIRED_KEYS_JSON", "")
    ar.reset_audit_runtime()
    await ar.configure_service_audit("memory-service", db.app_pool)
    conn = await asyncpg.connect(db.dsn_superuser, timeout=30)
    try:
        yield conn
    finally:
        ar.reset_audit_runtime()
        await conn.close()


def _path(request: Request) -> str:
    return request.path_params["user_id"]


async def test_ws09_f4_the_stored_rows_name_the_person_and_the_event(configured) -> None:
    app = FastAPI()
    read = ar.audit_phi_access("memory", subject=_path, event_type=AuditEventType.PHI_READ)
    by_service = ar.audit_phi_service_access("personality", subject=_path, event_type=AuditEventType.PHI_READ)

    @app.post("/read/{user_id}", dependencies=[Depends(read)])
    async def read_route(user_id: str):
        return {}

    @app.post("/service/{user_id}", dependencies=[Depends(by_service)])
    async def service_route(user_id: str):
        return {}

    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(user_id=CALLER, token_type=TokenType.ACCESS)
    app.dependency_overrides[get_current_service] = lambda: AuthenticatedService(
        service_name="orchestrator-service", on_behalf_of=CALLER)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        for path in (f"/read/urn:uuid:{LETTERS}", f"/service/{{{LETTERS}}}", f"/read/{TEXT}"):
            assert (await client.post(path, json={"note": TEXT})).status_code == 200

    rows = await configured.fetch(
        "SELECT event_type, actor_type, actor_id, action, subject_user_id::text AS subject, details::text AS details"
        " FROM audit_events ORDER BY chain_seq")
    stored = [(row["event_type"], row["actor_type"], row["actor_id"], row["action"], row["subject"]) for row in rows]
    read_row = (AuditEventType.PHI_READ.value, "user", CALLER, "POST /read/{user_id}")
    assert stored == [
        (*read_row, LETTERS),
        (AuditEventType.PHI_READ.value, "service", "orchestrator-service", "POST /service/{user_id}", LETTERS),
        (*read_row, None),
    ]
    assert json.loads(rows[1]["details"])["on_behalf_of"] == CALLER
    assert json.loads(rows[2]["details"])["reason_code"] == "subject_not_a_uuid"
    assert TEXT not in repr([dict(row) for row in rows])
    assert (await ar.verify_chain()).ok
