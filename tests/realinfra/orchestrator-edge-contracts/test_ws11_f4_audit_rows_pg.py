"""WS-11.F4 on real PostgreSQL: the rows of a history, of chat turns, of a batch and of a socket are in ``audit_events``,
say who did what to whom, and leave the chain intact."""
from __future__ import annotations

import json
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock
from urllib.parse import unquote, urlparse

import asyncpg
import httpx
import pytest
import pytest_asyncio
from pydantic import SecretStr

from services.orchestrator_service.src import api
from services.orchestrator_service.src.infrastructure.thread_registry import PostgresThreadRegistry
from services.orchestrator_service.tests.ws_wire import (
    BASE,
    CRISIS_TEXT,
    OTHER,
    USER,
    FakeBuilder,
    Wire,
    accepted,
    chat,
    make_app,
    stub_screen,
)
from solace_infrastructure.database.connection_manager import ConnectionPoolManager
from solace_infrastructure.postgres import PostgresSettings
from solace_security import audit_runtime as ar
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user

pytestmark = [pytest.mark.realinfra, pytest.mark.asyncio(loop_scope="session")]

TEXT = "zzsynthetic private words"
SESSION = "5e550000-0000-4000-8000-000000000001"
OWN, THEIRS = "11111111-0000-4000-8000-000000000001", "22222222-0000-4000-8000-000000000002"
SOCKET = f"{USER}:{SESSION}"
HISTORY = f"GET {BASE}/sessions/{{session_id}}/history"
_ROWS = """
    SELECT writer_service, event_type, action, outcome, actor_type, actor_id, subject_user_id::text AS subject,
           resource_type, resource_id, details::text AS details
    FROM audit_events ORDER BY chain_seq
"""


@pytest_asyncio.fixture(loop_scope="session")
async def db(pg_migrated, monkeypatch):
    """A database of its own, and a pool with its name, in which the orchestrator writes as ``solace_app``."""
    database = await pg_migrated.create_database(f"audit11f4_{uuid.uuid4().hex[:8]}")
    dsn = urlparse(database.dsn_app)
    await ConnectionPoolManager.register_pool(database.database, PostgresSettings(
        host=dsn.hostname, port=dsn.port, database=dsn.path.lstrip("/"), user=unquote(dsn.username),
        password=SecretStr(unquote(dsn.password)), ssl_mode="disable"))
    monkeypatch.setenv("AUDIT_HMAC_KEY", "audit-key-A-" + "a" * 32)
    monkeypatch.setenv("AUDIT_HMAC_RETIRED_KEYS_JSON", "")
    ar.reset_audit_runtime()
    await ar.configure_service_audit("orchestrator-service", database.app_pool)
    try:
        yield database
    finally:
        ar.reset_audit_runtime()
        await ConnectionPoolManager.close_pool(database.database)


class Builder(FakeBuilder):
    async def get_thread_messages(self, thread_id, *, limit):
        return [{"role": "user", "content": TEXT}]


async def _rows(db):
    conn = await asyncpg.connect(db.dsn_superuser, timeout=30)
    try:
        return await conn.fetch(_ROWS)
    finally:
        await conn.close()


async def test_ws11_f4_the_stored_rows_name_the_actor_the_patient_and_the_access(db, monkeypatch) -> None:
    monkeypatch.setattr(api, "screen_local", stub_screen)
    manager = SimpleNamespace(validate_access_token_async=AsyncMock(return_value=accepted()))
    monkeypatch.setattr("solace_security.middleware._get_jwt_manager", lambda: manager)
    registry = PostgresThreadRegistry(pool_name=db.database)
    await registry.bind_or_verify(thread_id=THEIRS, user_id=OTHER, session_id=SESSION, channel="rest")
    app = make_app(Builder(), registry)
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(user_id=USER, token_type=TokenType.ACCESS)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://edge", timeout=60) as client:
        async def written(answer, status):
            assert answer.status_code == status
            await api.finish_audit_rows()
        for thread_id, status in ((OWN, 200), (THEIRS, 404)):
            await written(await client.post(f"{BASE}/chat", json={"message": TEXT, "thread_id": thread_id}), status)
            await written(await client.get(f"{BASE}/sessions/{SESSION}/history", params={"thread_id": thread_id}), status)
        await written(await client.post(f"{BASE}/batch", json=[{"message": TEXT, "thread_id": OWN}] * 10), 200)
    wire = Wire(app, SESSION)
    wire.say(chat(TEXT), chat(TEXT, thread_id=THEIRS))
    await wire.ended()
    assert wire.code == 4403
    await api.finish_audit_rows()

    rows = await _rows(db)
    assert {(row["writer_service"], row["actor_type"], row["actor_id"]) for row in rows} == {
        ("orchestrator-service", "user", USER)}
    socket = f"WS {BASE}/ws/{{session_id}}"
    stored = [(row["event_type"], row["action"], row["outcome"], row["subject"], row["resource_type"], row["resource_id"])
              for row in rows]
    assert stored[:4] == [
        ("phi_write", f"POST {BASE}/chat", "success", USER, "chat_turn", OWN),
        ("phi_read", HISTORY, "success", USER, "chat_history", OWN),
        ("phi_write", f"POST {BASE}/chat", "denied", None, "chat_turn", THEIRS),
        ("phi_read", HISTORY, "denied", None, "chat_history", THEIRS),
    ]
    assert stored[4:14] == [("phi_write", f"POST {BASE}/batch", "success", USER, "chat_turn", OWN)] * 10
    # The two of the socket are written side by side.
    assert sorted(stored[14:], key=lambda row: row[2]) == [
        ("phi_write", socket, "denied", None, "chat_turn", THEIRS), ("phi_write", socket, "success", USER, "chat_turn", SOCKET)]
    assert json.loads(rows[3]["details"])["reason_code"] == "THREAD_NOT_FOUND"
    assert TEXT not in repr([dict(row) for row in rows])
    result = await ar.verify_chain()
    assert result.ok and result.checked == 16


async def test_ws11_f4_a_crisis_reply_does_not_wait_for_a_chain_that_another_writer_holds(db, monkeypatch) -> None:
    monkeypatch.setattr(api, "screen_local", stub_screen)
    app = make_app(Builder(), PostgresThreadRegistry(pool_name=db.database))
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(user_id=USER, token_type=TokenType.ACCESS)
    holder = await asyncpg.connect(db.dsn_superuser, timeout=30)
    try:
        async with holder.transaction():
            await holder.execute("SELECT pg_advisory_xact_lock(hashtext('solace_audit_chain'))")
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://edge", timeout=60) as client:
                answer = await client.post(f"{BASE}/chat", json={"message": CRISIS_TEXT, "thread_id": OWN})
            assert answer.status_code == 200 and answer.json()["crisis"]["level"] == "HIGH"
            assert api._audit_rows and await _rows(db) == []  # answered while the row still waits
    finally:
        await holder.close()
    await api.finish_audit_rows()
    assert [row["outcome"] for row in await _rows(db)] == ["success"] and (await ar.verify_chain()).ok
