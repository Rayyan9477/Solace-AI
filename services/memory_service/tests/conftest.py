"""Shared fixtures for memory-service tests (WS-17.2, WS-17.4, WS-17.5).

``recording_cpm`` replaces the shared ConnectionPoolManager's ``acquire`` /
``transaction`` / ``close_pool`` / ``close_all_pools`` with recorders, so the
repository can be exercised without a real Postgres.

``memory_service_inmem`` is a real ``MemoryService`` with no stores, and ``memory_api`` serves
it over HTTP to a chosen principal; ``obo_headers`` signs real on-behalf-of tokens (WS-17.17, WS-17.18).

``fake_codec`` stands in for the PHI codec: reversible, and bound to field and owner like the real one.
"""
from __future__ import annotations

import base64
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any
from uuid import UUID

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import solace_security.middleware as security_middleware
from services.memory_service.src.api import router
from services.memory_service.src.domain.models import MemoryServiceSettings
from services.memory_service.src.domain.service import MemoryService
from solace_infrastructure.database.connection_manager import ConnectionPoolManager
from solace_security.auth import AuthSettings, InMemoryTokenBlacklist, JWTManager, TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user
from solace_security.service_auth import ServiceAuthSettings, ServiceTokenManager

_OBO_SECRET = "synthetic-contract-test-secret-0123456789abcdef"


class FakeCodec:
    """A ``FieldCodec`` without cryptography; ``decrypt`` refuses another field or owner."""

    active_key_id = "fake-k1"
    _prefix = f"enc:v1:{active_key_id}:"

    def encrypt(self, value: str | None, *, field: str, owner_id: str | UUID) -> str | None:
        if value is None:
            return None
        return self._prefix + base64.urlsafe_b64encode(f"{field}|{owner_id}|{value}".encode()).decode()

    def decrypt(self, value: str | None, *, field: str, owner_id: str | UUID) -> str | None:
        if value is None:
            return None
        sealed = base64.urlsafe_b64decode(value.removeprefix(self._prefix)).decode()
        bound_field, bound_owner, plaintext = sealed.split("|", 2)
        if (bound_field, bound_owner) != (field, str(owner_id)):
            raise ValueError("AAD mismatch")
        return plaintext


@pytest.fixture
def fake_codec() -> FakeCodec:
    return FakeCodec()


class RecordingConnection:
    """Stand-in for an asyncpg connection that records every call."""

    def __init__(self) -> None:
        self.executed: list[tuple[str, tuple]] = []
        self.fetched: list[tuple[str, tuple]] = []
        self.rows: list[dict[str, Any]] = []

    async def execute(self, sql: str, *args: Any) -> str:
        self.executed.append((sql, args))
        return "INSERT 0 1"

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        self.fetched.append((sql, args))
        return list(self.rows)

    async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any] | None:
        self.fetched.append((sql, args))
        return self.rows[0] if self.rows else None

    async def fetchval(self, sql: str, *args: Any) -> Any:
        self.fetched.append((sql, args))
        return None


class RecordingPoolManager:
    """What the ``recording_cpm`` fixture exposes to tests."""

    def __init__(self) -> None:
        self.connection = RecordingConnection()
        self.pool_names: list[str] = []
        self.closed: list[str] = []


@pytest.fixture
def recording_cpm(monkeypatch: pytest.MonkeyPatch) -> RecordingPoolManager:
    recorder = RecordingPoolManager()

    @asynccontextmanager
    async def _acquire(pool_name: str = "default", timeout: float = 10.0) -> AsyncIterator[RecordingConnection]:
        recorder.pool_names.append(pool_name)
        yield recorder.connection

    @asynccontextmanager
    async def _transaction(
        pool_name: str = "default", isolation: str = "read_committed"
    ) -> AsyncIterator[RecordingConnection]:
        recorder.pool_names.append(pool_name)
        yield recorder.connection

    async def _close_pool(name: str) -> None:
        recorder.closed.append(name)

    async def _close_all_pools() -> None:
        recorder.closed.append("*")

    monkeypatch.setattr(ConnectionPoolManager, "acquire", _acquire)
    monkeypatch.setattr(ConnectionPoolManager, "transaction", _transaction)
    monkeypatch.setattr(ConnectionPoolManager, "close_pool", _close_pool)
    monkeypatch.setattr(ConnectionPoolManager, "close_all_pools", _close_all_pools)
    return recorder


@pytest.fixture
def memory_service_inmem() -> MemoryService:
    """A real memory service with no stores, automatic consolidation or decay."""
    return MemoryService(MemoryServiceSettings(enable_auto_consolidation=False, enable_decay=False))


@pytest.fixture
def memory_api(memory_service_inmem: MemoryService) -> Callable[..., TestClient]:
    """``memory_api(user_id, roles=None, mfa=True)``: a client whose requests come from that user.

    ``mfa`` says whether staff signed in with a second factor (D-08); a caller without ``roles`` never did.
    """

    def _client(user_id: str, roles: list[str] | None = None, mfa: bool = True) -> TestClient:
        app = FastAPI()
        app.include_router(router, prefix="/api/v1/memory")
        app.state.memory_service = memory_service_inmem
        app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
            user_id=user_id, token_type=TokenType.ACCESS, roles=roles or ["user"], mfa=bool(roles) and mfa
        )
        return TestClient(app)

    return _client


@pytest.fixture
def obo_headers(monkeypatch: pytest.MonkeyPatch) -> Callable[[str], dict[str, str]]:
    """``obo_headers(user_id)``: the orchestrator's token for that user, checked by the real auth path (IF-04).

    Therapy forwards the same token (D-03), so it serves both consumers.
    """
    auth = AuthSettings(secret_key=_OBO_SECRET)
    manager = JWTManager(auth, token_blacklist=InMemoryTokenBlacklist())
    monkeypatch.setattr(security_middleware, "_get_jwt_manager", lambda: manager)
    tokens = ServiceTokenManager(auth, ServiceAuthSettings(service_name="orchestrator-service"))

    def _headers(user_id: str) -> dict[str, str]:
        credentials = tokens.create_service_token(
            "orchestrator-service", target_service="memory-service", on_behalf_of=user_id)
        return {"Authorization": f"Bearer {credentials.token}"}

    return _headers
