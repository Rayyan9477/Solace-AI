"""Shared fakes for the Personality Service tests: a PHI codec and a recording connection pool (WS-18.4)."""
from __future__ import annotations

from base64 import urlsafe_b64decode, urlsafe_b64encode
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from uuid import UUID

import pytest

from solace_infrastructure.database import ConnectionPoolManager


class FakeCodec:
    """IF-13 stand-in: reversible and bound to field and owner, but not encryption."""

    active_key_id = "fake-k1"
    _prefix = f"enc:v1:{active_key_id}:"

    def encrypt(self, value: str | None, *, field: str, owner_id: str | UUID) -> str | None:
        if value is None:
            return None
        return self._prefix + urlsafe_b64encode(f"{field}|{owner_id}|{value}".encode()).decode()

    def decrypt(self, value: str | None, *, field: str, owner_id: str | UUID) -> str | None:
        if value is None:
            return None
        bound_field, bound_owner, plain = urlsafe_b64decode(value.removeprefix(self._prefix)).decode().split("|", 2)
        if (bound_field, bound_owner) != (field, str(owner_id)):
            raise ValueError("AAD mismatch")
        return plain


class RecordingConnection:
    """An asyncpg connection that records ``execute`` calls and serves canned ``rows``.

    ``statements`` holds the ``execute`` and ``fetchval`` calls together, in the order they were made.
    """

    def __init__(self) -> None:
        self.executed: list[tuple[str, tuple[Any, ...]]] = []
        self.statements: list[tuple[str, tuple[Any, ...]]] = []
        self.rows: list[dict[str, Any]] = []
        self.status = "INSERT 0 1"

    async def execute(self, sql: str, *args: Any) -> str:
        self.executed.append((sql, args))
        self.statements.append((sql, args))
        return self.status

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        return self.rows

    async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any] | None:
        return self.rows[0] if self.rows else None

    async def fetchval(self, sql: str, *args: Any) -> None:
        self.statements.append((sql, args))
        return None


class RecordingPool:
    """What ``ConnectionPoolManager`` was asked for: the pool names, and whether in a transaction."""

    def __init__(self) -> None:
        self.connection = RecordingConnection()
        self.pool_names: list[str] = []
        self.modes: list[str] = []

    def opener(self, mode: str) -> Any:
        @asynccontextmanager
        async def _open(pool_name: str = "default", **_: Any) -> AsyncIterator[RecordingConnection]:
            self.pool_names.append(pool_name)
            self.modes.append(mode)
            yield self.connection

        return _open


@pytest.fixture
def fake_codec() -> FakeCodec:
    return FakeCodec()


@pytest.fixture
def recording_cpm(monkeypatch: pytest.MonkeyPatch) -> RecordingPool:
    pool = RecordingPool()
    monkeypatch.setattr(ConnectionPoolManager, "acquire", pool.opener("acquire"))
    monkeypatch.setattr(ConnectionPoolManager, "transaction", pool.opener("transaction"))
    return pool
