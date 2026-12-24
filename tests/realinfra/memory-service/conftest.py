"""WS-17 real-infra fixtures: memory-service repositories on the IF-19 Postgres.

* ``superuser_conn`` -> an asyncpg connection to ``pg_migrated.dsn_superuser`` (with the pool's JSON codec). Tests
  seed and read back through it, because row level security does not bind it; the service itself never uses it.
* ``seed_users`` -> ``async seed_users(n) -> list[UUID]``: ``n`` synthetic users rows inserted as the superuser,
  deleted again (with the memory rows that cascade from them) after the test.
* ``cpm_default`` -> ConnectionPoolManager's ``"default"`` pool built from ``POSTGRES_*`` exactly as a service
  builds it, logging in as ``solace_app`` (NOSUPERUSER NOBYPASSRLS). ``pg_migrated``'s own ``"default"``
  registration is set aside for the test and put back afterwards, so later tests in the session still use it.
  Every statement on a memory table needs ``acting_as_user(user_id)``: without it a read finds nothing.
* ``phi_codec`` -> the process PHI codec on synthetic keys, with ``test-k1`` active; forgotten after the test.
"""
from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit
from uuid import UUID, uuid4

import asyncpg
import pytest
import pytest_asyncio

from solace_infrastructure.database.connection_manager import ConnectionPoolManager, init_connection

SeedUsers = Callable[[int], Awaitable[list[UUID]]]


@pytest_asyncio.fixture(loop_scope="session")
async def superuser_conn(pg_migrated: Any) -> AsyncIterator[asyncpg.Connection]:
    conn = await asyncpg.connect(pg_migrated.dsn_superuser, timeout=30)
    try:
        await init_connection(conn)
        yield conn
    finally:
        await conn.close()


@pytest_asyncio.fixture(loop_scope="session")
async def seed_users(superuser_conn: asyncpg.Connection) -> AsyncIterator[SeedUsers]:
    seeded: list[UUID] = []

    async def _seed(n: int) -> list[UUID]:
        ids = [uuid4() for _ in range(n)]
        now = datetime.now(UTC)
        for uid in ids:
            await superuser_conn.execute(
                "INSERT INTO users (id, created_at, updated_at, encryption_key_id, email, password_hash, display_name) "
                "VALUES ($1, $2, $2, 'none', $3, 'argon2-synthetic', 'Seed User')",
                uid, now, f"seed-{uid.hex}@test.invalid")
            seeded.append(uid)
        return ids

    yield _seed
    await superuser_conn.execute("DELETE FROM users WHERE id = ANY($1::uuid[])", seeded)


@pytest_asyncio.fixture(loop_scope="session")
async def cpm_default(pg_migrated: Any, monkeypatch: pytest.MonkeyPatch,
                      tmp_path: Path) -> AsyncIterator[asyncpg.Pool]:
    parts = urlsplit(pg_migrated.dsn_app)
    monkeypatch.setenv("POSTGRES_HOST", parts.hostname or "")
    monkeypatch.setenv("POSTGRES_PORT", str(parts.port))
    monkeypatch.setenv("POSTGRES_USER", unquote(parts.username or ""))
    monkeypatch.setenv("POSTGRES_PASSWORD", unquote(parts.password or ""))
    monkeypatch.setenv("POSTGRES_DATABASE", unquote(parts.path.lstrip("/")))
    monkeypatch.setenv("POSTGRES_SSL_MODE", "disable")
    monkeypatch.setenv("ENVIRONMENT", "test")
    # pg_migrated's "default" registration is set aside (not closed): close_all_pools() below would otherwise
    # close the session's app_pool under every later test that uses it.
    kept = {store: getattr(ConnectionPoolManager, store).pop("default", None)
            for store in ("_pools", "_pool_configs", "_locks")}
    await ConnectionPoolManager.close_all_pools()
    try:
        with contextlib.chdir(tmp_path):  # POSTGRES_* only: no .env from the working directory
            pool = await ConnectionPoolManager.get_pool("default")
        yield pool
    finally:
        await ConnectionPoolManager.close_all_pools()
        for store, value in kept.items():
            if value is not None:
                getattr(ConnectionPoolManager, store)["default"] = value


@pytest.fixture
def phi_codec(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Any]:
    # Imported here: the module is WS-09.7's, and the tests that need no codec must run without it.
    from solace_security.phi_codec import get_phi_codec, reset_phi_codec

    monkeypatch.setenv("ENCRYPTION_MASTER_KEY", "ab" * 32)
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", "search-salt-for-tests-0123456789")
    monkeypatch.setenv("ENCRYPTION_KEY_ID", "test-k1")
    monkeypatch.delenv("ENCRYPTION_RETIRED_KEYS_JSON", raising=False)
    reset_phi_codec()
    try:
        with contextlib.chdir(tmp_path):  # ENCRYPTION_* only: no .env from the working directory
            codec = get_phi_codec()
        yield codec
    finally:
        reset_phi_codec()
