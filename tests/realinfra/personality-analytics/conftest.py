"""WS-18 real-infra fixtures on the IF-19 Postgres (used by WS-18.3, WS-18.4 and WS-18.12).

* ``superuser_conn`` -> an asyncpg connection to ``pg_migrated.dsn_superuser`` (with the pool's JSON codec). Tests
  seed and read back through it; the service itself never uses it.
* ``seed_users`` -> ``async seed_users(n) -> list[UUID]``: synthetic users rows inserted as the superuser.
* ``cpm_default`` -> ConnectionPoolManager's ``"default"`` pool built from ``POSTGRES_*`` exactly as a service
  builds it, logging in as ``solace_app`` (NOSUPERUSER NOBYPASSRLS), so every repository query runs under RLS.
  ``pg_migrated``'s own ``"default"`` registration is set aside for the test and put back afterwards, so later
  tests in the session still use it.
* ``phi_codec`` -> the process-wide PHI codec (IF-13, WS-09.7) built from synthetic ``ENCRYPTION_*`` values, and
  dropped again afterwards.
"""
from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit
from uuid import UUID, uuid4

import asyncpg
import pytest
import pytest_asyncio

from solace_infrastructure.database.connection_manager import ConnectionPoolManager, init_connection

_INSERT_USER = ("INSERT INTO users (id, created_at, updated_at, encryption_key_id, email, password_hash, display_name) "
                "VALUES ($1, now(), now(), 'none', $2, 'argon2-synthetic', 'Seed User')")


@pytest_asyncio.fixture(loop_scope="session")
async def superuser_conn(pg_migrated: Any) -> AsyncIterator[asyncpg.Connection]:
    conn = await asyncpg.connect(pg_migrated.dsn_superuser, timeout=30)
    try:
        await init_connection(conn)
        yield conn
    finally:
        await conn.close()


@pytest_asyncio.fixture(loop_scope="session")
async def seed_users(superuser_conn: asyncpg.Connection) -> Callable[[int], Awaitable[list[UUID]]]:
    async def _seed(n: int) -> list[UUID]:
        user_ids = [uuid4() for _ in range(n)]
        for user_id in user_ids:
            await superuser_conn.execute(_INSERT_USER, user_id, f"seed-{user_id.hex}@test.invalid")
        return user_ids

    return _seed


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
    # Imported here: solace_security.phi_codec arrives with WS-09.7, and the slot 021 tests do not need it.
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
