"""Slot 018: memory PHI tables are RLS-isolated per user (WS-17.3).

Isolation runs twice: on a raw ``solace_app`` connection, where the test sets the user itself, and on the service's
own ``default`` pool, which takes the user from ``acting_as_user``.
"""
from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

import asyncpg
import pytest
import pytest_asyncio

from solace_common.request_context import acting_as_user
from solace_infrastructure.database.connection_manager import ConnectionPoolManager

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

_NOW = datetime.now(UTC)
# The NOT NULL columns without a server default, besides the five common ones that _insert adds.
ROWS: dict[str, dict[str, Any]] = {
    "session_summaries": {"session_number": 1, "summary_text": "enc:v1:synthetic", "session_date": _NOW},
    "therapeutic_events": {"event_type": "synthetic", "title": "enc:v1:synthetic",
                           "description": "enc:v1:synthetic", "occurred_at": _NOW, "ingested_at": _NOW},
    "memory_user_profiles": {},
}
SLOT_TABLES = tuple(ROWS)
RLS_TABLES = ("memory_records", *SLOT_TABLES)  # memory_records has been under RLS since 002
_PREDICATE = "(user_id = (NULLIF(current_setting('app.current_user_id'::text, true), ''::text))::uuid)"


async def _insert(conn: Any, table: str, owner: UUID) -> UUID:
    row = {"id": uuid4(), "user_id": owner, "created_at": _NOW, "updated_at": _NOW, "encryption_key_id": "test-k1",
           **ROWS[table]}
    if table == "session_summaries":
        row["session_id"] = uuid4()
    names, params = ", ".join(row), ", ".join(f"${i}" for i in range(1, len(row) + 1))
    await conn.execute(f"INSERT INTO {table} ({names}) VALUES ({params})", *row.values())  # noqa: S608
    return row["id"]


async def _ids(conn: Any, table: str) -> set[UUID]:
    return {r["id"] for r in await conn.fetch(f"SELECT id FROM {table}")}  # noqa: S608


async def _act_as(conn: asyncpg.Connection, user: UUID | None) -> None:
    await conn.execute("SELECT set_config('app.current_user_id', $1, false)", str(user) if user else "")


@pytest_asyncio.fixture(loop_scope="session")
async def app_conn(pg_migrated) -> AsyncIterator[asyncpg.Connection]:
    """A fresh solace_app session, so ``app.current_user_id`` has never been set on it."""
    conn = await asyncpg.connect(pg_migrated.dsn_app, timeout=30)
    try:
        yield conn
    finally:
        await conn.close()


@pytest.mark.parametrize("table", RLS_TABLES)
async def test_slot018_rls_is_forced_with_one_nullif_policy(superuser_conn, table) -> None:
    flags = await superuser_conn.fetchrow(
        "SELECT relrowsecurity, relforcerowsecurity FROM pg_class WHERE oid = $1::text::regclass", table)
    policies = await superuser_conn.fetch(
        "SELECT policyname, permissive, roles::text[] AS roles, cmd, qual, with_check FROM pg_policies "
        "WHERE schemaname = 'public' AND tablename = $1", table)
    assert tuple(flags) == (True, True)
    assert [tuple(p) for p in policies] == [
        (f"{table}_by_user", "PERMISSIVE", ["public"], "ALL", _PREDICATE, _PREDICATE)]


@pytest.mark.parametrize("table", SLOT_TABLES)
async def test_slot018_solace_app_cannot_write_or_read_another_users_row(app_conn, seed_users, table) -> None:
    owner, intruder = await seed_users(2)
    await _act_as(app_conn, intruder)
    with pytest.raises(asyncpg.InsufficientPrivilegeError, match="row-level security"):
        await _insert(app_conn, table, owner)
    await _act_as(app_conn, owner)
    row = await _insert(app_conn, table, owner)
    assert await _ids(app_conn, table) == {row}
    await _act_as(app_conn, intruder)
    assert await _ids(app_conn, table) == set()


@pytest.mark.parametrize("table", SLOT_TABLES)
async def test_slot018_without_a_user_nothing_is_read_or_written(
        app_conn, superuser_conn, seed_users, table) -> None:
    [owner] = await seed_users(1)
    row = await _insert(superuser_conn, table, owner)
    assert await _ids(app_conn, table) == set()  # the setting was never set
    with pytest.raises(asyncpg.InsufficientPrivilegeError, match="row-level security"):
        await _insert(app_conn, table, owner)
    await _act_as(app_conn, owner)
    assert await _ids(app_conn, table) == {row}
    await _act_as(app_conn, None)  # what the pool leaves behind on release
    assert await _ids(app_conn, table) == set()
    with pytest.raises(asyncpg.InsufficientPrivilegeError, match="row-level security"):
        await _insert(app_conn, table, owner)


@pytest.mark.parametrize("table", SLOT_TABLES)
async def test_slot018_service_pool_isolates_every_command(cpm_default, superuser_conn, seed_users, table) -> None:
    owner, intruder = await seed_users(2)
    with acting_as_user(owner):
        async with ConnectionPoolManager.acquire("default") as conn:
            row = await _insert(conn, table, owner)
            assert await _ids(conn, table) == {row}
            with pytest.raises(asyncpg.InsufficientPrivilegeError, match="row-level security"):
                await conn.execute(f"UPDATE {table} SET user_id = $1 WHERE id = $2", intruder, row)  # noqa: S608
    with acting_as_user(intruder):
        async with ConnectionPoolManager.acquire("default") as conn:
            assert await _ids(conn, table) == set()
            assert await conn.execute(
                f"UPDATE {table} SET encryption_key_id = 'taken' WHERE id = $1", row) == "UPDATE 0"  # noqa: S608
            assert await conn.execute(f"DELETE FROM {table} WHERE id = $1", row) == "DELETE 0"  # noqa: S608
    stored = await superuser_conn.fetchrow(
        f"SELECT user_id, encryption_key_id FROM {table} WHERE id = $1", row)  # noqa: S608
    assert tuple(stored) == (owner, "test-k1")
    with acting_as_user(owner):
        async with ConnectionPoolManager.acquire("default") as conn:
            assert await conn.execute(f"DELETE FROM {table} WHERE id = $1", row) == "DELETE 1"  # noqa: S608


async def test_slot018_records_the_no_user_facts_decision(superuser_conn) -> None:
    # Guard, not a defect test: facts are memory_records rows (D-01), so this passed before the slot was filled too.
    assert await superuser_conn.fetchval("SELECT to_regclass('public.user_facts')") is None
