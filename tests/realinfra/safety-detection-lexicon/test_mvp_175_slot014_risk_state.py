"""Slot 014 (WS-12.14, MVP-175): the risk state of a user is stored in one row, which only that user can reach.

``pg_migrated.app_pool`` sets no user by itself. Every test sets one for a single transaction, so no pooled
connection keeps it.
"""
from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import NamedTuple

import asyncpg
import pytest
import pytest_asyncio

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

TABLE = "safety_user_risk_state"
PREDICATE = "(user_id = (NULLIF(current_setting('app.current_user_id'::text, true), ''::text))::uuid)"
TZ = "timestamp with time zone"
COLUMNS = {  # name: (type, NOT NULL, default)
    "user_id": ("uuid", True, None), "last_crisis_level": ("character varying(16)", False, None),
    "last_crisis_at": (TZ, False, None), "crisis_events": ("integer", True, "0"),
    "recent_levels": ("character varying(16)[]", True, "'{}'::character varying[]"),
    "updated_at": (TZ, True, "now()"),
}
INSERT = "INSERT INTO safety_user_risk_state (user_id) VALUES ($1)"
COUNT = "SELECT count(*) FROM safety_user_risk_state"


class Users(NamedTuple):
    a: uuid.UUID
    b: uuid.UUID


@pytest_asyncio.fixture(loop_scope="session")
async def users(pg_migrated) -> AsyncIterator[Users]:
    pair = Users(uuid.uuid4(), uuid.uuid4())
    for uid in pair:
        await pg_migrated.superuser_fetch(
            "INSERT INTO users (id, created_at, updated_at, encryption_key_id, email, password_hash, display_name) "
            "VALUES ($1, now(), now(), 'none', $2, 'synthetic', 'Synthetic')", uid, f"{uid}@test.invalid")
    try:
        yield pair
    finally:
        await pg_migrated.superuser_fetch("DELETE FROM users WHERE id = ANY($1)", list(pair))


@asynccontextmanager
async def _app(pg, user: uuid.UUID | None) -> AsyncIterator[asyncpg.Connection]:
    """One transaction as solace_app for ``user``; None sets no user at all."""
    async with pg.app_pool.acquire() as conn, conn.transaction():
        if user is not None:
            await conn.execute("SELECT set_config('app.current_user_id', $1, true)", str(user))
        yield conn


async def _rows_of(pg, user: uuid.UUID) -> int:
    """The user's rows as the superuser sees them: RLS cannot hide one."""
    rows = await pg.superuser_fetch("SELECT count(*) AS n FROM safety_user_risk_state WHERE user_id = $1", user)
    return rows[0]["n"]


async def test_mvp_175_table_forces_rls_and_the_policy_uses_nullif(pg_migrated) -> None:
    flags = await pg_migrated.superuser_fetch(
        "SELECT relrowsecurity, relforcerowsecurity FROM pg_class WHERE oid = to_regclass('public.' || $1::text)", TABLE)
    assert [tuple(f) for f in flags] == [(True, True)]
    policies = await pg_migrated.superuser_fetch(
        "SELECT policyname, permissive, roles::text[] AS roles, cmd, qual, with_check FROM pg_policies "
        "WHERE schemaname = 'public' AND tablename = $1", TABLE)
    assert [tuple(p) for p in policies] == [
        (f"{TABLE}_by_user", "PERMISSIVE", ["public"], "ALL", PREDICATE, PREDICATE)]


async def test_mvp_175_columns_and_keys(pg_migrated) -> None:
    columns = await pg_migrated.superuser_fetch(
        "SELECT a.attname, format_type(a.atttypid, a.atttypmod) AS type, a.attnotnull, "
        "pg_get_expr(d.adbin, d.adrelid) AS dflt FROM pg_attribute a "
        "LEFT JOIN pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum "
        "WHERE a.attrelid = to_regclass('public.' || $1::text) AND a.attnum > 0 AND NOT a.attisdropped", TABLE)
    assert {c["attname"]: (c["type"], c["attnotnull"], c["dflt"]) for c in columns} == COLUMNS
    constraints = await pg_migrated.superuser_fetch(
        "SELECT pg_get_constraintdef(oid) AS def FROM pg_constraint WHERE conrelid = to_regclass('public.' || $1::text)",
        TABLE)
    assert {c["def"] for c in constraints} == {  # no CHECK on the levels: a refused row loses the crisis watch
        "PRIMARY KEY (user_id)", "FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE"}


async def test_mvp_175_owner_can_write_and_read_own_row(pg_migrated, users) -> None:
    at = datetime.now(UTC)
    async with _app(pg_migrated, users.a) as conn:
        await conn.execute(INSERT, users.a)
        fresh = await conn.fetchrow("SELECT * FROM safety_user_risk_state")
        assert (fresh["last_crisis_level"], fresh["last_crisis_at"], fresh["crisis_events"],
                fresh["recent_levels"]) == (None, None, 0, [])
    async with _app(pg_migrated, users.a) as conn:
        assert await conn.execute(
            "UPDATE safety_user_risk_state SET last_crisis_level = 'HIGH', last_crisis_at = $1, crisis_events = 1, "
            "recent_levels = $2", at, ["NONE", "HIGH"]) == "UPDATE 1"
    async with _app(pg_migrated, users.a) as conn:
        row = await conn.fetchrow("SELECT * FROM safety_user_risk_state")
        assert (row["user_id"], row["last_crisis_level"], row["last_crisis_at"], row["crisis_events"],
                row["recent_levels"]) == (users.a, "HIGH", at, 1, ["NONE", "HIGH"])
        assert await conn.execute("DELETE FROM safety_user_risk_state") == "DELETE 1"
    assert await _rows_of(pg_migrated, users.a) == 0


async def test_mvp_175_other_users_rows_are_invisible(pg_migrated, users) -> None:
    async with _app(pg_migrated, users.a) as conn:
        await conn.execute(INSERT, users.a)
    async with _app(pg_migrated, users.b) as conn:
        assert await conn.fetchval(COUNT) == 0
        assert await conn.execute("UPDATE safety_user_risk_state SET crisis_events = 0") == "UPDATE 0"
        assert await conn.execute("DELETE FROM safety_user_risk_state") == "DELETE 0"
    assert await _rows_of(pg_migrated, users.a) == 1


async def test_mvp_175_nobody_writes_a_row_for_another_user(pg_migrated, users) -> None:
    with pytest.raises(asyncpg.InsufficientPrivilegeError):
        async with _app(pg_migrated, users.b) as conn:
            await conn.execute(INSERT, users.a)
    async with _app(pg_migrated, users.b) as conn:
        await conn.execute(INSERT, users.b)
    with pytest.raises(asyncpg.InsufficientPrivilegeError):  # nor hands over a row they own
        async with _app(pg_migrated, users.b) as conn:
            await conn.execute("UPDATE safety_user_risk_state SET user_id = $1", users.a)
    assert await _rows_of(pg_migrated, users.a) == 0


async def test_mvp_175_no_context_sees_nothing_and_cannot_write(pg_migrated, users) -> None:
    async with _app(pg_migrated, users.a) as conn:
        await conn.execute(INSERT, users.a)
    async with _app(pg_migrated, None) as conn:
        assert await conn.fetchval(COUNT) == 0
        assert await conn.execute("DELETE FROM safety_user_risk_state") == "DELETE 0"
    with pytest.raises(asyncpg.InsufficientPrivilegeError):  # a writer without a user fails loud
        async with _app(pg_migrated, None) as conn:
            await conn.execute(INSERT, users.b)


async def test_mvp_175_a_hard_deleted_account_leaves_no_risk_state(pg_migrated, users) -> None:
    for user in users:
        async with _app(pg_migrated, user) as conn:
            await conn.execute(INSERT, user)
    async with _app(pg_migrated, None) as conn:  # the cascade does not need the user's context
        assert await conn.execute("DELETE FROM users WHERE id = $1", users.a) == "DELETE 1"
    assert (await _rows_of(pg_migrated, users.a), await _rows_of(pg_migrated, users.b)) == (0, 1)
