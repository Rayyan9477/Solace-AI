"""MVP-344 / MVP-099: slot 013 creates the MFA tables under per-user RLS and a context-free reset-token table.

Every statement runs as solace_app and sets its user for one transaction only, so no pooled connection keeps one.
"""
from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import NamedTuple
from uuid import UUID, uuid4

import asyncpg
import pytest
import pytest_asyncio

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

RLS_TABLES = ("user_mfa_factors", "mfa_recovery_codes")
TABLES = (*RLS_TABLES, "password_reset_tokens")
PREDICATE = "(user_id = (NULLIF(current_setting('app.current_user_id'::text, true), ''::text))::uuid)"
TZ = "timestamp with time zone"
COLUMNS = {  # table: {name: (type, NOT NULL, default)}
    "user_mfa_factors": {
        "user_id": ("uuid", True, None),
        "factor_type": ("character varying(16)", True, "'totp'::character varying"),
        "secret_ciphertext": ("text", True, None), "encryption_key_id": ("character varying(32)", True, None),
        "confirmed_at": (TZ, False, None), "last_used_step": ("bigint", False, None),
        "created_at": (TZ, True, "now()"), "updated_at": (TZ, True, "now()")},
    "mfa_recovery_codes": {
        "id": ("uuid", True, None), "user_id": ("uuid", True, None), "code_hash": ("character(64)", True, None),
        "used_at": (TZ, False, None), "created_at": (TZ, True, "now()")},
    "password_reset_tokens": {
        "token_hash": ("character(64)", True, None), "user_id": ("uuid", True, None),
        "created_at": (TZ, True, "now()"), "expires_at": (TZ, True, None), "used_at": (TZ, False, None)},
}
_TO_USERS = "FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE"
CONSTRAINTS = {
    "user_mfa_factors": {"PRIMARY KEY (user_id)", _TO_USERS,
                         "CHECK (((factor_type)::text = 'totp'::text))"},
    "mfa_recovery_codes": {"PRIMARY KEY (id)", _TO_USERS, "UNIQUE (user_id, code_hash)"},
    "password_reset_tokens": {"PRIMARY KEY (token_hash)", _TO_USERS},
}
INSERT_FACTOR = ("INSERT INTO user_mfa_factors (user_id, secret_ciphertext, encryption_key_id) "
                 "VALUES ($1, 'enc:v1:k1:synthetic', 'k1')")
INSERT_CODE = "INSERT INTO mfa_recovery_codes (id, user_id, code_hash) VALUES (gen_random_uuid(), $1, repeat('a', 64))"
INSERTS = {"user_mfa_factors": INSERT_FACTOR, "mfa_recovery_codes": INSERT_CODE}
INSERT_TOKEN = "INSERT INTO password_reset_tokens (token_hash, user_id, expires_at) VALUES ($1, $2, $3)"


class Users(NamedTuple):
    a: UUID
    b: UUID


@pytest_asyncio.fixture(loop_scope="session")
async def users(pg_migrated, insert_minimal_user) -> AsyncIterator[Users]:
    su = await asyncpg.connect(pg_migrated.dsn_superuser)
    try:
        pair = Users(await insert_minimal_user(su), await insert_minimal_user(su))
        try:
            yield pair
        finally:
            await su.execute("DELETE FROM users WHERE id = ANY($1)", list(pair))
    finally:
        await su.close()


@asynccontextmanager
async def _app(pg, user: UUID | None) -> AsyncIterator[asyncpg.Connection]:
    """One transaction as solace_app for ``user``; None is a request without a user."""
    async with pg.app_pool.acquire() as conn, conn.transaction():
        await conn.execute("SELECT set_config('app.current_user_id', $1, true)", str(user) if user else "")
        yield conn


async def _rows_of(pg, table: str, user: UUID) -> int:
    """The user's rows as the superuser sees them: RLS cannot hide one that was left behind."""
    rows = await pg.superuser_fetch(f"SELECT count(*) AS n FROM {table} WHERE user_id = $1", user)  # noqa: S608
    return rows[0]["n"]


async def test_mvp_344_slot_013_tables_exist_with_the_right_rls(pg_migrated) -> None:
    flags = await pg_migrated.superuser_fetch(
        "SELECT relname, relrowsecurity, relforcerowsecurity FROM pg_class WHERE relname = ANY($1)", list(TABLES))
    assert {r["relname"]: (r["relrowsecurity"], r["relforcerowsecurity"]) for r in flags} == {
        "user_mfa_factors": (True, True), "mfa_recovery_codes": (True, True), "password_reset_tokens": (False, False)}
    policies = await pg_migrated.superuser_fetch(
        "SELECT tablename, policyname, permissive, roles::text[] AS roles, cmd, qual, with_check FROM pg_policies "
        "WHERE schemaname = 'public' AND tablename = ANY($1) ORDER BY tablename DESC", list(TABLES))
    assert [tuple(p) for p in policies] == [
        (table, f"{table}_by_user", "PERMISSIVE", ["public"], "ALL", PREDICATE, PREDICATE) for table in RLS_TABLES]


@pytest.mark.parametrize("table", TABLES)
async def test_mvp_344_slot_013_columns_keys_and_index(pg_migrated, table) -> None:
    columns = await pg_migrated.superuser_fetch(
        "SELECT a.attname, format_type(a.atttypid, a.atttypmod) AS type, a.attnotnull, "
        "pg_get_expr(d.adbin, d.adrelid) AS dflt FROM pg_attribute a "
        "LEFT JOIN pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum "
        "WHERE a.attrelid = to_regclass($1::text) AND a.attnum > 0 AND NOT a.attisdropped", f"public.{table}")
    assert {c["attname"]: (c["type"], c["attnotnull"], c["dflt"]) for c in columns} == COLUMNS[table]
    constraints = await pg_migrated.superuser_fetch(
        "SELECT pg_get_constraintdef(oid) AS def FROM pg_constraint WHERE conrelid = to_regclass($1::text)",
        f"public.{table}")
    assert {c["def"] for c in constraints} == CONSTRAINTS[table]
    if table != "user_mfa_factors":  # there user_id is the key
        indexes = await pg_migrated.superuser_fetch(
            "SELECT indexdef FROM pg_indexes WHERE schemaname = 'public' AND tablename = $1", table)
        assert any(i["indexdef"].endswith("(user_id)") for i in indexes)


@pytest.mark.parametrize("table", RLS_TABLES)
async def test_mvp_344_rows_are_invisible_and_unwritable_across_users(pg_migrated, users, table) -> None:
    async with _app(pg_migrated, users.a) as conn:
        await conn.execute(INSERTS[table], users.a)
        assert await conn.fetchval(f"SELECT count(*) FROM {table}") == 1  # noqa: S608
    for other in (users.b, None):
        async with _app(pg_migrated, other) as conn:
            assert await conn.fetchval(f"SELECT count(*) FROM {table}") == 0  # noqa: S608
            assert await conn.execute(f"UPDATE {table} SET created_at = now()") == "UPDATE 0"  # noqa: S608
            assert await conn.execute(f"DELETE FROM {table}") == "DELETE 0"  # noqa: S608
    assert await _rows_of(pg_migrated, table, users.a) == 1


@pytest.mark.parametrize("table", RLS_TABLES)
async def test_mvp_344_nobody_writes_a_row_for_another_user(pg_migrated, users, table) -> None:
    for writer in (users.b, None):
        with pytest.raises(asyncpg.InsufficientPrivilegeError):
            async with _app(pg_migrated, writer) as conn:
                await conn.execute(INSERTS[table], users.a)
    async with _app(pg_migrated, users.b) as conn:
        await conn.execute(INSERTS[table], users.b)
    with pytest.raises(asyncpg.InsufficientPrivilegeError):  # nor hands over a row they own
        async with _app(pg_migrated, users.b) as conn:
            await conn.execute(f"UPDATE {table} SET user_id = $1", users.a)  # noqa: S608
    assert await _rows_of(pg_migrated, table, users.a) == 0


async def test_mvp_344_a_user_has_one_totp_factor_and_each_code_once(pg_migrated, users) -> None:
    async with _app(pg_migrated, users.a) as conn:
        await conn.execute(INSERT_FACTOR, users.a)
        await conn.execute(INSERT_CODE, users.a)
    for insert in (INSERT_FACTOR, INSERT_CODE):
        with pytest.raises(asyncpg.UniqueViolationError):
            async with _app(pg_migrated, users.a) as conn:
                await conn.execute(insert, users.a)
    with pytest.raises(asyncpg.CheckViolationError):
        async with _app(pg_migrated, users.a) as conn:
            await conn.execute("UPDATE user_mfa_factors SET factor_type = 'sms'")


async def test_mvp_099_reset_tokens_work_without_a_user_context(pg_migrated, users) -> None:
    token_hash, expires_at = uuid4().hex * 2, datetime.now(UTC) + timedelta(minutes=30)
    async with _app(pg_migrated, None) as conn:
        await conn.execute(INSERT_TOKEN, token_hash, users.a, expires_at)
    redeem = ("UPDATE password_reset_tokens SET used_at = now() "
              "WHERE token_hash = $1 AND used_at IS NULL AND expires_at > now() RETURNING user_id")
    async with _app(pg_migrated, None) as conn:
        assert await conn.fetchval(redeem, token_hash) == users.a
        assert await conn.fetchval(redeem, token_hash) is None  # one use
    with pytest.raises(asyncpg.UniqueViolationError):
        async with _app(pg_migrated, None) as conn:
            await conn.execute(INSERT_TOKEN, token_hash, users.b, expires_at)


async def test_mvp_344_a_hard_deleted_account_leaves_no_factor_code_or_token(pg_migrated, users) -> None:
    for user in users:
        async with _app(pg_migrated, user) as conn:
            await conn.execute(INSERT_FACTOR, user)
            await conn.execute(INSERT_CODE, user)
            await conn.execute(INSERT_TOKEN, uuid4().hex * 2, user, datetime.now(UTC) + timedelta(minutes=30))
    async with _app(pg_migrated, None) as conn:  # the cascade does not need the user's context
        assert await conn.execute("DELETE FROM users WHERE id = $1", users.a) == "DELETE 1"
    assert {t: await _rows_of(pg_migrated, t, users.a) for t in TABLES} == dict.fromkeys(TABLES, 0)
    assert {t: await _rows_of(pg_migrated, t, users.b) for t in TABLES} == dict.fromkeys(TABLES, 1)
