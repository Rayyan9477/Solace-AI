"""Slot 012 (W1): users.is_backup and account_tokens exist, are usable by solace_app and check their purpose."""
from __future__ import annotations

import asyncpg
import pytest

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]


async def test_slot012_adds_backup_flag_and_account_tokens(superuser_conn) -> None:
    users = {r["column_name"]: r for r in await superuser_conn.fetch(
        "SELECT column_name, is_nullable, column_default FROM information_schema.columns WHERE table_name = 'users'")}
    assert users["is_backup"]["is_nullable"] == "NO" and "false" in users["is_backup"]["column_default"]
    cols = {r["column_name"] for r in await superuser_conn.fetch(
        "SELECT column_name FROM information_schema.columns WHERE table_name = 'account_tokens'")}
    assert cols == {"token_hash", "user_id", "purpose", "created_at", "expires_at", "used_at"}
    assert await superuser_conn.fetchval("SELECT relrowsecurity FROM pg_class WHERE relname = 'account_tokens'") is False


async def test_slot012_solace_app_uses_account_tokens_and_purpose_is_checked(pg_migrated, seed_user) -> None:
    uid = await seed_user()
    conn = await asyncpg.connect(pg_migrated.dsn_app)
    try:
        await conn.execute("INSERT INTO account_tokens (token_hash, user_id, purpose, expires_at) "
                           "VALUES ($1, $2, 'account_setup', now() + interval '1 hour')", "a" * 64, uid)
        assert await conn.fetchval("UPDATE account_tokens SET used_at = now() WHERE token_hash = $1 "
                                   "AND used_at IS NULL RETURNING user_id", "a" * 64) == uid
        with pytest.raises(asyncpg.CheckViolationError):
            await conn.execute("INSERT INTO account_tokens (token_hash, user_id, purpose, expires_at) "
                               "VALUES ($1, $2, 'password_reset', now())", "b" * 64, uid)
    finally:
        await conn.close()


async def test_slot012_tokens_need_an_expiry_and_go_with_their_user(superuser_conn, seed_user) -> None:
    uid = await seed_user()
    insert = ("INSERT INTO account_tokens (token_hash, user_id, purpose, expires_at) "
              "VALUES ($1, $2, 'email_verification', $3)")
    with pytest.raises(asyncpg.NotNullViolationError):  # a token that never expires cannot be stored
        await superuser_conn.execute(insert, "c" * 64, uid, None)
    await superuser_conn.execute("INSERT INTO account_tokens (token_hash, user_id, purpose, expires_at) "
                                 "VALUES ($1, $2, 'email_verification', now())", "d" * 64, uid)
    row = await superuser_conn.fetchrow("SELECT created_at, used_at FROM account_tokens WHERE token_hash = $1", "d" * 64)
    assert row["created_at"] is not None and row["used_at"] is None
    assert await superuser_conn.fetchval(
        "SELECT indexdef FROM pg_indexes WHERE indexname = 'ix_account_tokens_user_purpose'") is not None
    await superuser_conn.execute("DELETE FROM users WHERE id = $1", uid)
    assert await superuser_conn.fetchval("SELECT count(*) FROM account_tokens WHERE user_id = $1", uid) == 0


async def test_slot012_token_hash_is_unique_and_every_token_has_a_user(superuser_conn, seed_user) -> None:
    first, second = await seed_user(), await seed_user()
    insert = ("INSERT INTO account_tokens (token_hash, user_id, purpose, expires_at) "
              "VALUES ($1, $2, $3, now() + interval '1 hour')")
    await superuser_conn.execute(insert, "e" * 64, first, "email_verification")
    with pytest.raises(asyncpg.UniqueViolationError):  # a hash names one token, whatever its user and purpose
        await superuser_conn.execute(insert, "e" * 64, second, "account_setup")
    with pytest.raises(asyncpg.NotNullViolationError):
        await superuser_conn.execute(insert, "f" * 64, None, "email_verification")


async def test_slot012_account_tokens_has_exactly_the_specified_columns_and_keys(superuser_conn) -> None:
    columns = {r["attname"]: (r["type"], r["attnotnull"], r["default"]) for r in await superuser_conn.fetch(
        "SELECT a.attname, format_type(a.atttypid, a.atttypmod) AS type, a.attnotnull, "
        "pg_get_expr(d.adbin, d.adrelid) AS default FROM pg_attribute a "
        "LEFT JOIN pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum "
        "WHERE a.attrelid = 'public.account_tokens'::regclass AND a.attnum > 0 AND NOT a.attisdropped")}
    assert columns == {
        "token_hash": ("character varying(64)", True, None),
        "user_id": ("uuid", True, None),
        "purpose": ("character varying(32)", True, None),
        "created_at": ("timestamp with time zone", True, "now()"),
        "expires_at": ("timestamp with time zone", True, None),
        "used_at": ("timestamp with time zone", False, None),
    }
    keys = {r["definition"] for r in await superuser_conn.fetch(
        "SELECT pg_get_constraintdef(oid) AS definition FROM pg_constraint "
        "WHERE conrelid = 'public.account_tokens'::regclass AND contype IN ('p', 'f')")}
    assert keys == {"PRIMARY KEY (token_hash)", "FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE"}
    index = await superuser_conn.fetchval(
        "SELECT indexdef FROM pg_indexes WHERE indexname = 'ix_account_tokens_user_purpose'")
    assert index.endswith("ON public.account_tokens USING btree (user_id, purpose)")
