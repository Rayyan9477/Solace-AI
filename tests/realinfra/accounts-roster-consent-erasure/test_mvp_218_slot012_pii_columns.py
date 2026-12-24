"""Slot 012 (W2): PII columns hold codec ciphertext, email is found by a unique blind index, consent stores its document version."""
from __future__ import annotations

import asyncio
from uuid import uuid4

import asyncpg
import pytest
from sqlalchemy.exc import DBAPIError

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]


async def _columns(conn, table):
    rows = await conn.fetch("SELECT column_name, data_type, character_maximum_length AS width, is_nullable, "
                            "column_default FROM information_schema.columns WHERE table_name = $1", table)
    return {r["column_name"]: r for r in rows}


async def test_slot012_users_pii_columns_fit_ciphertext_and_email_has_a_blind_index(superuser_conn) -> None:
    users = await _columns(superuser_conn, "users")
    assert {c: users[c]["data_type"] for c in ("email", "display_name", "phone_number", "bio")} == {
        "email": "text", "display_name": "text", "phone_number": "text", "bio": "text"}
    assert {c: users[c]["is_nullable"] for c in ("email", "display_name", "phone_number")} == {
        "email": "NO", "display_name": "NO", "phone_number": "YES"}
    assert (users["email_hash"]["data_type"], users["email_hash"]["width"]) == ("character varying", 64)
    indexes = {r["indexname"]: r["indexdef"] for r in await superuser_conn.fetch(
        "SELECT indexname, indexdef FROM pg_indexes WHERE tablename = 'users'")}
    assert "CREATE UNIQUE INDEX" in indexes["uq_users_email_hash"]
    # The exact key: one more column in either index would let the same address in twice.
    assert indexes["uq_users_email_hash"] == (
        "CREATE UNIQUE INDEX uq_users_email_hash ON public.users USING btree (email_hash)")
    assert indexes["uq_users_email_plaintext"] == (
        "CREATE UNIQUE INDEX uq_users_email_plaintext ON public.users USING btree (lower(email)) "
        "WHERE (email_hash IS NULL)")
    assert not [d for d in indexes.values() if d.startswith("CREATE UNIQUE INDEX") and d.endswith("(email)")]


async def test_slot012_consent_records_store_the_document_version(superuser_conn) -> None:
    consent = await _columns(superuser_conn, "consent_records")
    assert consent["document_version"]["is_nullable"] == "NO" and "1.0" in consent["document_version"]["column_default"]
    assert (consent["document_version"]["data_type"], consent["document_version"]["width"]) == ("character varying", 20)
    assert consent["expires_at"]["is_nullable"] == "YES"
    assert consent["expires_at"]["data_type"] == "timestamp with time zone"


async def test_slot012_one_account_per_address_until_the_hash_is_written(seed_user) -> None:
    """NULL hashes never collide, so for a row without one the address itself must."""
    local = f"mixed-{uuid4().hex[:12]}"
    await seed_user(email=f"{local}@test.invalid", email_hash=None)
    with pytest.raises(asyncpg.UniqueViolationError) as refused:
        await seed_user(email=f"{local.upper()}@Test.Invalid", email_hash=None)
    assert refused.value.constraint_name == "uq_users_email_plaintext"


async def test_slot012_the_blind_index_alone_decides_once_a_hash_is_written(seed_user) -> None:
    email, digest = f"hashed-{uuid4().hex[:12]}@test.invalid", uuid4().hex * 2
    await seed_user(email=email, email_hash=digest)
    with pytest.raises(asyncpg.UniqueViolationError) as refused:
        await seed_user(email_hash=digest)  # ciphertext differs on every write, the hash does not
    assert refused.value.constraint_name == "uq_users_email_hash"
    await seed_user(email=email, email_hash=uuid4().hex * 2)


async def test_slot012_migrates_live_rows_and_the_downgrade_never_cuts_a_value(pg_migrated) -> None:
    from scripts.db.migrate import run_migrations

    pg = await pg_migrated.create_database("solace_slot012_down", migrate_to="011_audit_trail")
    user, email = uuid4(), f"{uuid4().hex[:12]}@test.invalid"
    rows = "SELECT email, display_name, phone_number FROM users WHERE id = $1"

    async def migrate(command: str, target: str) -> None:
        await asyncio.to_thread(run_migrations, pg.dsn_migrator, command, target)

    conn = await asyncpg.connect(pg.dsn_superuser, timeout=30)
    try:
        await conn.execute(
            "INSERT INTO users (id, created_at, updated_at, encryption_key_id, email, password_hash, display_name, "
            "phone_number) VALUES ($1, now(), now(), 'synthetic', $2, 'synthetic', 'Synthetic', '+15550100')", user, email)
        await conn.execute(
            "INSERT INTO consent_records (id, created_at, updated_at, user_id, consent_type, granted, granted_at) "
            "VALUES ($1, now(), now(), $2, 'synthetic', true, now())", uuid4(), user)
        await migrate("upgrade", "012_user_accounts")
        assert tuple(await conn.fetchrow(rows, user)) == (email, "Synthetic", "+15550100")
        assert tuple(await conn.fetchrow("SELECT document_version, expires_at FROM consent_records")) == ("1.0", None)

        for column, fits in (("email", email), ("display_name", "Synthetic"), ("phone_number", "+15550100")):
            envelope = "enc:v1:" + "x" * 293
            await conn.execute(f"UPDATE users SET {column} = $1 WHERE id = $2", envelope, user)  # noqa: S608
            with pytest.raises(DBAPIError, match="value too long for type character varying"):
                await migrate("downgrade", "011_audit_trail")
            assert await conn.fetchval(f"SELECT {column} FROM users WHERE id = $1", user) == envelope  # noqa: S608
            assert await conn.fetchval("SELECT version_num FROM alembic_version") == "012_user_accounts"
            await conn.execute(f"UPDATE users SET {column} = $1 WHERE id = $2", fits, user)  # noqa: S608

        await migrate("downgrade", "011_audit_trail")
        assert tuple(await conn.fetchrow(rows, user)) == (email, "Synthetic", "+15550100")
        assert await conn.fetchval("SELECT count(*) FROM consent_records WHERE user_id = $1", user) == 1
    finally:
        await conn.close()
