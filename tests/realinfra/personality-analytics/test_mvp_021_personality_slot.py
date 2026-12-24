"""Slot 021: one personality profile per user and an RLS-isolated erasure tombstone (WS-18.3)."""
from __future__ import annotations

from uuid import uuid4

import asyncpg
import pytest

from solace_common.request_context import acting_as_user
from solace_infrastructure.database.connection_manager import ConnectionPoolManager

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]
INSERT_PROFILE = ("INSERT INTO personality_profiles (id, user_id, created_at, updated_at, encryption_key_id) "
                  "VALUES ($1, $2, now(), now(), 'test-k1')")
INSERT_TOMBSTONE = "INSERT INTO personality_erasure_tombstones (user_id) VALUES ($1)"
SELECT_TOMBSTONE = "SELECT erased_at FROM personality_erasure_tombstones WHERE user_id = $1"
SET_USER = "SELECT set_config('app.current_user_id', $1, false)"


async def test_slot021_allows_one_profile_per_user(superuser_conn, seed_users) -> None:
    (user_id,) = await seed_users(1)
    await superuser_conn.execute(INSERT_PROFILE, uuid4(), user_id)
    with pytest.raises(asyncpg.UniqueViolationError):
        await superuser_conn.execute(INSERT_PROFILE, uuid4(), user_id)


async def test_slot021_profile_upsert_by_user_id_keeps_one_row_for_the_app_role(
        cpm_default, seed_users, superuser_conn) -> None:
    """The ``ON CONFLICT (user_id)`` that WS-18.4 writes needs the unique index and must pass RLS as the owner."""
    (user_id,) = await seed_users(1)
    upsert = INSERT_PROFILE + " ON CONFLICT (user_id) DO UPDATE SET assessment_count = 2"
    with acting_as_user(user_id):
        for _ in range(2):
            async with ConnectionPoolManager.acquire("default") as conn:
                await conn.execute(upsert, uuid4(), user_id)
    rows = await superuser_conn.fetch("SELECT assessment_count FROM personality_profiles WHERE user_id = $1", user_id)
    assert [r["assessment_count"] for r in rows] == [2]


async def test_slot021_index_names_and_the_index_from_001_stay(superuser_conn) -> None:
    rows = await superuser_conn.fetch(
        "SELECT indexname, indexdef LIKE 'CREATE UNIQUE INDEX%' AS is_unique FROM pg_indexes "
        "WHERE tablename = 'personality_profiles' AND indexdef LIKE '%(user_id)'")
    assert {r["indexname"]: r["is_unique"] for r in rows} == {
        "ix_personality_profiles_user_id": False, "uq_personality_profiles_user_id": True}


async def test_slot021_tombstone_table_has_forced_rls_with_nullif(superuser_conn) -> None:
    rows = await superuser_conn.fetch(
        "SELECT c.relrowsecurity, c.relforcerowsecurity, p.policyname, p.permissive, p.cmd, p.roles::text[] AS roles, "
        "p.qual, p.with_check FROM pg_class c JOIN pg_policies p ON p.tablename = c.relname "
        "WHERE c.relname = 'personality_erasure_tombstones'")
    # Exactly one policy: a second permissive one would be OR-ed with it and could open the table.
    assert [(r["policyname"], r["permissive"], r["cmd"], r["roles"]) for r in rows] == [
        ("personality_erasure_tombstones_by_user", "PERMISSIVE", "ALL", ["public"])]
    (row,) = rows
    assert row["relrowsecurity"] and row["relforcerowsecurity"]
    assert "NULLIF" in row["qual"].upper() and "NULLIF" in row["with_check"].upper()


async def test_slot021_tombstone_holds_only_the_user_id_and_the_erasure_time(superuser_conn) -> None:
    """D-24: nothing else about an erased user is kept."""
    columns = await superuser_conn.fetch(
        "SELECT column_name, data_type, is_nullable, column_default FROM information_schema.columns "
        "WHERE table_name = 'personality_erasure_tombstones' ORDER BY ordinal_position")
    assert [tuple(c.values()) for c in columns] == [
        ("user_id", "uuid", "NO", None), ("erased_at", "timestamp with time zone", "NO", "now()")]
    constraints = await superuser_conn.fetch(
        "SELECT pg_get_constraintdef(k.oid) AS definition FROM pg_constraint k JOIN pg_class c ON c.oid = k.conrelid "
        "WHERE c.relname = 'personality_erasure_tombstones' AND k.contype IN ('p', 'f')")
    assert sorted(c["definition"] for c in constraints) == [
        "FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE", "PRIMARY KEY (user_id)"]


async def test_slot021_solace_app_cannot_tombstone_or_see_another_user(pg_migrated, seed_users) -> None:
    owner, intruder = await seed_users(2)
    conn = await asyncpg.connect(pg_migrated.dsn_app)
    try:
        await conn.execute(SET_USER, str(intruder))
        with pytest.raises(asyncpg.InsufficientPrivilegeError):
            await conn.execute(INSERT_TOMBSTONE, owner)
        await conn.execute(SET_USER, str(owner))
        await conn.execute(INSERT_TOMBSTONE, owner)
        await conn.execute(SET_USER, str(intruder))
        assert await conn.fetchval("SELECT count(*) FROM personality_erasure_tombstones") == 0
    finally:
        await conn.close()


async def test_slot021_repeated_erasure_keeps_the_first_erasure_time(cpm_default, seed_users) -> None:
    (owner,) = await seed_users(1)
    seen = []
    with acting_as_user(owner):
        for _ in range(2):  # two transactions, so now() moves between them
            async with ConnectionPoolManager.acquire("default") as conn:
                await conn.execute(INSERT_TOMBSTONE + " ON CONFLICT DO NOTHING", owner)
                seen.append(await conn.fetchval(SELECT_TOMBSTONE, owner))
    assert seen[0] is not None and seen[1] == seen[0]


async def test_slot021_intruder_cannot_remove_or_change_a_tombstone(pg_migrated, seed_users, superuser_conn) -> None:
    owner, intruder = await seed_users(2)
    await superuser_conn.execute(INSERT_TOMBSTONE, owner)
    before = await superuser_conn.fetchval(SELECT_TOMBSTONE, owner)
    conn = await asyncpg.connect(pg_migrated.dsn_app)
    try:
        await conn.execute(SET_USER, str(intruder))
        assert await conn.execute("DELETE FROM personality_erasure_tombstones WHERE user_id = $1", owner) == "DELETE 0"
        assert await conn.execute("UPDATE personality_erasure_tombstones SET erased_at = 'infinity' "
                                  "WHERE user_id = $1", owner) == "UPDATE 0"
    finally:
        await conn.close()
    assert await superuser_conn.fetchval(SELECT_TOMBSTONE, owner) == before


async def test_slot021_without_a_user_context_nothing_is_written_or_read(pg_migrated, seed_users,
                                                                         superuser_conn) -> None:
    tombstoned, target = await seed_users(2)
    await superuser_conn.execute(INSERT_TOMBSTONE, tombstoned)
    conn = await asyncpg.connect(pg_migrated.dsn_app)
    try:
        await conn.execute(SET_USER, str(tombstoned))
        assert await conn.fetchval("SELECT count(*) FROM personality_erasure_tombstones") == 1
        await conn.execute(SET_USER, "")  # what a pooled connection holds after the previous user is reset
        assert await conn.fetchval("SELECT count(*) FROM personality_erasure_tombstones") == 0
        with pytest.raises(asyncpg.InsufficientPrivilegeError):
            await conn.execute(INSERT_TOMBSTONE, target)
    finally:
        await conn.close()
