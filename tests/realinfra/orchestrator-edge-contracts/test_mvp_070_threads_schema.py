"""MVP-070: orchestrator_threads isolates thread ownership per user under RLS as solace_app."""
from __future__ import annotations

from uuid import uuid4

import asyncpg
import pytest

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

INSERT = "INSERT INTO orchestrator_threads (thread_id, user_id, session_id, channel) VALUES ($1, $2, 's1', 'rest')"
COLUMNS = {  # name: (type, NOT NULL, default)
    "thread_id": ("character varying(200)", True, None),
    "user_id": ("uuid", True, None),
    "session_id": ("character varying(200)", True, None),
    "channel": ("text", True, None),
    "therapy_session_id": ("uuid", False, None),
    "diagnosis_session_id": ("uuid", False, None),
    "diagnosis_turns": ("integer", True, "0"),
    "last_turn_id": ("uuid", False, None),
    "created_at": ("timestamp with time zone", True, "now()"),
    "last_turn_at": ("timestamp with time zone", True, "now()"),
}


async def _as_user(conn: asyncpg.Connection, user: str) -> None:
    await conn.execute("SELECT set_config('app.current_user_id', $1, false)", user)


async def test_mvp_070_thread_rows_are_isolated_per_user(pg_migrated) -> None:
    a, b = str(uuid4()), str(uuid4())
    async with pg_migrated.app_pool.acquire() as conn:
        await _as_user(conn, a)
        await conn.execute(INSERT, f"t-{a}", a)
        with pytest.raises(asyncpg.exceptions.InsufficientPrivilegeError):
            await conn.execute(INSERT, f"t-{b}", b)
        assert await conn.fetchval("SELECT count(*) FROM orchestrator_threads WHERE thread_id=$1", f"t-{a}") == 1
        await _as_user(conn, b)
        assert await conn.fetchval("SELECT count(*) FROM orchestrator_threads") == 0
        assert await conn.fetchval(f"{INSERT} ON CONFLICT (thread_id) DO NOTHING RETURNING user_id", f"t-{a}", b) is None
        await _as_user(conn, "")
        assert await conn.fetchval("SELECT count(*) FROM orchestrator_threads") == 0


async def test_mvp_070_another_user_cannot_change_delete_or_take_over_a_thread(pg_migrated) -> None:
    a, b = str(uuid4()), str(uuid4())
    async with pg_migrated.app_pool.acquire() as conn:
        await _as_user(conn, a)
        await conn.execute(INSERT, f"t-{a}", a)
        await _as_user(conn, b)
        await conn.execute(INSERT, f"t-{b}", b)
        assert await conn.execute("UPDATE orchestrator_threads SET diagnosis_turns = 9 WHERE thread_id=$1", f"t-{a}") == "UPDATE 0"
        assert await conn.execute("DELETE FROM orchestrator_threads WHERE thread_id=$1", f"t-{a}") == "DELETE 0"
        with pytest.raises(asyncpg.exceptions.InsufficientPrivilegeError):  # WITH CHECK: b cannot give a thread to a
            await conn.execute("UPDATE orchestrator_threads SET user_id = $2 WHERE thread_id=$1", f"t-{b}", a)
        # The owner can do both, so the zeros above come from the policy and not from a missing grant.
        assert await conn.execute("UPDATE orchestrator_threads SET diagnosis_turns = 1 WHERE thread_id=$1", f"t-{b}") == "UPDATE 1"
        assert await conn.execute("DELETE FROM orchestrator_threads WHERE thread_id=$1", f"t-{b}") == "DELETE 1"
    rows = await pg_migrated.superuser_fetch(
        "SELECT user_id::text, diagnosis_turns FROM orchestrator_threads WHERE thread_id = ANY($1)", [f"t-{a}", f"t-{b}"])
    assert [tuple(r) for r in rows] == [(a, 0)]


async def test_mvp_070_without_a_user_no_thread_can_be_written(pg_migrated) -> None:
    a = str(uuid4())
    async with pg_migrated.app_pool.acquire() as conn:
        await _as_user(conn, a)
        await conn.execute(INSERT, f"t-{a}", a)
        await _as_user(conn, "")  # what a reset connection carries
        with pytest.raises(asyncpg.exceptions.InsufficientPrivilegeError):
            await conn.execute(INSERT, f"t2-{a}", a)
        assert await conn.execute("UPDATE orchestrator_threads SET diagnosis_turns = 9") == "UPDATE 0"
        assert await conn.execute("DELETE FROM orchestrator_threads") == "DELETE 0"


async def test_mvp_070_only_rest_and_ws_channels_are_stored(pg_migrated) -> None:
    a = str(uuid4())
    insert = "INSERT INTO orchestrator_threads (thread_id, user_id, session_id, channel) VALUES ($1, $2, 's1', $3)"
    async with pg_migrated.app_pool.acquire() as conn:
        await _as_user(conn, a)
        for channel in ("rest", "ws"):
            await conn.execute(insert, f"{channel}-{a}", a, channel)
        with pytest.raises(asyncpg.exceptions.CheckViolationError) as refused:
            await conn.execute(insert, f"sms-{a}", a, "sms")
    assert refused.value.constraint_name == "ck_orchestrator_threads_channel"


async def test_mvp_070_table_has_the_contract_shape_and_forced_rls(pg_migrated) -> None:
    columns = await pg_migrated.superuser_fetch(
        "SELECT a.attname, format_type(a.atttypid, a.atttypmod) AS type, a.attnotnull, "
        "pg_get_expr(d.adbin, d.adrelid) AS default FROM pg_attribute a "
        "LEFT JOIN pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum "
        "WHERE a.attrelid = 'public.orchestrator_threads'::regclass AND a.attnum > 0 AND NOT a.attisdropped")
    assert {r["attname"]: (r["type"], r["attnotnull"], r["default"]) for r in columns} == COLUMNS
    constraints = await pg_migrated.superuser_fetch(
        "SELECT contype::text AS kind, pg_get_constraintdef(oid) AS def FROM pg_constraint "
        "WHERE conrelid = 'public.orchestrator_threads'::regclass")
    by_kind = {r["kind"]: r["def"] for r in constraints}
    assert by_kind.keys() == {"p", "c"}  # no foreign key: a missing users row must not stop a chat turn
    assert by_kind["p"] == "PRIMARY KEY (thread_id)"
    indexes = {r["indexname"]: r["indexdef"] for r in await pg_migrated.superuser_fetch(
        "SELECT indexname, indexdef FROM pg_indexes WHERE tablename = 'orchestrator_threads'")}
    assert indexes["ix_orchestrator_threads_user_id"].endswith("USING btree (user_id)")
    rls = await pg_migrated.superuser_fetch(
        "SELECT relrowsecurity, relforcerowsecurity FROM pg_class WHERE oid = 'public.orchestrator_threads'::regclass")
    assert tuple(rls[0]) == (True, True)
    policies = await pg_migrated.superuser_fetch(
        "SELECT policyname, cmd, permissive, qual, with_check FROM pg_policies WHERE tablename = 'orchestrator_threads'")
    assert [(r["policyname"], r["cmd"], r["permissive"]) for r in policies] == [
        ("orchestrator_threads_by_user", "ALL", "PERMISSIVE")]
    assert policies[0]["qual"] == policies[0]["with_check"]
