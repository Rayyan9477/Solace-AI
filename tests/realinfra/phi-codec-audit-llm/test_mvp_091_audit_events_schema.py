"""MVP-091 / MVP-345: slot 011 creates an append-only audit_events table on real PostgreSQL.

Every row goes into a private database: these rows carry no real HMAC, so in the session's shared database they would
break the chain that the later audit tests verify.
"""
from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import uuid
from pathlib import Path

import asyncpg
import pytest
import pytest_asyncio

pytestmark = [pytest.mark.realinfra, pytest.mark.asyncio(loop_scope="session")]

ROOT = Path(__file__).resolve().parents[3]

_INSERT = (
    "INSERT INTO audit_events (chain_seq, event_id, occurred_at, writer_service, event_type, actor_id, actor_type,"
    " action, outcome, resource_type, request_id, correlation_id, details, details_sha256, hmac_key_id, event_hash)"
    " VALUES (nextval('audit_events_chain_seq_seq'), COALESCE($1, gen_random_uuid()), now(), 'schema-test',"
    " 'phi_read', 'u-1', $2, 'GET /x', 'success', 'test', $3, $3, '{}'::jsonb, repeat('0', 64), 'kid',"
    " repeat('a', 64))"
)

# column -> (type, NOT NULL, default)
EXPECTED_COLUMNS = {
    "chain_seq": ("bigint", True, "nextval('audit_events_chain_seq_seq'::regclass)"),
    "event_id": ("uuid", True, None),
    "occurred_at": ("timestamp with time zone", True, None),
    "writer_service": ("character varying(64)", True, None),
    "event_type": ("character varying(64)", True, None),
    "actor_id": ("character varying(128)", True, None),
    "actor_type": ("character varying(16)", True, None),
    "action": ("character varying(128)", True, None),
    "outcome": ("character varying(16)", True, None),
    "resource_type": ("character varying(64)", True, None),
    "resource_id": ("character varying(128)", False, None),
    "subject_user_id": ("uuid", False, None),
    "request_id": ("character varying(128)", False, None),
    "correlation_id": ("character varying(128)", False, None),
    "details": ("jsonb", True, "'{}'::jsonb"),
    "details_sha256": ("character(64)", True, None),
    "hmac_key_id": ("character varying(32)", True, None),
    "previous_hash": ("character(64)", False, None),
    "event_hash": ("character(64)", True, None),
}


async def _insert(conn: asyncpg.Connection, *, event_id: uuid.UUID | None = None, actor_type: str = "user",
                  request_id: str | None = None) -> None:
    await conn.execute(_INSERT, event_id, actor_type, request_id)


@pytest_asyncio.fixture(scope="module", loop_scope="session")
async def audit_db(pg_migrated):
    return await pg_migrated.create_database(f"audit091_{uuid.uuid4().hex[:8]}")


@pytest_asyncio.fixture(loop_scope="session")
async def superuser(audit_db):
    conn = await asyncpg.connect(audit_db.dsn_superuser, timeout=30)
    try:
        yield conn
    finally:
        await conn.close()


async def test_mvp_091_slot_011_creates_exactly_the_specified_table(superuser):
    columns = {r["attname"]: (r["type"], r["attnotnull"], r["default"]) for r in await superuser.fetch(
        "SELECT a.attname, format_type(a.atttypid, a.atttypmod) AS type, a.attnotnull, "
        "pg_get_expr(d.adbin, d.adrelid) AS default FROM pg_attribute a "
        "LEFT JOIN pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum "
        "WHERE a.attrelid = to_regclass('public.audit_events') AND a.attnum > 0 AND NOT a.attisdropped")}
    assert columns == EXPECTED_COLUMNS
    indexes = {r["indexname"]: r["indexdef"].split(" USING ")[1] for r in await superuser.fetch(
        "SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = 'public' AND tablename = 'audit_events'")}
    assert indexes == {
        "audit_events_pkey": "btree (chain_seq)",
        "audit_events_event_id_key": "btree (event_id)",
        "ix_audit_events_subject": "btree (subject_user_id, occurred_at)",
        "ix_audit_events_type_time": "btree (event_type, occurred_at)",
        "ix_audit_events_writer": "btree (writer_service, chain_seq)",
    }
    # No foreign key: a hard-deleted user must leave the trail untouched.
    assert {r["contype"] for r in await superuser.fetch(
        "SELECT contype::text FROM pg_constraint WHERE conrelid = 'public.audit_events'::regclass")} == {"p", "u", "c"}
    # Later tasks disable the trigger and drop the rules by name. ev_type: '2' is UPDATE, '4' is DELETE; 'O' is enabled.
    assert {(r["tgname"], r["function"], r["enabled"]) for r in await superuser.fetch(
        "SELECT tgname, tgfoid::regproc::text AS function, tgenabled::text AS enabled FROM pg_trigger "
        "WHERE tgrelid = 'public.audit_events'::regclass AND NOT tgisinternal")} == {
        ("audit_events_no_truncate", "audit_events_reject_truncate", "O")}
    assert {(r["rulename"], r["event"], r["enabled"]) for r in await superuser.fetch(
        "SELECT rulename, ev_type::text AS event, ev_enabled::text AS enabled FROM pg_rewrite "
        "WHERE ev_class = 'public.audit_events'::regclass")} == {
        ("audit_events_no_update", "2", "O"), ("audit_events_no_delete", "4", "O")}
    comment = await superuser.fetchval("SELECT obj_description('public.audit_events'::regclass)")
    assert "IF-14" in comment and "D-10" in comment


async def test_mvp_091_solace_app_may_only_insert_and_select(audit_db, superuser):
    privileges = {r["p"] for r in await superuser.fetch(
        "SELECT p FROM unnest(ARRAY['SELECT','INSERT','UPDATE','DELETE','TRUNCATE','REFERENCES','TRIGGER']) AS p "
        "WHERE has_table_privilege('solace_app', 'audit_events', p)")}
    assert privileges == {"SELECT", "INSERT"}
    # setval() needs UPDATE on the sequence; the app role may only draw the next number.
    assert {r["p"] for r in await superuser.fetch(
        "SELECT p FROM unnest(ARRAY['USAGE','SELECT','UPDATE']) AS p "
        "WHERE has_sequence_privilege('solace_app', 'audit_events_chain_seq_seq', p)")} == {"USAGE", "SELECT"}
    async with audit_db.app_pool.acquire() as conn:
        assert await conn.fetchval("SELECT current_user") == "solace_app"
        await _insert(conn)
        rows = await conn.fetch("SELECT * FROM audit_events ORDER BY chain_seq")
        assert len(rows) >= 1
        # The rules drop both statements before the executor checks privileges, so they report 0 rows, no error.
        assert await conn.execute("UPDATE audit_events SET actor_id = 'x'") == "UPDATE 0"
        assert await conn.execute("DELETE FROM audit_events") == "DELETE 0"
        with pytest.raises(asyncpg.InsufficientPrivilegeError):
            await conn.execute("TRUNCATE audit_events")
        assert await conn.fetch("SELECT * FROM audit_events ORDER BY chain_seq") == rows


async def test_mvp_091_solace_app_is_refused_even_without_the_rules(superuser):
    """The privileges hold on their own: with both rules gone, solace_app still cannot rewrite the trail."""
    transaction = superuser.transaction()
    await transaction.start()  # rolled back: the rules stay for the other tests
    try:
        await _insert(superuser)
        await superuser.execute("DROP RULE audit_events_no_update ON audit_events")
        await superuser.execute("DROP RULE audit_events_no_delete ON audit_events")
        await superuser.execute("SET LOCAL ROLE solace_app")
        for statement in ("UPDATE audit_events SET actor_id = 'x'", "DELETE FROM audit_events"):
            with pytest.raises(asyncpg.InsufficientPrivilegeError):
                async with superuser.transaction():
                    await superuser.execute(statement)
    finally:
        await transaction.rollback()


@pytest.mark.parametrize("role", ["superuser", "migrator"])
async def test_mvp_345_owner_cannot_silently_rewrite_or_truncate(audit_db, role):
    """The migrator owns the table and the superuser bypasses every privilege: the rules and the trigger hold both."""
    conn = await asyncpg.connect(getattr(audit_db, f"dsn_{role}"), timeout=30)
    try:
        await _insert(conn)
        rows_before = await conn.fetch("SELECT * FROM audit_events ORDER BY chain_seq")
        assert await conn.execute("UPDATE audit_events SET actor_id = 'tampered'") == "UPDATE 0"
        assert await conn.execute("DELETE FROM audit_events") == "DELETE 0"
        with pytest.raises(asyncpg.RaiseError, match="audit_events is append-only"):
            await conn.execute("TRUNCATE audit_events")
        assert await conn.fetch("SELECT * FROM audit_events ORDER BY chain_seq") == rows_before
    finally:
        await conn.close()


async def test_mvp_345_an_event_id_is_stored_once_and_the_actor_type_is_known(audit_db):
    async with audit_db.app_pool.acquire() as conn:
        event_id = uuid.uuid4()
        await _insert(conn, event_id=event_id)
        with pytest.raises(asyncpg.UniqueViolationError):
            await _insert(conn, event_id=event_id)
        for actor_type in ("user", "service", "system"):
            await _insert(conn, actor_type=actor_type)
        with pytest.raises(asyncpg.CheckViolationError):
            await _insert(conn, actor_type="robot")


async def test_mvp_091_the_longest_accepted_request_id_is_stored(audit_db):
    """The runtime accepts an X-Request-ID of 128 characters; a narrower column would lose that caller's audit row."""
    request_id = "r" * 128
    async with audit_db.app_pool.acquire() as conn:
        await _insert(conn, request_id=request_id)
        assert await conn.fetchval("SELECT count(*) FROM audit_events WHERE request_id = $1 AND correlation_id = $1",
                                   request_id) == 1


async def test_mvp_091_downgrade_removes_the_table_and_the_function(pg_migrated):
    db = await pg_migrated.create_database(f"audit091_down_{uuid.uuid4().hex[:8]}", migrate_to="011_audit_trail")

    def migrate(command: str, target: str) -> None:
        env = {k: v for k, v in os.environ.items() if k != "DATABASE_URL_FILE"}
        env.update(DATABASE_URL=db.dsn_migrator, ENVIRONMENT="test",
                   PYTHONPATH=os.pathsep.join((str(ROOT), str(ROOT / "src"))))
        proc = subprocess.run([sys.executable, "-m", "scripts.db.migrate", command, target],  # noqa: S603 - fixed argv
                              cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
        assert proc.returncode == 0, f"{command} {target} failed with exit code {proc.returncode}"

    async def objects() -> set[str]:
        (row,) = await db.superuser_fetch(
            "SELECT to_regclass('public.audit_events')::text AS a, "
            "to_regclass('public.audit_events_chain_seq_seq')::text AS b, "
            "to_regproc('public.audit_events_reject_truncate')::text AS c")
        return {v for v in row.values() if v is not None}

    everything = {"audit_events", "audit_events_chain_seq_seq", "audit_events_reject_truncate"}
    assert await objects() == everything
    await asyncio.to_thread(migrate, "downgrade", "010_event_plane")
    assert await objects() == set()
    await asyncio.to_thread(migrate, "upgrade", "011_audit_trail")
    assert await objects() == everything
