"""Slot 012 (W3): erasure bookkeeping tables, one open request per user, completions keyed per service."""
from __future__ import annotations

from uuid import uuid4

import asyncpg
import pytest

from solace_infrastructure.database.connection_manager import init_connection

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]
INSERT_REQ = ("INSERT INTO erasure_requests (id, user_id, reason, status, expected_services, completed_at) "
              "VALUES ($1, $2, 'user_request', $3::text, ARRAY['memory-service'], "
              "CASE WHEN $3::text = 'complete' THEN now() END)")
TZ, WORD = "timestamp with time zone", "character varying"
EXPECTED_COLUMNS = {  # name: (type, NOT NULL, default)
    "erasure_requests": {
        "id": ("uuid", True, None), "user_id": ("uuid", True, None), "reason": (f"{WORD}(32)", True, None),
        "status": (f"{WORD}(16)", True, None), "expected_services": (f"{WORD}(64)[]", True, None),
        "local_stores": ("jsonb", True, "'{}'::jsonb"), "requested_at": (TZ, True, "now()"),
        "completed_at": (TZ, False, None), "repeat_count": ("smallint", True, "0")},
    "erasure_service_completions": {
        "request_id": ("uuid", True, None), "service_name": (f"{WORD}(64)", True, None),
        "stores": ("jsonb", True, "'{}'::jsonb"), "completed_at": (TZ, True, None)},
}
EXPECTED_KEYS = {
    "erasure_requests": {"erasure_requests_pkey": "PRIMARY KEY (id)"},
    "erasure_service_completions": {
        "erasure_service_completions_pkey": "PRIMARY KEY (request_id, service_name)",
        "erasure_service_completions_request_id_fkey":
            "FOREIGN KEY (request_id) REFERENCES erasure_requests(id) ON DELETE CASCADE"},
}


async def test_slot012_erasure_tables_exist_without_rls(superuser_conn) -> None:
    for table in ("erasure_requests", "erasure_service_completions"):
        assert await superuser_conn.fetchval("SELECT relrowsecurity FROM pg_class WHERE relname = $1", table) is False


async def test_slot012_erasure_tables_have_exactly_the_specified_columns(superuser_conn) -> None:
    """Exact, because D-24 lets these rows outlive the user: ids, service names and counts, nothing else."""
    for table, expected in EXPECTED_COLUMNS.items():
        rows = await superuser_conn.fetch(
            "SELECT a.attname, format_type(a.atttypid, a.atttypmod) AS type, a.attnotnull, "
            "pg_get_expr(d.adbin, d.adrelid) AS default FROM pg_attribute a "
            "LEFT JOIN pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum "
            "WHERE a.attrelid = to_regclass($1) AND a.attnum > 0 AND NOT a.attisdropped", f"public.{table}")
        assert {r["attname"]: (r["type"], r["attnotnull"], r["default"]) for r in rows} == expected


async def test_slot012_one_open_request_per_user_and_completion_keys(pg_migrated, seed_user) -> None:
    uid = await seed_user()
    conn = await asyncpg.connect(pg_migrated.dsn_app)
    try:
        await init_connection(conn)
        first, done = uuid4(), uuid4()
        await conn.execute(INSERT_REQ, first, uid, "fanout")
        with pytest.raises(asyncpg.UniqueViolationError) as second_open:
            await conn.execute(INSERT_REQ, uuid4(), uid, "fanout")
        assert second_open.value.constraint_name == "uq_erasure_requests_open_user"
        await conn.execute(INSERT_REQ, done, uid, "complete")
        await conn.execute("INSERT INTO erasure_service_completions (request_id, service_name, stores, completed_at) "
                           "VALUES ($1, 'memory-service', $2, now())", first, {"memory_records": 3})
        with pytest.raises(asyncpg.UniqueViolationError):
            await conn.execute("INSERT INTO erasure_service_completions (request_id, service_name, completed_at) "
                               "VALUES ($1, 'memory-service', now())", first)
        await conn.execute("INSERT INTO erasure_service_completions (request_id, service_name, completed_at) "
                           "VALUES ($1, 'safety-service', now())", first)  # one row per service, not per request
        with pytest.raises(asyncpg.CheckViolationError) as unknown_status:
            await conn.execute(INSERT_REQ, uuid4(), uid, "pending")
        assert unknown_status.value.constraint_name == "ck_erasure_requests_status"
        assert {r["service_name"]: r["stores"] for r in await conn.fetch(
            "SELECT service_name, stores FROM erasure_service_completions WHERE request_id = $1", first)} == {
            "memory-service": {"memory_records": 3}, "safety-service": {}}
    finally:
        await conn.close()


async def test_slot012_completed_at_is_set_exactly_when_the_request_is_complete(pg_migrated) -> None:
    async with pg_migrated.app_pool.acquire() as conn:
        await conn.execute(INSERT_REQ, request := uuid4(), uuid4(), "fanout")
        for half in ("status = 'complete'", "completed_at = now()"):
            with pytest.raises(asyncpg.CheckViolationError) as refused:
                await conn.execute(f"UPDATE erasure_requests SET {half} WHERE id = $1", request)  # noqa: S608
            assert refused.value.constraint_name == "ck_erasure_requests_completed_at"
        await conn.execute("UPDATE erasure_requests SET status = 'complete', completed_at = now() WHERE id = $1", request)


async def test_slot012_a_request_outlives_its_user_and_a_completion_needs_a_request(
        pg_migrated, superuser_conn, seed_user) -> None:
    uid, request = await seed_user(), uuid4()
    completion = ("INSERT INTO erasure_service_completions (request_id, service_name, completed_at) "
                  "VALUES ($1, 'memory-service', now())")
    async with pg_migrated.app_pool.acquire() as conn:
        await conn.execute(INSERT_REQ, request, uid, "fanout")
        await conn.execute(completion, request)
        with pytest.raises(asyncpg.ForeignKeyViolationError):
            await conn.execute(completion, uuid4())
    await superuser_conn.execute("DELETE FROM users WHERE id = $1", uid)
    assert await superuser_conn.fetchval("SELECT user_id FROM erasure_requests WHERE id = $1", request) == uid
    await superuser_conn.execute("DELETE FROM erasure_requests WHERE id = $1", request)
    assert await superuser_conn.fetchval(
        "SELECT count(*) FROM erasure_service_completions WHERE request_id = $1", request) == 0


async def test_slot012_the_app_role_cannot_delete_erasure_records(superuser_conn) -> None:
    """D-24 keeps these rows like audit rows; 009 grants DELETE on every new table by default."""
    rows = await superuser_conn.fetch(
        "SELECT t, p, has_table_privilege('solace_app', t, p) AS ok FROM "
        "unnest(ARRAY['erasure_requests', 'erasure_service_completions']) AS t, "
        "unnest(ARRAY['SELECT', 'INSERT', 'UPDATE', 'DELETE', 'TRUNCATE']) AS p")
    assert len(rows) == 10
    assert {(r["t"], r["p"]): r["ok"] for r in rows} == {
        (r["t"], r["p"]): r["p"] in ("SELECT", "INSERT", "UPDATE") for r in rows}


async def test_slot012_erasure_tables_have_exactly_the_specified_keys(superuser_conn) -> None:
    """Exact, because a key with a column too few or too many still passes a duplicate of the whole row."""
    for table, keys in EXPECTED_KEYS.items():
        rows = await superuser_conn.fetch(
            "SELECT conname, pg_get_constraintdef(oid) AS def FROM pg_constraint "
            "WHERE conrelid = to_regclass($1) AND contype IN ('p', 'f', 'u')", f"public.{table}")
        assert {r["conname"]: r["def"] for r in rows} == keys
    unique = await superuser_conn.fetch(
        "SELECT i.relname, pg_get_indexdef(i.oid) AS def FROM pg_index x JOIN pg_class i ON i.oid = x.indexrelid "
        "WHERE x.indrelid = ANY(ARRAY['erasure_requests', 'erasure_service_completions']::regclass[]) "
        "AND x.indisunique AND NOT x.indisprimary")
    assert {r["relname"]: r["def"] for r in unique} == {"uq_erasure_requests_open_user": (
        "CREATE UNIQUE INDEX uq_erasure_requests_open_user ON public.erasure_requests USING btree (user_id) "
        "WHERE ((status)::text = 'fanout'::text)")}


async def test_slot012_requests_are_indexed_by_user(superuser_conn) -> None:
    indexes = {r["indexname"]: r["indexdef"] for r in await superuser_conn.fetch(
        "SELECT indexname, indexdef FROM pg_indexes WHERE tablename = 'erasure_requests'")}
    assert indexes["ix_erasure_requests_user_id"] == (
        "CREATE INDEX ix_erasure_requests_user_id ON public.erasure_requests USING btree (user_id)")
