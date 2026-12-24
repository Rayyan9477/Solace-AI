"""MVP-097: therapy erasure registers outcome_measures, so the migrated schema must create it under RLS."""
from __future__ import annotations

from uuid import UUID, uuid4

import asyncpg
import pytest

from services.therapy_service.src.infrastructure.postgres_repository import (
    PostgresOutcomeMeasureRepository,
)
from solace_common.request_context import acting_as_user

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

INSERT = ("INSERT INTO outcome_measures (id, user_id, instrument, raw_score, recorded_at, encryption_key_id) "
          "VALUES ($1, $2, 'phq9', 12, now(), 'k1')")
ACT_AS = "SELECT set_config('app.current_user_id', $1, false)"
PREDICATE = "(user_id = (NULLIF(current_setting('app.current_user_id'::text, true), ''::text))::uuid)"
TZ = "timestamp with time zone"
EXPECTED_COLUMNS = {  # name: (type, NOT NULL, default)
    "id": ("uuid", True, None), "user_id": ("uuid", True, None), "session_id": ("uuid", False, None),
    "instrument": ("character varying(20)", True, None), "raw_score": ("integer", True, None),
    "subscale_scores": ("jsonb", True, "'{}'::jsonb"), "recorded_at": (TZ, True, None), "notes": ("text", False, None),
    "encryption_key_id": ("character varying(64)", True, None),
    "created_at": (TZ, True, "now()"), "updated_at": (TZ, True, "now()"),
}


async def _insert_user(dsn_superuser: str) -> UUID:
    uid = uuid4()
    conn = await asyncpg.connect(dsn_superuser)
    try:
        await conn.execute(
            "INSERT INTO users (id, created_at, updated_at, encryption_key_id, email, password_hash, display_name) "
            "VALUES ($1, now(), now(), 'test-key', $2, 'x', 'Test User')", uid, f"{uid}@test.invalid")
    finally:
        await conn.close()
    return uid


async def _rows_of(pg, user: UUID) -> int:
    """The user's rows as the superuser sees them: RLS cannot hide a row that was left behind."""
    return (await pg.superuser_fetch("SELECT count(*) AS n FROM outcome_measures WHERE user_id = $1", user))[0]["n"]


async def test_mvp_097_outcome_measures_table_has_forced_nullif_rls(pg_migrated) -> None:
    flags = await pg_migrated.superuser_fetch(
        "SELECT relrowsecurity, relforcerowsecurity FROM pg_class WHERE oid = to_regclass('public.outcome_measures')")
    assert flags, "outcome_measures is missing from the migrated schema"
    assert flags[0]["relrowsecurity"] and flags[0]["relforcerowsecurity"]
    policies = await pg_migrated.superuser_fetch(
        "SELECT policyname, permissive, cmd, roles::text[] AS roles, qual, with_check FROM pg_policies "
        "WHERE schemaname = 'public' AND tablename = 'outcome_measures'")
    assert [tuple(p) for p in policies] == [
        ("outcome_measures_by_user", "PERMISSIVE", "ALL", ["public"], PREDICATE, PREDICATE)]


async def test_mvp_097_app_role_writes_and_erases_only_own_rows(pg_migrated) -> None:
    user_a, user_b = await _insert_user(pg_migrated.dsn_superuser), await _insert_user(pg_migrated.dsn_superuser)
    app = await asyncpg.connect(pg_migrated.dsn_app)
    try:
        await app.execute(ACT_AS, str(user_a))
        await app.execute(INSERT, uuid4(), user_a)
        with pytest.raises(asyncpg.exceptions.InsufficientPrivilegeError):
            await app.execute(INSERT, uuid4(), user_b)
        with pytest.raises(asyncpg.exceptions.InsufficientPrivilegeError):  # nor may a row be handed to another user
            await app.execute("UPDATE outcome_measures SET user_id = $1 WHERE user_id = $2", user_b, user_a)

        await app.execute(ACT_AS, str(user_b))
        assert await app.fetchval("SELECT count(*) FROM outcome_measures") == 0
        assert await app.execute("UPDATE outcome_measures SET raw_score = 0 WHERE user_id = $1", user_a) == "UPDATE 0"
        assert await app.execute("DELETE FROM outcome_measures WHERE user_id = $1", user_a) == "DELETE 0"
        assert await _rows_of(pg_migrated, user_a) == 1

        await app.execute(ACT_AS, str(user_a))
        assert await app.execute("DELETE FROM outcome_measures WHERE user_id = $1", user_a) == "DELETE 1"
    finally:
        await app.close()
    assert await _rows_of(pg_migrated, user_a) == 0


async def test_mvp_097_without_a_user_nothing_is_read_and_a_write_is_refused(pg_migrated) -> None:
    user = await _insert_user(pg_migrated.dsn_superuser)
    app = await asyncpg.connect(pg_migrated.dsn_app)
    try:
        await app.execute(ACT_AS, str(user))
        await app.execute(INSERT, uuid4(), user)
        await app.execute(ACT_AS, "")  # what a pooled connection holds after a release
        assert await app.fetchval("SELECT count(*) FROM outcome_measures") == 0
        with pytest.raises(asyncpg.exceptions.InsufficientPrivilegeError):
            await app.execute(INSERT, uuid4(), user)
    finally:
        await app.close()
    assert await _rows_of(pg_migrated, user) == 1


async def test_mvp_097_a_row_without_its_encryption_key_id_is_refused(pg_migrated) -> None:
    user = await _insert_user(pg_migrated.dsn_superuser)
    app = await asyncpg.connect(pg_migrated.dsn_app)
    try:
        await app.execute(ACT_AS, str(user))
        with pytest.raises(asyncpg.exceptions.NotNullViolationError) as refused:
            await app.execute("INSERT INTO outcome_measures (id, user_id, instrument, raw_score, recorded_at) "
                              "VALUES ($1, $2, 'phq9', 12, now())", uuid4(), user)
        assert refused.value.column_name == "encryption_key_id"
    finally:
        await app.close()


async def test_mvp_097_hard_deleting_the_user_removes_the_rows(pg_migrated) -> None:
    user = await _insert_user(pg_migrated.dsn_superuser)
    app = await asyncpg.connect(pg_migrated.dsn_app)
    try:
        await app.execute(ACT_AS, str(user))
        await app.execute(INSERT, uuid4(), user)
    finally:
        await app.close()
    assert await _rows_of(pg_migrated, user) == 1
    await pg_migrated.superuser_fetch("DELETE FROM users WHERE id = $1", user)
    assert await _rows_of(pg_migrated, user) == 0


async def test_mvp_097_slot019_has_exactly_the_specified_columns_constraints_and_indexes(pg_migrated) -> None:
    table = "public.outcome_measures"
    columns = {r["attname"]: (r["type"], r["attnotnull"], r["default"]) for r in await pg_migrated.superuser_fetch(
        "SELECT a.attname, format_type(a.atttypid, a.atttypmod) AS type, a.attnotnull, "
        "pg_get_expr(d.adbin, d.adrelid) AS default FROM pg_attribute a "
        "LEFT JOIN pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum "
        "WHERE a.attrelid = to_regclass($1) AND a.attnum > 0 AND NOT a.attisdropped", table)}
    assert columns == EXPECTED_COLUMNS
    constraints = await pg_migrated.superuser_fetch(
        "SELECT pg_get_constraintdef(oid) AS d FROM pg_constraint WHERE conrelid = to_regclass($1) AND contype <> 'n'",
        table)
    assert {r["d"] for r in constraints} == {
        "PRIMARY KEY (id)", "FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE"}
    indexes = {r["indexname"]: r["indexdef"] for r in await pg_migrated.superuser_fetch(
        "SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = 'public' AND tablename = 'outcome_measures'")}
    assert indexes == {
        "outcome_measures_pkey": "CREATE UNIQUE INDEX outcome_measures_pkey ON public.outcome_measures USING btree (id)",
        "ix_outcome_measures_user_instrument_recorded":
            "CREATE INDEX ix_outcome_measures_user_instrument_recorded ON public.outcome_measures "
            "USING btree (user_id, instrument, recorded_at)"}


async def test_mvp_097_the_registered_erasure_deletes_from_the_table(pg_migrated) -> None:
    """The deleter that gdpr.py registers for this store, on the default pool: it raised while the table was missing."""
    user, other = await _insert_user(pg_migrated.dsn_superuser), await _insert_user(pg_migrated.dsn_superuser)
    app = await asyncpg.connect(pg_migrated.dsn_app)
    try:
        for owner in (user, user, other):
            await app.execute(ACT_AS, str(owner))
            await app.execute(INSERT, uuid4(), owner)
    finally:
        await app.close()
    with acting_as_user(user):
        assert await PostgresOutcomeMeasureRepository(None).delete_user_data(user) == 2
    assert (await _rows_of(pg_migrated, user), await _rows_of(pg_migrated, other)) == (0, 1)
