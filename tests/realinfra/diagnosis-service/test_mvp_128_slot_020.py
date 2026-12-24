"""MVP-128 / MVP-130: slot 020 lets diagnosis records hold encrypted codes and the review flag, under RLS as solace_app."""
from __future__ import annotations

import asyncio
from uuid import UUID, uuid4

import asyncpg
import pytest
from sqlalchemy.exc import DBAPIError

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

CIPHERTEXT = "enc:v1:test-k1:" + "A" * 120  # synthetic: the shape and length of an encrypted code
SLOT, BEFORE_SLOT = "020_diagnosis", "019_therapy"
CODES = ("dsm5_code", "icd11_code")
INSERT_SESSION = ("INSERT INTO diagnosis_sessions (id, created_at, updated_at, user_id, encryption_key_id, session_number, "
                  "started_at) VALUES ($1, now(), now(), $2, 'test-k1', 1, now())")
INSERT_RECORD = ("INSERT INTO diagnosis_records (id, created_at, updated_at, user_id, encryption_key_id, session_id, "
                 "primary_diagnosis, dsm5_code, icd11_code, confidence, severity) "
                 "VALUES ($1, now(), now(), $2, 'test-k1', $3, $4, $5, $6, 0.6, 'MODERATE')")
SLOT_COLUMNS = {  # name: (type, NOT NULL, default)
    "dsm5_code": ("text", False, None), "icd11_code": ("text", False, None),
    "requires_clinical_review": ("boolean", True, "false"), "confidence_level": ("character varying(20)", False, None)}


async def _insert_user(dsn_superuser: str) -> UUID:
    uid = uuid4()
    conn = await asyncpg.connect(dsn_superuser)
    try:
        await conn.execute("INSERT INTO users (id, created_at, updated_at, encryption_key_id, email, password_hash, display_name) "
                           "VALUES ($1, now(), now(), 'test-key', $2, 'x', 'Test User')", uid, f"{uid}@test.invalid")
    finally:
        await conn.close()
    return uid


async def _as_user(conn: asyncpg.Connection, user: UUID | str) -> None:
    await conn.execute("SELECT set_config('app.current_user_id', $1, false)", str(user))


async def _shape(pg) -> tuple[dict[str, tuple[str, bool, str | None]], dict[str, str]]:
    """The exact columns and indexes of diagnosis_records."""
    columns = await pg.superuser_fetch(
        "SELECT a.attname, format_type(a.atttypid, a.atttypmod) AS type, a.attnotnull, "
        "pg_get_expr(d.adbin, d.adrelid) AS default FROM pg_attribute a "
        "LEFT JOIN pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum "
        "WHERE a.attrelid = 'public.diagnosis_records'::regclass AND a.attnum > 0 AND NOT a.attisdropped")
    indexes = await pg.superuser_fetch("SELECT indexname, indexdef FROM pg_indexes WHERE tablename = 'diagnosis_records'")
    return ({r["attname"]: (r["type"], r["attnotnull"], r["default"]) for r in columns},
            {r["indexname"]: r["indexdef"] for r in indexes})


async def _seed_record(pg, dsm5_code: str | None, icd11_code: str | None) -> UUID:
    user, session, record = await _insert_user(pg.dsn_superuser), uuid4(), uuid4()
    conn = await asyncpg.connect(pg.dsn_app)
    try:
        await _as_user(conn, user)
        await conn.execute(INSERT_SESSION, session, user)
        await conn.execute(INSERT_RECORD, record, user, session, CIPHERTEXT, dsm5_code, icd11_code)
    finally:
        await conn.close()
    return record


async def _migrate(pg, command: str, revision: str) -> None:
    from scripts.db.migrate import run_migrations

    await asyncio.to_thread(run_migrations, pg.dsn_migrator, command, revision)


async def test_mvp_128_record_code_columns_hold_ciphertext(pg_migrated) -> None:
    cols = {r["column_name"]: r for r in await pg_migrated.superuser_fetch(
        "SELECT column_name, data_type, is_nullable, column_default FROM information_schema.columns "
        "WHERE table_name = 'diagnosis_records'")}
    assert cols["dsm5_code"]["data_type"] == "text" and cols["icd11_code"]["data_type"] == "text"
    assert cols["requires_clinical_review"]["is_nullable"] == "NO" and "false" in cols["requires_clinical_review"]["column_default"]
    assert cols["confidence_level"]["data_type"] == "character varying"


async def test_mvp_128_app_role_writes_session_then_record_for_its_own_user(pg_migrated) -> None:
    user_a, user_b = await _insert_user(pg_migrated.dsn_superuser), await _insert_user(pg_migrated.dsn_superuser)
    sid, rid = uuid4(), uuid4()
    app = await asyncpg.connect(pg_migrated.dsn_app)
    try:
        await _as_user(app, user_a)
        await app.execute(INSERT_SESSION, sid, user_a)
        await app.execute(INSERT_RECORD, rid, user_a, sid, CIPHERTEXT, CIPHERTEXT, CIPHERTEXT)
        row = await app.fetchrow("SELECT dsm5_code, icd11_code, requires_clinical_review, confidence_level "
                                 "FROM diagnosis_records WHERE id = $1", rid)
        assert tuple(row) == (CIPHERTEXT, CIPHERTEXT, False, None)
        await app.execute("UPDATE diagnosis_records SET requires_clinical_review = true, confidence_level = 'LOW' "
                          "WHERE id = $1", rid)
        with pytest.raises(asyncpg.exceptions.InsufficientPrivilegeError):
            await app.execute(INSERT_SESSION, uuid4(), user_b)
        with pytest.raises(asyncpg.exceptions.InsufficientPrivilegeError):
            await app.execute(INSERT_RECORD, uuid4(), user_b, sid, CIPHERTEXT, CIPHERTEXT, CIPHERTEXT)
        for other in (user_b, ""):  # another user, and no user at all
            await _as_user(app, other)
            assert await app.fetchval("SELECT count(*) FROM diagnosis_records WHERE user_id = $1", user_a) == 0
            assert await app.execute("UPDATE diagnosis_records SET requires_clinical_review = false WHERE id = $1",
                                     rid) == "UPDATE 0"
        await _as_user(app, user_a)
        assert await app.fetchval("SELECT requires_clinical_review FROM diagnosis_records WHERE id = $1", rid) is True
    finally:
        await app.close()


async def test_mvp_130_a_record_can_never_be_unclear_about_review(pg_migrated) -> None:
    record = await _seed_record(pg_migrated, "F32", None)
    conn = await asyncpg.connect(pg_migrated.dsn_superuser)
    try:
        with pytest.raises(asyncpg.exceptions.NotNullViolationError):
            await conn.execute("UPDATE diagnosis_records SET requires_clinical_review = NULL WHERE id = $1", record)
    finally:
        await conn.close()


async def test_mvp_128_downgrade_with_short_codes_restores_the_old_table_and_can_be_upgraded_again(pg_migrated) -> None:
    pg = await pg_migrated.create_database("solace_slot020_down", migrate_to=BEFORE_SLOT)
    before_columns, before_indexes = await _shape(pg)
    assert {name: before_columns[name][0] for name in CODES} == dict.fromkeys(CODES, "character varying(20)")
    await _migrate(pg, "upgrade", SLOT)
    record = await _seed_record(pg, "F" * 20, None)  # 20 characters: the most the old column holds
    assert await _shape(pg) == (before_columns | SLOT_COLUMNS, before_indexes)
    await _migrate(pg, "downgrade", BEFORE_SLOT)
    assert await _shape(pg) == (before_columns, before_indexes)
    rows = await pg.superuser_fetch("SELECT id, dsm5_code, icd11_code FROM diagnosis_records")
    assert [tuple(r) for r in rows] == [(record, "F" * 20, None)]
    await _migrate(pg, "upgrade", SLOT)
    assert await _shape(pg) == (before_columns | SLOT_COLUMNS, before_indexes)


@pytest.mark.parametrize("encrypted", CODES)
async def test_mvp_128_downgrade_refuses_to_cut_a_ciphertext(pg_migrated, encrypted: str) -> None:
    """A cut ciphertext can never be decrypted again, so the whole revision must stop and leave the row as it was."""
    pg = await pg_migrated.create_database(f"solace_slot020_keep_{encrypted}", migrate_to=SLOT)
    codes = {name: CIPHERTEXT if name == encrypted else "F32" for name in CODES}
    record = await _seed_record(pg, **codes)
    shape = await _shape(pg)
    with pytest.raises(DBAPIError, match=r"value too long for type character varying\(20\)") as refused:
        await _migrate(pg, "downgrade", BEFORE_SLOT)
    assert CIPHERTEXT not in str(refused.value)
    rows = await pg.superuser_fetch("SELECT id, dsm5_code, icd11_code, requires_clinical_review FROM diagnosis_records")
    assert [tuple(r) for r in rows] == [(record, codes["dsm5_code"], codes["icd11_code"], False)]
    assert await _shape(pg) == shape
    assert [r["version_num"] for r in await pg.superuser_fetch("SELECT version_num FROM alembic_version")] == [SLOT]
