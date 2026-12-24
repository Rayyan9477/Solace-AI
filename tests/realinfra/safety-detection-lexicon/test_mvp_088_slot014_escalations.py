"""Slot 014 (W1): escalations records the decision (turn, source, categories, layer) and one auto decision per turn."""
from __future__ import annotations

import uuid
from datetime import UTC, datetime

import asyncpg
import pytest

from services.safety_service.src.domain.escalation import (
    EscalationRecord,
    PostgresEscalationRepository,
)

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]
INSERT = ("INSERT INTO escalations (escalation_id, user_id, crisis_level, priority, status, reason, created_at, "
          "correlation_id, source, categories) VALUES ($1,$2,'CRITICAL','CRITICAL','PENDING','auto:CRITICAL',$3,$4,$5,$6)")


async def test_mvp_088_slot014_adds_decision_columns(pg_migrated) -> None:
    async with pg_migrated.app_pool.acquire() as conn:
        rows = await conn.fetch("SELECT column_name, data_type FROM information_schema.columns "
                                "WHERE table_name = 'escalations'")
    cols = {r["column_name"]: r["data_type"] for r in rows}
    assert {"correlation_id", "source", "categories", "detection_layer", "encryption_key_id",
            "pseudonymized_at"} <= cols.keys()
    assert cols["categories"] == "ARRAY" and cols["correlation_id"] == "uuid"


async def test_mvp_177_one_auto_decision_per_turn(pg_migrated) -> None:
    turn, user = uuid.uuid4(), uuid.uuid4()
    async with pg_migrated.app_pool.acquire() as conn:
        await conn.execute(INSERT, uuid.uuid4(), user, datetime.now(UTC), turn, "auto", ["suicidal_ideation"])
        with pytest.raises(asyncpg.UniqueViolationError):
            await conn.execute(INSERT, uuid.uuid4(), user, datetime.now(UTC), turn, "auto", [])
        await conn.execute(INSERT, uuid.uuid4(), user, datetime.now(UTC), turn, "manual", [])  # allowed
        await conn.execute(INSERT, uuid.uuid4(), user, datetime.now(UTC), turn, "manual", [])  # and again
        with pytest.raises(asyncpg.CheckViolationError):
            await conn.execute(INSERT, uuid.uuid4(), user, datetime.now(UTC), uuid.uuid4(), "robot", [])


async def test_mvp_088_slot014_has_exactly_the_specified_columns_check_and_indexes(pg_migrated) -> None:
    columns = {r["attname"]: (r["type"], r["attnotnull"], r["default"]) for r in await pg_migrated.superuser_fetch(
        "SELECT a.attname, format_type(a.atttypid, a.atttypmod) AS type, a.attnotnull, "
        "pg_get_expr(d.adbin, d.adrelid) AS default FROM pg_attribute a "
        "LEFT JOIN pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum "
        "WHERE a.attrelid = 'public.escalations'::regclass AND a.attnum > 0 AND NOT a.attisdropped")}
    expected = {
        "correlation_id": ("uuid", False, None),
        "source": ("character varying(16)", True, "'auto'::character varying"),
        "categories": ("text[]", True, "'{}'::text[]"),
        "detection_layer": ("smallint", False, None),
        "encryption_key_id": ("character varying(64)", False, None),
        "pseudonymized_at": ("timestamp with time zone", False, None),
    }
    assert {name: columns.get(name) for name in expected} == expected
    checks = {r["conname"]: r["definition"] for r in await pg_migrated.superuser_fetch(
        "SELECT conname, pg_get_constraintdef(oid) AS definition FROM pg_constraint "
        "WHERE conrelid = 'public.escalations'::regclass AND contype = 'c'")}
    assert set(checks) == {"ck_escalations_source"}
    indexes = {r["indexname"]: r["indexdef"] for r in await pg_migrated.superuser_fetch(
        "SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = 'public' AND tablename = 'escalations'")}
    assert indexes["ix_escalations_correlation_id"] == (
        "CREATE INDEX ix_escalations_correlation_id ON public.escalations USING btree (correlation_id)")
    unique = indexes["ux_escalations_auto_correlation"]
    assert unique.startswith("CREATE UNIQUE INDEX ux_escalations_auto_correlation ON public.escalations "
                             "USING btree (correlation_id) WHERE ")
    assert "'auto'" in unique and "(correlation_id IS NOT NULL)" in unique


async def test_mvp_177_on_conflict_infers_the_auto_decision_index(pg_migrated) -> None:
    """WS-12.9 dedups with this conflict target; a different predicate or column list would fail to infer."""
    turn, user, first = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    upsert = INSERT + (" ON CONFLICT (correlation_id) WHERE source = 'auto' AND correlation_id IS NOT NULL "
                       "DO NOTHING RETURNING escalation_id")
    async with pg_migrated.app_pool.acquire() as conn:
        assert await conn.fetchval(upsert, first, user, datetime.now(UTC), turn, "auto", []) == first
        assert await conn.fetchval(upsert, uuid.uuid4(), user, datetime.now(UTC), turn, "auto", []) is None
        assert await conn.fetchval("SELECT escalation_id FROM escalations WHERE correlation_id = $1", turn) == first


async def test_mvp_088_todays_writer_still_saves_every_escalation(pg_migrated, monkeypatch) -> None:
    """The current repository names none of the new columns. Its rows must never collide or be refused:
    EscalationManager.escalate swallows a failed save, so the crisis record would be lost."""
    # Without a PHI key, whatever the environment has: also then no row is lost, and no key id is claimed (WS-12.12).
    monkeypatch.setenv("ENCRYPTION_MASTER_KEY", "")
    monkeypatch.setattr("solace_security.phi_codec._codec", None)
    repo, user = PostgresEscalationRepository(pg_migrated.app_pool), uuid.uuid4()
    records = [EscalationRecord(user_id=user, crisis_level="CRITICAL", reason="synthetic") for _ in range(2)]
    for record in records:
        await repo.save_escalation(record)
    assert {r.escalation_id for r in await repo.get_active_escalations(user)} == {r.escalation_id for r in records}
    async with pg_migrated.app_pool.acquire() as conn:
        rows = await conn.fetch("SELECT correlation_id, source, categories, detection_layer, encryption_key_id, "
                                "pseudonymized_at FROM escalations WHERE user_id = $1", user)
    assert [tuple(r) for r in rows] == [(None, "auto", [], None, None, None)] * 2
