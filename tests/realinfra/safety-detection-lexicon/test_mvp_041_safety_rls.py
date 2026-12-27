"""Slot 014 (WS-12.F1, MVP-041): the five per-user safety tables are isolated by user for solace_app.

Every statement runs on ``ConnectionPoolManager.acquire("default")`` as a service does it: the pool puts the user of
``acting_as_user`` in the row level security setting at acquire. The raw ``pg_migrated.app_pool`` never sets it.
"""
from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any, NamedTuple

import asyncpg
import pytest
import pytest_asyncio

from services.safety_service.src.domain.escalation import (
    EscalationRecord,
    PostgresEscalationRepository,
)
from services.safety_service.src.infrastructure.gdpr import (
    SafetyClinicalTablesEraser,
    build_user_data_erasure,
)
from services.safety_service.src.infrastructure.repository import (
    PostgresSafetyAssessmentRepository,
    PostgresSafetyPlanRepository,
)
from solace_common.request_context import acting_as_user
from solace_infrastructure.database.connection_manager import ConnectionPoolManager
from solace_security.phi_codec import crisis_pseudonym, reset_phi_codec

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

# The NOT NULL columns without a server default, besides id, user_id, created_at and updated_at (added by _insert).
_NOW = datetime.now(UTC)
ROWS: dict[str, dict[str, Any]] = {
    "safety_assessments": {"encryption_key_id": "none", "assessment_type": "SYNTHETIC", "risk_level": "LOW",
                           "assessed_at": _NOW},
    "safety_plans": {"encryption_key_id": "none", "effective_from": _NOW},
    "safety_events": {"severity_level": 1, "event_type": "synthetic"},
    "risk_factors": {"encryption_key_id": "none", "factor_type": "synthetic", "factor_description": "synthetic",
                     "severity_level": 1, "identified_at": _NOW},
    "contraindication_checks": {"severity_level": 1, "event_type": "synthetic", "check_type": "synthetic",
                                "subject_identifier": "synthetic", "contraindications_found": False,
                                "risk_assessment": "LOW", "recommended_action": "none", "checked_at": _NOW,
                                "checked_by_system": "test", "check_version": "1"},
}
TABLES = tuple(ROWS)
_DELETE_BEFORE_USERS = ("safety_events", "contraindication_checks")  # users FK is ON DELETE RESTRICT
_PREDICATE = "(user_id = (NULLIF(current_setting('app.current_user_id'::text, true), ''::text))::uuid)"


class Users(NamedTuple):
    a: uuid.UUID
    b: uuid.UUID


async def _insert(table: str, owner: uuid.UUID, *, assessment_id: uuid.UUID | None = None) -> uuid.UUID:
    """Insert one row owned by ``owner`` as solace_app, in whatever user context the caller holds."""
    row = {"id": uuid.uuid4(), "user_id": owner, "created_at": _NOW, "updated_at": _NOW, **ROWS[table]}
    if table == "risk_factors":
        row["assessment_id"] = assessment_id
    names, params = ", ".join(row), ", ".join(f"${i}" for i in range(1, len(row) + 1))
    async with ConnectionPoolManager.acquire("default") as conn:
        await conn.execute(f"INSERT INTO {table} ({names}) VALUES ({params})", *row.values())  # noqa: S608
    return row["id"]


async def _seed(table: str, owner: uuid.UUID) -> uuid.UUID:
    """One row owned by ``owner``, written as ``owner``."""
    with acting_as_user(owner):
        parent = await _insert("safety_assessments", owner) if table == "risk_factors" else None
        return await _insert(table, owner, assessment_id=parent)


async def _execute(sql: str, *args: Any) -> str:
    async with ConnectionPoolManager.acquire("default") as conn:
        return await conn.execute(sql, *args)


async def _ids(table: str) -> set[uuid.UUID]:
    async with ConnectionPoolManager.acquire("default") as conn:
        return {r["id"] for r in await conn.fetch(f"SELECT id FROM {table}")}  # noqa: S608


@pytest_asyncio.fixture(loop_scope="session")
async def users(pg_migrated) -> AsyncIterator[Users]:
    pair = Users(uuid.uuid4(), uuid.uuid4())
    for uid in pair:
        await pg_migrated.superuser_fetch(
            "INSERT INTO users (id, created_at, updated_at, encryption_key_id, email, password_hash, display_name) "
            "VALUES ($1, $2, $2, 'none', $3, 'synthetic', 'Synthetic')", uid, _NOW, f"{uid}@test.invalid")
    try:
        yield pair
    finally:
        for table in (*_DELETE_BEFORE_USERS, "users"):
            column = "id" if table == "users" else "user_id"
            await pg_migrated.superuser_fetch(f"DELETE FROM {table} WHERE {column} = ANY($1)", list(pair))  # noqa: S608


async def _owner_rows(pg_migrated, table: str, owner: uuid.UUID) -> int:
    """Rows that really exist, counted by the superuser, whom RLS does not bind."""
    rows = await pg_migrated.superuser_fetch(
        f"SELECT count(*) AS n FROM {table} WHERE user_id = $1", owner)  # noqa: S608
    return rows[0]["n"]


@pytest.mark.parametrize("table", TABLES)
async def test_mvp_041_table_forces_rls_with_one_policy_for_all_commands(pg_migrated, table) -> None:
    flags = await pg_migrated.superuser_fetch(
        "SELECT relrowsecurity, relforcerowsecurity FROM pg_class WHERE oid = $1::text::regclass", table)
    policies = await pg_migrated.superuser_fetch(
        "SELECT policyname, permissive, roles::text[] AS roles, cmd, qual, with_check FROM pg_policies "
        "WHERE schemaname = 'public' AND tablename = $1", table)
    assert tuple(flags[0]) == (True, True)
    assert [tuple(p) for p in policies] == [
        (f"{table}_by_user", "PERMISSIVE", ["public"], "ALL", _PREDICATE, _PREDICATE)]


@pytest.mark.parametrize("table", TABLES)
async def test_mvp_041_another_user_cannot_read_change_or_delete_a_row(users, pg_migrated, table) -> None:
    row = await _seed(table, users.a)
    with acting_as_user(users.b):
        assert await _ids(table) == set()
        assert await _execute(f"UPDATE {table} SET version = version + 1 WHERE id = $1", row) == "UPDATE 0"  # noqa: S608
        assert await _execute(f"DELETE FROM {table} WHERE id = $1", row) == "DELETE 0"  # noqa: S608
    with acting_as_user(users.a):
        assert row in await _ids(table)
    kept = await pg_migrated.superuser_fetch(f"SELECT version FROM {table} WHERE id = $1", row)  # noqa: S608
    assert [r["version"] for r in kept] == [1]


@pytest.mark.parametrize("table", TABLES)
async def test_mvp_041_no_one_writes_a_row_for_another_user(users, table) -> None:
    mine = await _seed(table, users.b)
    with acting_as_user(users.a):
        parent = await _insert("safety_assessments", users.a)
    with acting_as_user(users.b):
        with pytest.raises(asyncpg.InsufficientPrivilegeError):
            await _insert(table, users.a, assessment_id=parent)
        with pytest.raises(asyncpg.InsufficientPrivilegeError):  # nor hand over a row they own
            await _execute(f"UPDATE {table} SET user_id = $1 WHERE id = $2", users.a, mine)  # noqa: S608


@pytest.mark.parametrize("table", TABLES)
async def test_mvp_041_without_a_user_nothing_is_read_or_written(users, table) -> None:
    row = await _seed(table, users.a)
    with acting_as_user(users.a):
        parent = await _insert("safety_assessments", users.a)
    with acting_as_user(None):
        assert await _ids(table) == set()
        assert await _execute(f"DELETE FROM {table} WHERE id = $1", row) == "DELETE 0"  # noqa: S608
        with pytest.raises(asyncpg.InsufficientPrivilegeError):
            await _insert(table, users.a, assessment_id=parent)


@pytest.mark.parametrize("table", TABLES)
async def test_mvp_041_the_owner_can_change_and_delete_their_row(users, pg_migrated, table) -> None:
    row = await _seed(table, users.a)
    with acting_as_user(users.a):
        assert await _execute(f"UPDATE {table} SET version = version + 1 WHERE id = $1", row) == "UPDATE 1"  # noqa: S608
        assert await _execute(f"DELETE FROM {table} WHERE id = $1", row) == "DELETE 1"  # noqa: S608
    assert await _owner_rows(pg_migrated, table, users.a) == 0


@pytest.mark.parametrize("repo_cls,table", [
    (PostgresSafetyAssessmentRepository, "safety_assessments"),
    (PostgresSafetyPlanRepository, "safety_plans"),
])
@pytest.mark.parametrize("caller", ["nobody", "other_user"])
async def test_mvp_041_delete_user_data_removes_the_owners_rows_for_any_caller(
        users, pg_migrated, repo_cls, table, caller) -> None:
    """An erasure runs from a job or for a different caller. RLS answers a wrong context with ``DELETE 0``, not an
    error, so the rows would stay while the erasure reports success."""
    await _seed(table, users.a)
    await _seed(table, users.a)
    await _seed(table, users.b)
    with acting_as_user(users.b if caller == "other_user" else None):
        assert await repo_cls().delete_user_data(users.a) == 2
    assert await _owner_rows(pg_migrated, table, users.a) == 0
    assert await _owner_rows(pg_migrated, table, users.b) == 1


async def test_mvp_041_the_erasure_leaves_no_row_of_the_user_behind(users, pg_migrated, monkeypatch) -> None:
    """The escalation is kept under the pseudonym (D-24, WS-12.12); the rows of the other tables are gone."""
    monkeypatch.setenv("ENCRYPTION_MASTER_KEY", "ab" * 32)
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", "synthetic-search-salt-for-tests")
    reset_phi_codec()
    for uid in users:
        for table in TABLES:
            if table != "safety_assessments":  # the row of risk_factors brings its own
                await _seed(table, uid)
    escalations = PostgresEscalationRepository(pg_migrated.app_pool)
    await escalations.save_escalation(EscalationRecord(user_id=users.a, crisis_level="CRITICAL", reason="synthetic"))

    async def nothing(user_id: str) -> int:
        return 0

    erasure = build_user_data_erasure(
        escalation_repo=escalations, clinical_tables=SafetyClinicalTablesEraser(), purge_in_memory=nothing)
    with acting_as_user(users.a):
        report = await erasure.erase(str(users.a))
    assert report.complete is True
    assert report.deleted == {"safety_in_memory_state": 0, "safety_user_risk_state": 0, "safety_assessments": 1,
                              "safety_plans": 1, "safety_events": 1, "contraindication_checks": 1, "escalations": 1}
    for table in (*TABLES, "escalations"):
        assert await _owner_rows(pg_migrated, table, users.a) == 0
    for table in TABLES:
        assert await _owner_rows(pg_migrated, table, users.b) == 1
    assert await _owner_rows(pg_migrated, "escalations", crisis_pseudonym(users.a)) == 1
    reset_phi_codec()
