"""tests/realinfra/service-auth-authz/test_mvp_120_subject_access_checker.py
MVP-120: the checker's SQL matches the migrated schema and runs as solace_app.
MVP-141: after authorization the clinician's connection reads the patient's rows, before it none."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

import asyncpg
import pytest
import pytest_asyncio
from fastapi import HTTPException

from solace_common.request_context import reset_current_user_id, set_current_user_id
from solace_infrastructure.database.connection_manager import ConnectionPoolManager
from solace_security.auth import TokenType
from solace_security.authorization import PostgresSubjectAccessChecker
from solace_security.middleware import AuthenticatedUser, authorize_subject

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

_PLACEHOLDERS = {"uuid": lambda: uuid4(), "boolean": lambda: False, "integer": lambda: 0, "bigint": lambda: 0,
                 "timestamp with time zone": lambda: datetime.now(timezone.utc), "jsonb": lambda: "{}",
                 "ARRAY": lambda: []}


async def _insert(conn: asyncpg.Connection, table: str, **known) -> None:
    """Insert one row; every NOT NULL column without a default gets a typed placeholder."""
    columns = await conn.fetch(
        "SELECT column_name, data_type FROM information_schema.columns "
        "WHERE table_name = $1 AND is_nullable = 'NO' AND column_default IS NULL", table)
    values = dict(known)
    for column in columns:
        if column["column_name"] not in values:
            values[column["column_name"]] = _PLACEHOLDERS.get(column["data_type"], lambda: f"x-{uuid4().hex[:12]}")()
    names = ", ".join(values)
    params = ", ".join(f"${i}" for i in range(1, len(values) + 1))
    await conn.execute(f"INSERT INTO {table} ({names}) VALUES ({params})", *values.values())  # noqa: S608


async def _user(conn: asyncpg.Connection, role: str = "user") -> UUID:
    uid = uuid4()
    await _insert(conn, "users", id=uid, email=f"{uid.hex}@test.invalid", role=role)
    return uid


async def _assign(conn: asyncpg.Connection, clinician: UUID, patient: UUID) -> None:
    await _insert(conn, "clinician_patient_assignments", id=uuid4(), clinician_id=clinician, patient_id=patient,
                  assigned_at=datetime.now(timezone.utc))


async def _episode(conn: asyncpg.Connection, patient: UUID, by: UUID | None, hours_ago: float | None,
                   status: str = "acknowledged") -> None:
    """One crisis episode; max_level has no default and status is always explicit (R-13-6)."""
    at = None if hours_ago is None else datetime.now(timezone.utc) - timedelta(hours=hours_ago)
    await _insert(conn, "crisis_alerts", alert_id=uuid4(), user_id=patient, acknowledged_by=by,
                  acknowledged_at=at, status=status, max_level="HIGH")


@pytest_asyncio.fixture(loop_scope="session")
async def superuser(pg_migrated):
    conn = await asyncpg.connect(pg_migrated.dsn_superuser, timeout=30)
    try:
        yield conn
    finally:
        await conn.close()


@pytest.fixture(autouse=True)
def _clean_context():
    reset_current_user_id()
    yield
    reset_current_user_id()


@pytest.mark.asyncio(loop_scope="session")  # app_pool belongs to the session-scoped IF-19 fixture
async def test_checker_reads_assignments_and_recent_acknowledgements_as_solace_app(pg_migrated, superuser):
    clinician, patient = await _user(superuser, "clinician"), await _user(superuser)
    acked, stale = await _user(superuser), await _user(superuser)
    await _assign(superuser, clinician, patient)
    await _episode(superuser, acked, clinician, 10)
    await _episode(superuser, stale, clinician, 80)
    checker = PostgresSubjectAccessChecker(pool=pg_migrated.app_pool)
    assert await checker.is_assigned(str(clinician), str(patient)) is True
    assert await checker.is_assigned(str(clinician), str(acked)) is False
    assert await checker.is_assigned(str(patient), str(clinician)) is False  # the assignment has a direction
    assert await checker.acknowledged_recent_episode(str(clinician), str(acked)) is True
    assert await checker.acknowledged_recent_episode(str(clinician), str(stale)) is False
    assert await checker.acknowledged_recent_episode(str(clinician), str(acked), within_hours=9) is False
    assert await checker.acknowledged_recent_episode(str(clinician), str(patient)) is False


@pytest.mark.asyncio(loop_scope="session")
async def test_only_the_clinician_who_acknowledged_gets_access_whatever_the_status(pg_migrated, superuser):
    clinician, colleague = await _user(superuser, "clinician"), await _user(superuser, "clinician")
    reopened, resolved, by_link = await _user(superuser), await _user(superuser), await _user(superuser)
    await _episode(superuser, reopened, clinician, 10, status="open")
    await _episode(superuser, resolved, clinician, 71.9, status="resolved")
    await _episode(superuser, by_link, None, 1)  # acknowledged through the e-mail link: nobody is named
    checker = PostgresSubjectAccessChecker(pool=pg_migrated.app_pool)
    assert await checker.acknowledged_recent_episode(str(clinician), str(reopened)) is True
    assert await checker.acknowledged_recent_episode(str(clinician), str(resolved)) is True
    assert await checker.acknowledged_recent_episode(str(clinician), str(by_link)) is False
    assert await checker.acknowledged_recent_episode(str(colleague), str(reopened)) is False


@pytest.mark.asyncio(loop_scope="session")
async def test_a_removed_assignment_ends_the_access_at_once_on_the_default_pool(pg_migrated, superuser):
    clinician, patient = await _user(superuser, "clinician"), await _user(superuser)
    await _assign(superuser, clinician, patient)
    checker = PostgresSubjectAccessChecker()  # no pool: ConnectionPoolManager's "default"
    assert await checker.is_assigned(str(clinician), str(patient)) is True
    await superuser.execute("DELETE FROM clinician_patient_assignments WHERE clinician_id = $1", clinician)
    assert await checker.is_assigned(str(clinician), str(patient)) is False


@pytest.mark.asyncio(loop_scope="session")
async def test_a_failed_query_raises(pg_migrated):
    pool = await asyncpg.create_pool(pg_migrated.dsn_app, min_size=1, max_size=1)
    await pool.close()
    checker = PostgresSubjectAccessChecker(pool=pool)
    with pytest.raises(asyncpg.InterfaceError):
        await checker.is_assigned(str(uuid4()), str(uuid4()))
    with pytest.raises(asyncpg.InterfaceError):
        await checker.acknowledged_recent_episode(str(uuid4()), str(uuid4()))


async def _themes_seen(patient: UUID) -> list[str]:
    async with ConnectionPoolManager.acquire("default") as conn:
        return [row["theme"] for row in await conn.fetch("SELECT theme FROM user_preferences WHERE user_id = $1",
                                                         patient)]


@pytest.mark.asyncio(loop_scope="session")
async def test_an_authorized_clinician_reads_the_patients_rows_under_rls(pg_migrated, superuser):
    clinician, patient, other = await _user(superuser, "clinician"), await _user(superuser), await _user(superuser)
    await _assign(superuser, clinician, patient)
    for uid in (patient, other):
        await _insert(superuser, "user_preferences", user_id=uid, theme="dark")
    principal = AuthenticatedUser(user_id=str(clinician), token_type=TokenType.ACCESS, roles=["clinician"],
                                  mfa=True)
    set_current_user_id(str(clinician))
    assert await _themes_seen(patient) == []  # MVP-141: as the caller, RLS hides an assigned patient's rows
    with pytest.raises(HTTPException) as exc:
        await authorize_subject(principal, other)
    assert exc.value.status_code == 403
    assert await _themes_seen(other) == []
    await authorize_subject(principal, patient)
    assert await _themes_seen(patient) == ["dark"]
    assert await _themes_seen(other) == []
