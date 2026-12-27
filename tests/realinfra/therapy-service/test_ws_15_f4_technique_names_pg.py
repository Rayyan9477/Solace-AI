"""WS-15.F4 on the real Postgres: no row and no event names a technique that a person practised, rows from before stay
readable, and one command seals them. Synthetic data only."""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import unquote, urlsplit
from uuid import UUID, uuid4

import asyncpg
import fakeredis.aioredis
import pytest
import pytest_asyncio
from structlog.testing import capture_logs

from services.therapy_service.src.domain.entities import TherapySessionEntity, TreatmentPlanEntity
from services.therapy_service.src.domain.service import TherapyOrchestrator
from services.therapy_service.src.domain.session_manager import SessionManager
from services.therapy_service.src.domain.technique_selector import TechniqueSelector
from services.therapy_service.src.events import (
    EventBus,
    InterventionCompletedEvent,
)
from services.therapy_service.src.infrastructure.event_bridge import (
    initialize_event_bridge,
    shutdown_event_bridge,
)
from services.therapy_service.src.infrastructure.redis_session_repository import RedisSessionRepository
from services.therapy_service.src.infrastructure.repository import create_unit_of_work
from services.therapy_service.src.schemas import SessionPhase
from solace_clinical import screen_text
from solace_common.request_context import acting_as_user
from solace_events.config import KafkaSettings
from solace_events.service_plane import shutdown_service_event_plane, start_service_event_plane
from solace_infrastructure.database.connection_manager import ConnectionPoolManager
from solace_security.phi_codec import PHICodec, PHIDecryptError

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

REPO = Path(__file__).resolve().parents[3]
PRACTISED, ACQUIRED, LEARNING = "Zebra Practised", "Zebra Acquired", "Zebra Learning"
NAME_COLUMNS = {"treatment_plans": ("skills_acquired", "skills_in_progress"), "therapy_sessions": ("skills_practiced",)}
IN_CLEAR = {
    "treatment_plans": "UPDATE treatment_plans SET skills_acquired = $2::text::jsonb, "
                       "skills_in_progress = $3::text::jsonb WHERE id = $1",
    "therapy_sessions": "UPDATE therapy_sessions SET skills_practiced = $2::text::jsonb WHERE id = $1"}


@pytest.fixture(scope="module", autouse=True)
def _warm_lexicon() -> None:
    screen_text("warm up")


@pytest.fixture
def command():
    """The one-time command (``python -m services.therapy_service.src.seal_technique_names``)."""
    from services.therapy_service.src import seal_technique_names
    return seal_technique_names


def _codec(key_id: str = "test-k2") -> PHICodec:
    """Strict: clear text is refused in every other column."""
    return PHICodec(active_key_id=key_id, keys={"test-k1": b"\x01" * 32, "test-k2": b"\x02" * 32},
                    search_salt=b"cd" * 16, allow_plaintext=False)


async def _insert_user(pg) -> UUID:
    uid = uuid4()
    await pg.superuser_fetch(
        "INSERT INTO users (id, created_at, updated_at, encryption_key_id, email, password_hash, display_name) "
        "VALUES ($1, now(), now(), 'test-key', $2, 'x', 'Test User')", uid, f"{uid}@test.invalid")
    return uid


async def _stored(pg, user: UUID, codec: PHICodec) -> tuple[TreatmentPlanEntity, TherapySessionEntity]:
    """A plan and a session of ``user``, written by the service."""
    uow = create_unit_of_work("postgres", codec=codec)
    plan = TreatmentPlanEntity(user_id=user, primary_diagnosis="Synthetic", skills_acquired=[ACQUIRED],
                               skills_in_progress=[LEARNING], contraindications=["synthetic"])
    session = TherapySessionEntity(
        user_id=user, treatment_plan_id=plan.plan_id, skills_practiced=[PRACTISED], summary="Synthetic summary",
        current_phase=SessionPhase.POST_SESSION, ended_at=datetime.now(UTC))
    with acting_as_user(user):
        await uow.treatment_plans.save(plan)
        await uow.sessions.save(session)
    return plan, session


async def _put_in_clear(pg, plan: TreatmentPlanEntity, session: TherapySessionEntity) -> None:
    """As a release before WS-15.F4 wrote the two rows."""
    await pg.superuser_fetch(IN_CLEAR["treatment_plans"], plan.plan_id, json.dumps(plan.skills_acquired),
                             json.dumps(plan.skills_in_progress))
    await pg.superuser_fetch(IN_CLEAR["therapy_sessions"], session.session_id, json.dumps(session.skills_practiced))


async def _row(pg, table: str, row_id: UUID) -> dict:
    return dict((await pg.superuser_fetch(f"SELECT * FROM {table} WHERE id = $1", row_id))[0])  # noqa: S608


async def _text(pg, table: str, row_id: UUID) -> str:
    """The whole row as text, every column of it, as a dump holds it."""
    [row] = await pg.superuser_fetch(f"SELECT t::text AS row FROM {table} t WHERE id = $1", row_id)  # noqa: S608
    return row["row"]


def _open(codec: PHICodec, table: str, row: dict, column: str, owner: UUID) -> list[str]:
    return json.loads(codec.decrypt(row[column], field=f"{table}.{column}", owner_id=owner))


# ---- What the service writes ----

async def test_ws_15_f4_no_column_of_a_row_names_a_technique(pg_migrated) -> None:
    user, codec = await _insert_user(pg_migrated), _codec()
    plan, session = await _stored(pg_migrated, user, codec)
    plan_text = await _text(pg_migrated, "treatment_plans", plan.plan_id)
    session_text = await _text(pg_migrated, "therapy_sessions", session.session_id)
    assert "Zebra" not in plan_text and "Zebra" not in session_text
    plan_row = await _row(pg_migrated, "treatment_plans", plan.plan_id)
    session_row = await _row(pg_migrated, "therapy_sessions", session.session_id)
    assert _open(codec, "treatment_plans", plan_row, "skills_acquired", user) == [ACQUIRED]
    assert _open(codec, "treatment_plans", plan_row, "skills_in_progress", user) == [LEARNING]
    assert _open(codec, "therapy_sessions", session_row, "skills_practiced", user) == [PRACTISED]
    uow = create_unit_of_work("postgres", codec=codec)
    with acting_as_user(user):
        assert await uow.treatment_plans.get(plan.plan_id) == plan
        assert await uow.sessions.get(session.session_id) == session


@pytest.mark.parametrize(("table", "column"), [(t, c) for t, columns in NAME_COLUMNS.items() for c in columns])
async def test_ws_15_f4_the_names_open_only_for_their_owner_and_column(pg_migrated, table, column) -> None:
    """A name in another user's row, or in another column, is refused as its neighbours are: never read as empty."""
    owner, other, codec = await _insert_user(pg_migrated), await _insert_user(pg_migrated), _codec()
    rows = {user: await _stored(pg_migrated, user, codec) for user in (owner, other)}
    uow = create_unit_of_work("postgres", codec=codec)
    index, repo = (0, uow.treatment_plans) if table == "treatment_plans" else (1, uow.sessions)
    ids = {user: pair[0].plan_id if index == 0 else pair[1].session_id for user, pair in rows.items()}
    value = (await _row(pg_migrated, table, ids[owner]))[column]
    with pytest.raises(PHIDecryptError):
        codec.decrypt(value, field=f"{table}.{column}", owner_id=other)
    await pg_migrated.superuser_fetch(
        f"UPDATE {table} SET {column} = (SELECT {column} FROM {table} WHERE id = $2) WHERE id = $1",  # noqa: S608
        ids[other], ids[owner])
    with acting_as_user(other), pytest.raises(PHIDecryptError):
        await repo.get(ids[other])
    neighbour = "contraindications" if index == 0 else "topics_covered"
    await pg_migrated.superuser_fetch(
        f"UPDATE {table} SET {column} = {neighbour} WHERE id = $1", ids[owner])  # noqa: S608
    with acting_as_user(owner), pytest.raises(PHIDecryptError):
        await repo.get(ids[owner])


# ---- A row from before ----

async def test_ws_15_f4_a_row_in_clear_is_read_and_then_written_sealed(pg_migrated) -> None:
    user, codec = await _insert_user(pg_migrated), _codec()
    plan, session = await _stored(pg_migrated, user, codec)
    await _put_in_clear(pg_migrated, plan, session)
    assert PRACTISED in await _text(pg_migrated, "therapy_sessions", session.session_id)
    uow = create_unit_of_work("postgres", codec=codec)

    def practise(stored: TreatmentPlanEntity) -> bool:
        stored.record_session(["Zebra New"])
        return True

    with acting_as_user(user):
        assert await uow.sessions.get(session.session_id) == session
        assert await uow.treatment_plans.get(plan.plan_id) == plan
        changed = await uow.treatment_plans.change(plan.plan_id, practise)
        await uow.sessions.save(replace(session, skills_practiced=[PRACTISED, "Zebra New"]))
        assert (await uow.sessions.get(session.session_id)).skills_practiced == [PRACTISED, "Zebra New"]
        assert await uow.treatment_plans.get(plan.plan_id) == replace(changed, _events=[])
    assert (changed.skills_acquired, changed.skills_in_progress) == ([ACQUIRED], [LEARNING, "Zebra New"])
    assert "Zebra" not in await _text(pg_migrated, "treatment_plans", plan.plan_id)
    assert "Zebra" not in await _text(pg_migrated, "therapy_sessions", session.session_id)


async def test_ws_15_f4_only_a_clear_list_of_names_is_read_in_strict(pg_migrated) -> None:
    """Clear text of another shape, or in another column, is refused as before."""
    user, codec = await _insert_user(pg_migrated), _codec()
    _, session = await _stored(pg_migrated, user, codec)
    uow = create_unit_of_work("postgres", codec=codec)
    for column, clear in (("skills_practiced", '"Zebra text"'), ("skills_practiced", '{"Zebra": 1}'),
                          ("topics_covered", '["Zebra topic"]')):
        with acting_as_user(user):
            await uow.sessions.save(session)
            await pg_migrated.superuser_fetch(
                f"UPDATE therapy_sessions SET {column} = $2::text::jsonb WHERE id = $1",  # noqa: S608
                session.session_id, clear)
            with pytest.raises(PHIDecryptError) as refused:
                await uow.sessions.get(session.session_id)
        assert "Zebra" not in str(refused.value)


# ---- The one-time step ----

async def test_ws_15_f4_the_step_seals_the_rows_of_every_user_and_changes_nothing_else(pg_migrated, command) -> None:
    codec, rows = _codec(), {}
    _, left = await command.seal_all(codec)  # what other tests left in this database
    for _ in range(2):
        user = await _insert_user(pg_migrated)
        rows[user] = await _stored(pg_migrated, user, codec)
        await _put_in_clear(pg_migrated, *rows[user])
    before = {user: (await _row(pg_migrated, "treatment_plans", plan.plan_id),
                     await _row(pg_migrated, "therapy_sessions", session.session_id))
              for user, (plan, session) in rows.items()}
    assert await command.seal_all(codec) == (4, left)
    uow = create_unit_of_work("postgres", codec=codec)
    for user, (plan, session) in rows.items():
        for table, row_id, old in (("treatment_plans", plan.plan_id, before[user][0]),
                                   ("therapy_sessions", session.session_id, before[user][1])):
            assert "Zebra" not in await _text(pg_migrated, table, row_id)
            new = await _row(pg_migrated, table, row_id)
            assert {name for name in new if new[name] != old[name]} == set(NAME_COLUMNS[table])
        with acting_as_user(user):
            assert await uow.treatment_plans.get(plan.plan_id) == plan
            assert await uow.sessions.get(session.session_id) == session
    assert await command.seal_all(codec) == (0, left)


async def test_ws_15_f4_the_step_moves_a_row_of_an_older_key_as_a_whole(pg_migrated, command) -> None:
    """The key id speaks for the whole row: an operator retires a key once no row carries its id."""
    _, left = await command.seal_all(_codec("test-k2"))
    user = await _insert_user(pg_migrated)
    plan, session = await _stored(pg_migrated, user, _codec("test-k1"))
    await _put_in_clear(pg_migrated, plan, session)
    assert await command.seal_all(_codec("test-k2")) == (2, left)
    for table, row_id in (("treatment_plans", plan.plan_id), ("therapy_sessions", session.session_id)):
        text, row = await _text(pg_migrated, table, row_id), await _row(pg_migrated, table, row_id)
        assert row["encryption_key_id"] == "test-k2" and "enc:v1:test-k1:" not in text and "Zebra" not in text
    uow = create_unit_of_work("postgres", codec=_codec("test-k2"))
    with acting_as_user(user):
        assert await uow.treatment_plans.get(plan.plan_id) == plan
        assert await uow.sessions.get(session.session_id) == session


async def test_ws_15_f4_the_step_reports_a_row_it_cannot_seal_and_goes_on(pg_migrated, command) -> None:
    _, left = await command.seal_all(_codec())
    broken, fine = await _insert_user(pg_migrated), await _insert_user(pg_migrated)
    lost = PHICodec(active_key_id="lost", keys={"lost": b"\x09" * 32}, search_salt=b"cd" * 16, allow_plaintext=False)
    pairs = {broken: await _stored(pg_migrated, broken, lost), fine: await _stored(pg_migrated, fine, _codec())}
    try:
        for pair in pairs.values():
            await _put_in_clear(pg_migrated, *pair)
        before = await _row(pg_migrated, "therapy_sessions", pairs[broken][1].session_id)
        with capture_logs() as logs:
            assert await command.seal_all(_codec()) == (2, left + 2)
        assert await _row(pg_migrated, "therapy_sessions", pairs[broken][1].session_id) == before
        assert "Zebra" not in await _text(pg_migrated, "therapy_sessions", pairs[fine][1].session_id)
        failed = [entry for entry in logs if entry["event"] == "therapy_technique_names_not_sealed"]
        assert {(e["table"], e["row_id"], e["error_type"]) for e in failed} >= {
            ("treatment_plans", str(pairs[broken][0].plan_id), "PHIDecryptError"),
            ("therapy_sessions", str(pairs[broken][1].session_id), "PHIDecryptError")}
        assert "Zebra" not in str(logs)
    finally:
        await pg_migrated.superuser_fetch("DELETE FROM users WHERE id = $1", broken)


@pytest.mark.parametrize(("change", "rows"), [
    ("UPDATE therapy_sessions SET skills_practiced = '[\"Zebra Later\"]' WHERE id = $1", 1),
    ("DELETE FROM therapy_sessions WHERE id = $1", 0)], ids=["written", "erased"])
async def test_ws_15_f4_the_step_waits_for_a_change_that_is_under_way(pg_migrated, command, change, rows) -> None:
    """It seals what the row holds after the change, and never brings an erased row back."""
    codec = _codec()
    _, left = await command.seal_all(codec)
    user = await _insert_user(pg_migrated)
    plan, session = await _stored(pg_migrated, user, codec)
    await pg_migrated.superuser_fetch(IN_CLEAR["therapy_sessions"], session.session_id, json.dumps([PRACTISED]))
    other = await asyncpg.connect(pg_migrated.dsn_superuser)
    try:
        async with other.transaction():
            await other.execute(change, session.session_id)
            step = asyncio.create_task(command.seal_all(codec))
            async with asyncio.timeout(30):
                while not await other.fetchval("SELECT count(*) FROM pg_locks WHERE NOT granted"):
                    await asyncio.sleep(0.02)
        assert await step == (rows, left)
    finally:
        await other.close()
    with acting_as_user(user):
        found = await create_unit_of_work("postgres", codec=codec).sessions.get_by_plan(plan.plan_id)
    assert [each.skills_practiced for each in found] == [["Zebra Later"]] * rows


def _run_command(db) -> subprocess.CompletedProcess[str]:
    """The command as an operator runs it: a process of its own, as ``solace_app``."""
    parts = urlsplit(db.dsn_app)
    env = {name: os.environ[name] for name in ("PATH",) if name in os.environ}
    env |= {"PYTHONPATH": os.pathsep.join([str(REPO), str(REPO / "src")]), "ENVIRONMENT": "test",
            "POSTGRES_HOST": parts.hostname, "POSTGRES_PORT": str(parts.port), "POSTGRES_USER": unquote(parts.username),
            "POSTGRES_PASSWORD": unquote(parts.password), "POSTGRES_DATABASE": parts.path.lstrip("/"),
            "POSTGRES_SSL_MODE": "disable", "ENCRYPTION_MASTER_KEY": "02" * 32, "ENCRYPTION_KEY_ID": "test-k2",
            "ENCRYPTION_SEARCH_HASH_SALT": "cd" * 16}
    return subprocess.run([sys.executable, "-m", "services.therapy_service.src.seal_technique_names"], cwd=REPO, env=env,
                          capture_output=True, text=True, timeout=120)


async def test_ws_15_f4_the_command_seals_a_database_from_before_and_a_second_run_finds_nothing(pg_migrated) -> None:
    db, codec = await pg_migrated.create_database(f"names15f4_{uuid4().hex[:8]}"), _codec()
    user, plan, session = await _insert_user(db), uuid4(), uuid4()
    await db.superuser_fetch(
        "INSERT INTO treatment_plans (id, user_id, created_at, updated_at, encryption_key_id, primary_diagnosis, severity, "
        "stepped_care_level, primary_modality, current_phase, phase_sessions_completed, total_sessions_completed, "
        "session_frequency_per_week, response_status, is_active, skills_acquired, skills_in_progress) VALUES ($1, $2, "
        "now(), now(), 'test-k2', $3, 'unspecified', '1', 'cbt', 'foundation', 0, 0, 1, 'not_started', true, "
        "$4::text::jsonb, $5::text::jsonb)", plan, user,
        codec.encrypt("Synthetic", field="treatment_plans.primary_diagnosis", owner_id=user), json.dumps([ACQUIRED]),
        json.dumps([LEARNING]))
    await db.superuser_fetch(
        "INSERT INTO therapy_sessions (id, user_id, treatment_plan_id, created_at, updated_at, encryption_key_id, "
        "session_number, current_phase, started_at, current_risk, skills_practiced) VALUES ($1, $2, $3, now(), now(), "
        "'test-k2', 1, 'post_session', now(), 'none', $4::text::jsonb)", session, user, plan, json.dumps([PRACTISED]))
    first = await asyncio.to_thread(_run_command, db)
    assert (first.returncode, first.stdout) == (0, "sealed=2\nfailed=0\n"), first.stderr[-800:]
    assert "Zebra" not in first.stderr
    assert "Zebra" not in await _text(db, "treatment_plans", plan) + await _text(db, "therapy_sessions", session)
    row = await _row(db, "treatment_plans", plan)
    assert _open(codec, "treatment_plans", row, "skills_in_progress", user) == [LEARNING]
    again = await asyncio.to_thread(_run_command, db)
    assert (again.returncode, again.stdout) == (0, "sealed=0\nfailed=0\n"), again.stderr[-800:]


# ---- The events ----

@pytest_asyncio.fixture(loop_scope="session")
async def bus(pg_migrated, monkeypatch):
    """The bus of the service with its bridge to the real outbox; the broker is in memory."""
    monkeypatch.setenv("EVENTS_ENABLED", "true")
    pool = await ConnectionPoolManager.get_pool()
    await start_service_event_plane("therapy-service", pool=pool, strict=False, use_mock=True)
    event_bus = EventBus()
    await initialize_event_bridge(event_bus=event_bus, kafka_settings=KafkaSettings(), use_mock=True, postgres_pool=pool)
    yield event_bus
    await shutdown_event_bridge()
    await shutdown_service_event_plane()


async def test_ws_15_f4_no_event_of_a_session_puts_a_name_on_the_outbox(pg_migrated, bus) -> None:
    user, codec = await _insert_user(pg_migrated), _codec()
    store = RedisSessionRepository(client=fakeredis.aioredis.FakeRedis(decode_responses=True), codec=codec)
    orch = TherapyOrchestrator(
        technique_selector=TechniqueSelector(), session_manager=SessionManager(), event_bus=bus,
        unit_of_work=create_unit_of_work("postgres", codec=codec), session_store=store)
    await orch.initialize()
    with acting_as_user(user):
        sid = (await orch.start_session(user, uuid4(), {})).session_id
        orch._session_manager.update_state(sid, {"skills_practiced": PRACTISED})
        await store.save_session_cas_merge(orch._session_manager.get_session(sid))
        ended = await orch.end_session(sid, user)
        await bus.publish(InterventionCompletedEvent.create(uuid4(), sid, user, PRACTISED, 0.8))
    assert ended.summary.skills_practiced == [PRACTISED]  # the person still gets the name
    rows = await pg_migrated.superuser_fetch(
        "SELECT o.event_type, o::text AS row FROM event_outbox o WHERE event_payload->>'user_id' = $1", str(user))
    assert {row["event_type"] for row in rows} == {"therapy.session.started", "therapy.intervention.delivered"}
    assert "Zebra" not in str([row["row"] for row in rows])
    assert "Zebra" not in await _text(pg_migrated, "therapy_sessions", sid)
