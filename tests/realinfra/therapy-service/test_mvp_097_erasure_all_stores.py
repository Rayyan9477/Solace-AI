"""MVP-097 / MVP-198 on the real Postgres and Redis: an erasure empties every therapy store of one user, counts what it
deleted, and a write that is under way brings nothing back. MVP-196: a record never loses a risk that it has."""
from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from datetime import timedelta
from uuid import UUID, uuid4

import asyncpg
import pytest
import pytest_asyncio
import redis.asyncio
from redis.asyncio.client import Pipeline

from services.therapy_service.src.domain.entities import (
    TherapySessionEntity,
    TreatmentPlanEntity,
)
from services.therapy_service.src.domain.homework import HomeworkManager
from services.therapy_service.src.domain.models import SessionState
from services.therapy_service.src.domain.service import TherapyOrchestrator
from services.therapy_service.src.domain.session_manager import (
    SessionErased,
    SessionManager,
)
from services.therapy_service.src.domain.technique_selector import TechniqueSelector
from services.therapy_service.src.domain.treatment_planner import TreatmentPlanner
from services.therapy_service.src.domain.value_objects import OutcomeMeasure
from services.therapy_service.src.infrastructure.gdpr import build_user_data_erasure
from services.therapy_service.src.infrastructure.redis_session_repository import (
    RedisSessionRepository,
    marker_key,
)
from services.therapy_service.src.infrastructure.repository import create_unit_of_work
from services.therapy_service.src.main import (
    TherapyServiceAppSettings,
    build_therapy_components,
)
from services.therapy_service.src.schemas import (
    OutcomeInstrument,
    RiskLevel,
    SessionPhase,
)
from services.therapy_service.tests.runtime_fakes import end_erasure_lock, fake_runtime
from solace_clinical import screen_text
from solace_common.request_context import acting_as_user
from solace_events.schemas import EventMetadata, UserDeletedKafkaEvent
from solace_events.service_plane import (
    erase_user_events,
    shutdown_service_event_plane,
    start_service_event_plane,
)
from solace_infrastructure.database.connection_manager import ConnectionPoolManager
from solace_infrastructure.gdpr.consumer import erasure_group_id, handle_user_deleted
from solace_security.phi_codec import PHICodec

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]
SERVICE = "therapy-service"
TABLES = ("therapy_sessions", "treatment_plans", "outcome_measures")
NORMAL = "Work was stressful this week"


@pytest.fixture(scope="module", autouse=True)
def _warm_lexicon() -> None:
    screen_text("warm up")


@pytest.fixture
def phi_codec() -> PHICodec:
    return PHICodec(active_key_id="test-k1", keys={"test-k1": bytes(range(32))}, search_salt=b"s" * 16,
                    allow_plaintext=False)


@pytest_asyncio.fixture(loop_scope="session")
async def client(redis_url) -> AsyncIterator[redis.asyncio.Redis]:
    connected = redis.asyncio.from_url(redis_url, decode_responses=True)
    yield connected
    await connected.aclose()


@pytest_asyncio.fixture(loop_scope="session")
async def plane(pg_migrated, monkeypatch):
    """The event plane on the real outbox, with a broker in memory."""
    async def audit(event_type, **kwargs) -> None: ...  # its row has its own suite (WS-09.11)

    monkeypatch.setenv("EVENTS_ENABLED", "true")
    monkeypatch.setattr("solace_security.audit_runtime.audit", audit)
    plane = await start_service_event_plane(SERVICE, pool=await ConnectionPoolManager.get_pool(), strict=False,
                                            use_mock=True)
    yield plane
    await shutdown_service_event_plane()


async def _insert_users(pg, number: int = 1) -> list[UUID]:
    users = [uuid4() for _ in range(number)]
    for uid in users:
        await pg.superuser_fetch(
            "INSERT INTO users (id, created_at, updated_at, encryption_key_id, email, password_hash, display_name) "
            "VALUES ($1, now(), now(), 'test-key', $2, 'x', 'Test User')", uid, f"{uid}@test.invalid")
    return users


def _measure() -> OutcomeMeasure:
    return OutcomeMeasure(measure_id=uuid4(), instrument=OutcomeInstrument.PHQ9, raw_score=3)


async def _counts(pg, user: UUID) -> list[int]:
    """The rows of the user in each table, as the superuser sees them."""
    return [(await pg.superuser_fetch(f"SELECT count(*) AS n FROM {table} WHERE user_id = $1", user))[0]["n"]  # noqa: S608
            for table in TABLES]


class _Answer:
    """The answer of the store about an erasure, held back until ``go``: the write that asked is then in the middle of
    its transaction, and has been told that there is no erasure."""

    def __init__(self, store) -> None:
        self._store, self.hold = store, False
        self.given, self.go = asyncio.Event(), asyncio.Event()

    async def __call__(self, user_id: UUID):
        until = await self._store.erased_until(user_id)
        if self.hold:
            self.hold = False
            self.given.set()
            await self.go.wait()
        return until


def _worker(client, codec, erased_until=None) -> TherapyOrchestrator:
    """One worker with its own store and repositories, that can erase."""
    store = RedisSessionRepository(client=client, codec=codec)
    uow = create_unit_of_work("postgres", codec=codec, erased_until=erased_until or store.erased_until)
    return TherapyOrchestrator(
        technique_selector=TechniqueSelector(), session_manager=SessionManager(), unit_of_work=uow,
        treatment_planner=TreatmentPlanner(), homework_manager=HomeworkManager(), session_store=store,
        user_data_erasure=build_user_data_erasure(
            treatment_plan_repo=uow.treatment_plans, session_repo=uow.sessions, outcome_repo=uow.outcomes,
            redis_session_repo=store))


async def _keys_of(client, *ids: UUID) -> list[str]:
    return [key for key in await client.keys("*") for each in ids if str(each) in key]


# ---- Every store ----

async def test_mvp_097_therapy_erasure_removes_every_store(pg_migrated, client, phi_codec) -> None:
    user_a, user_b = await _insert_users(pg_migrated, 2)
    store = RedisSessionRepository(client=client, codec=phi_codec)
    uow = create_unit_of_work("postgres", codec=phi_codec, erased_until=store.erased_until)
    live = {}
    for user in (user_a, user_b):
        plan = TreatmentPlanEntity(user_id=user, primary_diagnosis="Synthetic")
        with acting_as_user(str(user)):
            await uow.treatment_plans.save(plan)
            await uow.sessions.save(TherapySessionEntity(user_id=user, treatment_plan_id=plan.plan_id))
            await uow.outcomes.save(_measure(), user)
        live[user] = SessionState(user_id=user, treatment_plan_id=plan.plan_id)
        await store.save_session_cas_merge(live[user])
    erasure = build_user_data_erasure(treatment_plan_repo=uow.treatment_plans, session_repo=uow.sessions,
                                      outcome_repo=uow.outcomes, redis_session_repo=store)
    with acting_as_user(str(user_a)):
        report = await erasure.erase(str(user_a))
        again = await erasure.erase(str(user_a))
    assert report.complete is True and report.deleted == {
        "therapy_sessions": 1, "treatment_plans": 1, "outcome_measures": 1, "therapy_redis": 1}
    assert again.complete is True and set(again.deleted.values()) == {0}
    assert await _counts(pg_migrated, user_a) == [0, 0, 0] and await _counts(pg_migrated, user_b) == [1, 1, 1]
    assert await _keys_of(client, user_a, live[user_a].session_id) == []
    assert await client.exists(f"solace:therapy:session:{live[user_b].session_id}") == 1


async def test_mvp_097_user_deleted_erases_the_user_and_their_event_rows(pg_migrated, client, phi_codec, plane) -> None:
    gone, other = await _insert_users(pg_migrated, 2)
    # Under ENVIRONMENT=test the composition takes the repositories in memory.
    runtime = fake_runtime(redis=client, pg_pool=pg_migrated.app_pool, event_plane=plane, phi_codec=phi_codec)
    from services.therapy_service.src.infrastructure import (
        repository as repository_module,
    )
    create = repository_module.create_unit_of_work
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(repository_module, "create_unit_of_work", lambda **kwargs: create("postgres", **kwargs))
        orch = (await build_therapy_components(runtime, TherapyServiceAppSettings())).orchestrator

    from services.therapy_service.src.events import to_kafka_event

    async def _bridge(event) -> None:
        if (kafka_event := to_kafka_event(event)) is not None:
            await plane.publish(kafka_event)
    orch._event_bus.subscribe_all(_bridge)
    for user in (gone, other):
        with acting_as_user(str(user)):
            ended = (await orch.start_session(user, uuid4(), {})).session_id
            assert (await orch.end_session(ended, user)).success is True
            await orch.start_session(user, uuid4(), {})

    async def _outbox(user: UUID, event_type: str) -> list[dict]:
        rows = await pg_migrated.superuser_fetch(
            "SELECT event_payload FROM event_outbox WHERE event_type = $1 AND event_payload->>'user_id' = $2 "
            "ORDER BY created_at", event_type, str(user))
        return [p if isinstance(p, dict) else json.loads(p) for p in (r["event_payload"] for r in rows)]

    before = await _counts(pg_migrated, other)
    assert before == await _counts(pg_migrated, gone) == [1, 2, 0]
    assert len(await _outbox(gone, "therapy.session.started")) == 2
    for _ in range(2):  # WS-14.F3 publishes it again
        event = UserDeletedKafkaEvent(user_id=gone, metadata=EventMetadata(source_service="user-service"))
        await plane._groups[erasure_group_id(SERVICE)].consumer._process_message(
            "solace.users", 0, 0, json.dumps(event.to_dict()).encode())
    assert await _counts(pg_migrated, gone) == [0, 0, 0] and await _counts(pg_migrated, other) == before
    assert await _outbox(gone, "therapy.session.started") == []
    assert len(await _outbox(other, "therapy.session.started")) == 2
    first, second = await _outbox(gone, "user.erasure.completed")
    assert first["stores"] == {"therapy_redis": 1, "therapy_sessions": 1, "treatment_plans": 2, "outcome_measures": 0,
                               "event_tables": 2}
    assert set(second["stores"].values()) == {0} and await _keys_of(client, gone) == []
    assert {s.user_id for s in orch._session_manager._active_sessions.values()} == {other}


async def test_mvp_198_an_event_whose_insert_ends_after_the_erasure_is_deleted_again(
        pg_migrated, client, phi_codec, plane) -> None:
    from services.therapy_service.src.events import EventBus, to_kafka_event

    [user], reported = await _insert_users(pg_migrated), []
    here, there = _worker(client, phi_codec), _worker(client, phi_codec)
    here._event_bus, here._erase_events = EventBus(), erase_user_events

    async def _bridge(event) -> None:
        if not reported:  # everything is erased, and the report is out, when this insert begins
            reported.append(await handle_user_deleted(
                UserDeletedKafkaEvent(user_id=user, metadata=EventMetadata(source_service="user-service")),
                plane=plane, service_name=SERVICE, erasure=there._user_data_erasure, purge_caches=there.purge_user_caches))
        await plane.publish(to_kafka_event(event))
    here._event_bus.subscribe_all(_bridge)
    with acting_as_user(str(user)):
        start = await here.start_session(user, uuid4(), {})
    assert (start.success, start.error_code) == (False, "TREATMENT_PLAN_NOT_FOUND") and reported[0] is not None
    rows = await pg_migrated.superuser_fetch(
        "SELECT event_type FROM event_outbox WHERE event_payload->>'user_id' = $1", str(user))
    assert [row["event_type"] for row in rows] == ["user.erasure.completed"]
    assert await _counts(pg_migrated, user) == [0, 0, 0] and await _keys_of(client, user) == []


# ---- A write that is under way ----

@pytest.mark.parametrize("call", ["end", "start", "outcome"])
async def test_mvp_198_a_row_that_is_not_committed_yet_is_erased_too(pg_migrated, client, phi_codec, call) -> None:
    """The write has asked for the marker, but its row is not committed: a delete cannot see it, so the erasure waits."""
    [user], answer = await _insert_users(pg_migrated), _Answer(RedisSessionRepository(client=client))
    here, there = _worker(client, phi_codec, answer), _worker(client, phi_codec)
    with acting_as_user(str(user)):
        sid = (await here.start_session(user, uuid4(), {})).session_id
        answer.hold = True
        request = asyncio.create_task({
            "end": lambda: here.end_session(sid, user), "start": lambda: here.start_session(user, uuid4(), {}),
            "outcome": lambda: here._unit_of_work.outcomes.save(_measure(), user)}[call]())
        await asyncio.wait_for(answer.given.wait(), 10)
    erasure = asyncio.create_task(there.erase_user_data(user))
    await asyncio.sleep(0.5)
    waits = not erasure.done()
    answer.go.set()
    await asyncio.wait_for(asyncio.gather(request, erasure, return_exceptions=True), 20)
    assert erasure.exception() is None and waits
    assert await _counts(pg_migrated, user) == [0, 0, 0] and await _keys_of(client, user, sid) == []
    if call != "outcome":
        assert (request.result().success, bool(request.result().error_code)) == (False, True)
    with acting_as_user(str(user)):
        assert (await here.process_message(sid, user, NORMAL, [])).error_code == "SESSION_NOT_FOUND"
        assert here._session_manager.get_user_sessions(user) == [] == here._treatment_planner.get_plans_for_user(user)


@pytest.mark.parametrize("call", ["end", "start"])
async def test_mvp_198_a_request_that_waits_for_its_transaction_writes_nothing_after_the_erasure(
        pg_migrated, client, phi_codec, call) -> None:
    [user] = await _insert_users(pg_migrated)
    here, there = _worker(client, phi_codec), _worker(client, phi_codec)
    with acting_as_user(str(user)):
        sid = (await here.start_session(user, uuid4(), {})).session_id
        repo, name = ((here._unit_of_work.sessions, "save") if call == "end"
                      else (here._unit_of_work.treatment_plans, "add"))
        save, meanwhile = getattr(repo, name), [there.erase_user_data]

        async def _save(row):
            while meanwhile:
                await meanwhile.pop()(user)
            return await save(row)
        setattr(repo, name, _save)
        result = await (here.end_session(sid, user) if call == "end" else here.start_session(user, uuid4(), {}))
        assert (result.success, result.error_code) == (
            False, "SESSION_NOT_FOUND" if call == "end" else "TREATMENT_PLAN_NOT_FOUND")
        assert meanwhile == [] and here._session_manager.get_user_sessions(user) == []
    assert await _counts(pg_migrated, user) == [0, 0, 0] and await _keys_of(client, user, sid) == []


async def test_mvp_198_after_the_lock_only_a_session_from_before_the_erasure_is_refused(
        pg_migrated, client, phi_codec) -> None:
    [user] = await _insert_users(pg_migrated)
    worker = _worker(client, phi_codec)
    uow = worker._unit_of_work
    old = TherapySessionEntity(user_id=user)
    with acting_as_user(str(user)):
        assert (await worker.erase_user_data(user)).complete
        for refused in (lambda: uow.sessions.save(TherapySessionEntity(user_id=user)),
                        lambda: uow.treatment_plans.save(TreatmentPlanEntity(user_id=user)),
                        lambda: uow.outcomes.save(_measure(), user)):
            with pytest.raises(SessionErased):
                await refused()
        await end_erasure_lock(user, worker)
        with pytest.raises(SessionErased):
            await uow.sessions.save(old)
        start = await worker.start_session(user, uuid4(), {})
        assert (await worker.end_session(start.session_id, user)).success is True
    assert await _counts(pg_migrated, user) == [1, 1, 0]


async def test_mvp_198_a_plan_is_saved_and_a_record_is_not_while_redis_is_down(pg_migrated, client, phi_codec) -> None:
    async def _down(user_id):
        raise ConnectionError("down")

    [user] = await _insert_users(pg_migrated)
    worker = _worker(client, phi_codec, _down)
    with acting_as_user(str(user)):
        start = await worker.start_session(user, uuid4(), {})
        assert start.success is True
        with pytest.raises(ConnectionError):
            await worker.end_session(start.session_id, user)
    assert await _counts(pg_migrated, user) == [0, 1, 0]


async def test_mvp_198_a_real_redis_refuses_the_write_that_meets_the_marker(client, monkeypatch) -> None:
    store, session = RedisSessionRepository(client=client), SessionState(user_id=uuid4())
    execute, erased = Pipeline.execute, []

    async def _execute(pipe, *args, **kwargs):
        if not erased:
            erased.append(None)
            erased.append(await store.delete_user_data(session.user_id))  # on another connection of the pool
        return await execute(pipe, *args, **kwargs)

    monkeypatch.setattr(Pipeline, "execute", _execute)
    with pytest.raises(SessionErased):
        await store.save_session_cas_merge(session)
    assert erased == [None, 0] and await _keys_of(client, session.user_id, session.session_id) == []
    assert 7200 < await client.ttl(marker_key("erasure", session.user_id)) <= 30 * 86400


# ---- MVP-196: the record of a session never loses a risk ----

async def test_mvp_196_a_late_write_never_lowers_the_risk_of_the_record(pg_migrated, client, phi_codec) -> None:
    [user] = await _insert_users(pg_migrated)
    uow = create_unit_of_work("postgres", codec=phi_codec)
    plan, sid = TreatmentPlanEntity(user_id=user), uuid4()

    def _row(risk: RiskLevel, *flags: str, summary: str) -> TherapySessionEntity:
        return TherapySessionEntity(
            session_id=sid, user_id=user, treatment_plan_id=plan.plan_id, current_phase=SessionPhase.POST_SESSION,
            current_risk=risk, safety_flags=list(flags), summary=summary)

    with acting_as_user(str(user)):
        await uow.treatment_plans.save(plan)
        await uow.sessions.save(_row(RiskLevel.CRITICAL, "self_harm", summary="first"))
        late = await uow.sessions.save(_row(RiskLevel.LOW, "violence", summary="late"))
        stored = await uow.sessions.get(sid)
        assert (stored.current_risk, stored.safety_flags, stored.summary) == (
            RiskLevel.CRITICAL, ["self_harm", "violence"], "late")
        assert (late.current_risk, late.safety_flags) == (stored.current_risk, stored.safety_flags)
        sid = uuid4()  # both find no row: the second one must still see the first
        await asyncio.gather(*(uow.sessions.save(_row(risk, flag, summary="x")) for risk, flag in (
            (RiskLevel.CRITICAL, "self_harm"), (RiskLevel.NONE, "violence"), (RiskLevel.HIGH, "hopelessness"))))
        both = await uow.sessions.get(sid)
    assert both.current_risk == RiskLevel.CRITICAL and set(both.safety_flags) == {"self_harm", "violence", "hopelessness"}


@pytest.mark.parametrize("how", ["end", "message"])
async def test_mvp_196_a_session_whose_key_has_expired_still_gets_its_record(pg_migrated, client, phi_codec, how) -> None:
    [user] = await _insert_users(pg_migrated)
    worker = _worker(client, phi_codec)
    with acting_as_user(str(user)):
        sid = (await worker.start_session(user, uuid4(), {})).session_id
        copy = worker._session_manager.get_session(sid)
        copy.current_risk, copy.safety_flags = RiskLevel.CRITICAL, ["suicidal_ideation"]
        copy.started_at -= timedelta(hours=25)
        copy.updated_at -= timedelta(hours=25)
        await client.delete(f"solace:therapy:session:{sid}")
        if how == "end":
            assert (await worker.end_session(sid, user)).success is True
        else:
            result = await worker.process_message(sid, user, NORMAL, [])
            assert (result.error_code, result.degraded) == ("SESSION_NOT_FOUND", [])
        record = await worker._unit_of_work.sessions.get(sid)
    assert (record.current_risk, record.safety_flags) == (RiskLevel.CRITICAL, ["suicidal_ideation"])
    assert await _counts(pg_migrated, user) == [1, 1, 0] and await client.exists(f"solace:therapy:session:{sid}") == 0


# ---- The risk of a record that nobody can decrypt (WS-15.16, JOINFIX2-3) ----

async def _record_of(pg, client, codec) -> tuple[UUID, UUID, RedisSessionRepository, _Answer, object]:
    [user] = await _insert_users(pg)
    store = RedisSessionRepository(client=client, codec=codec)
    answer = _Answer(store)
    uow = create_unit_of_work("postgres", codec=codec, erased_until=answer)
    plan = TreatmentPlanEntity(user_id=user, primary_diagnosis="Synthetic")
    record = TherapySessionEntity(user_id=user, treatment_plan_id=plan.plan_id)
    with acting_as_user(str(user)):
        await uow.treatment_plans.save(plan)
        await uow.sessions.save(record)
    return user, record.session_id, store, answer, uow


async def test_mvp_320_an_erasure_waits_for_a_risk_that_is_being_raised_and_then_no_row_is_left(
        pg_migrated, client, phi_codec) -> None:
    user, sid, _store, answer, uow = await _record_of(pg_migrated, client, phi_codec)
    answer.hold = True
    with acting_as_user(str(user)):
        raising = asyncio.create_task(uow.sessions.raise_risk(sid, RiskLevel.HIGH))
        await asyncio.wait_for(answer.given.wait(), 10)
        erasing = asyncio.create_task(uow.sessions.delete_user_data(user))
        await asyncio.sleep(0.5)
        assert not erasing.done()
        answer.go.set()
        await asyncio.wait_for(asyncio.gather(raising, erasing), 10)
    assert (await _counts(pg_migrated, user))[TABLES.index("therapy_sessions")] == 0


async def test_mvp_320_the_risk_of_a_user_with_a_marker_is_not_raised(pg_migrated, client, phi_codec) -> None:
    user, sid, store, _answer, uow = await _record_of(pg_migrated, client, phi_codec)
    await store.delete_user_data(user)  # sets the marker; the rows are deleted after it
    with acting_as_user(str(user)), pytest.raises(SessionErased):
        await uow.sessions.raise_risk(sid, RiskLevel.HIGH)
    [row] = await pg_migrated.superuser_fetch("SELECT current_risk FROM therapy_sessions WHERE id = $1", sid)
    assert row["current_risk"] == "NONE"


async def test_mvp_320_a_raised_risk_never_lands_on_a_higher_one_of_the_same_moment(pg_migrated, client, phi_codec) -> None:
    user, sid, _store, _answer, uow = await _record_of(pg_migrated, client, phi_codec)
    writer = await asyncpg.connect(pg_migrated.dsn_superuser)
    try:
        async with writer.transaction():
            await writer.execute("SELECT pg_advisory_xact_lock(hashtext('therapy_session:' || $1::text))", str(sid))
            with acting_as_user(str(user)):
                raising = asyncio.create_task(uow.sessions.raise_risk(sid, RiskLevel.HIGH))
            await asyncio.sleep(0.5)
            assert not raising.done()
            await writer.execute("UPDATE therapy_sessions SET current_risk = 'CRITICAL' WHERE id = $1", sid)
        await asyncio.wait_for(raising, 10)
    finally:
        await writer.close()
    [row] = await pg_migrated.superuser_fetch("SELECT current_risk FROM therapy_sessions WHERE id = $1", sid)
    assert row["current_risk"] == "CRITICAL"

