"""MVP-204: the level of care, the counters and a severity that nobody stated survive the real plan table."""
from __future__ import annotations

import asyncio
from collections.abc import Iterator
from dataclasses import replace
from uuid import UUID, uuid4

import asyncpg
import fakeredis
import fakeredis.aioredis
import pytest
from structlog.testing import capture_logs

from services.therapy_service.src.domain.entities import TreatmentPlanEntity
from services.therapy_service.src.domain.service import TherapyOrchestrator
from services.therapy_service.src.domain.session_manager import SessionManager
from services.therapy_service.src.domain.technique_selector import TechniqueSelector
from services.therapy_service.src.domain.treatment_planner import TreatmentPlanner
from services.therapy_service.src.infrastructure.redis_session_repository import (
    RedisSessionRepository,
)
from services.therapy_service.src.infrastructure.repository import create_unit_of_work
from services.therapy_service.src.schemas import SeverityLevel, SteppedCareLevel
from solace_common.request_context import acting_as_user
from solace_security.phi_codec import PHICodec, get_phi_codec, reset_phi_codec

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]


@pytest.fixture
def phi_codec(monkeypatch) -> Iterator[PHICodec]:
    monkeypatch.setenv("ENCRYPTION_MASTER_KEY", "ab" * 32)
    monkeypatch.setenv("ENCRYPTION_KEY_ID", "test-k1")
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", "cd" * 16)
    reset_phi_codec()
    yield get_phi_codec()
    reset_phi_codec()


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


def _worker(uow, server, planner: bool) -> TherapyOrchestrator:
    """A worker with nothing cached: it shares only the database and the session store with the others."""
    return TherapyOrchestrator(
        technique_selector=TechniqueSelector(), session_manager=SessionManager(), unit_of_work=uow,
        treatment_planner=TreatmentPlanner() if planner else None,
        session_store=RedisSessionRepository(client=fakeredis.aioredis.FakeRedis(server=server, decode_responses=True)))


@pytest.mark.parametrize("planner", [True, False], ids=["planner", "no-planner"])
@pytest.mark.parametrize(("severity", "column"), [(None, "unspecified"), ("severe", "SEVERE")])
async def test_mvp_204_level_counters_and_severity_round_trip(pg_migrated, phi_codec, planner, severity, column) -> None:
    user, plan_id = await _insert_user(pg_migrated.dsn_superuser), uuid4()
    uow, server = create_unit_of_work("postgres", codec=phi_codec), fakeredis.FakeServer()
    with acting_as_user(str(user)):
        for done in (1, 2):
            start = await _worker(uow, server, planner).start_session(
                user, plan_id, {"severity": severity, "phq9_score": 21})
            assert start.treatment_plan_id == plan_id and "clinician" in start.initial_message
            plan = await _worker(uow, server, planner).get_treatment_plan(start.session_id)
            assert (plan.stepped_care_level, plan.referral_required, plan.sessions_completed) == (4, True, done - 1)
            assert plan.severity == (SeverityLevel.SEVERE if severity else None)
            assert (await _worker(uow, server, planner).end_session(start.session_id, user)).success
        stored = await uow.treatment_plans.get(plan_id)
    assert (stored.total_sessions_completed, stored.phase_sessions_completed) == (2, 2)
    assert (stored.stepped_care_level, stored.baseline_phq9) == (SteppedCareLevel.INTENSIVE_REFERRAL, 21)
    [row] = await pg_migrated.superuser_fetch(
        "SELECT severity, stepped_care_level, total_sessions_completed FROM treatment_plans WHERE user_id = $1", user)
    assert tuple(row.values()) == (column, "4", 2)


async def _ready(pg_migrated, phi_codec):
    """A user with a plan of level 2 that has no session yet."""
    user, plan_id = await _insert_user(pg_migrated.dsn_superuser), uuid4()
    uow, server = create_unit_of_work("postgres", codec=phi_codec), fakeredis.FakeServer()
    return user, plan_id, uow, server


async def test_mvp_204_two_workers_that_end_a_session_together_count_it_once(pg_migrated, phi_codec) -> None:
    user, plan_id, uow, server = await _ready(pg_migrated, phi_codec)
    here, there = _worker(uow, server, True), _worker(uow, server, True)
    both, first_done, remove = asyncio.Barrier(2), asyncio.Event(), there._session_store.remove_session

    async def _together(*args, remove=here._session_store.remove_session, **kwargs):
        await both.wait()
        return await remove(*args, **kwargs)

    async def _later(*args, **kwargs):
        await both.wait()  # both have the live session, and both get the answer that it is removed
        await first_done.wait()
        return await remove(*args, **kwargs)
    here._session_store.remove_session, there._session_store.remove_session = _together, _later

    async def _first(session_id: UUID):
        try:
            return await here.end_session(session_id, user)
        finally:
            first_done.set()
    with acting_as_user(str(user)):
        start = await here.start_session(user, plan_id, {})
        ends = await asyncio.gather(_first(start.session_id), there.end_session(start.session_id, user))
        assert all(end.success for end in ends)
        assert (await _worker(uow, server, True).end_session(start.session_id, user)).success  # a third one, later
        stored = await uow.treatment_plans.get(plan_id)
    assert (stored.total_sessions_completed, stored.phase_sessions_completed) == (1, 1)


async def test_mvp_204_no_change_of_a_plan_is_lost_when_several_come_together(pg_migrated, phi_codec) -> None:
    """Sessions of one plan end while a start states a score: nobody writes an older plan over a newer one."""
    user, plan_id, uow, server = await _ready(pg_migrated, phi_codec)
    workers = [_worker(uow, server, True) for _ in range(6)]
    with acting_as_user(str(user)):
        starts = [await worker.start_session(user, plan_id, {}) for worker in workers]
        *ends, start, _ = await asyncio.gather(
            *(worker.end_session(s.session_id, user) for worker, s in zip(workers, starts, strict=True)),
            _worker(uow, server, True).start_session(user, plan_id, {"phq9_score": 25}),
            _worker(uow, server, True).start_session(user, plan_id, {"phq9_score": 16}),
        )
        assert all(end.success for end in ends)
        stored = await uow.treatment_plans.get(plan_id)
    assert (stored.total_sessions_completed, stored.stepped_care_level) == (6, SteppedCareLevel.INTENSIVE_REFERRAL)
    assert "clinician" in start.initial_message


@pytest.mark.parametrize("broken", ["the-removal", "the-count"])
async def test_mvp_204_the_retry_of_an_end_counts_on_another_worker(pg_migrated, phi_codec, broken) -> None:
    user, plan_id, uow, server = await _ready(pg_migrated, phi_codec)
    here = _worker(uow, server, True)
    with acting_as_user(str(user)):
        start = await here.start_session(user, plan_id, {})
        if broken == "the-removal":
            remove = here._session_store.remove_session

            async def _reply_lost(*args, **kwargs):
                await remove(*args, **kwargs)
                raise ConnectionError
            here._session_store.remove_session = _reply_lost
            with pytest.raises(ConnectionError):
                await here.end_session(start.session_id, user)
        else:
            change = uow.treatment_plans.change

            async def _down(*args, **kwargs):
                raise ConnectionError
            uow.treatment_plans.change = _down
            assert (await here.end_session(start.session_id, user)).success
            uow.treatment_plans.change = change
        assert (await uow.treatment_plans.get(plan_id)).total_sessions_completed == 0
        for worker in (_worker(uow, server, True), here, _worker(uow, server, True)):
            assert (await worker.end_session(start.session_id, user)).success
        assert (await uow.treatment_plans.get(plan_id)).total_sessions_completed == 1


async def test_mvp_204_a_later_score_raises_the_stored_plan_and_a_lower_one_does_not(pg_migrated, phi_codec) -> None:
    user, plan_id, uow, server = await _ready(pg_migrated, phi_codec)
    with acting_as_user(str(user)):
        messages = [(await _worker(uow, server, True).start_session(user, plan_id, context)).initial_message
                    for context in ({"diagnosis": "Insomnia"}, {"phq9_score": 25}, {"severity": "SEVERE"},
                                    {"phq9_score": 3, "severity": "MILD"}, {})]
        stored = await uow.treatment_plans.get(plan_id)
    assert ["clinician" in message for message in messages] == [False, True, True, True, True]
    assert (stored.stepped_care_level, stored.severity) == (SteppedCareLevel.INTENSIVE_REFERRAL, SeverityLevel.SEVERE)
    assert (stored.baseline_phq9, stored.latest_phq9, stored.primary_diagnosis) == (None, 3, "Insomnia")


async def test_mvp_204_a_plan_of_another_user_is_not_changed(pg_migrated, phi_codec) -> None:
    user, plan_id, uow, server = await _ready(pg_migrated, phi_codec)
    with acting_as_user(str(user)):
        await _worker(uow, server, True).start_session(user, plan_id, {})
    called = []
    with acting_as_user(str(await _insert_user(pg_migrated.dsn_superuser))):
        assert await uow.treatment_plans.change(plan_id, called.append) is None and called == []


@pytest.mark.parametrize("planner", [True, False], ids=["planner", "no-planner"])
@pytest.mark.parametrize("late", [{}, {"phq9_score": 25}], ids=str)
async def test_mvp_204_two_first_starts_at_once_lose_nothing_that_one_stated(pg_migrated, phi_codec, planner, late) -> None:
    """Both find no plan, and the insert of ``late`` comes when the other one has long committed."""
    user, plan_id, uow, server = await _ready(pg_migrated, phi_codec)
    read, looked, done = uow.treatment_plans.get, asyncio.Event(), asyncio.Event()

    async def _late(asked):
        uow.treatment_plans.get = read
        plan = await read(asked)
        looked.set()
        await done.wait()
        return plan
    uow.treatment_plans.get = _late
    with acting_as_user(str(user)):
        last = asyncio.create_task(_worker(uow, server, planner).start_session(user, plan_id, late))
        await looked.wait()
        await _worker(uow, server, planner).start_session(user, plan_id, {} if late else {"phq9_score": 25})
        done.set()
        assert "clinician" in (await last).initial_message
        [stored] = await uow.treatment_plans.get_by_user(user)
    assert (stored.plan_id, stored.stepped_care_level) == (plan_id, SteppedCareLevel.INTENSIVE_REFERRAL)
    assert stored.latest_phq9 == 25


async def test_mvp_204_many_first_starts_at_once_make_one_plan_with_the_score(pg_migrated, phi_codec) -> None:
    user, plan_id, uow, server = await _ready(pg_migrated, phi_codec)
    read, all_looked = uow.treatment_plans.get, asyncio.Barrier(6)

    async def _together(asked):
        plan = await read(asked)
        await all_looked.wait()
        return plan
    uow.treatment_plans.get = _together
    with acting_as_user(str(user)):
        starts = await asyncio.gather(*(
            _worker(uow, server, True).start_session(user, plan_id, {"phq9_score": 25} if number == 0 else {})
            for number in range(6)))
        [stored] = await uow.treatment_plans.get_by_user(user)
    assert {start.treatment_plan_id for start in starts} == {plan_id} == {stored.plan_id}
    assert (stored.stepped_care_level, stored.latest_phq9) == (SteppedCareLevel.INTENSIVE_REFERRAL, 25)


async def test_mvp_204_a_new_plan_never_replaces_a_row(pg_migrated, phi_codec) -> None:
    """The row of the same user is the answer; the id of another user's row is refused, and nothing of it shows."""
    user, plan_id, uow, _ = await _ready(pg_migrated, phi_codec)
    first = TreatmentPlanEntity(plan_id=plan_id, user_id=user, stepped_care_level=SteppedCareLevel.INTENSIVE_REFERRAL,
                                latest_phq9=25, total_sessions_completed=3)
    second = replace(first, stepped_care_level=SteppedCareLevel.MEDIUM_INTENSITY, latest_phq9=None)
    with acting_as_user(str(user)):
        assert await uow.treatment_plans.add(first) is first
        for stored in (await uow.treatment_plans.add(second), await uow.treatment_plans.get(plan_id)):
            assert (stored.stepped_care_level, stored.latest_phq9, stored.total_sessions_completed) == (
                SteppedCareLevel.INTENSIVE_REFERRAL, 25, 3)
    other = await _insert_user(pg_migrated.dsn_superuser)
    with acting_as_user(str(other)):
        with pytest.raises(asyncpg.UniqueViolationError) as refused:
            await uow.treatment_plans.add(replace(first, user_id=other))
        assert str(user) not in str(refused.value)
        start = await _worker(uow, fakeredis.FakeServer(), True).start_session(other, plan_id, {})
        assert start.success and start.treatment_plan_id != plan_id
    with acting_as_user(str(user)):
        assert (await uow.treatment_plans.get(plan_id)).latest_phq9 == 25


@pytest.mark.parametrize("reply", ["comes", "lost"])
async def test_mvp_204_a_deleted_session_with_a_record_counts_on_no_worker(pg_migrated, phi_codec, reply) -> None:
    """An end fails and leaves a record, the user deletes the session on another worker, and asks for the end again."""
    user, plan_id, uow, server = await _ready(pg_migrated, phi_codec)
    here, there = _worker(uow, server, True), _worker(uow, server, True)

    async def _down(*args, **kwargs):
        raise ConnectionError
    remove = there._session_store.remove_session

    async def _reply_lost(*args, **kwargs):
        await remove(*args, **kwargs)
        raise ConnectionError
    with acting_as_user(str(user)):
        start = await here.start_session(user, plan_id, {})
        here._session_store.remove_session = _down
        with pytest.raises(ConnectionError):
            await here.end_session(start.session_id, user)
        assert await uow.sessions.get(start.session_id) is not None
        if reply == "comes":
            await there.delete_session(start.session_id)
        else:
            there._session_store.remove_session = _reply_lost
            with pytest.raises(ConnectionError):
                await there.delete_session(start.session_id)
        for worker in (_worker(uow, server, True), here, there):
            assert (await worker.end_session(start.session_id, user)).success
        assert (await uow.treatment_plans.get(plan_id)).total_sessions_completed == 0
        # The next session of the plan counts as ever.
        again = await there.start_session(user, plan_id, {})
        there._session_store.remove_session = remove
        assert (await there.end_session(again.session_id, user)).success
        assert (await uow.treatment_plans.get(plan_id)).total_sessions_completed == 1


async def test_mvp_204_a_delete_does_not_depend_on_the_count(pg_migrated, phi_codec) -> None:
    user, plan_id, uow, server = await _ready(pg_migrated, phi_codec)
    worker = _worker(uow, server, True)

    async def _down(*args, **kwargs):
        raise ConnectionError("db down PHI-MARK")
    with acting_as_user(str(user)):
        start = await worker.start_session(user, plan_id, {})
        uow.sessions.leave_uncounted = _down
        with capture_logs() as logs:
            await worker.delete_session(start.session_id)
        assert await worker.get_session_state(start.session_id) is None
    assert [e["error_type"] for e in logs if e["event"] == "therapy_deleted_session_not_marked"] == ["ConnectionError"]
    assert "PHI-MARK" not in str(logs)
