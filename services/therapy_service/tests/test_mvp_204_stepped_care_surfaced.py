"""MVP-204: stepped-care routing is surfaced, PHQ-9 of 0 counts, and completed sessions advance the plan.

Also the half of MVP-202 that WS-15.12 left: a severity that nobody stated is not reported as a finding (D-05, D-30).
Synthetic data only."""
from __future__ import annotations

import asyncio
from dataclasses import replace
from uuid import uuid4

import fakeredis
import pytest
from structlog.testing import capture_logs

from services.therapy_service.src.domain.entities import TreatmentPlanEntity
from services.therapy_service.src.domain.service import TherapyOrchestrator
from services.therapy_service.src.domain.session_manager import SessionErased, SessionManager
from services.therapy_service.src.domain.technique_selector import TechniqueSelector
from services.therapy_service.src.domain.treatment_planner import TreatmentPlanner
from services.therapy_service.src.infrastructure.redis_session_repository import erasure_lock_end
from services.therapy_service.src.infrastructure.repository import create_unit_of_work
from services.therapy_service.src.schemas import (
    SessionPhase,
    SeverityLevel,
    SteppedCareLevel,
    TherapyModality,
)
from services.therapy_service.tests.test_mvp_190_durable_plans_and_risk import _failing, _orch
from services.therapy_service.tests.test_mvp_197_api_status_contract import (
    UID,
    _client,
    _post,
    _start,
)
from services.therapy_service.tests.test_ws_15_f3_session_ends_and_begins import _World
from solace_clinical import screen_text

INTENSIVE = SteppedCareLevel.INTENSIVE_REFERRAL
each_planner = pytest.mark.parametrize("planner", [True, False], ids=["planner", "no-planner"])


@pytest.fixture(scope="module", autouse=True)
def _warm_lexicon() -> None:
    """The service loads the lexicon at startup, so no turn below spends its time on it."""
    screen_text("warm up")


@pytest.fixture
def world() -> _World:
    return _World()


def _worker(uow, planner: bool = True, server=None) -> TherapyOrchestrator:
    return _orch(uow, server or fakeredis.FakeServer(), treatment_planner=TreatmentPlanner() if planner else None)


async def _started(context: dict, planner: bool = True):
    """The start, its plan as the caller gets it, and the stored one."""
    uow = create_unit_of_work("memory")
    orch = _worker(uow, planner)
    start = await orch.start_session(uuid4(), uuid4(), context)
    return start, await orch.get_treatment_plan(start.session_id), await uow.treatment_plans.get(start.treatment_plan_id)


# ---- The level of care ----

@pytest.mark.parametrize(("severity", "phq9_score", "level"), [
    (None, None, 2), (None, 0, 0), (None, 3, 0), (None, 9, 1), (None, 19, 3), (None, 20, 4), (None, 27, 4),
    ("MINIMAL", None, 0), ("MODERATE", None, 2), ("SEVERE", None, 4),
    # The higher of the two counts, whichever it is (D-05).
    ("SEVERE", 3, 4), ("SEVERE", 0, 4), ("MODERATE", 0, 2), ("MINIMAL", 22, 4), ("MILD", 16, 3),
    ("SEVERE", 7, 4), ("SEVERE", 12, 4), ("SEVERE", 19, 4), ("MODERATE", 7, 2), ("MODERATELY_SEVERE", 12, 3),
])
@each_planner
async def test_mvp_204_the_higher_of_score_and_severity_gives_the_level(planner, severity, phq9_score, level) -> None:
    start, plan, stored = await _started({"severity": severity, "phq9_score": phq9_score}, planner)
    assert (plan.stepped_care_level, plan.referral_required) == (level, level == 4)
    assert stored.stepped_care_level == SteppedCareLevel(level)
    assert ("clinician" in start.initial_message.lower()) is (level == 4)


def test_mvp_204_phq9_zero_is_wellness() -> None:
    plan = TreatmentPlanner().create_plan(uuid4(), "unspecified", None, TherapyModality.CBT, phq9_score=0)
    assert plan.stepped_care_level == SteppedCareLevel.WELLNESS and plan.session_frequency_per_week == 0


@pytest.mark.asyncio
async def test_mvp_204_intensive_referral_is_surfaced() -> None:
    orch = TherapyOrchestrator(technique_selector=TechniqueSelector(), session_manager=SessionManager(),
                               treatment_planner=TreatmentPlanner())
    await orch.initialize()
    start = await orch.start_session(uuid4(), uuid4(), {"phq9_score": 22})
    plan = await orch.get_treatment_plan(start.session_id)
    assert plan.stepped_care_level == SteppedCareLevel.INTENSIVE_REFERRAL.value and plan.referral_required is True
    assert "clinician" in start.initial_message.lower()
    assert "22" not in start.initial_message and "severe" not in start.initial_message.lower()


@each_planner
async def test_mvp_204_the_referral_survives_a_restart(planner) -> None:
    uow, server, uid, plan_id = create_unit_of_work("memory"), fakeredis.FakeServer(), uuid4(), uuid4()
    await _worker(uow, planner, server).start_session(uid, plan_id, {"phq9_score": 22})
    restarted = _worker(uow, planner, server)
    again = await restarted.start_session(uid, plan_id, {})
    plan = await restarted.get_treatment_plan(again.session_id)
    assert (plan.stepped_care_level, plan.referral_required) == (INTENSIVE.value, True)
    assert "clinician" in again.initial_message
    later = await restarted.start_session(uid, plan_id, {})
    assert later.initial_message.startswith("Welcome back") and "clinician" in later.initial_message


async def test_mvp_204_a_plan_row_that_is_written_again_keeps_the_level() -> None:
    uow, uid = create_unit_of_work("memory"), uuid4()
    orch = _worker(uow)
    start = await orch.start_session(uid, uuid4(), {"severity": "SEVERE"})
    await uow.treatment_plans.delete(start.treatment_plan_id)
    assert (await orch.end_session(start.session_id, uid)).success
    [plan] = await uow.treatment_plans.get_by_user(uid)
    assert (plan.stepped_care_level, plan.severity, plan.total_sessions_completed) == (
        INTENSIVE, SeverityLevel.SEVERE, 1)


# ---- A value that is stated once the plan exists (the orchestrator makes the plan of a user from an empty context) ----

@pytest.mark.parametrize("context", [{"phq9_score": 25}, {"severity": "SEVERE"}, {"severity": "SEVERE", "phq9_score": 7}],
                         ids=str)
@pytest.mark.parametrize("restart", [False, True], ids=["same-worker", "restarted"])
@each_planner
async def test_mvp_204_a_later_start_raises_the_level_of_the_plan(planner, restart, context) -> None:
    uow, server, uid, plan_id = create_unit_of_work("memory"), fakeredis.FakeServer(), uuid4(), uuid4()
    worker = _worker(uow, planner, server)
    first = await worker.start_session(uid, plan_id, {"diagnosis": "Insomnia", "initial_goals": ["sleep"]})
    assert "clinician" not in first.initial_message
    before = replace(await uow.treatment_plans.get(plan_id))
    if restart:
        worker = _worker(uow, planner, server)
    with capture_logs() as logs:
        start = await worker.start_session(uid, plan_id, context)
    assert start.treatment_plan_id == plan_id and "clinician" in start.initial_message
    plan, stored = await worker.get_treatment_plan(start.session_id), await uow.treatment_plans.get(plan_id)
    severity = SeverityLevel.SEVERE if "severity" in context else None
    assert (plan.stepped_care_level, plan.referral_required, plan.severity) == (4, True, severity)
    assert (stored.stepped_care_level, stored.severity) == (INTENSIVE, severity)
    assert (stored.baseline_phq9, stored.latest_phq9) == (None, context.get("phq9_score"))
    assert stored.version > before.version and stored.goals == before.goals and stored.primary_diagnosis == "Insomnia"
    assert stored.session_frequency_per_week == 5
    [raised] = [e for e in logs if e["event"] == "therapy_care_level_raised"]
    assert (raised["old"], raised["new"]) == (2, 4)
    # And it stays, also for a worker that has never seen the score.
    again = await _worker(uow, planner, server).start_session(uid, plan_id, {})
    assert "clinician" in again.initial_message


@pytest.mark.parametrize(("first", "then", "level", "severity", "latest"), [
    ({"phq9_score": 22}, {"phq9_score": 3}, 4, None, 3),
    ({"severity": "SEVERE"}, {"severity": "MINIMAL", "phq9_score": 0}, 4, "SEVERE", 0),
    ({}, {"phq9_score": 3}, 2, None, 3),
    ({}, {"severity": "MILD"}, 2, "MILD", None),
    ({"severity": "MILD"}, {"phq9_score": 16}, 3, "MILD", 16),
    ({"phq9_score": 12}, {"severity": "MODERATELY_SEVERE"}, 3, "MODERATELY_SEVERE", 12),
])
@each_planner
async def test_mvp_204_a_later_value_never_lowers_the_level_and_never_vanishes(
        planner, first, then, level, severity, latest) -> None:
    uow, uid, plan_id = create_unit_of_work("memory"), uuid4(), uuid4()
    worker = _worker(uow, planner)
    await worker.start_session(uid, plan_id, first)
    start = await worker.start_session(uid, plan_id, then)
    plan, stored = await worker.get_treatment_plan(start.session_id), await uow.treatment_plans.get(plan_id)
    severity = SeverityLevel[severity] if severity else None
    assert (plan.stepped_care_level, plan.severity) == (level, severity)
    assert (stored.stepped_care_level.value, stored.severity, stored.latest_phq9) == (level, severity, latest)
    assert stored.baseline_phq9 == first.get("phq9_score")
    assert ("clinician" in start.initial_message) is (level == 4)


async def test_mvp_204_a_value_that_the_plan_has_already_is_not_written_again() -> None:
    uow, uid, plan_id = create_unit_of_work("memory"), uuid4(), uuid4()
    worker = _worker(uow)
    await worker.start_session(uid, plan_id, {"phq9_score": 21, "severity": "SEVERE"})
    version = (await uow.treatment_plans.get(plan_id)).version
    _failing(uow.treatment_plans, "save", AssertionError("written"))
    for context in ({"phq9_score": 21, "severity": "SEVERE"}, {"severity": "MILD"}, {}):
        assert "clinician" in (await worker.start_session(uid, plan_id, context)).initial_message
    assert (await uow.treatment_plans.get(plan_id)).version == version


async def test_mvp_204_a_level_that_cannot_be_stored_fails_the_start_as_a_new_plan_does() -> None:
    uow, uid, plan_id = create_unit_of_work("memory"), uuid4(), uuid4()
    worker = _worker(uow)
    await worker.start_session(uid, plan_id, {})
    sessions = len(worker._session_manager.get_user_sessions(uid))
    _failing(uow.treatment_plans, "save", ConnectionError("db down"))
    with pytest.raises(ConnectionError):
        await worker.start_session(uid, plan_id, {"phq9_score": 25})
    assert len(worker._session_manager.get_user_sessions(uid)) == sessions


async def test_mvp_204_the_level_goes_up_on_a_plan_without_a_row() -> None:
    """Without a repository, and when the row is lost: the copy of the worker is the plan."""
    alone = TherapyOrchestrator(technique_selector=TechniqueSelector(), session_manager=SessionManager(),
                                treatment_planner=TreatmentPlanner())
    uow = create_unit_of_work("memory")
    for worker in (alone, _worker(uow)):
        uid, plan_id = uuid4(), uuid4()
        await worker.start_session(uid, plan_id, {})
        await uow.treatment_plans.delete(plan_id)
        start = await worker.start_session(uid, plan_id, {"phq9_score": 25})
        assert "clinician" in start.initial_message
        assert (await worker.get_treatment_plan(start.session_id)).referral_required is True
        assert "clinician" in (await worker.start_session(uid, plan_id, {})).initial_message


async def test_mvp_204_the_level_goes_up_on_the_users_own_plan_when_the_id_is_taken() -> None:
    uow, taken, uid = create_unit_of_work("memory"), uuid4(), uuid4()
    worker = _worker(uow)
    await worker.start_session(uuid4(), taken, {})
    own = (await worker.start_session(uid, taken, {})).treatment_plan_id
    start = await worker.start_session(uid, taken, {"phq9_score": 25})
    assert start.treatment_plan_id == own != taken and "clinician" in start.initial_message
    assert (await uow.treatment_plans.get(own)).stepped_care_level == INTENSIVE
    assert (await uow.treatment_plans.get(taken)).stepped_care_level == SteppedCareLevel.MEDIUM_INTENSITY


def _overtaken(plans) -> asyncio.Event:
    """The next read of a plan finds what is there now, and is answered only once the returned event is set."""
    read, done = plans.get, asyncio.Event()

    async def _late(asked):
        plans.get = read
        plan = await read(asked)
        await done.wait()
        return plan
    plans.get = _late
    return done


@pytest.mark.parametrize("late", [{}, {"phq9_score": 25}, {"severity": "SEVERE"}], ids=str)
@pytest.mark.parametrize("workers", [1, 2])
@each_planner
async def test_mvp_204_two_first_starts_at_once_lose_nothing_that_one_of_them_stated(planner, workers, late) -> None:
    """Both find no plan. The one that stores its plan last gets the plan of the first, whatever it stated."""
    uow, uid, plan_id = create_unit_of_work("memory"), uuid4(), uuid4()
    here = _worker(uow, planner)
    there = here if workers == 1 else _worker(uow, planner)
    done = _overtaken(uow.treatment_plans)
    last = asyncio.create_task(here.start_session(uid, plan_id, late))
    await asyncio.sleep(0)
    await there.start_session(uid, plan_id, {} if late else {"phq9_score": 25, "severity": "SEVERE"})
    done.set()
    start = await last
    [stored] = await uow.treatment_plans.get_by_user(uid)
    assert (stored.plan_id, stored.stepped_care_level) == (plan_id, INTENSIVE)
    assert (stored.latest_phq9, stored.severity) == (
        late.get("phq9_score") if late else 25, None if "phq9_score" in late else SeverityLevel.SEVERE)
    assert "clinician" in start.initial_message
    assert (await here.get_treatment_plan(start.session_id)).referral_required is True


async def test_mvp_204_two_first_starts_at_once_of_two_users_keep_both_plans() -> None:
    uow, first, second, plan_id = create_unit_of_work("memory"), uuid4(), uuid4(), uuid4()
    done = _overtaken(uow.treatment_plans)
    last = asyncio.create_task(_worker(uow).start_session(second, plan_id, {}))
    await asyncio.sleep(0)
    await _worker(uow).start_session(first, plan_id, {"phq9_score": 25})
    done.set()
    assert (await last).treatment_plan_id != plan_id
    kept = await uow.treatment_plans.get(plan_id)
    assert (kept.user_id, kept.stepped_care_level) == (first, INTENSIVE)
    assert len(await uow.treatment_plans.get_by_user(second)) == 1


async def test_mvp_204_an_end_that_stores_a_lost_plan_again_does_not_replace_a_newer_one() -> None:
    uow, server, uid, plan_id = create_unit_of_work("memory"), fakeredis.FakeServer(), uuid4(), uuid4()
    here, there = _worker(uow, server=server), _worker(uow, server=server)
    session_id = (await here.start_session(uid, plan_id, {})).session_id
    await uow.treatment_plans.delete(plan_id)
    done = _overtaken(uow.treatment_plans)
    end = asyncio.create_task(here.end_session(session_id, uid))
    while uow.treatment_plans.get.__name__ == "_late":  # the end has not looked for the row yet
        await asyncio.sleep(0)
    await there.start_session(uid, plan_id, {"phq9_score": 25})
    done.set()
    assert (await end).success
    stored = await uow.treatment_plans.get(plan_id)
    assert (stored.stepped_care_level, stored.latest_phq9, stored.total_sessions_completed) == (INTENSIVE, 25, 1)


async def test_mvp_204_a_start_sees_the_level_that_another_worker_has_raised() -> None:
    uow, server, uid, plan_id = create_unit_of_work("memory"), fakeredis.FakeServer(), uuid4(), uuid4()
    here, there = _worker(uow, server=server), _worker(uow, server=server)
    for worker in (here, there):
        await worker.start_session(uid, plan_id, {})
    await there.start_session(uid, plan_id, {"phq9_score": 25})
    assert "clinician" in (await here.start_session(uid, plan_id, {})).initial_message
    # In an outage of the database a start still goes on with the copy of the worker.
    _failing(uow.treatment_plans, "get", ConnectionError("db down"))
    assert "clinician" in (await here.start_session(uid, plan_id, {})).initial_message


@pytest.mark.parametrize("known", ["here", "in-the-store"])
async def test_mvp_204_a_raised_level_never_brings_back_an_erased_plan(monkeypatch, known) -> None:
    uow, uid, plan_id = create_unit_of_work("memory"), uuid4(), uuid4()
    worker, plans, saved = _worker(uow), uow.treatment_plans, []
    await worker.start_session(uid, plan_id, {})
    get, calls = plans.get, iter(range(9))

    async def _erased_meanwhile(asked):
        plan = await get(asked)
        if next(calls) == 1:  # the start has read the plan; this is the read of the change
            await plans.delete(plan_id)
            if known == "here":
                await worker.purge_user_caches(uid)
        return plan

    async def _save(plan):
        saved.append(plan)
        raise SessionErased(plan.plan_id, erasure_lock_end())
    monkeypatch.setattr(plans, "get", _erased_meanwhile)
    monkeypatch.setattr(plans, "save", _save)
    start = await worker.start_session(uid, plan_id, {"phq9_score": 25})
    assert (start.success, start.error_code) == (False, "TREATMENT_PLAN_NOT_FOUND")
    assert len(saved) == (0 if known == "here" else 1)
    assert await plans.get_by_user(uid) == [] and plan_id not in worker._treatment_plans


# ---- What the caller stated, and nothing else ----

@each_planner
async def test_mvp_204_an_unstated_severity_is_not_reported_as_a_finding(planner) -> None:
    for context in ({}, {"severity": None, "phq9_score": None, "modality": None}, {"phq9_score": 12}):
        _, plan, stored = await _started(context, planner)
        assert (plan.severity, stored.severity, plan.primary_modality) == (None, None, TherapyModality.CBT)
        assert plan.stepped_care_level == 2 and plan.referral_required is False


@each_planner
async def test_mvp_204_the_plan_has_what_the_caller_stated(planner) -> None:
    _, plan, stored = await _started({"severity": " mild ", "phq9_score": 16, "modality": "mindfulness"}, planner)
    assert (plan.severity, plan.primary_modality) == (SeverityLevel.MILD, TherapyModality.MINDFULNESS)
    assert TherapyModality.MINDFULNESS not in plan.adjunct_modalities
    assert (stored.severity, stored.baseline_phq9, stored.latest_phq9) == (SeverityLevel.MILD, 16, 16)


@pytest.mark.parametrize("context", [
    {"phq9_score": "22"}, {"phq9_score": 100}, {"phq9_score": 28}, {"phq9_score": -1}, {"phq9_score": True},
    {"phq9_score": 12.0}, {"phq9_score": [22]},
    {"severity": "PHI-MARK"}, {"severity": 22}, {"severity": ["SEVERE"]}, {"severity": ""},
    {"modality": "PHI-MARK"}, {"modality": 22}, {"modality": ["cbt"]},
], ids=str)
@each_planner
async def test_mvp_204_a_value_that_cannot_be_read_is_refused_before_anything_is_stored(planner, context) -> None:
    uow, uid = create_unit_of_work("memory"), uuid4()
    orch = _worker(uow, planner)
    [(key, value)] = context.items()
    with pytest.raises(ValueError, match=key) as refused:
        await orch.start_session(uid, uuid4(), context)
    assert "PHI-MARK" not in str(refused.value) and "'22'" not in str(refused.value) and "100" not in str(refused.value)
    assert refused.value.__cause__ is None and (refused.value.__suppress_context__ or refused.value.__context__ is None)
    assert await uow.treatment_plans.get_by_user(uid) == [] and orch._session_manager.get_user_sessions(uid) == []


async def test_mvp_204_the_route_answers_400_and_shows_the_level() -> None:
    orch = _worker(create_unit_of_work("memory"))
    refused = await _post(orch, "/start", {**_start(), "context": {"phq9_score": "PHI-MARK"}})
    assert (refused.status_code, refused.json()["detail"]) == (400, "Invalid request")
    started = (await _post(orch, "/start", {**_start(), "context": {"phq9_score": 21}})).json()
    assert started["user_id"] == str(UID) and "clinician" in started["initial_message"]
    async with _client(orch) as client:
        plan = (await client.get(f"/api/v1/therapy/sessions/{started['session_id']}/treatment-plan")).json()
    assert (plan["severity"], plan["stepped_care_level"], plan["referral_required"]) == (None, 4, True)


async def test_mvp_204_a_technique_is_chosen_without_a_severity() -> None:
    selector = TechniqueSelector()
    choice = {"user_id": uuid4(), "diagnosis": "unspecified", "severity": None, "session_phase": SessionPhase.WORKING,
              "user_context": {}, "treatment_plan": {}}
    assert (await selector.select_technique(modality=TherapyModality.CBT, **choice))["selected"] is not None
    # The library has nothing for this modality, and the warning about it names the severity.
    assert (await selector.select_technique(modality=TherapyModality.PSYCHOEDUCATION, **choice))["selected"] is None


# ---- A completed session counts on its plan ----

async def _plan(uow, uid) -> TreatmentPlanEntity:
    [plan] = await uow.treatment_plans.get_by_user(uid)
    return plan


@pytest.mark.asyncio
async def test_mvp_204_session_completion_advances_plan_counters() -> None:
    uow = create_unit_of_work("memory")
    orch = TherapyOrchestrator(technique_selector=TechniqueSelector(), session_manager=SessionManager(),
                               treatment_planner=TreatmentPlanner(), unit_of_work=uow)
    await orch.initialize()
    uid = uuid4()
    start = await orch.start_session(uid, uuid4(), {})
    await orch.end_session(start.session_id, uid)
    assert (await uow.treatment_plans.get_by_user(uid))[0].total_sessions_completed == 1


async def test_mvp_204_a_completed_session_counts_once_with_its_skills(world) -> None:
    worker = await world.started()
    session = worker._session_manager.get_session(world.sid)
    session.skills_practiced = ["Thought Record"]
    await worker._persist_session(session)
    for _ in range(3):  # the answer of an end can be lost, so its caller asks again
        assert (await worker.end_session(world.sid, world.uid)).success
    plan = await _plan(world.uow, world.uid)
    assert (plan.total_sessions_completed, plan.phase_sessions_completed) == (1, 1)
    assert (plan.skills_in_progress, plan.skills_acquired) == (["Thought Record"], [])
    await world.again(worker)
    assert (await worker.get_treatment_plan(world.sid)).sessions_completed == 1
    await worker.end_session(world.sid, world.uid)
    assert (await _plan(world.uow, world.uid)).total_sessions_completed == 2


async def test_mvp_204_two_ends_at_once_count_the_session_once(world, monkeypatch) -> None:
    worker = await world.started()
    both, remove = asyncio.Barrier(2), worker._session_store.remove_session

    async def _together(*args, **kwargs):
        await both.wait()
        return await remove(*args, **kwargs)
    monkeypatch.setattr(worker._session_store, "remove_session", _together)
    ends = await asyncio.gather(*(worker.end_session(world.sid, world.uid) for _ in range(2)))
    assert all(end.success for end in ends)
    assert (await _plan(world.uow, world.uid)).total_sessions_completed == 1


async def test_mvp_204_an_end_after_a_pause_counts_as_the_end_that_it_is(world) -> None:
    worker = await world.started()
    await world.turn(worker)
    await world.pause(61)
    result = await world.returns(worker)
    assert result.success and (await _plan(world.uow, world.uid)).total_sessions_completed == 1
    assert (await worker.get_treatment_plan(world.sid)).sessions_completed == 1


async def test_mvp_204_an_end_after_a_pause_counts_although_its_reply_was_lost(world, monkeypatch) -> None:
    worker = await world.started()
    await world.turn(worker)
    await world.pause(61)
    remove = worker._session_store.remove_session

    async def _reply_lost(*args, **kwargs):
        await remove(*args, **kwargs)
        raise ConnectionError
    monkeypatch.setattr(worker._session_store, "remove_session", _reply_lost)
    assert (await world.turn(worker)).error_code == "SESSION_NOT_FOUND"
    for _ in range(100):
        if (await _plan(world.uow, world.uid)).total_sessions_completed:
            break
        await asyncio.sleep(0.01)
    assert (await _plan(world.uow, world.uid)).total_sessions_completed == 1


async def test_mvp_204_a_deleted_session_does_not_count(world) -> None:
    worker = await world.started()
    await worker.delete_session(world.sid)
    assert (await _plan(world.uow, world.uid)).total_sessions_completed == 0


async def test_mvp_204_an_end_that_fails_counts_with_the_end_that_works(world, monkeypatch) -> None:
    worker = await world.started()
    with monkeypatch.context() as broken:
        broken.setattr(worker._session_store, "remove_session", None)
        with pytest.raises(TypeError):
            await worker.end_session(world.sid, world.uid)
    assert (await _plan(world.uow, world.uid)).total_sessions_completed == 0
    assert (await worker.end_session(world.sid, world.uid)).success
    assert (await _plan(world.uow, world.uid)).total_sessions_completed == 1


@pytest.mark.parametrize("broken", ["the-reply", "the-last-look", "the-caller"])
async def test_mvp_204_an_end_that_fails_after_the_removal_counts_with_its_retry(world, monkeypatch, broken) -> None:
    """The session is gone but its caller got an error, so they ask again (as after a pause: the test above)."""
    worker = await world.started()
    error = asyncio.CancelledError if broken == "the-caller" else ConnectionError
    with monkeypatch.context() as patch:
        owner, name = (worker, "_raise_record") if broken == "the-last-look" else (worker._session_store, "remove_session")
        real = getattr(owner, name)

        async def _broken(*args, **kwargs):
            await real(*args, **kwargs)
            raise error
        patch.setattr(owner, name, _broken)
        with pytest.raises(error):
            await worker.end_session(world.sid, world.uid)
    assert await world.stored() is None and (await _plan(world.uow, world.uid)).total_sessions_completed == 0
    for _ in range(3):
        again = await worker.end_session(world.sid, world.uid)
        assert again.success and again.summary is not None
    plan = await _plan(world.uow, world.uid)
    assert (plan.total_sessions_completed, plan.phase_sessions_completed) == (1, 1)


async def test_mvp_204_an_end_whose_caller_goes_away_during_the_count_counts_with_its_retry(world, monkeypatch) -> None:
    worker = await world.started()
    get = world.uow.treatment_plans.get

    async def _gone(asked):
        if worker._session_manager.get_session(world.sid) is None:  # the session is gone: this is the count
            raise asyncio.CancelledError
        return await get(asked)
    with monkeypatch.context() as patch:
        patch.setattr(world.uow.treatment_plans, "get", _gone)
        with pytest.raises(asyncio.CancelledError):
            await worker.end_session(world.sid, world.uid)
    assert (await worker.end_session(world.sid, world.uid)).success
    assert (await _plan(world.uow, world.uid)).total_sessions_completed == 1


async def test_mvp_204_a_session_that_is_deleted_after_a_failed_end_does_not_count(world, monkeypatch) -> None:
    """The failed end has left a record, so an end after the delete still succeeds."""
    worker = await world.started()
    with monkeypatch.context() as broken:
        broken.setattr(worker._session_store, "remove_session", None)
        with pytest.raises(TypeError):
            await worker.end_session(world.sid, world.uid)
    await worker.delete_session(world.sid)
    assert (await worker.end_session(world.sid, world.uid)).success
    assert (await _plan(world.uow, world.uid)).total_sessions_completed == 0


async def test_mvp_204_a_delete_whose_reply_is_lost_does_not_count(world, monkeypatch) -> None:
    """The caller got an error, but the session is gone: that is no end."""
    worker = await world.started()
    remove = worker._session_store.remove_session

    async def _reply_lost(*args, **kwargs):
        await remove(*args, **kwargs)
        raise ConnectionError
    with monkeypatch.context() as patch:
        patch.setattr(worker._session_store, "remove_session", _reply_lost)
        with pytest.raises(ConnectionError):
            await worker.delete_session(world.sid)
    await worker.end_session(world.sid, world.uid)
    assert (await _plan(world.uow, world.uid)).total_sessions_completed == 0


async def test_mvp_204_a_session_whose_delete_failed_still_counts(world, monkeypatch) -> None:
    worker = await world.started()
    async def _down(*args, **kwargs):
        raise ConnectionError
    with monkeypatch.context() as patch:
        patch.setattr(worker._session_store, "remove_session", _down)
        with pytest.raises(ConnectionError):
            await worker.delete_session(world.sid)
    assert (await worker.end_session(world.sid, world.uid)).success
    assert (await _plan(world.uow, world.uid)).total_sessions_completed == 1


async def test_mvp_204_a_plan_that_cannot_be_written_does_not_fail_the_end(world) -> None:
    worker = await world.started()
    _failing(world.uow.treatment_plans, "save", ConnectionError("db down PHI-MARK"))
    with capture_logs() as logs:
        assert (await worker.end_session(world.sid, world.uid)).success
    assert [(e["log_level"], e["error_type"]) for e in logs if e["event"] == "therapy_session_not_counted"] == [
        ("error", "ConnectionError")]
    assert "PHI-MARK" not in str(logs) and (await world.stored()) is None


async def test_mvp_204_another_worker_shows_the_new_count(world) -> None:
    worker, other = await world.started(), world.worker()
    assert (await other.get_treatment_plan(world.sid)).sessions_completed == 0
    await worker.end_session(world.sid, world.uid)
    await world.again(other)
    assert (await other.get_treatment_plan(world.sid)).sessions_completed == 1


async def test_mvp_204_the_count_goes_on_when_the_plan_row_is_lost(world) -> None:
    """The copy of the worker stands in for the row, in an answer and when the row is written again."""
    worker = await world.started()
    await worker.end_session(world.sid, world.uid)
    await world.again(worker)
    await world.uow.treatment_plans.delete((await _plan(world.uow, world.uid)).plan_id)
    assert (await worker.get_treatment_plan(world.sid)).sessions_completed == 1
    await worker.end_session(world.sid, world.uid)
    assert (await _plan(world.uow, world.uid)).total_sessions_completed == 2


async def test_mvp_204_the_count_goes_on_from_the_stored_plan(world) -> None:
    worker = await world.started()
    plan = await _plan(world.uow, world.uid)
    await world.uow.treatment_plans.save(replace(
        plan, total_sessions_completed=9, phase_sessions_completed=2, version=5, contraindications=["trauma_dissociation"]))
    await worker.end_session(world.sid, world.uid)
    plan = await _plan(world.uow, world.uid)
    assert (plan.total_sessions_completed, plan.phase_sessions_completed) == (10, 3)
    assert (plan.version, plan.contraindications) == (6, ["trauma_dissociation"])


@pytest.mark.parametrize("known", ["here", "in-the-store"])
async def test_mvp_204_the_count_never_brings_back_an_erased_plan(world, monkeypatch, known) -> None:
    """The user is erased while the count reads the plan. Another worker's erasure shows in the refused write."""
    worker = await world.started()
    plan_id, get, plans = (await _plan(world.uow, world.uid)).plan_id, world.uow.treatment_plans.get, world.uow.treatment_plans
    saved, session = [], worker._session_manager.get_session(world.sid)

    async def _erased_meanwhile(asked):
        plan = await get(asked)
        if worker._session_manager.get_session(world.sid) is None:  # the session is gone: this is the count
            await plans.delete(plan_id)
            if known == "here":
                await worker.purge_user_caches(world.uid)
        return plan

    async def _save(plan):
        saved.append(plan)
        raise SessionErased(plan.plan_id, erasure_lock_end())
    monkeypatch.setattr(plans, "get", _erased_meanwhile)
    monkeypatch.setattr(plans, "save", _save)
    ended = await worker.end_session(world.sid, world.uid)
    assert (ended.success, ended.error_code, ended.summary) == (False, "SESSION_NOT_FOUND", None)
    assert len(saved) == (0 if known == "here" else 1)
    assert await plans.get_by_user(world.uid) == [] and plan_id not in worker._treatment_plans
    assert worker._erased_since(world.uid, session.started_at)


async def test_mvp_204_the_count_leaves_a_plan_of_another_user_alone(world) -> None:
    worker = await world.started()
    plan = await _plan(world.uow, world.uid)
    foreign = replace(plan, user_id=uuid4())
    world.uow.treatment_plans._storage[plan.plan_id] = foreign
    await worker.end_session(world.sid, world.uid)
    assert foreign.total_sessions_completed == 0
