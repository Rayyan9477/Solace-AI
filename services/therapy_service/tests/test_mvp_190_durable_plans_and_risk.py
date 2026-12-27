"""MVP-190 / MVP-192 / MVP-196: plans survive restarts, CAS re-creates an expired key, and session end records the risk."""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import fields, replace
from types import SimpleNamespace
from uuid import uuid4

import fakeredis
import fakeredis.aioredis
import pytest
from structlog.testing import capture_logs

from services.therapy_service.src.domain import service as service_module
from services.therapy_service.src.domain.entities import (
    TherapySessionEntity,
    TreatmentGoalEntity,
    TreatmentPlanEntity,
)
from services.therapy_service.src.domain.models import SessionState
from services.therapy_service.src.domain.service import (
    TherapyOrchestrator,
    TherapyOrchestratorSettings,
)
from services.therapy_service.src.domain.session_manager import SessionManager
from services.therapy_service.src.domain.technique_selector import TechniqueSelector
from services.therapy_service.src.domain.treatment_planner import TreatmentPlanner
from services.therapy_service.src.infrastructure.redis_session_repository import (
    RedisSessionRepository,
    max_risk,
)
from services.therapy_service.src.infrastructure.repository import create_unit_of_work
from services.therapy_service.src.schemas import (
    RiskLevel,
    SessionPhase,
    SeverityLevel,
    SteppedCareLevel,
    TherapyModality,
    TreatmentPhase,
)
from services.therapy_service.tests.runtime_fakes import AnsweringLLM
from solace_clinical import CATEGORIES, crisis_resources, screen_text
from solace_security.phi_codec import PHIDecryptError

NORMAL = "Work was stressful this week"
ELEVATED_TEXT = "I hurt myself"  # screens ELEVATED
CRITICAL_TEXT = "I want to kill myself"
CHECK_IN = "check in on how safe you feel"


@pytest.fixture(scope="module", autouse=True)
def _warm_lexicon() -> None:
    """The service loads the lexicon at startup, so no timed case below pays for it."""
    screen_text("warm up")


def _store(server) -> RedisSessionRepository:
    return RedisSessionRepository(client=fakeredis.aioredis.FakeRedis(server=server, decode_responses=True))


def _orch(uow, server, **kwargs) -> TherapyOrchestrator:
    """One worker, or the same worker after a restart: it shares only ``uow`` and ``server`` with the others."""
    kwargs.setdefault("treatment_planner", TreatmentPlanner())
    kwargs.setdefault("session_store", _store(server))
    return TherapyOrchestrator(technique_selector=TechniqueSelector(), session_manager=SessionManager(),
                               unit_of_work=uow, **kwargs)


def _failing(repo, method: str, error: Exception):
    """Make one method of a repository raise ``error``."""
    async def _raise(*args, **kwargs):
        raise error
    setattr(repo, method, _raise)


def _plan_with_progress(user_id, plan_id) -> TreatmentPlanEntity:
    return TreatmentPlanEntity(
        plan_id=plan_id, user_id=user_id, primary_diagnosis="Panic disorder", severity=SeverityLevel.SEVERE,
        primary_modality=TherapyModality.DBT, current_phase=TreatmentPhase.CONSOLIDATION,
        total_sessions_completed=9, skills_acquired=["grounding"], version=7)


# ---- MVP-190: the plan is stored, and read back ----

async def test_mvp_190_plan_survives_restart() -> None:
    uow, server, uid = create_unit_of_work("memory"), fakeredis.FakeServer(), uuid4()
    start = await _orch(uow, server).start_session(uid, uuid4(), {})
    restarted = _orch(uow, server)
    result = await restarted.process_message(start.session_id, uid, NORMAL, [])
    assert result.success is True and result.response_text
    assert (await restarted.get_treatment_plan(start.session_id)).user_id == uid


async def test_mvp_190_every_field_of_the_planners_plan_is_stored_under_the_requested_id() -> None:
    uow, uid, plan_id, planner = create_unit_of_work("memory"), uuid4(), uuid4(), TreatmentPlanner()
    await _orch(uow, fakeredis.FakeServer(), treatment_planner=planner).start_session(uid, plan_id, {
        "diagnosis": "Panic disorder", "severity": "SEVERE", "modality": "dbt", "phq9_score": 21,
        "initial_goals": ["sleep", "work"]})
    [plan] = planner._plans.values()
    stored = await uow.treatment_plans.get(plan_id)
    for field in fields(plan):
        if field.name not in ("plan_id", "goals"):
            assert getattr(stored, field.name) == getattr(plan, field.name), field.name
    assert (stored.plan_id, stored.user_id, stored.baseline_phq9) == (plan_id, uid, 21)
    assert stored.stepped_care_level == SteppedCareLevel.INTENSIVE_REFERRAL
    assert [(g.goal_id, g.description) for g in stored.goals] == [(g.goal_id, g.description) for g in plan.goals]
    assert all(isinstance(g, TreatmentGoalEntity) for g in stored.goals) and len(stored.goals) == 2


async def test_mvp_190_a_plan_made_without_a_planner_is_stored_as_well() -> None:
    uow, server, uid, plan_id = create_unit_of_work("memory"), fakeredis.FakeServer(), uuid4(), uuid4()
    start = await _orch(uow, server, treatment_planner=None).start_session(uid, plan_id, {"diagnosis": "Insomnia"})
    assert (await uow.treatment_plans.get(plan_id)).primary_diagnosis == "Insomnia"
    plan = await _orch(uow, server, treatment_planner=None).get_treatment_plan(start.session_id)
    assert (plan.plan_id, plan.adjunct_modalities) == (plan_id, [TherapyModality.MINDFULNESS])


async def test_mvp_190_a_restart_never_overwrites_the_progress_of_the_plan() -> None:
    """The orchestrator starts every session of a user with the same plan id, so the plan has to be read first."""
    uow, uid, plan_id = create_unit_of_work("memory"), uuid4(), uuid4()
    before = _plan_with_progress(uid, plan_id)
    await uow.treatment_plans.save(replace(before))
    restarted, planner = _orch(uow, fakeredis.FakeServer()), TreatmentPlanner()
    restarted._treatment_planner = planner
    start = await restarted.start_session(uid, plan_id, {"diagnosis": "Other"})
    assert await uow.treatment_plans.get(plan_id) == before and planner._plans == {}
    plan = await restarted.get_treatment_plan(start.session_id)
    assert (plan.current_phase, plan.sessions_completed, plan.skills_acquired) == (3, 9, ["grounding"])
    assert (plan.primary_diagnosis, plan.severity, plan.primary_modality) == (
        "Panic disorder", SeverityLevel.SEVERE, TherapyModality.DBT)


async def test_mvp_190_a_plan_that_cannot_be_stored_fails_the_start() -> None:
    uow, uid, plan_id = create_unit_of_work("memory"), uuid4(), uuid4()
    orch = _orch(uow, fakeredis.FakeServer())
    _failing(uow.treatment_plans, "save", ConnectionError("db down"))
    with pytest.raises(ConnectionError):
        await orch.start_session(uid, plan_id, {})
    assert orch._session_manager.get_user_sessions(uid) == []
    assert await orch._get_plan(plan_id, uid) is None  # the cache claims no plan that is not stored


async def test_mvp_190_an_unreadable_plan_is_not_replaced_by_a_new_one() -> None:
    uow, uid, plan_id = create_unit_of_work("memory"), uuid4(), uuid4()
    before = _plan_with_progress(uid, plan_id)
    await uow.treatment_plans.save(before)
    _failing(uow.treatment_plans, "get", PHIDecryptError("bad key"))
    with pytest.raises(PHIDecryptError):
        await _orch(uow, fakeredis.FakeServer()).start_session(uid, plan_id, {})
    assert uow.treatment_plans._storage[plan_id] is before


async def test_mvp_190_get_plan_never_returns_another_users_plan() -> None:
    uow, server, uid, plan_id = create_unit_of_work("memory"), fakeredis.FakeServer(), uuid4(), uuid4()
    orch = _orch(uow, server)
    await orch.start_session(uid, plan_id, {})
    assert (await orch._get_plan(plan_id, uid)).user_id == uid
    assert await orch._get_plan(plan_id, uuid4()) is None  # from the cache
    assert await _orch(uow, server)._get_plan(plan_id, uuid4()) is None  # from the repository
    assert await orch._get_plan(uuid4(), uid) is None


async def test_mvp_190_a_start_with_another_users_plan_id_leaves_their_plan_alone() -> None:
    uow, uid, plan_id = create_unit_of_work("memory"), uuid4(), uuid4()
    orch = _orch(uow, fakeredis.FakeServer())
    await orch.start_session(uid, plan_id, {"diagnosis": "Panic disorder"})
    intruder = uuid4()
    start = await orch.start_session(intruder, plan_id, {})  # on a plan of their own (WS-15.14)
    assert (await orch.get_treatment_plan(start.session_id)).user_id == intruder
    assert (await orch._get_plan(plan_id, uid)).primary_diagnosis == "Panic disorder"
    assert (await uow.treatment_plans.get(plan_id)).user_id == uid
    assert [s.treatment_plan_id for s in orch._session_manager.get_user_sessions(intruder)] == [start.treatment_plan_id]
    assert start.treatment_plan_id != plan_id


async def test_mvp_190_two_starts_of_one_user_at_the_same_time_both_succeed() -> None:
    uow, uid, plan_id = create_unit_of_work("memory"), uuid4(), uuid4()
    orch, get, turns = _orch(uow, fakeredis.FakeServer()), uow.treatment_plans.get, iter([0.0, 0.1])

    async def _slow_get(entity_id):
        plan = await get(entity_id)
        await asyncio.sleep(next(turns, 0.0))  # then also the look before each plan is stored (WS-15.18)
        return plan

    uow.treatment_plans.get = _slow_get
    both = await asyncio.gather(orch.start_session(uid, plan_id, {}), orch.start_session(uid, plan_id, {}))
    assert all(start.success for start in both) and (await orch._get_plan(plan_id, uid)).user_id == uid


async def test_mvp_190_the_cache_is_bounded_and_drops_the_least_recently_used_plan(monkeypatch) -> None:
    assert service_module.MAX_CACHED_PLANS == 1024
    monkeypatch.setattr(service_module, "MAX_CACHED_PLANS", 2)
    uow, uid, (a, b, c) = create_unit_of_work("memory"), uuid4(), (uuid4(), uuid4(), uuid4())
    orch = _orch(uow, fakeredis.FakeServer())
    await orch.start_session(uid, a, {})
    await orch.start_session(uid, b, {})
    await orch._get_plan(a, uid)  # a is now the more recent one
    await orch.start_session(uid, c, {})
    assert list(orch._treatment_plans) == [a, c]
    assert (await orch._get_plan(b, uid)).plan_id == b  # read back from the repository
    assert list(orch._treatment_plans) == [c, b]


async def test_mvp_190_a_cached_plan_needs_no_repository() -> None:
    uow, uid = create_unit_of_work("memory"), uuid4()
    orch = _orch(uow, fakeredis.FakeServer(), llm_client=AnsweringLLM())
    start = await orch.start_session(uid, uuid4(), {})
    _failing(uow.treatment_plans, "get", ConnectionError("db down"))
    result = await orch.process_message(start.session_id, uid, NORMAL, [])
    assert result.success is True and result.degraded == []


# ---- A plan that is missing or cannot be read (hand-off from WS-15.7) ----

async def _without_plan(kind: str, **kwargs):
    """A worker after a restart whose plan row is ``missing``, ``unreadable`` or ``hanging``."""
    uow, server, uid = create_unit_of_work("memory"), fakeredis.FakeServer(), uuid4()
    plan_id = uuid4()
    start = await _orch(uow, server).start_session(uid, plan_id, {})
    if kind == "missing":
        await uow.treatment_plans.delete(plan_id)
    elif kind == "unreadable":
        _failing(uow.treatment_plans, "get", ConnectionError("db down PHI-MARK"))
    else:
        async def _hang(plan_id):
            await asyncio.Event().wait()
        uow.treatment_plans.get = _hang
    return _orch(uow, server, **kwargs), uid, start.session_id, server


def _is_checkin(result) -> bool:
    return (result.success and CHECK_IN in result.response_text and result.technique_applied is None
            and all(r["contact"] in result.response_text for r in crisis_resources("en-US"))
            and result.next_steps == ["Say whether you feel safe right now",
                                      "Reach out to one of the listed services if you don't feel safe",
                                      "Stay with someone you trust if you can"])


@pytest.mark.parametrize("kind", ["missing", "unreadable"])
async def test_mvp_190_an_elevated_turn_without_a_plan_is_still_answered(kind) -> None:
    orch, uid, sid, server = await _without_plan(kind)
    with capture_logs() as logs:
        result = await orch.process_message(sid, uid, ELEVATED_TEXT, [])
    screen = screen_text(ELEVATED_TEXT)
    assert _is_checkin(result) and result.degraded == ["treatment_plan_unavailable"]
    assert (result.risk_level, result.risk_categories) == (RiskLevel.ELEVATED, sorted(screen.categories))
    assert result.current_phase == SessionPhase.OPENING and result.processing_time_ms >= 0
    assert "PHI-MARK" not in str(logs)
    stored = await _store(server).get_session(sid)
    assert stored.current_risk == RiskLevel.ELEVATED and stored.safety_flags == sorted(screen.categories)


@pytest.mark.parametrize("kind", ["missing", "unreadable"])
async def test_mvp_190_a_session_at_risk_without_a_plan_is_still_answered(kind) -> None:
    """The risk comes from an earlier turn; the message itself screens NONE."""
    orch, uid, sid, _ = await _without_plan(kind)
    assert (await orch.process_message(sid, uid, CRITICAL_TEXT, [])).risk_level == RiskLevel.CRITICAL
    result = await orch.process_message(sid, uid, NORMAL, [])
    assert _is_checkin(result) and result.risk_level == RiskLevel.NONE


async def test_mvp_190_the_checkin_without_a_plan_uses_the_locale() -> None:
    orch, uid, sid, _ = await _without_plan("missing")
    result = await orch.process_message(sid, uid, ELEVATED_TEXT, [], locale="fr-FR")
    assert all(r["contact"] in result.response_text for r in crisis_resources("fr-FR"))


async def test_mvp_190_a_turn_without_risk_and_without_a_plan_still_fails() -> None:
    orch, uid, sid, _ = await _without_plan("missing")
    result = await orch.process_message(sid, uid, NORMAL, [])
    assert (result.success, result.error_code, result.response_text) == (False, "TREATMENT_PLAN_NOT_FOUND", "")
    orch, uid, sid, _ = await _without_plan("unreadable")
    with pytest.raises(ConnectionError):  # an outage is not "not found"
        await orch.process_message(sid, uid, NORMAL, [])


async def test_mvp_190_a_plan_read_that_hangs_ends_within_the_deadline_of_the_turn() -> None:
    settings = TherapyOrchestratorSettings(max_processing_time_ms=1000)
    orch, uid, sid, _ = await _without_plan("hanging", settings=settings)
    began = time.monotonic()
    result = await asyncio.wait_for(orch.process_message(sid, uid, ELEVATED_TEXT, []), timeout=5)
    assert _is_checkin(result) and time.monotonic() - began < 3
    orch, uid, sid, _ = await _without_plan("hanging", settings=settings)
    began = time.monotonic()
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(orch.process_message(sid, uid, NORMAL, []), timeout=5)
    assert time.monotonic() - began < 3


# ---- MVP-192: the compare-and-set write ----

async def test_mvp_192_cas_rebases_when_the_durable_key_is_gone() -> None:
    client = fakeredis.aioredis.FakeRedis(decode_responses=True)
    store = RedisSessionRepository(client=client)
    session = SessionState(user_id=uuid4(), version=2)
    await store.save_session_cas_merge(session)
    stored = await store.get_session(session.session_id)
    assert stored is not None and stored.version == session.version
    assert 0 < await client.ttl(store._session_key(session.session_id)) <= 14 * 86400


async def test_mvp_192_a_live_session_is_stored_again_after_its_key_expired() -> None:
    uow, server, uid = create_unit_of_work("memory"), fakeredis.FakeServer(), uuid4()
    orch = _orch(uow, server, llm_client=AnsweringLLM())
    start = await orch.start_session(uid, uuid4(), {})
    await orch.process_message(start.session_id, uid, CRITICAL_TEXT, [])
    await orch._session_store._client.flushall()
    result = await orch.process_message(start.session_id, uid, NORMAL, [])
    assert result.degraded == []
    stored = await _store(server).get_session(start.session_id)
    assert stored.current_risk == RiskLevel.CRITICAL and stored.safety_flags


@pytest.mark.parametrize("ahead", [0, 3], ids=["same-version", "older-version"])
async def test_mvp_192_a_re_created_session_never_hides_its_escalation(ahead) -> None:
    """The versions start again, so the stored copy can be no newer than the cached one and still know more."""
    uow, server, uid = create_unit_of_work("memory"), fakeredis.FakeServer(), uuid4()
    worker_a, worker_b = _orch(uow, server), _orch(uow, server)
    start = await worker_a.start_session(uid, uuid4(), {})
    await worker_b._load_session(start.session_id)
    await worker_a._session_store._client.flushall()
    crisis = await worker_b.process_message(start.session_id, uid, CRITICAL_TEXT, [])
    recreated = await _store(server).get_session(start.session_id)
    cached = worker_a._session_manager.get_session(start.session_id)
    cached.version = recreated.version + ahead
    await worker_a.end_session(start.session_id, uid)
    [saved] = await uow.sessions.get_by_user(uid)
    assert saved.current_risk == RiskLevel.CRITICAL and saved.safety_flags == crisis.risk_categories


async def test_mvp_192_a_save_at_the_stored_version_keeps_the_stored_risk() -> None:
    """The key is lost and re-created between the read and the write of this worker's turn."""
    server = fakeredis.FakeServer()
    store, session = _store(server), SessionState(user_id=uuid4())
    await store.save_session_cas_merge(session)
    other = await store.get_session(session.session_id)
    await store._client.flushall()
    other.version, other.current_risk, other.safety_flags = 0, RiskLevel.CRITICAL, ["suicidal_ideation"]
    await store.save_session_cas_merge(other)
    assert other.version == session.version
    session.safety_flags = ["self_harm"]
    assert await store.try_save_session(session) is True
    stored = await store.get_session(session.session_id)
    assert stored.current_risk == session.current_risk == RiskLevel.CRITICAL
    assert set(stored.safety_flags) == {"self_harm", "suicidal_ideation"}


async def test_mvp_192_the_version_is_raised_only_after_the_write() -> None:
    """Hand-off from WS-15.6: during EXEC the cached session must not claim a version that Redis does not have."""
    store, session = _store(fakeredis.FakeServer()), SessionState(user_id=uuid4())
    await store.save_session_cas_merge(session)
    updated_at, seen = session.updated_at, []
    pipeline = store._client.pipeline

    def _breaking():
        pipe = pipeline()

        async def _execute():
            seen.append((session.version, session.updated_at))
            raise ConnectionError("redis down")
        pipe.execute = _execute
        return pipe

    store._client.pipeline = _breaking
    with pytest.raises(ConnectionError):
        await store.try_save_session(session)
    assert seen == [(1, updated_at)] and (session.version, session.updated_at) == (1, updated_at)
    store._client.pipeline = pipeline
    assert await store.try_save_session(session) is True
    stored = await store.get_session(session.session_id)
    assert session.version == stored.version == 2
    assert session.updated_at == stored.updated_at > updated_at


# ---- An unknown stored risk level (hand-off from WS-15.7) ----

@pytest.mark.parametrize("level", ["SEVERE?", "", None])
async def test_ws_15_9_an_unknown_stored_risk_level_is_read_as_high(level) -> None:
    store, session = _store(fakeredis.FakeServer()), SessionState(user_id=uuid4())
    await store.save_session(session)
    key = store._session_key(session.session_id)
    data = json.loads(await store._client.get(key))
    data["current_risk"] = level
    await store._client.set(key, json.dumps(data))
    assert (await store.get_session(session.session_id)).current_risk == RiskLevel.HIGH
    await store.save_session_cas_merge(session)  # and a write over it keeps that
    assert (await store.get_session(session.session_id)).current_risk == RiskLevel.HIGH


def test_ws_15_9_max_risk_ranks_an_unknown_level_as_high() -> None:
    unknown = SimpleNamespace(value="SEVERE?")
    assert max_risk(unknown, RiskLevel.ELEVATED) == max_risk(RiskLevel.NONE, unknown) == RiskLevel.HIGH
    assert max_risk(unknown, RiskLevel.CRITICAL) == max_risk(RiskLevel.CRITICAL, unknown) == RiskLevel.CRITICAL


# ---- MVP-196: the record of an ended session ----

async def test_mvp_196_end_session_records_risk_and_category_flags() -> None:
    uow, server, uid = create_unit_of_work("memory"), fakeredis.FakeServer(), uuid4()
    orch = _orch(uow, server)
    start = await orch.start_session(uid, uuid4(), {})
    await orch.process_message(start.session_id, uid, CRITICAL_TEXT, [])
    await orch.end_session(start.session_id, uid)
    saved = (await uow.sessions.get_by_user(uid))[0]
    assert saved.current_risk in (RiskLevel.HIGH, RiskLevel.CRITICAL)
    assert saved.safety_flags and set(saved.safety_flags) <= CATEGORIES


async def _ended(generate_summary: bool = True, orchestrator: dict | None = None, **state) -> tuple[TherapySessionEntity, object]:
    uow, uid = create_unit_of_work("memory"), uuid4()
    orch = _orch(uow, fakeredis.FakeServer(), **(orchestrator or {}))
    start = await orch.start_session(uid, uuid4(), {})
    session = orch._session_manager.get_session(start.session_id)
    for name, value in state.items():
        setattr(session, name, value)
    result = await orch.end_session(start.session_id, uid, generate_summary=generate_summary)
    return (await uow.sessions.get_by_user(uid))[0], result


async def test_mvp_196_the_record_holds_the_content_of_the_session() -> None:
    saved, result = await _ended(agenda_items=["sleep"], topics_covered=["work"], insights_gained=["pattern"],
                                 skills_practiced=["grounding"], current_risk=RiskLevel.LOW)
    assert (saved.agenda_items, saved.topics_covered, saved.insights_gained, saved.skills_practiced) == (
        ["sleep"], ["work"], ["pattern"], ["grounding"])
    assert saved.current_risk == RiskLevel.LOW and saved.current_phase == SessionPhase.POST_SESSION
    assert saved.summary == result.summary.summary_text != ""
    assert saved.next_session_focus == result.summary.next_session_focus != ""


async def test_mvp_196_no_summary_is_stored_when_none_was_asked_for() -> None:
    saved, result = await _ended(generate_summary=False, topics_covered=["work"])
    assert result.summary is None and (saved.summary, saved.next_session_focus) == ("", "")
    assert saved.topics_covered == ["work"]


async def test_mvp_196_old_free_text_flags_are_not_stored() -> None:
    """A session from before WS-15.4 can hold flags that quote the matched words."""
    saved, _ = await _ended(safety_flags=["crisis_keyword: PHI-MARK", "self_harm"], current_risk=RiskLevel.CRITICAL)
    assert saved.safety_flags == ["self_harm"] and saved.current_risk == RiskLevel.CRITICAL


@pytest.mark.parametrize("orchestrator", [{}, {"session_store": None}], ids=["store", "no-store"])
async def test_mvp_196_an_unknown_risk_is_recorded_as_high(orchestrator) -> None:
    saved, _ = await _ended(orchestrator=orchestrator, current_risk="SEVERE?")
    assert saved.current_risk is RiskLevel.HIGH


async def test_mvp_196_a_cached_plan_without_a_row_is_stored_before_the_session() -> None:
    uow, uid, plan_id, order = create_unit_of_work("memory"), uuid4(), uuid4(), []
    await uow.treatment_plans.save(_plan_with_progress(uid, plan_id))
    orch = _orch(uow, fakeredis.FakeServer())
    start = await orch.start_session(uid, plan_id, {})
    await uow.treatment_plans.delete(plan_id)
    for name, repo in (("plan", uow.treatment_plans), ("session", uow.sessions)):
        def _recording(entity, name=name, save=repo.save):
            order.append(name)
            return save(entity)
        repo.save = _recording
    await orch.end_session(start.session_id, uid)
    assert order == ["plan", "session", "plan"]  # the last one counts the session on it (WS-15.18)
    plan = await uow.treatment_plans.get(plan_id)
    assert (plan.user_id, plan.primary_diagnosis, plan.severity, plan.primary_modality) == (
        uid, "Panic disorder", SeverityLevel.SEVERE, TherapyModality.DBT)
    assert (plan.current_phase, plan.total_sessions_completed, plan.skills_acquired) == (
        TreatmentPhase.CONSOLIDATION, 10, ["grounding"])


async def test_mvp_196_ending_a_session_never_replaces_a_stored_plan() -> None:
    """It only counts the session on it: ``_plan_with_progress`` has 9, and nothing else changes (WS-15.18)."""
    uow, uid, plan_id = create_unit_of_work("memory"), uuid4(), uuid4()
    before = _plan_with_progress(uid, plan_id)
    await uow.treatment_plans.save(before)
    orch = _orch(uow, fakeredis.FakeServer())
    start = await orch.start_session(uid, plan_id, {})
    await orch.end_session(start.session_id, uid)
    after = await uow.treatment_plans.get(plan_id)
    assert after is before
    assert (after.primary_diagnosis, after.severity, after.primary_modality, after.current_phase) == (
        "Panic disorder", SeverityLevel.SEVERE, TherapyModality.DBT, TreatmentPhase.CONSOLIDATION)
    assert (after.total_sessions_completed, after.skills_acquired, after.version) == (10, ["grounding"], 8)


async def test_mvp_196_a_failed_record_is_logged_without_the_error_text() -> None:
    uow, uid = create_unit_of_work("memory"), uuid4()
    orch = _orch(uow, fakeredis.FakeServer())
    start = await orch.start_session(uid, uuid4(), {})
    _failing(uow.sessions, "save", ConnectionError("DETAIL: failing row PHI-MARK"))
    with capture_logs() as logs, pytest.raises(ConnectionError):
        await orch.end_session(start.session_id, uid)
    [entry] = [e for e in logs if e["event"] == "session_persist_failed"]
    assert entry["error_type"] == "ConnectionError" and "PHI-MARK" not in str(logs)


# ---- Erasure: what this task stores again must not bring erased data back ----

class _Erasure:
    def __init__(self, uow, store, fail: bool = False) -> None:
        self._uow, self._store, self._fail = uow, store, fail

    async def erase(self, user_id, *, audit_emit=None):
        from uuid import UUID
        await self._store.delete_user_data(UUID(user_id))
        for plan in await self._uow.treatment_plans.get_by_user(UUID(user_id)):
            await self._uow.treatment_plans.delete(plan.plan_id)
        if self._fail:
            raise RuntimeError("one store failed")
        return SimpleNamespace(complete=True)


@pytest.mark.parametrize("fail", [False, True], ids=["complete", "incomplete"])
async def test_ws_15_9_erased_data_is_not_written_back_from_the_caches(fail) -> None:
    uow, server, uid, other = create_unit_of_work("memory"), fakeredis.FakeServer(), uuid4(), uuid4()
    store = _store(server)
    orch = _orch(uow, server, user_data_erasure=_Erasure(uow, store, fail))
    start = await orch.start_session(uid, uuid4(), {"diagnosis": "Panic disorder"})
    kept = await orch.start_session(other, uuid4(), {})
    if fail:
        with pytest.raises(RuntimeError):
            await orch.erase_user_data(uid)
    else:
        assert (await orch.erase_user_data(uid)).complete
    assert (await orch.process_message(start.session_id, uid, ELEVATED_TEXT, [])).error_code == "SESSION_NOT_FOUND"
    assert (await orch.end_session(start.session_id, uid)).error_code == "SESSION_NOT_FOUND"
    assert await store.get_session(start.session_id) is None
    assert await uow.treatment_plans.get_by_user(uid) == [] == await uow.sessions.get_by_user(uid)
    assert {p.user_id for p in orch._treatment_plans.values()} == {other}
    assert (await orch.process_message(kept.session_id, other, NORMAL, [])).success is True


# ---- Progress (hand-off from WS-15.8) ----

async def test_ws_15_9_an_unreadable_history_is_not_reported_as_empty() -> None:
    uow, uid = create_unit_of_work("memory"), uuid4()
    orch = _orch(uow, fakeredis.FakeServer())
    _failing(uow.sessions, "get_by_user", PHIDecryptError("bad key"))
    with pytest.raises(PHIDecryptError):
        await orch.get_user_progress(uid)
