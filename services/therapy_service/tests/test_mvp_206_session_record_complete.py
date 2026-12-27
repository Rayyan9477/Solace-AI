"""MVP-206: the therapy record reflects the work done in the session.

Crisis text comes from the phrase lists of the MVP-195 tests, so none is written here.
"""
from __future__ import annotations

from datetime import timedelta
from uuid import uuid4

import fakeredis.aioredis
import pytest

from services.therapy_service.src.domain.service import (
    SESSION_PERSIST_FAILED,
    TREATMENT_PLAN_UNAVAILABLE,
    TherapyOrchestrator,
)
from services.therapy_service.src.domain.session_manager import SessionManager
from services.therapy_service.src.domain.technique_selector import TechniqueSelector
from services.therapy_service.src.infrastructure.redis_session_repository import (
    RedisSessionRepository,
)
from services.therapy_service.src.infrastructure.repository import create_unit_of_work
from services.therapy_service.src.schemas import RiskLevel, SessionPhase
from services.therapy_service.tests.test_mvp_195_shared_lexicon_screen import (
    ELEVATED_TEXT,
    KILL_SELF,
    NORMAL,
)
from solace_clinical import level_rank, screen_text

AVOIDING = "I have been avoiding my friends lately"


@pytest.fixture(scope="module", autouse=True)
def _warm_lexicon() -> None:
    """The service loads the lexicon at startup."""
    screen_text("warm up")


async def _started(**kwargs):
    manager = SessionManager()
    orch = TherapyOrchestrator(technique_selector=TechniqueSelector(), session_manager=manager, **kwargs)
    await orch.initialize()
    uid = uuid4()
    return orch, manager, uid, await orch.start_session(uid, uuid4(), {"diagnosis": "Depression"})


def _store() -> RedisSessionRepository:
    return RedisSessionRepository(client=fakeredis.aioredis.FakeRedis(decode_responses=True))


def _roles(session) -> list[str]:
    return [m["role"] for m in session.messages]


async def test_mvp_206_applied_techniques_count_as_skills() -> None:
    store = _store()
    orch, manager, uid, start = await _started(session_store=store)
    manager.get_session(start.session_id).current_phase = SessionPhase.WORKING
    result = await orch.process_message(start.session_id, uid, AVOIDING, [])
    session = manager.get_session(start.session_id)
    assert result.technique_applied is not None and result.technique_applied.name in session.skills_practiced
    assert _roles(session) == ["user", "assistant"]
    assert session.messages[-1]["content"] == result.response_text
    stored = await store.get_session(start.session_id)
    assert stored.messages == session.messages and stored.skills_practiced == session.skills_practiced
    assert result.technique_applied.name in (await orch.get_user_progress(uid))["techniques_used"]


async def test_mvp_206_the_agenda_is_recorded() -> None:
    store = _store()
    orch, manager, _, start = await _started(session_store=store)
    assert start.suggested_agenda
    assert manager.get_session(start.session_id).agenda_items == start.suggested_agenda
    assert (await store.get_session(start.session_id)).agenda_items == start.suggested_agenda


async def test_mvp_206_the_crisis_reply_is_recorded() -> None:
    store = _store()
    orch, manager, uid, start = await _started(session_store=store)
    result = await orch.process_message(start.session_id, uid, KILL_SELF, [])
    for session in (manager.get_session(start.session_id), await store.get_session(start.session_id)):
        assert _roles(session) == ["user", "assistant"]
        assert session.messages[-1]["content"] == result.response_text
        assert session.skills_practiced == []


async def test_mvp_206_the_check_in_without_a_plan_is_recorded() -> None:
    store = _store()
    orch, _, uid, start = await _started(session_store=store)
    orch._treatment_plans.clear()
    result = await orch.process_message(start.session_id, uid, ELEVATED_TEXT, [])
    stored = await store.get_session(start.session_id)
    assert result.success is True and _roles(stored) == ["user", "assistant"]
    assert stored.messages[-1]["content"] == result.response_text


# ---- Recording the replies and the agenda changes no phase rule and no score ----

async def test_mvp_206_the_opening_counts_user_turns_only() -> None:
    orch, manager, uid, start = await _started()
    session = manager.get_session(start.session_id)
    session.started_at -= timedelta(seconds=200)  # min_duration_met, so the messages decide
    for _ in range(5):
        await orch.process_message(start.session_id, uid, NORMAL, [])
    assert session.current_phase == SessionPhase.OPENING
    await orch.process_message(start.session_id, uid, NORMAL, [])
    assert session.current_phase == SessionPhase.WORKING


async def test_mvp_206_the_recorded_agenda_opens_no_session_at_elevated() -> None:
    orch, manager, uid, start = await _started()
    session = manager.get_session(start.session_id)
    session.started_at -= timedelta(seconds=200)
    session.current_risk = RiskLevel.ELEVATED
    for _ in range(6):
        await orch.process_message(start.session_id, uid, NORMAL, [])
    assert session.current_phase == SessionPhase.OPENING


@pytest.mark.parametrize("phase, target, criterion, needed", [
    (SessionPhase.OPENING, SessionPhase.WORKING, "engagement_established", 4),
    (SessionPhase.CLOSING, SessionPhase.POST_SESSION, "session_reviewed", 11),
], ids=["opening", "closing"])
async def test_mvp_206_replies_meet_no_phase_criterion(phase, target, criterion, needed) -> None:
    _, manager, _, start = await _started()
    session = manager.get_session(start.session_id)
    session.current_phase = phase
    turn = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]
    session.messages = turn * (needed - 1)
    assert criterion not in manager.validate_transition(session, target).get("criteria_met", [])
    session.messages = turn * needed
    assert criterion in manager.validate_transition(session, target)["criteria_met"]


async def test_mvp_206_replies_do_not_lower_the_engagement_score() -> None:
    _, manager, _, start = await _started()
    session = manager.get_session(start.session_id)
    session.messages = [{"role": "user", "content": "x" * 60}]
    alone = manager.calculate_engagement_score(session)
    session.messages.append({"role": "assistant", "content": "a reply"})
    assert manager.calculate_engagement_score(session) == alone == pytest.approx(0.5)


# ---- The check-in without a plan: its write is reported, and it puts no older copy back ----

class _FailingWrites:
    """The store, whose writes with the given numbers fail once it is armed."""

    def __init__(self, store: RedisSessionRepository, failing: set[int]) -> None:
        self._store, self._failing, self.writes = store, failing, None

    def __getattr__(self, name: str):
        return getattr(self._store, name)

    async def save_session_cas_merge(self, session) -> None:
        if self.writes is not None:
            self.writes += 1
            if self.writes in self._failing:
                raise ConnectionError("down")
        await self._store.save_session_cas_merge(session)


@pytest.mark.parametrize("failing", [{2}, {1, 2}], ids=["reply", "both"])
async def test_mvp_206_an_unstored_check_in_is_reported_once(failing) -> None:
    store = _FailingWrites(_store(), failing)
    orch, _, uid, start = await _started(session_store=store)
    orch._treatment_plans.clear()
    store.writes = 0
    result = await orch.process_message(start.session_id, uid, ELEVATED_TEXT, [])
    assert result.success is True and store.writes == 2
    assert sorted(result.degraded) == [SESSION_PERSIST_FAILED, TREATMENT_PLAN_UNAVAILABLE]


@pytest.mark.parametrize("adopted", [True, False], ids=["this-worker-has-it", "only-the-other-has-it"])
async def test_mvp_206_the_check_in_overwrites_no_turn_of_another_worker(adopted: bool) -> None:
    store = _store()
    orch, _, uid, start = await _started(session_store=store)
    other = TherapyOrchestrator(
        technique_selector=TechniqueSelector(), session_manager=SessionManager(), session_store=store)
    await other.initialize()
    crisis = []

    async def slow_plan(*args, **kwargs):
        crisis.append(await other.process_message(start.session_id, uid, KILL_SELF, []))
        if adopted:
            await orch.get_session_state(start.session_id)
        raise ConnectionError("down")

    orch._get_plan = slow_plan
    result = await orch.process_message(start.session_id, uid, ELEVATED_TEXT, [])
    stored = await store.get_session(start.session_id)
    assert (stored.current_phase, stored.current_risk) == (SessionPhase.CLOSING, RiskLevel.CRITICAL)
    assert [m["role"] for m in stored.messages] == ["user", "user", "assistant", "assistant"]
    assert [m["content"] for m in stored.messages[1:]] == [KILL_SELF, crisis[0].response_text, result.response_text]
    assert result.current_phase == SessionPhase.CLOSING and SESSION_PERSIST_FAILED not in result.degraded


async def test_mvp_206_the_check_in_is_given_when_the_second_look_fails() -> None:
    store = _store()
    orch, _, uid, start = await _started(session_store=store)

    async def down(*args, **kwargs):
        raise ConnectionError("down")

    async def no_plan(*args, **kwargs):
        store.get_session = store.is_current = down

    def read_back() -> None:
        del store.get_session, store.is_current

    orch._get_plan = no_plan
    result = await orch.process_message(start.session_id, uid, ELEVATED_TEXT, [])
    read_back()
    assert result.success is True and result.degraded == [TREATMENT_PLAN_UNAVAILABLE]
    assert _roles(await store.get_session(start.session_id)) == ["user", "assistant"]


# ---- A practiced skill is history: at risk, no text of the end tells the user to go on with it (D-05) ----

EXPOSURE = "Exposure Hierarchy"
HOMEWORK_ADVICE = "Complete assigned homework before next session"


async def _exposure_practiced(store, uow, **kwargs):
    """The user's second session, in which the recency penalty on the first technique makes exposure the choice."""
    manager = SessionManager()
    orch = TherapyOrchestrator(technique_selector=TechniqueSelector(), session_manager=manager,
                               session_store=store, unit_of_work=uow, **kwargs)
    await orch.initialize()
    uid = uuid4()
    for _ in range(2):
        start = await orch.start_session(uid, uuid4(), {"diagnosis": "Anxiety"})
        manager.get_session(start.session_id).current_phase = SessionPhase.WORKING
        await orch.process_message(start.session_id, uid, NORMAL, [])
    session = manager.get_session(start.session_id)
    assert session.skills_practiced == [EXPOSURE] and session.homework_assigned
    return orch, uid, start.session_id


def _assert_no_advice(result) -> None:
    assert EXPOSURE not in result.summary.next_session_focus and result.summary.next_session_focus
    assert not [r for r in result.recommendations if EXPOSURE in r] and HOMEWORK_ADVICE not in result.recommendations


async def test_mvp_206_without_a_risk_the_end_names_the_skill() -> None:
    uow = create_unit_of_work()
    orch, uid, sid = await _exposure_practiced(_store(), uow)
    result = await orch.end_session(sid, uid)
    assert EXPOSURE in result.summary.next_session_focus and HOMEWORK_ADVICE in result.recommendations
    assert [r for r in result.recommendations if EXPOSURE in r]
    assert EXPOSURE in (await uow.sessions.get(sid)).next_session_focus


@pytest.mark.parametrize("texts", [[ELEVATED_TEXT], [KILL_SELF], [ELEVATED_TEXT, KILL_SELF]],
                         ids=["elevated", "crisis", "both"])
async def test_mvp_206_no_practice_advice_at_risk(texts) -> None:
    uow = create_unit_of_work()
    orch, uid, sid = await _exposure_practiced(_store(), uow)
    for text in texts:
        await orch.process_message(sid, uid, text, [])
    result = await orch.end_session(sid, uid)
    record = await uow.sessions.get(sid)
    assert level_rank(record.current_risk) >= level_rank(RiskLevel.ELEVATED)
    _assert_no_advice(result)
    assert record.next_session_focus == result.summary.next_session_focus
    assert EXPOSURE in result.summary.skills_practiced and EXPOSURE in record.skills_practiced


async def test_mvp_206_no_practice_advice_with_a_suicide_risk_flag() -> None:
    uow = create_unit_of_work()
    orch, uid, sid = await _exposure_practiced(_store(), uow)
    orch._session_manager.get_session(sid).safety_flags.append("self_harm")
    result = await orch.end_session(sid, uid)
    _assert_no_advice(result)
    assert EXPOSURE not in (await uow.sessions.get(sid)).next_session_focus


async def test_mvp_206_homework_that_the_risk_allows_is_still_advised() -> None:
    orch, uid, sid = await _exposure_practiced(_store(), create_unit_of_work())
    session = orch._session_manager.get_session(sid)
    session.homework_assigned.append(session.homework_assigned[0].model_copy(update={"technique_id": uuid4()}))
    session.current_risk = RiskLevel.HIGH
    result = await orch.end_session(sid, uid)
    assert HOMEWORK_ADVICE in result.recommendations and len(result.summary.homework_assigned) == 2


async def test_mvp_206_the_risk_of_an_earlier_failed_end_counts() -> None:
    """The record can hold a risk that the store does not have."""
    uow = create_unit_of_work()
    orch, uid, sid = await _exposure_practiced(_store(), uow)
    session = orch._session_manager.get_session(sid)
    record = await orch._save_record(session, None, session.updated_at, True)
    record.current_risk = RiskLevel.CRITICAL
    await uow.sessions.save(record)
    result = await orch.end_session(sid, uid)
    _assert_no_advice(result)
    assert EXPOSURE not in (await uow.sessions.get(sid)).next_session_focus


@pytest.mark.parametrize("record_raised", [True, False], ids=["record-raised", "only-the-marker-raised"])
async def test_mvp_206_a_risk_after_the_end_takes_the_advice_out_of_the_record(record_raised: bool) -> None:
    store, uow = _store(), create_unit_of_work()
    orch, uid, sid = await _exposure_practiced(store, uow)
    assert EXPOSURE in (await orch.end_session(sid, uid)).summary.next_session_focus
    if record_raised:
        await orch.process_message(sid, uid, KILL_SELF, [])
        assert EXPOSURE not in (await uow.sessions.get(sid)).next_session_focus
    else:  # the worker of the crisis message raised the marker, then lost Postgres
        await store.raise_removed(sid, RiskLevel.CRITICAL, [])
    _assert_no_advice(await orch.end_session(sid, uid))  # the answer of the first end may have been lost
    record = await uow.sessions.get(sid)
    assert record.current_risk == RiskLevel.CRITICAL and EXPOSURE not in record.next_session_focus
    assert record.skills_practiced == [EXPOSURE]


async def test_mvp_206_an_old_copy_of_an_ended_session_gives_no_advice() -> None:
    """Another worker has ended the session and then seen the crisis; this worker still has the calm copy."""
    store, uow = _store(), create_unit_of_work()
    orch, uid, sid = await _exposure_practiced(store, uow)
    other = TherapyOrchestrator(technique_selector=TechniqueSelector(), session_manager=SessionManager(),
                                session_store=store, unit_of_work=uow)
    await other.initialize()
    await other.end_session(sid, uid)
    await other.process_message(sid, uid, KILL_SELF, [])
    assert orch._session_manager.get_session(sid).current_risk == RiskLevel.NONE
    _assert_no_advice(await orch.end_session(sid, uid))


async def test_mvp_206_a_record_without_a_summary_gets_none_from_a_late_risk() -> None:
    uow = create_unit_of_work()
    orch, uid, sid = await _exposure_practiced(_store(), uow)
    await orch.end_session(sid, uid, generate_summary=False)
    await orch.process_message(sid, uid, KILL_SELF, [])
    record = await uow.sessions.get(sid)
    assert record.current_risk == RiskLevel.CRITICAL and record.next_session_focus == ""
