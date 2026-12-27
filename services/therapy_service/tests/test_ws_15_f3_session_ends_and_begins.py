"""WS-15.F3: a therapy session ends and begins again as people really talk.

A session in CLOSING goes back to WORKING when its user goes on. After a pause of ``session_timeout_minutes`` it is ended
as by an explicit end, and the next start takes over its risk, its flags and its crisis watch. Synthetic data; the texts at
risk are the constants of older tests.
"""
from __future__ import annotations

import asyncio
import itertools
import time
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from pydantic import ValidationError

from services.therapy_service.src.domain import service as service_module
from services.therapy_service.src.domain.models import SessionState
from services.therapy_service.src.domain.service import (
    TherapyOrchestrator,
    TherapyOrchestratorSettings,
    watch_runs,
)
from services.therapy_service.src.domain.session_manager import SessionManager
from services.therapy_service.src.domain.technique_selector import TechniqueSelector
from services.therapy_service.src.events import EventBus, EventType
from services.therapy_service.src.schemas import RiskLevel, SessionPhase
from services.therapy_service.tests.runtime_fakes import AnsweringLLM, end_erasure_lock
from services.therapy_service.tests.test_mvp_190_durable_plans_and_risk import (
    CHECK_IN,
    CRITICAL_TEXT,
    ELEVATED_TEXT,
    NORMAL,
)
from services.therapy_service.tests.test_mvp_192_removed_sessions import (
    _at_read,
    _once,
)
from services.therapy_service.tests.test_mvp_198_erasure_across_workers import (
    _World as _ErasableWorld,
)
from services.therapy_service.tests.test_mvp_201_crisis_reply_integrity import HIGH_MESSAGE
from services.therapy_service.tests.test_ws_15_f2_crisis_watch import _lists
from services.therapy_service.tests.test_ws_15_f2_crisis_watch import _World as _Workers
from solace_clinical import crisis_resources, screen_text

CLOSING_LINE = "That's a valuable insight."
GOODBYE_LINE = "Thank you for our session today."
each_risk = pytest.mark.parametrize("text", [ELEVATED_TEXT, HIGH_MESSAGE, CRITICAL_TEXT],
                                    ids=["elevated", "high", "critical"])
WINDOWS = ("crisis_watch_turns_left", "crisis_watch_until", "checkin_turns_left", "checkin_until")


@pytest.fixture(scope="module", autouse=True)
def _warm_lexicon() -> None:
    screen_text("warm up")


def _shift(session: SessionState, by: timedelta) -> None:
    """Everything that the session knows of happened ``by`` earlier."""
    for name in ("started_at", "updated_at", "crisis_watch_until", "checkin_until"):
        if getattr(session, name) is not None:
            setattr(session, name, getattr(session, name) - by)
    for chat, at in getattr(session, "risk_chats", {}).items():
        session.risk_chats[chat] = at - by
    for step in session.phase_history:
        step["timestamp"] = (datetime.fromisoformat(step["timestamp"]) - by).isoformat()


class _World(_Workers):
    """The workers of one deployment and one user, whose pauses take no time."""

    def __init__(self) -> None:
        super().__init__()
        self.workers: list[TherapyOrchestrator] = []

    def worker(self, **kwargs) -> TherapyOrchestrator:
        kwargs.setdefault("event_bus", EventBus())
        self.workers.append(super().worker(**kwargs))
        return self.workers[-1]

    async def pause(self, minutes: float) -> None:
        by = timedelta(minutes=minutes)
        for stored in await self.look.get_active_sessions(self.uid):
            _shift(stored, by)
            await self.look._client.set(self.look._session_key(stored.session_id), self.look._seal(stored), keepttl=True)
        for worker in self.workers:
            for cached in worker._session_manager.get_user_sessions(self.uid):
                _shift(cached, by)
            if self.uid in worker._user_risks:
                _shift(worker._user_risks[self.uid], by)
        if (shared := await self.look.share_risk(SessionState(user_id=self.uid))) is not None:
            _shift(shared, by)
            await self.look._client.set(self.look._risk_key(self.uid), self.look._seal_risk(shared), keepttl=True)

    async def stored(self, sid=None) -> SessionState | None:
        return await self.look.get_session(sid or self.sid)

    async def again(self, worker) -> None:
        """What the orchestrator does after SESSION_NOT_FOUND: it starts a session on the plan of the user."""
        plan_id = (await self.uow.treatment_plans.get_active_by_user(self.uid))[0].plan_id
        started = await worker.start_session(self.uid, plan_id, {})
        assert started.success is True and started.treatment_plan_id == plan_id and started.session_id != self.sid
        self.sid = started.session_id

    async def returns(self, worker, text: str = NORMAL):
        """The user's next message after a pause, as the orchestrator sends it."""
        lost = await self.turn(worker, text)
        assert lost.error_code == "SESSION_NOT_FOUND"
        await self.again(worker)
        return await self.turn(worker, text)


@pytest.fixture
def world() -> _World:
    return _World()


def _ended(*workers) -> list:
    return [e for w in workers for e in w._event_bus.get_published_events() if e.event_type == EventType.SESSION_ENDED]


async def _set_phase(world, worker, phase: SessionPhase, *, minutes: float = 0) -> None:
    session = worker._session_manager.get_session(world.sid)
    session.current_phase = phase
    await worker._persist_session(session)
    await world.pause(minutes)


class _NotingLLM(AnsweringLLM):
    def __init__(self) -> None:
        self.contexts: list[str] = []

    async def generate(self, **kwargs) -> str:
        self.contexts.append(kwargs["context"])
        return await super().generate(**kwargs)


# ---- CLOSING is not the end of the road ----

async def test_a_long_talk_does_not_stay_in_closing(world) -> None:
    """The probe of the finding: 40 turns two minutes apart. From turn 26 on every reply began with the same line."""
    worker = await world.started(llm_client=None)
    phases, closing_lines = [], 0
    for _ in range(40):
        await world.pause(2)
        result = await world.turn(worker)
        phases.append(result.current_phase)
        closing_lines += result.response_text.startswith(CLOSING_LINE)
    assert SessionPhase.CLOSING in phases
    assert all((a, b) != (SessionPhase.CLOSING,) * 2 for a, b in itertools.pairwise(phases))
    assert phases.count(SessionPhase.CLOSING) <= 5 and closing_lines <= 5


@pytest.mark.parametrize("minutes", [0, 1, 55])
async def test_a_user_who_goes_on_brings_the_session_back_to_working(world, minutes) -> None:
    llm = _NotingLLM()
    worker = await world.started(llm_client=llm)
    await _set_phase(world, worker, SessionPhase.CLOSING, minutes=minutes)
    sid = world.sid
    result = await world.turn(worker)
    assert result.success is True and world.sid == sid and _ended(worker) == []
    assert result.current_phase == SessionPhase.WORKING == (await world.stored()).current_phase
    assert "Session Phase: working" in llm.contexts[-1]
    step = (await world.stored()).phase_history[-1]
    assert (step["from_phase"], step["to_phase"]) == ("closing", "working")


async def test_the_fifteen_minutes_of_work_start_again_with_the_return(world) -> None:
    worker = await world.started()
    await _set_phase(world, worker, SessionPhase.CLOSING, minutes=40)
    phases = []
    for minutes in (0, 5, 5, 6, 1):
        await world.pause(minutes)
        phases.append((await world.turn(worker)).current_phase)
    assert phases == [SessionPhase.WORKING] * 3 + [SessionPhase.CLOSING, SessionPhase.WORKING]


async def test_a_crisis_keeps_the_session_in_closing_until_its_watch_is_over(world) -> None:
    llm = _NotingLLM()
    worker = await world.started(llm_client=llm)
    assert (await world.turn(worker, CRITICAL_TEXT)).current_phase == SessionPhase.CLOSING
    for _ in range(4):
        result = await world.turn(worker)
        assert result.current_phase == SessionPhase.CLOSING and _lists(result.response_text)
    await world.pause(31)
    assert (await world.turn(worker)).current_phase == SessionPhase.WORKING
    assert "Session Phase: closing" in llm.contexts[-2] and "Session Phase: working" in llm.contexts[-1]
    assert (await world.stored()).current_risk == RiskLevel.CRITICAL


async def test_a_session_whose_end_failed_goes_on(world) -> None:
    """The end has put it into its last phase: the user then got a goodbye for each message."""
    worker = await world.started(llm_client=None)
    for _ in range(11):
        await world.turn(worker)
    await _set_phase(world, worker, SessionPhase.CLOSING)

    async def _down() -> None:
        raise ConnectionError("synthetic")
    _once(world.uow.sessions, "save", before=_down)
    with pytest.raises(ConnectionError):
        await worker.end_session(world.sid, world.uid)
    assert worker._session_manager.get_session(world.sid).current_phase == SessionPhase.POST_SESSION
    result = await world.turn(worker)
    assert result.current_phase == SessionPhase.WORKING and GOODBYE_LINE not in result.response_text


@pytest.mark.parametrize(("turns_after", "minutes", "phase"), [
    (6, 0, SessionPhase.OPENING), (6, 31, SessionPhase.WORKING), (2, 31, SessionPhase.OPENING),
])
async def test_a_risk_does_not_hold_the_opening_for_ever(world, turns_after, minutes, phase) -> None:
    """The same defect at the other end: a session at ELEVATED never met the three criteria of the opening."""
    worker = await world.started()
    for _ in range(4):
        await world.turn(worker)
    await world.turn(worker, ELEVATED_TEXT)
    await world.pause(4)
    for _ in range(turns_after - 1):
        await world.turn(worker)
    await world.pause(minutes)
    assert (await world.turn(worker)).current_phase == phase


async def test_a_risk_of_an_unknown_time_does_hold_the_opening(world) -> None:
    worker = await world.started()
    worker._session_manager.get_session(world.sid).current_risk = RiskLevel.HIGH
    await world.pause(40)
    for _ in range(8):
        assert (await world.turn(worker)).current_phase == SessionPhase.OPENING


# ---- After a pause the session is ended, and a new one starts ----

@pytest.mark.parametrize("phase", [SessionPhase.OPENING, SessionPhase.WORKING, SessionPhase.CLOSING])
@pytest.mark.parametrize("minutes", [61, 600])
async def test_a_session_after_a_pause_is_ended_as_by_its_user(world, phase, minutes) -> None:
    worker = await world.started()
    await world.pause(20)
    await world.turn(worker)
    await _set_phase(world, worker, phase, minutes=minutes)
    before, last_turn = world.sid, (await world.stored()).updated_at
    lost = await world.turn(worker)
    assert lost.success is False and lost.error_code == "SESSION_NOT_FOUND"
    record = await world.uow.sessions.get(before)
    assert record.current_phase == SessionPhase.POST_SESSION and record.current_risk == RiskLevel.NONE
    assert record.ended_at == last_turn and record.summary  # it ended with its last turn, not hours later
    [event] = _ended(worker)
    assert event.aggregate_id == before
    assert event.payload["duration_minutes"] == int((record.ended_at - record.started_at).total_seconds() / 60) == 20
    assert await world.stored() is None and await world.look.is_removed(before)
    assert await world.look.get_active_sessions(world.uid) == []  # nothing to hand over
    await world.again(worker)
    result = await world.turn(worker)
    assert result.success is True and result.current_phase == SessionPhase.OPENING
    fresh = await world.stored()
    assert fresh.treatment_plan_id == record.treatment_plan_id
    assert [m["role"] for m in fresh.messages] == ["user", "assistant"]  # one turn, with its reply (MVP-206)
    assert len(_ended(worker)) == 1 and len(await world.uow.sessions.get_by_user(world.uid)) == 1


async def test_a_pause_within_the_time_ends_nothing(world) -> None:
    worker = await world.started()
    sid = world.sid
    for _ in range(4):  # each turn starts the time again
        await world.pause(59)
        assert (await world.turn(worker)).success is True
    assert world.sid == sid and _ended(worker) == [] and await world.uow.sessions.get(sid) is None


async def test_the_pause_is_a_setting_and_never_zero(world) -> None:
    worker = await world.started(settings=TherapyOrchestratorSettings(session_timeout_minutes=5))
    await world.pause(4)
    assert (await world.turn(worker)).success is True
    await world.pause(6)
    assert (await world.returns(worker)).success is True
    with pytest.raises(ValidationError):  # every message would end the session that was started for it
        TherapyOrchestratorSettings(session_timeout_minutes=0)


async def test_another_worker_with_an_old_copy_does_not_end_a_session_in_use(world) -> None:
    here, there = await world.started(), world.worker()
    await world.turn(there)
    await world.pause(50)
    await world.turn(here)
    await world.pause(50)  # 100 minutes after the last turn that this worker knows of
    assert (await world.turn(there)).success is True and _ended(here, there) == []


async def test_a_stored_turn_counts_also_when_the_versions_say_nothing(world) -> None:
    """Redis had lost the key, so its versions began again: the copies of two workers have the same one."""
    here, there = await world.started(), world.worker()
    await world.turn(there)
    await world.pause(61)
    await world.look._client.flushall()
    there._session_manager.get_session(world.sid).updated_at = datetime.now(UTC)
    await world.turn(there)
    stored = await world.stored()
    here._session_manager.get_session(world.sid).version = stored.version
    assert (await world.turn(here)).success is True and _ended(here, there) == []


async def test_a_session_that_was_never_stored_goes_on(world, monkeypatch) -> None:
    """Its time is that of its start: nobody knows of its turns while the store took none of them."""
    worker = await world.started()
    copy = worker._session_manager.get_session(world.sid)
    await world.look._client.flushall()
    copy.version = 0
    await world.pause(61)
    assert (await world.turn(worker)).success is True and (await world.stored()).version == 2


async def test_a_turn_during_the_end_keeps_the_session(world) -> None:
    """Another worker has stored a turn since this one read the session: it is in use again."""
    here, there = await world.started(), world.worker()
    await world.pause(61)

    async def _crisis() -> None:
        await world.turn(there, CRITICAL_TEXT)
    _once(here, "_end_idle_session", before=_crisis)
    result = await world.turn(here)
    assert result.success is True and _lists(result.response_text) and _ended(here, there) == []
    stored = await world.stored()
    assert stored.current_risk == RiskLevel.CRITICAL
    assert [m["role"] for m in stored.messages] == ["user", "assistant"] * 2  # both turns, with their replies (MVP-206)


async def test_without_a_store_the_pause_counts_from_the_last_turn() -> None:
    """Dev without Redis: nothing else notes the time of a turn."""
    orch, uid = TherapyOrchestrator(technique_selector=TechniqueSelector(), session_manager=SessionManager(),
                                    llm_client=AnsweringLLM()), uuid4()
    sid = (await orch.start_session(uid, uuid4(), {})).session_id
    for _ in range(3):
        _shift(orch._session_manager.get_session(sid), timedelta(minutes=40))
        assert (await orch.process_message(sid, uid, NORMAL, [])).success is True
    _shift(orch._session_manager.get_session(sid), timedelta(minutes=61))
    assert (await orch.process_message(sid, uid, NORMAL, [])).error_code == "SESSION_NOT_FOUND"
    assert orch._session_manager.get_session(sid) is None


# ---- The risk, the flags and the watch carry over ----

@each_risk
@pytest.mark.parametrize("who", ["same", "other", "restarted"])
@pytest.mark.parametrize("minutes", [61, 600])
async def test_the_next_session_has_the_risk_and_the_watch(world, text, who, minutes) -> None:
    first = await world.started()
    await world.turn(first, text)
    await world.turn(first)
    await world.pause(minutes)
    before = await world.stored()
    ends, starts = first, {"same": first, "other": world.worker(), "restarted": world.worker()}[who]
    if who == "restarted":
        ends = world.worker()
    old = world.sid
    lost = await world.turn(ends)
    assert lost.error_code == "SESSION_NOT_FOUND" and lost.crisis_watch is (text != ELEVATED_TEXT)
    record = await world.uow.sessions.get(old)
    assert (record.current_risk, record.safety_flags) == (before.current_risk, before.safety_flags)
    await world.again(starts)
    fresh = await world.stored()
    assert (fresh.current_risk, fresh.safety_flags) == (before.current_risk, before.safety_flags) and fresh.safety_flags
    assert [getattr(fresh, name) for name in WINDOWS] == [getattr(before, name) for name in WINDOWS]
    assert fresh.current_phase == SessionPhase.OPENING and fresh.messages == [] == fresh.techniques_used
    assert datetime.now(UTC) - fresh.started_at < timedelta(minutes=1)
    seen = [_lists((await world.turn(starts)).response_text) for _ in range(3)]
    assert seen == ([False] * 3 if text == ELEVATED_TEXT else [True, True, False])  # one turn before, two after it
    assert len(world.publisher.events) == (text != ELEVATED_TEXT)  # nobody is paged again
    assert len(await world.look.get_active_sessions(world.uid)) == 1


@each_risk
async def test_the_checkin_without_a_model_goes_on_in_the_next_session(world, text) -> None:
    worker = await world.started(llm_client=None)
    await world.turn(worker, text)
    await world.pause(90)
    assert CHECK_IN in (await world.returns(worker)).response_text
    assert [CHECK_IN in (await world.turn(worker)).response_text for _ in range(3)] == [True, True, False]


async def test_a_used_up_watch_does_not_come_back(world) -> None:
    worker = await world.started()
    await world.turn(worker, CRITICAL_TEXT)
    await world.pause(31)
    for _ in range(3):
        await world.turn(worker)
    await world.pause(61)
    result = await world.returns(worker)
    assert not _lists(result.response_text) and not watch_runs(await world.stored())
    assert (await world.stored()).current_risk == RiskLevel.CRITICAL


async def test_the_risk_goes_on_over_several_pauses(world) -> None:
    worker = await world.started()
    await world.turn(worker, CRITICAL_TEXT)
    for _ in range(3):
        await world.pause(61)
        await world.returns(world.worker())
        assert (await world.stored()).current_risk == RiskLevel.CRITICAL
    assert len(await world.uow.sessions.get_by_user(world.uid)) == 3
    assert len(await world.look.get_active_sessions(world.uid)) == 1


async def test_a_message_at_risk_after_a_pause_keeps_its_risk(world) -> None:
    worker = await world.started()
    await world.pause(61)
    lost = await world.turn(worker, ELEVATED_TEXT)
    assert (lost.error_code, lost.risk_level) == ("SESSION_NOT_FOUND", RiskLevel.ELEVATED)
    await world.again(worker)
    assert (await world.stored()).current_risk == RiskLevel.ELEVATED
    assert _lists((await world.turn(worker, ELEVATED_TEXT)).response_text)


async def test_the_route_shows_the_resources_with_the_end_of_a_watched_session(world) -> None:
    worker = await world.started()
    await world.turn(worker, CRITICAL_TEXT)
    await world.pause(61)
    response = await world.post(worker)
    assert response.status_code == 404 and response.json()["detail"]["resources"] == crisis_resources("en-US")


async def test_only_the_next_start_takes_the_risk(world) -> None:
    worker = await world.started()
    await world.turn(worker, CRITICAL_TEXT)
    for _ in range(4):  # until the window of the risk is over: while it runs, every session of the person knows of it
        await world.pause(11)
        await world.turn(worker)
    other = (await worker.start_session(world.uid, uuid4(), {})).session_id
    assert (await world.stored(other)).current_risk == RiskLevel.NONE  # the first one is still in use
    await world.pause(61)
    await world.returns(worker)
    third = (await worker.start_session(world.uid, uuid4(), {})).session_id
    assert third != world.sid and (await world.stored(third)).current_risk == RiskLevel.NONE
    stranger = (await worker.start_session(uuid4(), uuid4(), {})).session_id
    assert (await world.stored(stranger)).current_risk == RiskLevel.NONE


async def test_the_next_session_begins_with_its_start(world) -> None:
    """On the plan and at the time of that start, also when it comes long after the end."""
    worker = await world.started()
    await world.turn(worker, ELEVATED_TEXT)
    await world.pause(61)
    await world.turn(worker)
    await world.pause(90)
    started = await worker.start_session(world.uid, plan_id := uuid4(), {})
    stored = await world.stored(started.session_id)
    assert started.treatment_plan_id == plan_id == stored.treatment_plan_id
    assert stored.current_risk == RiskLevel.ELEVATED
    assert datetime.now(UTC) - stored.started_at < timedelta(minutes=1)
    world.sid = started.session_id
    assert (await world.turn(worker)).success is True


async def test_two_starts_at_once_both_have_the_risk(world) -> None:
    worker = await world.started()
    await world.turn(worker, CRITICAL_TEXT)
    await world.pause(61)
    await world.turn(worker)
    started = await asyncio.gather(*(w.start_session(world.uid, uuid4(), {}) for w in (worker, worker, world.worker())))
    for start in started:
        assert start.success and (await world.stored(start.session_id)).current_risk == RiskLevel.CRITICAL


async def test_a_start_whose_answer_is_lost_does_not_cost_the_risk(world) -> None:
    """The caller starts once more. The first one has taken the risk, and nobody will ever use its session."""
    worker = await world.started()
    await world.turn(worker, CRITICAL_TEXT)
    await world.pause(61)
    await world.turn(worker)
    await world.again(worker)
    await world.again(world.worker())
    stored = await world.stored()
    assert stored.current_risk == RiskLevel.CRITICAL and watch_runs(stored)


@pytest.mark.parametrize("before", [None, ELEVATED_TEXT], ids=["calm", "elevated"])
async def test_a_crisis_while_the_session_ends_carries_over(world, before) -> None:
    """Another worker stores it after the first look at the risk: it is in the record, and in the next session too."""
    here, there = await world.started(), world.worker()
    if before:
        await world.turn(here, before)
    await world.turn(there)
    await world.pause(61)

    async def _crisis() -> None:
        await world.turn(there, CRITICAL_TEXT)
    _once(here._session_store, "remove_session", before=_crisis)
    old = world.sid
    result = await world.returns(here)
    assert _lists(result.response_text) and (await world.stored()).current_risk == RiskLevel.CRITICAL
    assert (await world.uow.sessions.get(old)).current_risk == RiskLevel.CRITICAL


async def test_a_risk_that_only_a_worker_has_carries_over_as_well(world) -> None:
    """Redis has lost the session more than the lifetime of a marker ago; the copy of the worker still knows the risk."""
    worker = await world.started()
    await world.turn(worker, CRITICAL_TEXT)
    await world.pause(25 * 60)
    await world.look._client.flushall()
    old = world.sid
    result = await world.returns(worker)
    assert _lists(result.response_text) and (await world.stored()).current_risk == RiskLevel.CRITICAL
    assert (await world.uow.sessions.get(old)).current_risk == RiskLevel.CRITICAL


async def test_an_erasure_takes_the_waiting_risk_too(world) -> None:
    worker = await world.started()
    await world.turn(worker, CRITICAL_TEXT)
    await world.pause(61)
    await world.turn(worker)
    [waiting] = await world.look.get_active_sessions(world.uid)
    assert waiting.current_phase == SessionPhase.PRE_SESSION
    assert (await worker.erase_user_data(world.uid)).complete
    assert await world.look.get_active_sessions(world.uid) == []
    assert worker._session_manager.get_user_sessions(world.uid) == []
    await end_erasure_lock(world.uid, worker)
    start = await worker.start_session(world.uid, uuid4(), {})
    assert start.success and (await world.stored(start.session_id)).current_risk == RiskLevel.NONE


async def test_a_start_that_cannot_look_for_the_risk_uses_what_the_worker_has(world, monkeypatch) -> None:
    worker = await world.started()
    await world.turn(worker, CRITICAL_TEXT)
    await world.pause(61)
    await world.turn(worker)

    async def _down(*args, **kwargs):
        raise ConnectionError("synthetic")
    monkeypatch.setattr(worker._session_store, "get_active_sessions", _down)
    await world.again(worker)
    assert (await world.stored()).current_risk == RiskLevel.CRITICAL


async def test_a_start_goes_on_when_nobody_can_look_for_a_risk(world, monkeypatch) -> None:
    worker = world.worker()

    async def _hangs(*args, **kwargs):
        await asyncio.sleep(60)
    monkeypatch.setattr(service_module, "CRISIS_SESSION_STORE_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(worker._session_store, "get_active_sessions", _hangs)
    assert (await worker.start_session(world.uid, uuid4(), {})).success is True


# ---- The end never costs the user a reply ----

@pytest.mark.parametrize("text", [HIGH_MESSAGE, CRITICAL_TEXT], ids=["high", "critical"])
async def test_a_crisis_after_a_pause_is_answered_at_once_in_its_session(world, monkeypatch, text) -> None:
    worker = await world.started()
    await world.pause(600)

    async def _no_end(*args, **kwargs):
        raise AssertionError("a crisis waits for no end")
    monkeypatch.setattr(worker, "_end_session", _no_end)
    result = await world.turn(worker, text)
    assert result.success is True and result.degraded == [] and _lists(result.response_text)
    assert len(world.publisher.events) == 1
    stored = await world.stored()
    assert watch_runs(stored) and stored.current_risk == screen_text(text).level
    assert (await world.turn(worker)).success is True  # the pause is over


@pytest.mark.parametrize("before", [None, CRITICAL_TEXT], ids=["calm", "critical"])
@pytest.mark.parametrize("broken", ["record", "removal", "slow"])
async def test_a_session_that_cannot_be_ended_answers_the_turn(world, monkeypatch, before, broken) -> None:
    worker = await world.started()
    for _ in range(11):
        await world.turn(worker)
    if before:
        await world.turn(worker, before)
    await _set_phase(world, worker, SessionPhase.CLOSING, minutes=61)

    async def _down(*args, **kwargs):
        raise ConnectionError("synthetic")

    async def _hangs(*args, **kwargs):
        await asyncio.sleep(60)
    monkeypatch.setattr(service_module, "IDLE_END_SECONDS", 0.2)
    with monkeypatch.context() as patch:
        if broken == "removal":
            patch.setattr(worker._session_store, "remove_session", _down)
        else:
            patch.setattr(world.uow.sessions, "save", _down if broken == "record" else _hangs)
        began = time.perf_counter()
        result = await world.turn(worker)
        assert time.perf_counter() - began < 5
        assert result.success is True and result.response_text.startswith("a reply")
        assert result.current_phase != SessionPhase.POST_SESSION  # the orchestrator would forget the session
        assert _lists(result.response_text) is bool(before)
        assert _ended(worker) == []  # it is still in use
    stored = await world.stored()
    assert stored is not None and stored.current_risk == (RiskLevel.CRITICAL if before else RiskLevel.NONE)
    await asyncio.sleep(0.1)
    await world.pause(61)
    result = await world.returns(worker)
    assert result.success is True and _lists(result.response_text) is bool(before)
    assert len(await world.uow.sessions.get_by_user(world.uid)) == 1
    assert len(await world.look.get_active_sessions(world.uid)) == 1


async def test_a_session_is_not_ended_before_its_risk_has_a_place(world, monkeypatch) -> None:
    worker = await world.started()
    await world.turn(worker, CRITICAL_TEXT)
    await world.pause(61)
    real, sid = worker._session_store.save_session_cas_merge, world.sid

    async def _only_known(session, *args, **kwargs):
        if session.session_id != sid:
            raise ConnectionError("synthetic")
        return await real(session, *args, **kwargs)
    monkeypatch.setattr(worker._session_store, "save_session_cas_merge", _only_known)
    result = await world.turn(worker)
    assert result.success is True and _lists(result.response_text)
    assert (await world.stored()).current_risk == RiskLevel.CRITICAL and _ended(worker) == []


async def test_a_failure_after_the_removal_is_an_end_all_the_same(world, monkeypatch) -> None:
    """The session is gone and its risk was handed on before that: the caller has to start the next one."""
    worker = await world.started()
    await world.turn(worker, CRITICAL_TEXT)
    await world.pause(61)

    async def _down(*args, **kwargs):
        raise ConnectionError("synthetic")
    with monkeypatch.context() as patch:
        async def _break() -> None:
            patch.setattr(worker._session_store, "save_session_cas_merge", _down)
        _once(worker._session_store, "remove_session", after=_break)
        assert (await world.turn(worker)).error_code == "SESSION_NOT_FOUND"
    await world.again(world.worker())
    assert (await world.stored()).current_risk == RiskLevel.CRITICAL


@pytest.mark.parametrize("always", [True, False], ids=["down", "one-read-fails"])
async def test_no_session_is_ended_by_a_turn_that_could_not_read_it(world, monkeypatch, always) -> None:
    worker = await world.started()
    await world.pause(61)

    async def _down(*args, **kwargs):
        raise ConnectionError("synthetic")
    if always:
        for name in ("get_session", "is_current"):
            monkeypatch.setattr(worker._session_store, name, _down)
    else:
        _at_read(worker._session_store, before=_down)
    result = await world.turn(worker)
    assert result.success is True and "session_store_unavailable" in result.degraded and _ended(worker) == []


async def test_a_stranger_ends_nothing(world) -> None:
    worker = await world.started()
    await world.pause(61)
    result = await worker.process_message(world.sid, uuid4(), NORMAL, [])
    assert result.error_code == "USER_ID_MISMATCH" and await world.stored() is not None and _ended(worker) == []


# ---- Fix round 1: one event for each session that has ended, and none for one that goes on ----

async def _down(*args, **kwargs):
    raise ConnectionError("synthetic")


async def _hangs(*args, **kwargs):
    await asyncio.sleep(60)


async def test_an_end_that_fails_again_and_again_sends_one_event_in_all(world, monkeypatch) -> None:
    worker = await world.started()
    with monkeypatch.context() as patch:
        patch.setattr(worker._session_store, "remove_session", _down)
        for _ in range(3):
            await world.pause(61)
            assert (await world.turn(worker)).success is True
        assert _ended(worker) == []
    await world.pause(61)
    old = world.sid
    await world.returns(worker)
    assert [event.aggregate_id for event in _ended(worker)] == [old]


@pytest.mark.parametrize("text", [None, CRITICAL_TEXT], ids=["calm", "critical"])
async def test_an_end_that_breaks_after_the_removal_still_sends_its_event(world, monkeypatch, text) -> None:
    """The session is gone, so the caller starts the next one. Also a crisis of the last moment is in that one."""
    here, there = await world.started(), world.worker()
    await world.turn(there)
    await world.pause(61)

    async def _crisis() -> None:
        await world.turn(there, text)
    if text:
        _once(here._session_store, "remove_session", before=_crisis)
    old = world.sid
    with monkeypatch.context() as patch:
        patch.setattr(here._session_store, "raise_removed", _down)
        lost = await world.turn(here)
        assert lost.error_code == "SESSION_NOT_FOUND"
    assert [event.aggregate_id for event in _ended(here)] == [old]
    await world.again(world.worker())
    assert (await world.stored()).current_risk == (RiskLevel.CRITICAL if text else RiskLevel.NONE)


async def test_a_slow_bridge_does_not_cost_the_event_of_an_end(world, monkeypatch) -> None:
    worker, sent = await world.started(), []

    async def _bridge(event) -> None:
        await asyncio.sleep(0.4)
        sent.append(event.event_type)
    worker._event_bus.subscribe_all(_bridge)
    await world.pause(61)
    monkeypatch.setattr(service_module, "IDLE_END_SECONDS", 0.2)
    assert (await world.turn(worker)).error_code == "SESSION_NOT_FOUND"
    await asyncio.sleep(0.5)
    assert sent == [EventType.SESSION_ENDED]


async def test_without_a_store_an_idle_end_has_its_event_and_hands_on_the_risk() -> None:
    orch, uid = TherapyOrchestrator(technique_selector=TechniqueSelector(), session_manager=SessionManager(),
                                    llm_client=AnsweringLLM(), event_bus=EventBus()), uuid4()
    sid = (await orch.start_session(uid, uuid4(), {})).session_id
    await orch.process_message(sid, uid, CRITICAL_TEXT, [])
    _shift(orch._session_manager.get_session(sid), timedelta(minutes=61))
    assert (await orch.process_message(sid, uid, NORMAL, [])).error_code == "SESSION_NOT_FOUND"
    assert [event.aggregate_id for event in _ended(orch)] == [sid]
    fresh = (await orch.start_session(uid, uuid4(), {})).session_id
    assert orch._session_manager.get_session(fresh).current_risk == RiskLevel.CRITICAL


@pytest.mark.parametrize("both_remove", [False, True])
async def test_two_messages_at_once_after_a_pause_end_the_session_once(world, monkeypatch, both_remove) -> None:
    worker = await world.started()
    await world.pause(61)
    if both_remove:
        both, remove = asyncio.Barrier(2), worker._session_store.remove_session

        async def _together(*args, **kwargs):
            await both.wait()
            return await remove(*args, **kwargs)
        monkeypatch.setattr(worker._session_store, "remove_session", _together)
    results = await asyncio.gather(world.turn(worker), world.turn(worker))
    assert [r.error_code for r in results] == ["SESSION_NOT_FOUND"] * 2 and len(_ended(worker)) == 1


@pytest.mark.parametrize("when", ["before", "after"])
async def test_an_erasure_during_the_end_leaves_nothing_of_the_user(when) -> None:
    world = _ErasableWorld()  # its stores refuse the rows of an erased user, as the real ones do
    here, there = world.worker(), world.worker()
    sid = await world.session(here)
    await here.process_message(sid, world.uid, CRITICAL_TEXT, [])
    stored = await world.look.get_session(sid)
    _shift(stored, timedelta(minutes=61))
    await world.look._client.set(world.look._session_key(sid), world.look._seal(stored))
    here._session_manager.put_session(stored)

    async def _erase() -> None:
        await world.erase(there)
        _once(here._session_store, "get_active_sessions", before=lambda: asyncio.sleep(0.05))  # it outlasts the request
    _once(here._session_store, "remove_session", **{when: _erase})
    result = await here.process_message(sid, world.uid, NORMAL, [])
    assert result.error_code == "SESSION_NOT_FOUND"
    await asyncio.sleep(0.2)
    assert await world.left() == [] == here._session_manager.get_user_sessions(world.uid)
    assert [e for e in here._event_bus.get_published_events() if e.user_id == world.uid] == []


# ---- Fix round 1: the message that ends the session is not lost with it ----

@pytest.mark.parametrize("who", ["same", "other"])
async def test_a_message_at_risk_that_ends_a_session_is_in_its_record_and_in_the_next_one(world, who) -> None:
    """The caller may not get as far as to send it again."""
    first = await world.started()
    await world.turn(first)
    await world.pause(61)
    worker, old = first if who == "same" else world.worker(), world.sid
    assert (await world.turn(worker, ELEVATED_TEXT)).error_code == "SESSION_NOT_FOUND"
    known = (RiskLevel.ELEVATED, sorted(screen_text(ELEVATED_TEXT).categories))
    record = await world.uow.sessions.get(old)
    assert (record.current_risk, record.safety_flags) == known
    await world.again(world.worker())
    fresh = await world.stored()
    assert (fresh.current_risk, fresh.safety_flags) == known
    assert fresh.checkin_turns_left == 3 and fresh.checkin_until > datetime.now(UTC) + timedelta(minutes=29)


async def test_a_low_message_in_the_watch_starts_the_checkin_of_the_next_session(world, monkeypatch) -> None:
    """D-06: in the watch it counts as ELEVATED, also when it is the message that ends the session."""
    await world.turn(await world.started(), CRITICAL_TEXT)
    await world.pause(61)
    screen = replace(screen_text(NORMAL), level=RiskLevel.LOW)
    monkeypatch.setattr(service_module, "screen_text", lambda text: screen)
    lost = await world.turn(world.worker())
    assert (lost.error_code, lost.risk_level) == ("SESSION_NOT_FOUND", RiskLevel.ELEVATED)
    await world.again(world.worker())
    assert (await world.stored()).checkin_until > datetime.now(UTC) + timedelta(minutes=29)


async def test_a_low_message_counts_for_a_watch_that_came_during_the_end(world, monkeypatch) -> None:
    here, there = await world.started(), world.worker()
    await world.pause(61)

    async def _crisis() -> None:
        await world.turn(there, CRITICAL_TEXT)
    # Only the first message is LOW; the crisis comes after it was screened, and the end finds the session in use.
    low = replace(screen_text(NORMAL), level=RiskLevel.LOW)
    real, seen = service_module.screen_text, iter([low])
    monkeypatch.setattr(service_module, "screen_text", lambda text: next(seen, None) or real(text))
    _once(here, "_end_idle_session", before=_crisis)
    result = await world.turn(here)
    assert result.success is True and result.risk_level == RiskLevel.ELEVATED


# ---- Fix round 1: a session that only a worker knows goes after its risk has a place, as any other ----

async def _only_known_here(world):
    """A session with a crisis, 25 hours old, of which only the copy of this worker is left."""
    worker = await world.started()
    await world.turn(worker, CRITICAL_TEXT)
    await world.pause(25 * 60)
    await world.look._client.flushall()
    return worker


@pytest.mark.parametrize("starts", ["same", "other"])
@pytest.mark.parametrize(("call", "how"), [("get", _down), ("get", _hangs), ("save", _down), ("save", _hangs)],
                         ids=["read-fails", "read-hangs", "write-fails", "write-hangs"])
async def test_a_record_that_fails_does_not_cost_the_next_session_the_risk(
        world, monkeypatch, call, how, starts) -> None:
    worker = await _only_known_here(world)
    copy = worker._session_manager.get_session(world.sid)
    _once(world.uow.sessions, call, before=how)
    began = time.perf_counter()
    lost = await world.turn(worker)
    assert time.perf_counter() - began < 3
    assert lost.error_code == "SESSION_NOT_FOUND" and lost.degraded == ["session_persist_failed"]
    assert worker._session_manager.get_session(world.sid) is copy and _ended(worker) == []
    await world.again(worker if starts == "same" else world.worker())
    fresh = await world.stored()
    assert (fresh.current_risk, fresh.safety_flags) == (RiskLevel.CRITICAL, copy.safety_flags)
    assert fresh.crisis_watch_turns_left == 3 and _lists((await world.turn(world.worker())).response_text)


@pytest.mark.parametrize("broken", ["write-fails", "write-hangs", "all-hangs"])
async def test_such_a_session_stays_until_its_risk_has_a_place(world, monkeypatch, broken) -> None:
    worker = await _only_known_here(world)
    old = world.sid
    monkeypatch.setattr(service_module, "CRISIS_SESSION_STORE_TIMEOUT_SECONDS", 0.4)
    with monkeypatch.context() as patch:
        patch.setattr(worker._session_store, "save_session_cas_merge", _down if broken == "write-fails" else _hangs)
        if broken == "all-hangs":
            patch.setattr(worker._session_store, "get_active_sessions", _hangs)
        lost = await world.turn(worker)
    assert lost.error_code == "SESSION_NOT_FOUND" and lost.degraded == ["session_persist_failed"]
    assert worker._session_manager.get_session(old).current_risk == RiskLevel.CRITICAL
    assert await world.uow.sessions.get(old) is None and not await world.look.is_removed(old)
    await world.again(worker)
    assert (await world.stored()).current_risk == RiskLevel.CRITICAL and watch_runs(
        await world.stored()) is True


async def test_such_a_session_sends_its_event_as_well(world) -> None:
    worker = await _only_known_here(world)
    old = world.sid
    await world.returns(worker)
    record = await world.uow.sessions.get(old)
    [event] = _ended(worker)
    assert event.aggregate_id == old
    assert event.payload["duration_minutes"] == int((record.ended_at - record.started_at).total_seconds() / 60)


async def test_a_crisis_on_such_a_session_waits_no_longer_than_before(world, monkeypatch) -> None:
    worker = await _only_known_here(world)
    monkeypatch.setattr(service_module, "CRISIS_SESSION_STORE_TIMEOUT_SECONDS", 0.6)
    for owner, name in ((world.uow.sessions, "get"), (worker._session_store, "get_active_sessions"),
                        (worker._session_store, "save_session_cas_merge")):
        monkeypatch.setattr(owner, name, _hangs)
    began = time.perf_counter()
    assert await worker._record_refused_turn(world.sid, world.uid, screen_text(CRITICAL_TEXT)) is False
    assert time.perf_counter() - began < 1.2


# ---- Fix round 1: a waiting session belongs to one start only ----

async def _used_elsewhere(world, *, ended: bool = False):
    """``here`` has ended a session at risk. ``there`` has started the waiting one, and its user has talked in it."""
    here, there = await world.started(), world.worker()
    await world.turn(here, CRITICAL_TEXT)
    await world.pause(61)
    await world.turn(here)
    await world.again(there)
    for _ in range(4):
        await world.turn(there)
    if ended:
        assert (await there.end_session(world.sid, world.uid)).success is True
        await world.look._client.flushall()  # hours later also the marker is gone
    [copy] = [s for s in here._session_manager.get_user_sessions(world.uid) if s.session_id == world.sid]
    assert copy.current_phase == SessionPhase.PRE_SESSION and copy.messages == []
    return here


def _break_the_look(worker, how: str) -> None:
    if how == "list-fails":
        _once(worker._session_store, "get_active_sessions", before=_down)
    else:
        _once(worker._session_store, "get_session", before=_down)


@pytest.mark.parametrize("ended", [False, True], ids=["in-use", "ended"])
@pytest.mark.parametrize("how", ["list-fails", "one-read-fails"])
async def test_a_start_that_cannot_look_takes_no_session_of_another_worker(world, how, ended) -> None:
    here = await _used_elsewhere(world, ended=ended)
    used, before = world.sid, await world.stored()
    record = await world.uow.sessions.get(used)
    _break_the_look(here, how)
    await world.again(here)  # another id than the one in use
    fresh = await world.stored()
    assert fresh.current_risk == RiskLevel.CRITICAL and fresh.current_phase == SessionPhase.OPENING
    assert await world.stored(used) == before and await world.uow.sessions.get(used) == record
    if not ended:
        assert [m["role"] for m in before.messages] == ["user", "assistant"] * 4  # with the replies (MVP-206)


@pytest.mark.parametrize("how", ["list-fails", "one-read-fails"])
async def test_an_end_that_cannot_look_writes_into_no_session_of_another_worker(world, how) -> None:
    here = await _used_elsewhere(world)
    used, before = world.sid, await world.stored()
    second = SessionState(user_id=world.uid, treatment_plan_id=before.treatment_plan_id,
                          current_risk=RiskLevel.HIGH, messages=[{"role": "user", "content": NORMAL}])
    _break_the_look(here, how)
    await here._hand_on_risk(second)
    assert await world.stored(used) == before
    [waiting] = [s for s in await world.look.get_active_sessions(world.uid) if s.session_id != used]
    assert (waiting.current_phase, waiting.current_risk) == (SessionPhase.PRE_SESSION, RiskLevel.HIGH)


async def test_a_waiting_session_that_was_removed_meanwhile_is_not_taken(world) -> None:
    """This worker removes it while a start reads it."""
    worker = await world.started()
    await world.turn(worker, CRITICAL_TEXT)
    await world.pause(61)
    await world.turn(worker)
    [waiting] = await world.look.get_active_sessions(world.uid)

    async def _remove() -> None:
        await worker.delete_session(waiting.session_id)
    _at_read(worker._session_store, after=_remove)
    started = await worker.start_session(world.uid, uuid4(), {})
    assert started.success and started.session_id != waiting.session_id


# ---- Fix round 1: a pause of more than a day ----

async def _expire(world, minutes: float) -> None:
    """:meth:`_World.pause`, in which also the keys of the sessions grow older, and go."""
    await world.pause(minutes)
    client = world.look._client
    for key in await client.keys(f"{world.look._settings.key_prefix}*"):
        left = await client.pttl(key) - int(minutes * 60_000)
        await (client.pexpire(key, left) if left > 0 else client.delete(key))


@pytest.mark.parametrize("text", [None, CRITICAL_TEXT], ids=["calm", "critical"])
@pytest.mark.parametrize("who", ["same", "restarted"])
@pytest.mark.parametrize("hours", [25, 7 * 24 + 1])
async def test_a_session_is_ended_after_days_too(world, text, who, hours) -> None:
    """With the default lifetime of the store, THERAPY_SESSION_STORE_SESSION_TTL."""
    worker = await world.started()
    await world.turn(worker, text or NORMAL)
    await _expire(world, hours * 60)
    worker, old = worker if who == "same" else world.worker(), world.sid
    result = await world.returns(worker)
    risk = RiskLevel.CRITICAL if text else RiskLevel.NONE
    assert (await world.uow.sessions.get(old)).current_risk == risk == (await world.stored()).current_risk
    assert _lists(result.response_text) is bool(text) and [e.aggregate_id for e in _ended(worker)] == [old]


# ---- Fix round 2: a look that hangs leaves the time for the write ----

async def test_a_look_that_hangs_leaves_the_time_to_store_the_risk(world) -> None:
    """Only the look for a waiting session hangs: the risk is stored all the same, and the old session has its record."""
    worker = await _only_known_here(world)
    old = world.sid
    _once(worker._session_store, "get_active_sessions", before=_hangs)
    lost = await world.turn(worker)
    assert lost.error_code == "SESSION_NOT_FOUND" and lost.degraded == []
    [waiting] = await world.look.get_active_sessions(world.uid)
    assert (waiting.current_phase, waiting.current_risk) == (SessionPhase.PRE_SESSION, RiskLevel.CRITICAL)
    assert waiting.crisis_watch_turns_left == 3
    assert (await world.uow.sessions.get(old)).current_risk == RiskLevel.CRITICAL


# ---- Fix round 2: the event of an end whose removal was carried out, but not answered ----

def _lose_the_reply(worker, how) -> None:
    """Redis carries the next removal out, and this worker never hears of it."""
    _once(worker._session_store, "remove_session", after=how)


@pytest.mark.parametrize("text", [None, CRITICAL_TEXT], ids=["calm", "critical"])
@pytest.mark.parametrize("look", ["answers", "hangs", "fails"])
async def test_a_removal_whose_reply_hangs_sends_its_event_once(world, monkeypatch, text, look) -> None:
    worker = await world.started()
    await world.turn(worker, text or NORMAL)
    await world.pause(61)
    old, ended_at = world.sid, (await world.stored()).updated_at
    monkeypatch.setattr(service_module, "IDLE_END_SECONDS", 0.2)
    monkeypatch.setattr(service_module, "CRISIS_SESSION_STORE_TIMEOUT_SECONDS", 0.25)

    async def _stall() -> None:
        if look != "answers":
            _once(worker._session_store, "is_removed", before=_down if look == "fails" else _hangs)
        await _hangs()
    _lose_the_reply(worker, _stall)
    result = await world.turn(worker)
    assert result.success is True and _lists(result.response_text) is bool(text)  # the end costs no reply
    await asyncio.sleep(0.5)
    assert [t for t in service_module._bounded_calls if t.get_loop() is asyncio.get_running_loop()] == []
    await world.returns(worker)
    await asyncio.sleep(0.1)
    [event] = _ended(worker)
    record = await world.uow.sessions.get(old)
    assert event.aggregate_id == old and record.ended_at == ended_at
    assert event.payload["duration_minutes"] == int((ended_at - record.started_at).total_seconds() / 60)
    assert (await world.stored()).current_risk == record.current_risk == (RiskLevel.CRITICAL if text else RiskLevel.NONE)


@pytest.mark.parametrize("seconds", [0, 0.2])
async def test_a_removal_whose_reply_is_lost_ends_the_session_at_once(world, seconds) -> None:
    """The connection breaks after the removal: the session is gone, so the caller has to start the next one."""
    worker = await world.started()
    await world.pause(61)
    old = world.sid
    _once(worker._session_store, "is_removed", before=lambda: asyncio.sleep(seconds))
    _lose_the_reply(worker, _down)
    assert (await world.turn(worker)).error_code == "SESSION_NOT_FOUND"
    await world.again(worker)
    assert (await world.turn(worker)).success is True
    assert [event.aggregate_id for event in _ended(worker)] == [old]


async def test_the_look_for_a_removal_does_not_cost_the_correction_of_the_record(world, monkeypatch) -> None:
    worker, corrected = await world.started(), []
    await world.pause(61)
    real = worker._raise_record

    async def _raise(*args, **kwargs):
        corrected.append(await real(*args, **kwargs))
        return corrected[-1]
    monkeypatch.setattr(worker, "_raise_record", _raise)
    monkeypatch.setattr(service_module, "IDLE_END_SECONDS", 0.3)
    _once(worker._session_store, "remove_session", before=_down)
    _once(worker._session_store, "is_removed", before=_hangs)
    assert (await world.turn(worker)).success is True
    assert corrected == [True]


async def test_a_second_message_that_is_late_with_its_removal_sends_no_second_event(world, monkeypatch) -> None:
    """Both have found the session after a pause. One has ended it before the other one gets as far as its removal."""
    worker, removed = await world.started(), asyncio.Event()
    await world.pause(61)

    async def _gone() -> None:
        removed.set()
    _once(worker._session_store, "remove_session", after=_gone)

    async def _late() -> None:
        await removed.wait()
        await asyncio.sleep(0.05)
    _once(world.uow.sessions, "save", before=_late)
    results = await asyncio.gather(world.turn(worker), world.turn(worker))
    await asyncio.sleep(0.1)
    assert [r.error_code for r in results] == ["SESSION_NOT_FOUND"] * 2 and len(_ended(worker)) == 1


@pytest.mark.parametrize("how", [_down, _hangs], ids=["fails", "hangs"])
async def test_a_session_that_only_a_worker_knows_sends_its_event_without_the_reply_too(world, monkeypatch, how) -> None:
    worker = await _only_known_here(world)
    old = world.sid
    monkeypatch.setattr(service_module, "CRISIS_SESSION_STORE_TIMEOUT_SECONDS", 0.4)
    _lose_the_reply(worker, how)
    assert (await world.turn(worker)).error_code == "SESSION_NOT_FOUND"
    await asyncio.sleep(0.5)  # nobody asks for this session again
    assert [event.aggregate_id for event in _ended(worker)] == [old]
    await world.again(world.worker())
    assert (await world.stored()).current_risk == RiskLevel.CRITICAL


@pytest.mark.parametrize("then", ["end", "delete"])
@pytest.mark.parametrize("stored", [True, False], ids=["stored", "not-stored"])
async def test_a_removal_that_never_happened_sends_no_event_of_its_own(world, monkeypatch, then, stored) -> None:
    """The session goes on. Its user then ends it, which has one event, or deletes it, which has none."""
    worker = await world.started()
    await world.pause(61)
    with monkeypatch.context() as patch:
        for name in ["remove_session"] + ["save_session_cas_merge"] * (not stored):
            patch.setattr(worker._session_store, name, _down)
        assert (await world.turn(worker)).success is True
    if then == "end":
        assert (await worker.end_session(world.sid, world.uid)).success is True
    else:
        await worker.delete_session(world.sid)
    await asyncio.sleep(0.1)
    assert [event.aggregate_id for event in _ended(worker)] == [world.sid] * (then == "end")


async def test_a_turn_that_is_stored_after_a_failed_removal_closes_that_end(world, monkeypatch) -> None:
    """Another worker ends the session later on, with an event of its own."""
    here, there = await world.started(), world.worker()
    await world.pause(61)
    with monkeypatch.context() as patch:
        patch.setattr(here._session_store, "remove_session", _down)
        assert (await world.turn(here)).success is True
    assert (await there.end_session(world.sid, world.uid)).success is True
    assert (await world.turn(here)).error_code == "SESSION_NOT_FOUND"
    await asyncio.sleep(0.1)
    assert len(_ended(there)) == 1 and _ended(here) == []


async def test_an_erasure_takes_an_end_without_a_reply_too(monkeypatch) -> None:
    world = _ErasableWorld()
    worker = world.worker()
    sid = await world.session(worker)
    stored = await world.look.get_session(sid)
    _shift(stored, timedelta(minutes=61))
    await world.look._client.set(world.look._session_key(sid), world.look._seal(stored))
    worker._session_manager.put_session(stored)
    with monkeypatch.context() as patch:
        for name in ("remove_session", "save_session_cas_merge"):
            patch.setattr(worker._session_store, name, _down)
        assert (await worker.process_message(sid, world.uid, NORMAL, [])).success is True
    held = [value for value in vars(worker).values() if isinstance(value, dict) and value is not worker._erased_users]
    assert any(str(world.uid) in repr(value) for value in held)
    await world.erase(worker)
    assert not any(str(world.uid) in repr(value) for value in held)
    assert (await worker.process_message(sid, world.uid, NORMAL, [])).error_code == "SESSION_NOT_FOUND"
    await asyncio.sleep(0.1)
    assert _ended(worker) == [] and await world.left() == []
