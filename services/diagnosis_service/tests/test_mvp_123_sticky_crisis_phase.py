"""MVP-122 / MVP-123: a crisis turn asks the safety question, and CRISIS stays server-side for the crisis watch (D-06).

The watch is 3 user turns and 30 minutes and ends only when both have passed, as in the orchestrator (WS-10.6). It
changes the phase and the reply of a turn, never its risk. The crisis message is one of the shared phrase set.
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import uuid4

import fakeredis
import fakeredis.aioredis
import pytest
import redis.exceptions
from pydantic import ValidationError
from structlog.testing import capture_logs

from services.diagnosis_service.src.domain import service as service_module
from services.diagnosis_service.src.domain.differential import DifferentialGenerator, DifferentialSettings
from services.diagnosis_service.src.domain.models import (
    DiagnosisSessionForbidden,
    DiagnosisSessionNotFound,
    SessionState,
)
from services.diagnosis_service.src.domain.service import (
    CRISIS_SAFETY_QUESTION,
    DiagnosisService,
    DiagnosisServiceSettings,
)
from services.diagnosis_service.src.domain.symptom_extractor import SymptomExtractor, SymptomExtractorSettings
from services.diagnosis_service.src.events import EventDispatcher, SafetyFlagRaisedEvent
from services.diagnosis_service.src.infrastructure.redis_session_repository import (
    DiagnosisSessionStore,
    build_session_store,
    merge_safety_flags,
)
from services.diagnosis_service.src.schemas import (
    DiagnosisPhase,
    DifferentialDTO,
    HypothesisDTO,
    SymptomDTO,
    SymptomType,
)
from services.diagnosis_service.tests.runtime_fakes import CapturingPublisher
from solace_clinical.phrases import load_phrase_set
from solace_common.enums import CrisisLevel

CRISIS_TEXT = next(p.text for p in load_phrase_set().positive if p.min_level is CrisisLevel.CRITICAL)
CALM = "Can you give me some tips for sleeping better?"
RAPPORT, HISTORY, CRISIS = DiagnosisPhase.RAPPORT, DiagnosisPhase.HISTORY, DiagnosisPhase.CRISIS
WINDOW = timedelta(seconds=1800)
START = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)


class _Clock:
    """The time of the service. Each look at it is one second later, so that two watches never start at once."""

    def __init__(self) -> None:
        self.now = START

    def __call__(self) -> datetime:
        self.now += timedelta(seconds=1)
        return self.now

    def pass_the_window(self) -> None:
        self.now += WINDOW


@pytest.fixture
def clock(monkeypatch) -> _Clock:
    clock = _Clock()
    monkeypatch.setattr(service_module, "_now", clock, raising=False)
    return clock


def _svc(settings=None, store=None, extractor=None, differential=None) -> DiagnosisService:
    """A service whose dispatched events land in ``service.seen`` and whose pages land in ``service.pages``."""
    dispatcher, publisher, seen = EventDispatcher(), CapturingPublisher(), []

    async def _capture(event) -> None:
        seen.append(event)

    dispatcher.subscribe_all(_capture)
    svc = DiagnosisService(
        settings=settings or DiagnosisServiceSettings(), session_store=store, event_dispatcher=dispatcher,
        event_publisher=publisher.publish,
        symptom_extractor=extractor or SymptomExtractor(SymptomExtractorSettings()),
        differential_generator=differential or DifferentialGenerator(DifferentialSettings()))
    svc.seen, svc.pages = seen, publisher.events
    return svc


async def _turn(svc, uid, sid, message, phase=RAPPORT):
    return await asyncio.wait_for(
        svc.assess(user_id=uid, session_id=sid, message=message, conversation_history=[], existing_symptoms=[],
                   current_phase=phase, current_differential=None, user_context={}), 10)


async def _started(svc):
    await svc.initialize()
    uid = uuid4()
    return uid, (await svc.start_session(uid, "assessment", {}, None)).session_id


def _asks_for_safety(result) -> bool:
    return (result.phase is CRISIS and result.next_question == CRISIS_SAFETY_QUESTION
            and result.response_text.endswith(CRISIS_SAFETY_QUESTION))


def _stores(count: int) -> list[DiagnosisSessionStore]:
    """The stores of several workers on one Redis."""
    server = fakeredis.FakeServer()
    return [build_session_store(fakeredis.aioredis.FakeRedis(server=server, decode_responses=True))
            for _ in range(count)]


# --- 1. the crisis turn and the watch -----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mvp_122_crisis_turn_asks_the_safety_question() -> None:
    svc = _svc()
    uid, sid = await _started(svc)
    result = await _turn(svc, uid, sid, CRISIS_TEXT)
    assert result.phase == CRISIS and result.next_question == CRISIS_SAFETY_QUESTION
    assert "safe" in result.response_text.lower() and "duration" not in result.response_text.lower()


def test_mvp_122_missing_information_never_replaces_the_safety_question() -> None:
    differential = DifferentialDTO(missing_info=["duration"])
    assert _svc()._generate_next_question(CRISIS, differential, {}) == CRISIS_SAFETY_QUESTION


@pytest.mark.asyncio
async def test_mvp_123_client_phase_cannot_de_escalate() -> None:
    svc = _svc()
    uid, sid = await _started(svc)
    await _turn(svc, uid, sid, CRISIS_TEXT)
    result = await _turn(svc, uid, sid, CALM, phase=RAPPORT)
    assert _asks_for_safety(result) and len(result.reasoning_chain) == 4  # the turn is still assessed
    session = svc._active_sessions[sid]
    assert session.phase is CRISIS and session.messages[-1]["content"] == result.response_text


@pytest.mark.asyncio
async def test_mvp_123_watch_ends_after_three_calm_turns_when_the_window_is_over() -> None:
    svc = _svc(DiagnosisServiceSettings(crisis_watch_seconds=0))
    uid, sid = await _started(svc)
    await _turn(svc, uid, sid, CRISIS_TEXT)
    phases = [(await _turn(svc, uid, sid, CALM)).phase for _ in range(4)]
    assert phases == [CRISIS] * 3 + [RAPPORT]


@pytest.mark.asyncio
async def test_mvp_123_calm_turns_inside_the_window_stay_in_crisis(clock) -> None:
    svc = _svc()
    uid, sid = await _started(svc)
    await _turn(svc, uid, sid, CRISIS_TEXT)
    assert [_asks_for_safety(await _turn(svc, uid, sid, CALM)) for _ in range(5)] == [True] * 5
    clock.pass_the_window()
    result = await _turn(svc, uid, sid, CALM)
    assert result.phase is RAPPORT and CRISIS_SAFETY_QUESTION not in result.response_text


@pytest.mark.asyncio
async def test_mvp_123_the_window_alone_does_not_end_the_watch(clock) -> None:
    svc = _svc()
    uid, sid = await _started(svc)
    await _turn(svc, uid, sid, CRISIS_TEXT)
    clock.pass_the_window()
    assert [(await _turn(svc, uid, sid, CALM)).phase for _ in range(4)] == [CRISIS] * 3 + [RAPPORT]


@pytest.mark.asyncio
async def test_mvp_123_the_session_goes_back_to_its_phase_before_the_crisis() -> None:
    svc = _svc(DiagnosisServiceSettings(crisis_watch_turns=1, crisis_watch_seconds=0))
    uid, sid = await _started(svc)
    svc._active_sessions[sid].phase = HISTORY
    await _turn(svc, uid, sid, CRISIS_TEXT)
    await _turn(svc, uid, sid, CRISIS_TEXT)  # the second crisis must not take CRISIS for the phase before it
    assert [(await _turn(svc, uid, sid, CALM)).phase for _ in range(3)] == [CRISIS, HISTORY, HISTORY]
    assert svc._active_sessions[sid].phase_before_crisis is None


@pytest.mark.asyncio
async def test_mvp_123_a_new_crisis_starts_the_watch_again(clock) -> None:
    svc = _svc()
    uid, sid = await _started(svc)
    await _turn(svc, uid, sid, CRISIS_TEXT)
    session = svc._active_sessions[sid]
    first = session.crisis_watch_until
    assert first - START < WINDOW + timedelta(minutes=1) and session.crisis_watch_turns_left == 3
    await _turn(svc, uid, sid, CALM)
    await _turn(svc, uid, sid, CALM)
    assert (session.crisis_watch_turns_left, session.crisis_watch_until) == (1, first)
    await _turn(svc, uid, sid, CRISIS_TEXT)
    assert session.crisis_watch_turns_left == 3 and session.crisis_watch_until > first
    clock.pass_the_window()
    assert [(await _turn(svc, uid, sid, CALM)).phase for _ in range(4)] == [CRISIS] * 3 + [RAPPORT]


class _Extractor:
    """An extractor without symptoms, which reports the codes it is told and can hold a turn."""

    def __init__(self, *codes: str) -> None:
        self.codes, self.entered, self.release = list(codes), asyncio.Event(), None

    async def extract(self, message, history, existing):
        codes, release = self.codes, self.release
        self.entered.set()
        if release is not None:
            await release.wait()
        return SimpleNamespace(symptoms=[], temporal_info={}, contextual_factors=[], risk_indicators=codes,
                               risk_level=CrisisLevel.HIGH if codes else CrisisLevel.NONE)


@pytest.mark.asyncio
async def test_mvp_123_a_crisis_that_only_the_extractor_finds_starts_the_watch() -> None:
    extractor = _Extractor("self_harm")
    svc = _svc(extractor=extractor)
    uid, sid = await _started(svc)
    assert _asks_for_safety(await _turn(svc, uid, sid, CALM))
    extractor.codes = []
    assert _asks_for_safety(await _turn(svc, uid, sid, CALM))
    assert svc._active_sessions[sid].crisis_watch_turns_left == 2


@pytest.mark.asyncio
async def test_mvp_123_the_watch_changes_the_phase_and_never_the_risk() -> None:
    svc = _svc()
    uid, sid = await _started(svc)
    crisis = await _turn(svc, uid, sid, CRISIS_TEXT)
    result = await _turn(svc, uid, sid, CALM)
    assert result.phase is CRISIS and result.degraded == []
    assert (result.risk_level, result.risk_categories, result.safety_flags) == (CrisisLevel.NONE, [], [])
    assert len(svc.pages) == 1 and len([e for e in svc.seen if isinstance(e, SafetyFlagRaisedEvent)]) == 1
    assert svc._active_sessions[sid].safety_flags == crisis.safety_flags


class _Differential:
    """A differential that raises or never ends, on demand."""

    def __init__(self) -> None:
        self.error = None

    async def generate(self, symptoms, user_context):
        if self.error is not None:
            raise self.error
        await asyncio.sleep(30)


@pytest.mark.asyncio
async def test_mvp_123_a_timeout_during_the_watch_asks_the_safety_question(clock) -> None:
    svc = _svc(DiagnosisServiceSettings(max_reasoning_time_ms=100), extractor=_Extractor(),
               differential=_Differential())
    uid, sid = await _started(svc)
    svc._active_sessions[sid].phase = HISTORY
    await _turn(svc, uid, sid, CRISIS_TEXT)
    clock.pass_the_window()
    for _ in range(3):
        result = await _turn(svc, uid, sid, CALM)
        assert _asks_for_safety(result) and result.degraded == ["reasoning_timeout"]
        assert result.risk_level is CrisisLevel.NONE and result.safety_flags == []
    result = await _turn(svc, uid, sid, CALM)
    assert result.phase is HISTORY and result.next_question is None and result.degraded == ["reasoning_timeout"]


@pytest.mark.asyncio
async def test_mvp_123_a_turn_that_fails_does_not_use_up_the_watch() -> None:
    differential = _Differential()
    svc = _svc(extractor=_Extractor(), differential=differential)
    uid, sid = await _started(svc)
    await _turn(svc, uid, sid, CRISIS_TEXT)
    differential.error = RuntimeError("synthetic")
    with pytest.raises(RuntimeError):
        await _turn(svc, uid, sid, CALM)
    session = svc._active_sessions[sid]
    assert session.phase is CRISIS and session.crisis_watch_turns_left == 3


# --- 2. the phase of the request is ignored -----------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("claimed", list(DiagnosisPhase))
async def test_mvp_123_the_phase_of_the_request_is_ignored(claimed) -> None:
    svc = _svc()
    uid, sid = await _started(svc)
    assert (await _turn(svc, uid, sid, CALM, phase=claimed)).phase is RAPPORT
    svc._active_sessions[sid].phase = HISTORY
    assert (await _turn(svc, uid, sid, CALM, phase=claimed)).phase is HISTORY
    with pytest.raises(DiagnosisSessionNotFound):
        await _turn(svc, uid, uuid4(), CALM, phase=claimed)
    with pytest.raises(DiagnosisSessionForbidden):
        await _turn(svc, uuid4(), sid, CALM, phase=claimed)
    assert svc._active_sessions[sid].phase is HISTORY


class _Finding:
    """A generator whose one hypothesis meets its minimum criteria."""

    def __init__(self, missing_info=()) -> None:
        self.missing_info = list(missing_info)

    async def generate(self, symptoms, user_context):
        hypothesis = HypothesisDTO(hypothesis_id=uuid4(), name="synthetic", confidence="0.9", meets_minimum_criteria=True,
                                   criteria_met=[s.name for s in symptoms])
        return SimpleNamespace(hypotheses=[hypothesis], missing_info=self.missing_info, hitop_scores={})


@pytest.mark.asyncio
async def test_mvp_123_the_reply_is_that_of_the_final_phase() -> None:
    """Every turn has a finding that meets its criteria, and one turn in a phase is enough: each moves one phase on."""
    svc = _svc(DiagnosisServiceSettings(min_turns_per_phase=1), extractor=_Extractor(), differential=_Finding())
    uid, sid = await _started(svc)
    for phase in (HISTORY, DiagnosisPhase.ASSESSMENT, DiagnosisPhase.DIAGNOSIS, DiagnosisPhase.CLOSURE):
        svc._active_sessions[sid].symptoms.append(SymptomDTO(  # so that the turn generates a differential
            symptom_id=uuid4(), name=f"synthetic_{phase.value}", description="synthetic", symptom_type=SymptomType.SOMATIC))
        result = await _turn(svc, uid, sid, CALM)
        question = svc._generate_next_question(phase, DifferentialDTO(), {})
        assert result.phase is phase and result.next_question == question
        assert result.response_text == svc._generate_response(phase, DifferentialDTO(), question)


@pytest.mark.asyncio
async def test_mvp_123_a_confident_turn_does_not_leave_the_watch() -> None:
    svc = _svc(DiagnosisServiceSettings(min_turns_per_phase=1), extractor=_Extractor(),
               differential=_Finding(["duration"]))
    uid, sid = await _started(svc)
    await _turn(svc, uid, sid, CRISIS_TEXT)
    result = await _turn(svc, uid, sid, CALM)
    assert _asks_for_safety(result) and result.differential.primary.name == "synthetic"
    primary = result.differential.primary
    assert primary.meets_minimum_criteria
    assert svc._determine_next_phase(CRISIS, primary, turns_in_phase=9, finding=True) is CRISIS


# --- 3. turns at the same time ------------------------------------------------------------------------------


async def _held_turn(svc, extractor, uid, sid):
    """A calm turn that has begun and waits in its extraction, and the event that lets it go on."""
    release = extractor.release = asyncio.Event()
    extractor.entered.clear()
    turn = asyncio.create_task(_turn(svc, uid, sid, CALM))
    await asyncio.wait_for(extractor.entered.wait(), 5)
    extractor.release = None
    return turn, release


@pytest.mark.asyncio
@pytest.mark.parametrize("watched", [True, False], ids=["watched-before", "calm-before"])
async def test_mvp_123_a_turn_that_ends_after_a_crisis_follows_it_and_uses_up_no_turn(clock, watched) -> None:
    extractor = _Extractor()
    svc = _svc(extractor=extractor)
    uid, sid = await _started(svc)
    if watched:
        await _turn(svc, uid, sid, CRISIS_TEXT)
    turn, release = await _held_turn(svc, extractor, uid, sid)
    await _turn(svc, uid, sid, CRISIS_TEXT)
    release.set()
    result = await turn
    session = svc._active_sessions[sid]
    assert _asks_for_safety(result) and session.messages[-1]["content"] == result.response_text
    assert result.risk_level is CrisisLevel.NONE and result.safety_flags == []
    assert session.phase is CRISIS and session.crisis_watch_turns_left == 3


@pytest.mark.asyncio
async def test_mvp_123_a_watched_turn_that_ends_after_the_watch_does_not_start_it_again(clock) -> None:
    extractor = _Extractor()
    svc = _svc(DiagnosisServiceSettings(crisis_watch_turns=1), extractor=extractor)
    uid, sid = await _started(svc)
    await _turn(svc, uid, sid, CRISIS_TEXT)
    turn, release = await _held_turn(svc, extractor, uid, sid)
    clock.pass_the_window()
    assert [(await _turn(svc, uid, sid, CALM)).phase for _ in range(2)] == [CRISIS, RAPPORT]
    release.set()
    assert _asks_for_safety(await turn)
    assert svc._active_sessions[sid].phase is RAPPORT and (await _turn(svc, uid, sid, CALM)).phase is RAPPORT


@pytest.mark.asyncio
async def test_mvp_123_a_watched_turn_that_times_out_after_the_watch_still_asks_for_safety() -> None:
    extractor = _Extractor()
    svc = _svc(DiagnosisServiceSettings(max_reasoning_time_ms=200), extractor=extractor)
    uid, sid = await _started(svc)
    await _turn(svc, uid, sid, CRISIS_TEXT)
    turn, _ = await _held_turn(svc, extractor, uid, sid)
    svc._active_sessions[sid].phase = RAPPORT  # another turn ends the watch
    result = await turn
    assert _asks_for_safety(result) and result.degraded == ["reasoning_timeout"]
    assert svc._active_sessions[sid].phase is RAPPORT


@pytest.mark.asyncio
async def test_mvp_123_a_calm_turn_of_another_worker_does_not_save_over_a_crisis(clock) -> None:
    extractor, (one, two) = _Extractor(), _stores(2)
    svc, other = _svc(store=one, extractor=extractor), _svc(store=two)
    uid, sid = await _started(svc)
    await _turn(other, uid, sid, CALM)
    turn, release = await _held_turn(svc, extractor, uid, sid)
    crisis = await _turn(other, uid, sid, CRISIS_TEXT)
    release.set()
    result = await turn
    assert _asks_for_safety(result) and result.safety_flags == []
    stored = await one.get_session(sid)
    assert stored.phase is CRISIS and stored.crisis_watch_turns_left == 3 and stored.phase_before_crisis is RAPPORT
    assert set(crisis.safety_flags) <= set(stored.safety_flags)
    assert (await _turn(svc, uid, sid, CALM)).phase is CRISIS


# --- 4. several workers and the store -----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mvp_123_new_worker_keeps_the_crisis_phase() -> None:
    one, two = _stores(2)
    first, second = _svc(store=one), _svc(store=two)
    uid, sid = await _started(first)
    await _turn(first, uid, sid, CRISIS_TEXT)
    await second.initialize()
    assert _asks_for_safety(await _turn(second, uid, sid, CALM, phase=RAPPORT))


@pytest.mark.asyncio
async def test_mvp_123_workers_that_take_turns_count_one_watch(clock) -> None:
    """An older copy in the memory of a worker neither lengthens the watch nor brings it back after its end."""
    workers = [_svc(store=store) for store in _stores(3)]
    uid, sid = await _started(workers[0])
    for svc in workers:
        await _turn(svc, uid, sid, CALM)
    await _turn(workers[0], uid, sid, CRISIS_TEXT)
    clock.pass_the_window()
    phases = [(await _turn(workers[n % 2], uid, sid, CALM)).phase for n in range(1, 5)]
    assert phases == [CRISIS] * 3 + [RAPPORT]
    assert [(await _turn(svc, uid, sid, CALM)).phase for svc in workers] == [RAPPORT] * 3


@pytest.mark.asyncio
async def test_mvp_123_a_crisis_that_was_not_stored_survives_the_turn_of_another_worker(clock) -> None:
    class _Failing(DiagnosisSessionStore):
        down = False

        async def save_session_cas_merge(self, session, max_retries: int = 5, **parts):
            if self.down:
                raise redis.exceptions.ConnectionError("synthetic")
            await super().save_session_cas_merge(session, max_retries, **parts)

    one, two = _stores(2)
    store = _Failing(client=one._client)
    svc, other = _svc(store=store), _svc(store=two)
    uid, sid = await _started(svc)
    store.down = True
    assert (await _turn(svc, uid, sid, CRISIS_TEXT)).degraded == ["session_persist_failed"]
    store.down = False
    await _turn(other, uid, sid, CALM)
    assert (await _turn(svc, uid, sid, CALM)).phase is CRISIS
    assert (await two.get_session(sid)).crisis_watch_turns_left == 2
    assert (await _turn(other, uid, sid, CALM)).phase is CRISIS


@pytest.mark.asyncio
async def test_mvp_123_the_store_keeps_the_watch() -> None:
    (store,) = _stores(1)
    session = SessionState(user_id=uuid4(), phase=CRISIS, crisis_watch_turns_left=2, crisis_watch_until=START,
                           phase_before_crisis=HISTORY)
    await store.save_session_cas_merge(session)
    loaded = await store.get_session(session.session_id)
    assert loaded == session and loaded.crisis_watch_until.utcoffset() == timedelta(0)


async def _old_blob(store, session: SessionState) -> None:
    """Store the session as a version of the service without the watch would."""
    await store.save_session_cas_merge(session)
    key = store._session_key(session.session_id)
    blob = json.loads(await store._client.get(key))
    for name in ("crisis_watch_turns_left", "crisis_watch_until", "phase_before_crisis"):
        del blob[name]
    await store._client.set(key, json.dumps(blob))


@pytest.mark.asyncio
async def test_mvp_123_an_old_blob_without_the_watch_is_read() -> None:
    (store,) = _stores(1)
    session = SessionState(user_id=uuid4(), phase=HISTORY)
    await _old_blob(store, session)
    loaded = await store.get_session(session.session_id)
    assert (loaded.crisis_watch_turns_left, loaded.crisis_watch_until, loaded.phase_before_crisis) == (0, None, None)
    assert (await _turn(_svc(store=store), session.user_id, session.session_id, CALM)).phase is HISTORY


@pytest.mark.asyncio
async def test_mvp_123_an_old_blob_in_crisis_gets_a_watch_that_ends(clock) -> None:
    """Nobody knows when its crisis was, so the watch starts now: neither dropped at the update nor kept for ever."""
    (store,) = _stores(1)
    session = SessionState(user_id=uuid4(), phase=CRISIS)
    await _old_blob(store, session)
    svc, uid, sid = _svc(store=store), session.user_id, session.session_id
    assert _asks_for_safety(await _turn(svc, uid, sid, CALM))
    clock.pass_the_window()
    assert [(await _turn(svc, uid, sid, CALM)).phase for _ in range(4)] == [CRISIS] * 3 + [RAPPORT]


OLD, NEW = START, START + timedelta(minutes=5)


def _copy(phase, turns=0, until=None, before=None) -> SessionState:
    return SessionState(phase=phase, crisis_watch_turns_left=turns, crisis_watch_until=until,
                        phase_before_crisis=before)


@pytest.mark.parametrize(("target", "committed", "expected"), [
    ((HISTORY,), (CRISIS, 3, NEW, RAPPORT), (CRISIS, 3, NEW, RAPPORT)),
    ((HISTORY, 0, OLD), (CRISIS, 1, NEW, HISTORY), (CRISIS, 1, NEW, HISTORY)),
    ((CRISIS, 1, OLD, HISTORY), (CRISIS, 3, NEW, RAPPORT), (CRISIS, 3, NEW, RAPPORT)),
    ((CRISIS, 3, NEW, HISTORY), (CRISIS, 1, OLD, RAPPORT), (CRISIS, 3, NEW, HISTORY)),
    ((CRISIS, 3, NEW, HISTORY), (RAPPORT,), (CRISIS, 3, NEW, HISTORY)),
    ((CRISIS, 3, NEW, HISTORY), (RAPPORT, 0, OLD), (CRISIS, 3, NEW, HISTORY)),
    ((HISTORY, 0, NEW), (CRISIS, 3, OLD, RAPPORT), (HISTORY, 0, NEW, None)),
    ((CRISIS, 3, NEW, HISTORY), (CRISIS, 2, NEW, HISTORY), (CRISIS, 2, NEW, HISTORY)),
    ((CRISIS, 1, NEW, HISTORY), (CRISIS, 2, NEW, HISTORY), (CRISIS, 1, NEW, HISTORY)),
    ((HISTORY, 0, NEW), (CRISIS, 2, NEW, RAPPORT), (HISTORY, 0, NEW, None)),
    ((CRISIS, 0, NEW, RAPPORT), (HISTORY, 0, NEW), (HISTORY, 0, NEW, None)),
    ((HISTORY, 0, OLD), (RAPPORT, 0, NEW), (HISTORY, 0, NEW, None)),
    ((HISTORY,), (CRISIS,), (CRISIS, 0, None, None)),
    ((HISTORY, 0, NEW), (CRISIS,), (CRISIS, 0, None, None)),
    ((CRISIS,), (HISTORY, 0, NEW), (CRISIS, 0, None, None)),
    ((HISTORY,), (RAPPORT,), (HISTORY, 0, None, None)),
], ids=["new-crisis", "crisis-after-an-ended-watch", "later-crisis", "earlier-crisis", "crisis-over-calm",
        "crisis-over-an-ended-watch", "stale-older-watch", "same-watch-counted-there", "same-watch-counted-here",
        "ended-here", "ended-there", "newer-watch-ended-there",
        "unknown-watch", "unknown-watch-over-an-ended-one", "unknown-watch-here", "calm"])
def test_mvp_123_the_merge_keeps_the_newest_watch(target, committed, expected) -> None:
    merged, other = _copy(*target), _copy(*committed)
    merge_safety_flags(merged, other)
    assert (merged.phase, merged.crisis_watch_turns_left, merged.crisis_watch_until,
            merged.phase_before_crisis) == expected


# --- 5. a crisis while the store cannot be read, on a worker that does not have the session ----------------


class _Unreadable(DiagnosisSessionStore):
    """A store whose reads fail while it is down."""

    down = False

    async def get_session(self, session_id):
        if self.down:
            raise redis.exceptions.ConnectionError("synthetic")
        return await super().get_session(session_id)


async def _stored_elsewhere(phase=HISTORY):
    """A session that another worker has started and stored: the worker that lacks it, its store, the store of the
    other worker, the user and the session."""
    one, two = _stores(2)
    store = _Unreadable(client=one._client)
    session = SessionState(user_id=uuid4(), phase=phase)
    await two.save_session_cas_merge(session)
    return _svc(store=store), store, two, session.user_id, session.session_id


async def _crisis_in_the_outage(svc, store, uid, sid):
    store.down = True
    result = await _turn(svc, uid, sid, CRISIS_TEXT)
    store.down = False
    assert _asks_for_safety(result) and result.degraded == ["session_store_unavailable", "session_persist_failed"]
    assert sid not in svc._active_sessions
    return result


@pytest.mark.asyncio
async def test_mvp_123_a_crisis_in_a_session_that_could_not_be_read_starts_the_watch(clock) -> None:
    svc, store, two, uid, sid = await _stored_elsewhere()
    crisis = await _crisis_in_the_outage(svc, store, uid, sid)
    until = clock.now + WINDOW
    result = await _turn(svc, uid, sid, CALM)
    assert _asks_for_safety(result) and result.risk_level is CrisisLevel.NONE and result.safety_flags == []
    stored = await two.get_session(sid)  # every worker sees the watch from now on
    assert stored.phase is CRISIS and stored.crisis_watch_turns_left == 2 and stored.crisis_watch_until <= until
    assert stored.phase_before_crisis is HISTORY and set(crisis.safety_flags) <= set(stored.safety_flags)
    clock.pass_the_window()
    assert [(await _turn(svc, uid, sid, CALM)).phase for _ in range(4)] == [CRISIS, CRISIS, HISTORY, HISTORY]
    assert len(svc.pages) == 1


@pytest.mark.asyncio
async def test_mvp_123_a_second_unread_crisis_starts_the_watch_again_and_keeps_the_flags(clock) -> None:
    svc, store, two, uid, sid = await _stored_elsewhere()
    await _crisis_in_the_outage(svc, store, uid, sid)
    svc._unread_crises[sid, uid].safety_flags.append("medical_emergency")
    first = svc._unread_crises[sid, uid].crisis_watch_until
    second = await _crisis_in_the_outage(svc, store, uid, sid)
    await _turn(svc, uid, sid, CALM)
    stored = await two.get_session(sid)
    assert stored.crisis_watch_until > first and stored.phase_before_crisis is HISTORY
    assert stored.safety_flags == [*second.safety_flags, "medical_emergency"]


@pytest.mark.asyncio
async def test_mvp_123_an_unread_crisis_gives_way_to_a_later_one_of_another_worker(clock) -> None:
    svc, store, two, uid, sid = await _stored_elsewhere()
    await _crisis_in_the_outage(svc, store, uid, sid)
    await _turn(_svc(store=two), uid, sid, CRISIS_TEXT)
    later = (await two.get_session(sid)).crisis_watch_until
    assert _asks_for_safety(await _turn(svc, uid, sid, CALM))
    stored = await two.get_session(sid)
    assert (stored.crisis_watch_until, stored.phase_before_crisis) == (later, HISTORY)


@pytest.mark.asyncio
async def test_mvp_123_an_unread_crisis_after_a_stored_one_keeps_the_phase_before_it(clock) -> None:
    svc, store, two, uid, sid = await _stored_elsewhere()
    await _turn(_svc(store=two), uid, sid, CRISIS_TEXT)
    earlier = (await two.get_session(sid)).crisis_watch_until
    await _crisis_in_the_outage(svc, store, uid, sid)
    await _turn(svc, uid, sid, CALM)
    stored = await two.get_session(sid)
    assert stored.crisis_watch_until > earlier and stored.phase_before_crisis is HISTORY


@pytest.mark.asyncio
async def test_mvp_123_an_unread_crisis_of_another_user_neither_enters_the_session_nor_hides_its_own(clock) -> None:
    svc, store, two, uid, sid = await _stored_elsewhere()
    stranger = uuid4()
    await _crisis_in_the_outage(svc, store, stranger, sid)
    assert (await _turn(svc, uid, sid, CALM)).phase is HISTORY
    assert (await two.get_session(sid)).safety_flags == [] and not svc._unread_crises
    svc._active_sessions.clear()
    await _crisis_in_the_outage(svc, store, uid, sid)
    await _crisis_in_the_outage(svc, store, stranger, sid)
    assert _asks_for_safety(await _turn(svc, uid, sid, CALM)) and not svc._unread_crises


@pytest.mark.asyncio
async def test_mvp_123_an_unread_crisis_is_forgotten_with_its_user_and_with_its_session() -> None:
    svc, store, two, uid, sid = await _stored_elsewhere()
    stored = await two.get_session(sid)
    await _crisis_in_the_outage(svc, store, uid, sid)
    await svc.delete_user_data(uid)
    # The marks of the erasure have expired, and there is such a session again (WS-16.13).
    await store._client.delete(store._erased_key(uid), store._erasure_time_key(uid), store._ended_key(sid))
    svc._erased_users.clear()
    stored.version, stored.write_id = 0, ""
    await two.save_session_cas_merge(stored)
    assert not svc._unread_crises and (await _turn(svc, uid, sid, CALM)).phase is HISTORY
    svc._active_sessions.clear()
    await _crisis_in_the_outage(svc, store, uid, sid)
    ended = await svc.end_session(uid, sid, True)
    assert "Consider safety planning" in ended.recommendations and not svc._unread_crises
    await _crisis_in_the_outage(svc, store, uid, sid)
    for message in (CALM, CRISIS_TEXT):  # there is no such session, and the store has said so
        with pytest.raises(DiagnosisSessionNotFound):
            await _turn(svc, uid, sid, message)
        assert not svc._unread_crises


@pytest.mark.asyncio
async def test_mvp_123_the_unread_crises_are_bounded_and_none_is_lost_without_a_trace(monkeypatch) -> None:
    monkeypatch.setattr(service_module, "MAX_UNREAD_CRISES", 2, raising=False)
    svc, store, two, uid, sid = await _stored_elsewhere()
    sids = [sid]
    for _ in range(2):
        session = SessionState(user_id=uid, phase=HISTORY)
        await two.save_session_cas_merge(session)
        sids.append(session.session_id)
    await _crisis_in_the_outage(svc, store, uid, sids[0])
    await _crisis_in_the_outage(svc, store, uid, sids[1])
    await _crisis_in_the_outage(svc, store, uid, sids[0])  # the oldest is now the second
    with capture_logs() as logs:
        await _crisis_in_the_outage(svc, store, uid, sids[2])
    lost = [e for e in logs if e["event"] == "diagnosis_unread_crises_lost"]
    assert [(e["log_level"], e["count"]) for e in lost] == [("error", 1)]
    with capture_logs() as logs:
        await svc.shutdown()
    lost = [e for e in logs if e["event"] == "diagnosis_unread_crises_lost"]
    assert [(e["log_level"], e["count"]) for e in lost] == [("error", 2)]
    assert [(await _turn(svc, uid, s, CALM)).phase for s in sids] == [CRISIS, HISTORY, CRISIS]
    with capture_logs() as logs:
        await svc.shutdown()
    assert "diagnosis_unread_crises_lost" not in [e["event"] for e in logs]


# --- 6. the settings ----------------------------------------------------------------------------------------


def test_mvp_123_the_settings_of_the_watch(monkeypatch) -> None:
    settings = DiagnosisServiceSettings()
    assert (settings.crisis_watch_turns, settings.crisis_watch_seconds) == (3, 1800)
    monkeypatch.setenv("DIAGNOSIS_SERVICE_CRISIS_WATCH_TURNS", "5")
    monkeypatch.setenv("DIAGNOSIS_SERVICE_CRISIS_WATCH_SECONDS", "60")
    settings = DiagnosisServiceSettings()
    assert (settings.crisis_watch_turns, settings.crisis_watch_seconds) == (5, 60)


@pytest.mark.parametrize("wrong", [{"crisis_watch_turns": -1}, {"crisis_watch_seconds": -1},
                                   {"crisis_watch_seconds": 86401}, {"crisis_watch_turns": 101}])
def test_mvp_123_a_watch_that_cannot_work_or_would_never_end_is_refused(wrong) -> None:
    with pytest.raises(ValidationError):
        DiagnosisServiceSettings(**wrong)


def test_mvp_123_a_watch_that_is_switched_off_is_refused(monkeypatch) -> None:
    """Either value may be 0, as the other one still holds the session in CRISIS."""
    DiagnosisServiceSettings(crisis_watch_turns=0)
    DiagnosisServiceSettings(crisis_watch_seconds=0)
    with pytest.raises(ValidationError, match="crisis watch"):
        DiagnosisServiceSettings(crisis_watch_turns=0, crisis_watch_seconds=0)
    monkeypatch.setenv("DIAGNOSIS_SERVICE_CRISIS_WATCH_TURNS", "0")
    monkeypatch.setenv("DIAGNOSIS_SERVICE_CRISIS_WATCH_SECONDS", "0")
    with pytest.raises(ValidationError, match="crisis watch"):
        DiagnosisServiceSettings()
