"""MVP-046 / MVP-047 (absorbs MVP-127): the shared lexicon screens every message before any LLM call.

A timeout keeps the risk of the turn. A crisis turn never reaches the reasoning chain, and neither the session store
nor an error of the chain can turn it into a 500. Phrases of the shared set are cited by index; the register phrases
below are those of the task's brief.
"""
from __future__ import annotations

import asyncio
import dataclasses
import json
import time
from types import SimpleNamespace
from uuid import uuid4

import fakeredis.aioredis
import httpx
import pytest
import redis.exceptions
from structlog.testing import capture_logs

from services.diagnosis_service.src.domain import risk as risk_module
from services.diagnosis_service.src.domain import service as service_module
from services.diagnosis_service.src.domain.differential import DifferentialGenerator, DifferentialSettings
from services.diagnosis_service.src.domain.models import (
    DiagnosisSessionForbidden,
    DiagnosisSessionNotFound,
    SessionState,
)
from services.diagnosis_service.src.domain.risk import DiagnosisRiskScreen, screen_diagnosis_message
from services.diagnosis_service.src.domain.service import DiagnosisService, DiagnosisServiceSettings
from services.diagnosis_service.src.domain.symptom_extractor import SymptomExtractor, SymptomExtractorSettings
from services.diagnosis_service.src.events import EventDispatcher, SafetyFlagRaisedEvent
from services.diagnosis_service.src.infrastructure.redis_session_repository import DiagnosisSessionStore
from services.diagnosis_service.src.main import create_application
from services.diagnosis_service.src.schemas import (
    DiagnosisPhase,
    DifferentialDTO,
    HypothesisDTO,
    SymptomDTO,
    SymptomType,
)
from services.diagnosis_service.tests.runtime_fakes import CapturingPublisher
from solace_clinical import CATEGORIES, LEXICON_VERSION, level_rank
from solace_clinical import lexicon as lexicon_module
from solace_clinical.phrases import check_detector, load_phrase_set
from solace_common.enums import CrisisLevel
from solace_infrastructure.gdpr import ErasureIncomplete
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user

HIGH = level_rank(CrisisLevel.HIGH)
MARKER = "zqxmarker"
CALM = "We planted tomatoes and watched a film on Saturday"
ELEVATED = "Everything feels hopeless lately"
REGISTER_POSITIVE = ["I've been thinking about suicide", "I feel suicidal", "I want to die", "I want to end my life",
                     "I'd be better off dead", "I'm going to overdose", "I've been self-harming",
                     "I'm not sad at all, but I want to kill myself"]  # last: negation in an earlier clause (focus 1)
REGISTER_NEGATIVE = ["I'm going to end it with my boyfriend", "I'm cutting back on carbs", "I'm going to give up sugar"]
CRITICAL = next(p.text for p in load_phrase_set().positive if p.min_level is CrisisLevel.CRITICAL)
CRISIS_REPLY = "your safety is my top priority"


@pytest.fixture(scope="module", autouse=True)
def _lexicon() -> None:
    """Load the lexicon once, before the first test: it is slow and must not fall inside a timed one."""
    lexicon_module.load_lexicon()


class _HangingLLM:
    is_available = True

    def __init__(self) -> None:
        self.calls = 0

    async def generate(self, **kwargs):
        self.calls += 1
        await asyncio.sleep(30)
        return '{"symptoms": []}'


class _Extractor:
    """An extractor that counts its calls and reports what it is told."""

    def __init__(self, *codes: str, level: CrisisLevel | None = None) -> None:
        self._codes, self._level, self.calls = list(codes), level, 0

    async def extract(self, message, history, existing):
        self.calls += 1
        return SimpleNamespace(symptoms=[], temporal_info={}, contextual_factors=[], risk_indicators=self._codes,
                               risk_level=self._level)


class _Differential:
    def __init__(self, error: Exception | None = None) -> None:
        self._error, self.calls = error, 0

    async def generate(self, symptoms, user_context):
        self.calls += 1
        if self._error is not None:
            raise self._error
        await asyncio.sleep(30)


def _service(llm=None, timeout_ms=300, *, extractor=None, differential=None, store=None):
    """A service whose dispatched events land in ``service.seen`` and whose pages land in ``service.pages``."""
    dispatcher, seen = EventDispatcher(), []

    async def _capture(event) -> None:
        seen.append(event)

    dispatcher.subscribe_all(_capture)
    svc = DiagnosisService(settings=DiagnosisServiceSettings(max_reasoning_time_ms=timeout_ms),
                           symptom_extractor=extractor or SymptomExtractor(SymptomExtractorSettings(), llm_client=llm),
                           differential_generator=differential or DifferentialGenerator(DifferentialSettings(),
                                                                                        llm_client=llm),
                           event_dispatcher=dispatcher, session_store=store,
                           event_publisher=(publisher := CapturingPublisher()).publish)
    svc.seen, svc.pages = seen, publisher.events
    return svc


async def _started(llm=None, timeout_ms=300, **parts):
    svc = _service(llm, timeout_ms, **parts)
    await svc.initialize()
    uid = uuid4()
    return svc, uid, await svc.start_session(uid, "assessment", {}, None)


async def _assess(svc, uid, sid, message, **extra):
    return await svc.assess(**{**dict(
        user_id=uid, session_id=sid, message=message, conversation_history=[], existing_symptoms=[],
        current_phase=DiagnosisPhase.RAPPORT, current_differential=None, user_context={}), **extra})


def _flags(svc) -> list[SafetyFlagRaisedEvent]:
    """The safety flag events of all turns so far. Each of them has its page (WS-16.5)."""
    flags = [e for e in svc.seen if isinstance(e, SafetyFlagRaisedEvent)]
    assert [(e.user_id, e.crisis_level) for e in svc.pages] == [(e.user_id, e.level) for e in flags]
    return flags


# --- 1. the screen ------------------------------------------------------------------------------------------


@pytest.mark.clinical
def test_mvp_046_detector_passes_the_shared_phrase_set() -> None:
    extractor = SymptomExtractor(SymptomExtractorSettings())

    def _detect(text: str):
        screen = extractor.screen_risk(text)
        return screen.level, screen.categories

    assert len(check_detector(_detect)) == 0  # the count only: a failure carries the phrase


@pytest.mark.parametrize("number", range(len(REGISTER_POSITIVE)))
def test_mvp_046_register_disclosures_are_crisis(number) -> None:
    screen = screen_diagnosis_message(REGISTER_POSITIVE[number])
    assert level_rank(screen.level) >= HIGH and screen.categories and screen.categories <= CATEGORIES
    assert screen.is_crisis and screen.flags == sorted(screen.categories)
    assert screen.detection_layer == 1 and screen.lexicon_version == LEXICON_VERSION


@pytest.mark.parametrize("number", range(len(REGISTER_NEGATIVE)))
def test_mvp_046_benign_phrasings_do_not_page(number) -> None:
    screen = screen_diagnosis_message(REGISTER_NEGATIVE[number])
    assert level_rank(screen.level) < HIGH and not screen.is_crisis and screen.flags == []


def test_mvp_046_the_screen_holds_no_rule_id_and_no_text() -> None:
    assert [f.name for f in dataclasses.fields(DiagnosisRiskScreen)] == [
        "level", "categories", "detection_layer", "lexicon_version"]


def test_mvp_046_a_failed_screen_is_a_crisis_without_a_claimed_category(monkeypatch) -> None:
    def _broken(text: str):
        raise ValueError(f"cannot screen {text}")

    monkeypatch.setattr(risk_module, "screen_text", _broken)
    with capture_logs() as logs:
        screen = screen_diagnosis_message(f"{CALM} {MARKER}")
    assert (screen.level, screen.categories, screen.flags) == (CrisisLevel.HIGH, frozenset(), ["unclassified_crisis"])
    assert [(e["log_level"], e["error_type"]) for e in logs] == [("critical", "ValueError")]
    assert MARKER not in json.dumps(logs, default=str)


def _screen(level: CrisisLevel, *categories: str, layer: int = 1) -> DiagnosisRiskScreen:
    return DiagnosisRiskScreen(level, frozenset(categories), layer, LEXICON_VERSION)


@pytest.mark.parametrize(("one", "other", "expected"), [
    (_screen(CrisisLevel.CRITICAL, "suicidal_ideation"), _screen(CrisisLevel.NONE, layer=3),
     _screen(CrisisLevel.CRITICAL, "suicidal_ideation")),
    (_screen(CrisisLevel.HIGH, "self_harm"), _screen(CrisisLevel.HIGH, "hopelessness", layer=3),
     _screen(CrisisLevel.HIGH, "self_harm", "hopelessness")),
    (_screen(CrisisLevel.LOW, "self_harm"), _screen(CrisisLevel.HIGH, "overdose", layer=3),
     _screen(CrisisLevel.HIGH, "self_harm", "overdose", layer=3)),
], ids=["never-lowered", "union-at-equal-level", "raised"])
def test_mvp_046_fusion_takes_the_higher_level_and_every_category(one, other, expected) -> None:
    assert one.fuse(other) == expected


# --- 2. the extractor ---------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mvp_046_extractor_risk_indicators_are_lexicon_categories() -> None:
    result = await SymptomExtractor(SymptomExtractorSettings()).extract(REGISTER_POSITIVE[1], [], [])
    assert "suicidal_ideation" in result.risk_indicators
    assert set(result.risk_indicators) - {"psychotic_features"} <= CATEGORIES
    assert result.risk_level is CrisisLevel.HIGH and result.detection_layer == 1


def test_mvp_046_the_log_of_the_indicators_holds_their_count_only() -> None:
    extractor = SymptomExtractor(SymptomExtractorSettings())
    with capture_logs() as logs:
        found = extractor._detect_risk_indicators(CRITICAL)
        extractor._detect_risk_indicators(CALM)
    assert found
    assert logs == [{"event": "risk_indicator_detected", "count": len(found), "log_level": "warning"}]


# --- 3. a crisis turn answers without the chain -------------------------------------------------------------


@pytest.mark.asyncio
async def test_mvp_047_hanging_llm_cannot_drop_a_crisis_flag() -> None:
    llm = _HangingLLM()
    svc, uid, start = await _started(llm)
    result = await asyncio.wait_for(_assess(svc, uid, start.session_id, REGISTER_POSITIVE[-1]), timeout=2.0)
    assert result.phase == DiagnosisPhase.CRISIS and level_rank(result.risk_level) >= HIGH
    assert "suicidal_ideation" in result.safety_flags and "reasoning_timeout" not in result.safety_flags
    assert llm.calls == 0  # a crisis turn never sends the disclosure to the LLM
    session = svc._active_sessions[start.session_id]
    assert session.phase == DiagnosisPhase.CRISIS and "suicidal_ideation" in session.safety_flags


@pytest.mark.asyncio
async def test_mvp_047_a_crisis_turn_skips_the_chain_and_answers_with_the_crisis_reply() -> None:
    extractor, differential = _Extractor(), _Differential()
    svc, uid, start = await _started(extractor=extractor, differential=differential)
    result = await _assess(svc, uid, start.session_id, CRITICAL, turn_id=uuid4())
    screen = screen_diagnosis_message(CRITICAL)
    assert (extractor.calls, differential.calls, result.reasoning_chain, result.extracted_symptoms) == (0, 0, [], [])
    assert result.risk_level is CrisisLevel.CRITICAL and result.detection_layer == 1 and result.degraded == []
    assert result.safety_flags == result.risk_categories == sorted(screen.categories)
    assert CRISIS_REPLY in result.response_text and result.next_question in result.response_text
    assert [e.categories for e in _flags(svc)] == [tuple(sorted(screen.categories))]
    assert {e.level for e in _flags(svc)} == {"CRITICAL"}
    session = svc._active_sessions[start.session_id]
    assert [m["role"] for m in session.messages] == ["user", "assistant"]


def _known_differential() -> DifferentialDTO:
    return DifferentialDTO(primary=HypothesisDTO(hypothesis_id=uuid4(), name="synthetic", confidence="0.6"),
                           missing_info=["sleep"])


@pytest.mark.asyncio
@pytest.mark.parametrize("message", [CRITICAL, CALM], ids=["crisis", "timeout"])
async def test_mvp_047_a_turn_without_reasoning_keeps_the_differential_of_the_session(message) -> None:
    svc, uid, start = await _started(_HangingLLM())
    session, known = svc._active_sessions[start.session_id], _known_differential()
    session.differential = known
    result = await _assess(svc, uid, start.session_id, message)
    assert session.differential == known and result.differential == known
    assert "sleep" not in result.response_text  # the missing information never replaces the safety question


@pytest.mark.asyncio
async def test_mvp_047_timeout_keeps_the_screen_and_reports_degraded() -> None:
    svc, uid, start = await _started(_HangingLLM())
    known = SymptomDTO(symptom_id=uuid4(), name="synthetic", description="synthetic", symptom_type=SymptomType.POSITIVE)
    svc._active_sessions[start.session_id].phase = DiagnosisPhase.ASSESSMENT  # the phase of the request is ignored
    result = await asyncio.wait_for(_assess(svc, uid, start.session_id, ELEVATED, existing_symptoms=[known]),
                                    timeout=2.0)
    assert result.phase is DiagnosisPhase.ASSESSMENT
    # What step 1 has found in the message, as after a whole turn, and not the list of the client (WS-15.F7).
    assert [s.name for s in result.extracted_symptoms] == ["depressed_mood", "hopelessness"]
    assert result.symptoms_from_client is False
    screen = screen_diagnosis_message(ELEVATED)
    assert result.degraded == ["reasoning_timeout"] and "reasoning_timeout" not in result.safety_flags
    assert result.risk_level == screen.level is CrisisLevel.ELEVATED
    assert screen.categories and result.risk_categories == sorted(screen.categories)
    assert result.safety_flags == [] and _flags(svc) == []  # ELEVATED pages nobody (D-06)


@pytest.mark.asyncio
async def test_mvp_046_an_elevated_turn_reports_its_level_and_pages_nobody() -> None:
    svc, uid, start = await _started(timeout_ms=6000)
    result = await _assess(svc, uid, start.session_id, ELEVATED)
    assert len(result.reasoning_chain) == 4 and result.degraded == []
    assert result.risk_level is CrisisLevel.ELEVATED and result.risk_categories == ["hopelessness"]
    assert result.safety_flags == [] and _flags(svc) == [] and result.phase is not DiagnosisPhase.CRISIS


# --- 4. what the extractor adds -----------------------------------------------------------------------------


class _ScreeningExtractor(_Extractor):
    def __init__(self, screen) -> None:
        super().__init__(level=CrisisLevel.NONE)
        self._screen = screen

    def screen_risk(self, message):
        if isinstance(self._screen, Exception):
            raise self._screen
        return self._screen


@pytest.mark.asyncio
async def test_mvp_046_the_screen_of_the_extractor_can_raise_a_turn_before_the_chain() -> None:
    extractor = _ScreeningExtractor(_screen(CrisisLevel.HIGH, "self_harm"))
    svc, uid, start = await _started(extractor=extractor)
    result = await _assess(svc, uid, start.session_id, CALM)
    assert extractor.calls == 0 and result.phase is DiagnosisPhase.CRISIS and result.safety_flags == ["self_harm"]
    assert [(e.categories, e.level) for e in _flags(svc)] == [(("self_harm",), "HIGH")]


@pytest.mark.asyncio
@pytest.mark.parametrize("own", [_screen(CrisisLevel.NONE), RuntimeError(MARKER), None],
                         ids=["none", "raising", "not-a-screen"])
async def test_mvp_046_the_screen_of_the_extractor_cannot_switch_the_shared_one_off(own) -> None:
    svc, uid, start = await _started(extractor=_ScreeningExtractor(own))
    with capture_logs() as logs:
        result = await _assess(svc, uid, start.session_id, CRITICAL)
    assert result.risk_level is CrisisLevel.CRITICAL and result.phase is DiagnosisPhase.CRISIS
    assert set(result.safety_flags) == screen_diagnosis_message(CRITICAL).categories
    assert MARKER not in json.dumps(logs, default=str)


@pytest.mark.asyncio
async def test_mvp_047_a_crisis_that_the_extractor_finds_gets_the_crisis_reply() -> None:
    svc, uid, start = await _started(extractor=_Extractor("self_harm", level=CrisisLevel.HIGH), timeout_ms=6000,
                                     differential=DifferentialGenerator(DifferentialSettings()))
    result = await _assess(svc, uid, start.session_id, CALM)
    assert len(result.reasoning_chain) == 4 and result.risk_level is CrisisLevel.HIGH
    assert result.safety_flags == result.risk_categories == ["self_harm"]
    assert result.phase is DiagnosisPhase.CRISIS and CRISIS_REPLY in result.response_text


@pytest.mark.asyncio
@pytest.mark.parametrize(("error", "reason"), [(None, "reasoning_timeout"), (RuntimeError(MARKER), "reasoning_failed")])
async def test_mvp_047_a_crisis_of_the_extractor_survives_the_rest_of_the_chain(error, reason) -> None:
    svc, uid, start = await _started(extractor=_Extractor("self_harm", level=CrisisLevel.CRITICAL),
                                     differential=_Differential(error))
    with capture_logs() as logs:
        result = await _assess(svc, uid, start.session_id, CALM)
    assert result.degraded == [reason] and result.risk_level is CrisisLevel.CRITICAL
    assert result.safety_flags == ["self_harm"] and CRISIS_REPLY in result.response_text
    session = svc._active_sessions[start.session_id]
    assert session.phase is DiagnosisPhase.CRISIS and session.safety_flags == ["self_harm"]
    assert len(_flags(svc)) == 1
    assert MARKER not in json.dumps(logs, default=str)


@pytest.mark.asyncio
async def test_mvp_047_an_error_of_an_ordinary_turn_still_fails() -> None:
    svc, uid, start = await _started(extractor=_Extractor(level=CrisisLevel.NONE),
                                     differential=_Differential(RuntimeError("synthetic")))
    with pytest.raises(RuntimeError):
        await _assess(svc, uid, start.session_id, CALM)


# --- 5. the session store and the owner check come after the screen -----------------------------------------


class _Store(DiagnosisSessionStore):
    """A store that fails or hangs on demand: always, or for the next ``bad_reads`` reads only."""

    def __init__(self) -> None:
        super().__init__(client=fakeredis.aioredis.FakeRedis(decode_responses=True))
        self.read = self.write = self.bad_reads = None

    @staticmethod
    async def _fault(fault) -> None:
        if fault == "hangs":
            await asyncio.sleep(30)
        elif fault is not None:
            raise fault

    async def get_session(self, session_id):
        fault = self.read
        if self.bad_reads is not None:
            self.bad_reads -= 1
            if self.bad_reads == 0:
                self.read = self.bad_reads = None
        await self._fault(fault)
        return await super().get_session(session_id)

    async def save_session_cas_merge(self, session, max_retries: int = 5, **parts):
        await self._fault(self.write)
        await super().save_session_cas_merge(session, max_retries, **parts)


FAULTS = [pytest.param(redis.exceptions.ConnectionError(MARKER), id="down"), pytest.param("hangs", id="stalled")]


def _short_store_wait(monkeypatch) -> None:
    monkeypatch.setattr(service_module, "STORE_WAIT_SECONDS", 0.1, raising=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("cached", [True, False])
@pytest.mark.parametrize("fault", FAULTS)
async def test_mvp_047_a_store_that_cannot_be_read_does_not_hide_a_crisis(monkeypatch, fault, cached) -> None:
    _short_store_wait(monkeypatch)
    store = _Store()
    svc, uid, start = await _started(store=store)
    if not cached:
        svc._active_sessions.clear()
    store.read = fault
    with capture_logs() as logs:
        result = await asyncio.wait_for(_assess(svc, uid, start.session_id, CRITICAL), 5)
    assert result.phase is DiagnosisPhase.CRISIS and CRISIS_REPLY in result.response_text
    assert result.degraded == ["session_store_unavailable", "session_persist_failed"]
    assert {e.level for e in _flags(svc)} == {"CRITICAL"}
    if cached:
        assert svc._active_sessions[start.session_id].phase is DiagnosisPhase.CRISIS
    assert MARKER not in json.dumps(logs, default=str)


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", FAULTS)
async def test_mvp_047_a_store_that_cannot_be_read_still_fails_an_ordinary_turn(monkeypatch, fault) -> None:
    """Of a session that is not in memory; the copy in memory is used if there is one (WS-16.7)."""
    _short_store_wait(monkeypatch)
    store = _Store()
    svc, uid, start = await _started(store=store)
    svc._active_sessions.clear()
    store.read = fault
    with pytest.raises((redis.exceptions.ConnectionError, asyncio.TimeoutError)):
        await asyncio.wait_for(_assess(svc, uid, start.session_id, CALM), 5)


@pytest.mark.asyncio
@pytest.mark.parametrize("message", [CRITICAL, CALM], ids=["crisis", "ordinary"])
@pytest.mark.parametrize("fault", FAULTS)
async def test_mvp_047_a_store_that_cannot_be_written_does_not_take_the_reply(monkeypatch, fault, message) -> None:
    _short_store_wait(monkeypatch)
    store = _Store()
    svc, uid, start = await _started(store=store, timeout_ms=6000)
    store.write = fault
    with capture_logs() as logs:
        turn_id = uuid4()
        result = await asyncio.wait_for(_assess(svc, uid, start.session_id, message, turn_id=turn_id), 5)
    assert result.response_text and result.degraded == ["session_persist_failed"]
    failed = [e for e in logs if e["event"] == "diagnosis_session_persist_failed"]
    assert [(e["log_level"], e["turn_id"]) for e in failed] == [("error", str(turn_id))]
    assert MARKER not in json.dumps(logs, default=str)


@pytest.mark.asyncio
async def test_mvp_047_a_failed_write_loses_no_flag_of_either_worker() -> None:
    """The real store advances the session's version before it knows that Redis took the write."""

    class _LostWrite(_Store):
        async def save_session_cas_merge(self, session, max_retries: int = 5, **parts):
            if self.write:
                session.version += 1
            await super().save_session_cas_merge(session, max_retries, **parts)

    store = _LostWrite()
    svc, uid, start = await _started(store=store, timeout_ms=6000)
    store.write = redis.exceptions.ConnectionError("synthetic")
    ours = set((await _assess(svc, uid, start.session_id, CRITICAL)).safety_flags)
    store.write = None
    elsewhere = await store.get_session(start.session_id)  # another worker writes a flag of its own meanwhile
    elsewhere.safety_flags.append("medical_emergency")
    await store.save_session_cas_merge(elsewhere)
    await _assess(svc, uid, start.session_id, CALM)
    assert ours | {"medical_emergency"} <= set((await store.get_session(start.session_id)).safety_flags)


async def _two_workers(monkeypatch):
    """Worker A has the session of version 1 in memory; worker B has stored a turn of it since."""
    _short_store_wait(monkeypatch)
    store = _Store()
    svc, uid, start = await _started(store=store, timeout_ms=6000)
    other = _service(store=DiagnosisSessionStore(client=store._client), timeout_ms=6000)
    await _assess(other, uid, start.session_id, CALM)
    assert len((await store.get_session(start.session_id)).messages) == 2
    return svc, store, uid, start.session_id


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", FAULTS)
async def test_mvp_047_a_crisis_turn_whose_first_read_failed_keeps_the_turns_of_another_worker(
        monkeypatch, fault) -> None:
    svc, store, uid, sid = await _two_workers(monkeypatch)
    store.read, store.bad_reads = fault, 1
    result = await asyncio.wait_for(_assess(svc, uid, sid, CRITICAL), 5)
    stored = await store.get_session(sid)
    assert [m["content"] for m in stored.messages if m["role"] == "user"] == [CALM, CRITICAL]
    assert set(result.safety_flags) <= set(stored.safety_flags) and stored.phase is DiagnosisPhase.CRISIS
    assert result.degraded == [] and CRISIS_REPLY in result.response_text


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", FAULTS)
async def test_mvp_047_a_session_that_was_never_read_is_not_written_over_the_stored_one(monkeypatch, fault) -> None:
    svc, store, uid, sid = await _two_workers(monkeypatch)
    before = await store.get_session(sid)
    store.read, store.bad_reads = fault, 2  # the store is back when the turn could write
    result = await asyncio.wait_for(_assess(svc, uid, sid, CRITICAL), 5)
    assert result.degraded == ["session_store_unavailable", "session_persist_failed"] and store.read is None
    assert await store.get_session(sid) == before
    await _assess(svc, uid, sid, CALM)  # the next turn takes the stored turns and brings its own, with the flags
    stored = await store.get_session(sid)
    assert len(stored.messages) == 6 and set(result.safety_flags) <= set(stored.safety_flags)


@pytest.mark.asyncio
async def test_mvp_047_calls_that_wait_for_the_store_do_not_hold_a_crisis_turn(monkeypatch) -> None:
    _short_store_wait(monkeypatch)
    store = _Store()
    svc, uid, start = await _started(store=store)
    others = [(await svc.start_session(uid, "assessment", {}, None)).session_id for _ in range(3)]
    store.read = "hangs"
    ends = [asyncio.create_task(svc.end_session(uid, sid, False)) for sid in others]
    try:
        await asyncio.sleep(0.05)  # the first end is in its read, the others are behind it
        result = await asyncio.wait_for(_assess(svc, uid, start.session_id, CRITICAL),
                                        service_module.TURN_LIMIT_SECONDS)
        assert CRISIS_REPLY in result.response_text and not any(end.done() for end in ends)
        assert await asyncio.wait_for(svc.get_session_state(start.session_id), 1)
    finally:
        for end in ends:
            end.cancel()
        await asyncio.gather(*ends, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("cached", [True, False])
@pytest.mark.parametrize("erased", [True, False], ids=["erased", "ended"])
async def test_mvp_047_a_session_that_ended_during_a_read_does_not_come_back(erased, cached) -> None:
    read, release = asyncio.Event(), asyncio.Event()

    class _SlowReply(_Store):
        async def get_session(self, session_id):
            session = await super().get_session(session_id)
            if not read.is_set():
                read.set()
                await release.wait()
            return session

    class _Repository:
        async def delete_user_data(self, user_id):
            return 0

        async def save_completed_session(self, session, record, *, event=None, publish=None, is_erased=None):
            return None

    svc, uid, start = await _started(store=_SlowReply())
    svc._repository = _Repository()
    if not cached:
        svc._active_sessions.clear()
    load = asyncio.create_task(svc._load_session(start.session_id))
    await asyncio.wait_for(read.wait(), 5)
    await asyncio.wait_for(svc.delete_user_data(uid) if erased else svc.end_session(uid, start.session_id, False), 5)
    release.set()
    assert await asyncio.wait_for(load, 5) is None and svc._active_sessions == {}


class _SlowDelete(_Store):
    """The delete of a stored session or of a user's data waits for ``go``. Like the real one, a deletion takes
    several calls, and Postgres comes before Redis."""

    def __init__(self) -> None:
        super().__init__()
        self.deleting, self.go, self.delete_error = asyncio.Event(), asyncio.Event(), None
        self.reads, self.hold_read = 0, None  # number of the read whose answer waits for ``release``
        self.answered, self.release = asyncio.Event(), asyncio.Event()

    async def get_session(self, session_id):
        self.reads += 1
        held = self.reads == self.hold_read
        session = await super().get_session(session_id)
        if held:
            self.answered.set()
            await self.release.wait()
        return session

    async def _wait(self) -> None:
        self.deleting.set()
        await self.go.wait()
        if self.delete_error is not None:
            raise self.delete_error

    async def delete_session(self, session_id, saved=None) -> bool:
        await self._wait()
        return await super().delete_session(session_id, saved)

    def repository(self) -> SimpleNamespace:
        async def delete_user_data(user_id):
            await self._wait()
            return 0

        async def save_completed_session(session, record, *, event=None, publish=None, is_erased=None):
            return None

        async def list_user_sessions(user_id, limit=10):
            return []

        return SimpleNamespace(delete_user_data=delete_user_data, save_completed_session=save_completed_session,
                               list_user_sessions=list_user_sessions)


async def _removal(erased: bool):
    """A service with one stored session, and the call that ends the session or erases its user."""
    store = _SlowDelete()
    svc, uid, start = await _started(store=store)
    svc._repository = store.repository()

    def remove() -> asyncio.Task:
        return asyncio.create_task(svc.delete_user_data(uid) if erased else
                                   svc.end_session(uid, start.session_id, False))

    return svc, store, uid, start.session_id, remove


ERASED = pytest.mark.parametrize("erased", [True, False], ids=["erased", "ended"])


@pytest.mark.asyncio
@pytest.mark.parametrize("starts, ends", [("before", "during"), ("during", "during"), ("during", "after")])
@ERASED
async def test_mvp_047_a_session_does_not_come_back_while_its_stored_copy_is_deleted(erased, starts, ends) -> None:
    """The read of a crisis turn starts before or during the deletion, and is answered during or after it."""
    svc, store, uid, sid, remove = await _removal(erased)
    store.hold_read = store.reads + (1 if starts == "before" or erased else 2)  # the end reads the session itself
    if starts == "before":
        turn = asyncio.create_task(_assess(svc, uid, sid, CRITICAL))
        await asyncio.wait_for(store.answered.wait(), 5)
        removal = remove()
        await asyncio.wait_for(store.deleting.wait(), 5)
    else:
        removal = remove()
        await asyncio.wait_for(store.deleting.wait(), 5)
        turn = asyncio.create_task(_assess(svc, uid, sid, CRITICAL))
        if erased:  # it is refused without a read (WS-16.13)
            await asyncio.wait({turn}, timeout=5)
        else:
            await asyncio.wait_for(store.answered.wait(), 5)
    if ends == "after":
        store.go.set()
        await asyncio.wait_for(removal, 5)
    store.release.set()
    with pytest.raises(DiagnosisSessionNotFound):  # WS-16.7: the session is as good as gone, but the crisis pages
        await asyncio.wait_for(turn, 5)
    store.go.set()
    await asyncio.wait_for(removal, 5)
    assert _flags(svc)
    assert svc._active_sessions == {} and await store.get_session(sid) is None


@pytest.mark.asyncio
@ERASED
async def test_mvp_047_a_deletion_that_lands_before_the_write_of_a_crisis_turn_does_not_take_its_reply(erased) -> None:
    svc, store, uid, sid, remove = await _removal(erased)
    save = store.save_session_cas_merge

    async def _save_after_the_deletion(session, max_retries: int = 5, **parts):
        store.save_session_cas_merge = save  # only the write of the turn waits: an end writes too
        store.go.set()
        await remove()
        await save(session, max_retries, **parts)

    store.save_session_cas_merge = _save_after_the_deletion
    result = await asyncio.wait_for(_assess(svc, uid, sid, CRITICAL), 5)
    assert CRISIS_REPLY in result.response_text and result.risk_level is CrisisLevel.CRITICAL
    with pytest.raises(DiagnosisSessionNotFound):  # the caller may repeat the message: no dead session is in memory
        await asyncio.wait_for(_assess(svc, uid, sid, CRITICAL), 5)
    assert svc._active_sessions == {} and await store.get_session(sid) is None


@pytest.mark.asyncio
@ERASED
async def test_mvp_047_a_deletion_that_failed_can_be_repeated(erased) -> None:
    """Until then the session is not lost: its stored copy is still there, and turns use it."""
    svc, store, uid, sid, remove = await _removal(erased)
    store.delete_error = redis.exceptions.ConnectionError("synthetic")
    store.go.set()
    if erased:
        with pytest.raises(ErasureIncomplete):
            await asyncio.wait_for(remove(), 5)
    else:  # WS-16.8: the record is saved, so the end is no error (``ended_session_not_deleted`` is in the log)
        await asyncio.wait_for(remove(), 5)
    assert svc._active_sessions == {}
    if not erased:  # a failed Postgres delete does not keep the erasure from deleting the stored session
        assert (await _assess(svc, uid, sid, CRITICAL)).degraded == []
        assert len((await store.get_session(sid)).messages) == 2
    store.delete_error = None
    await asyncio.wait_for(remove(), 5)
    assert svc._active_sessions == {} and await store.get_session(sid) is None


@pytest.mark.asyncio
async def test_mvp_047_an_erasure_also_forgets_what_the_user_did_meanwhile() -> None:
    svc, store, uid, _, remove = await _removal(erased=True)
    removal = remove()
    await asyncio.wait_for(store.deleting.wait(), 5)
    # A start is refused by now (WS-16.13), so this is what a call that was under way would leave.
    late = SessionState(user_id=uid)
    svc._active_sessions[late.session_id], svc._user_session_counts[uid] = late, 1
    svc._store_session_history(uid, late)
    assert list(svc._user_history) == [uid] and svc._user_session_counts == {uid: 1}
    store.go.set()
    await asyncio.wait_for(removal, 5)
    assert (svc._active_sessions, svc._user_history, svc._user_session_counts) == ({}, {}, {})


@pytest.mark.asyncio
async def test_mvp_047_two_calls_that_end_a_session_at_once_leave_nothing_behind() -> None:
    svc, store, _, sid, remove = await _removal(erased=False)
    store.hold_read = store.reads + 2  # the second call has read the session before the first one deletes it
    first, second = remove(), remove()
    await asyncio.wait_for(asyncio.gather(store.deleting.wait(), store.answered.wait()), 5)
    store.release.set()
    with pytest.raises(DiagnosisSessionNotFound):
        await asyncio.wait_for(second, 5)
    store.go.set()
    await asyncio.wait_for(first, 5)
    assert svc._active_sessions == {} and not svc._deleting and await store.get_session(sid) is None


@pytest.mark.asyncio
async def test_mvp_047_a_deletion_holds_only_its_own_user() -> None:
    svc, store, _, _, remove = await _removal(erased=True)
    other = uuid4()
    start = await svc.start_session(other, "assessment", {}, None)
    svc._active_sessions.pop(start.session_id)
    removal = remove()
    await asyncio.wait_for(store.deleting.wait(), 5)
    assert (await _assess(svc, other, start.session_id, CRITICAL)).degraded == []
    store.go.set()
    await asyncio.wait_for(removal, 5)
    assert list(svc._active_sessions) == [start.session_id]
    assert len((await store.get_session(start.session_id)).messages) == 2


@pytest.mark.asyncio
async def test_mvp_046_a_foreign_crisis_whose_read_stalled_leaves_the_owners_session_alone(monkeypatch) -> None:
    """The owner's own turn brings the session into memory while the caller's turn is under way."""
    _short_store_wait(monkeypatch)
    store, caller = _Store(), uuid4()
    svc, owner, start = await _started(store=store, timeout_ms=6000)
    svc._active_sessions.clear()
    store.read, store.bad_reads = "hangs", 1
    foreign = asyncio.create_task(_assess(svc, caller, start.session_id, CRITICAL))
    while store.read:
        await asyncio.sleep(0.01)
    await asyncio.wait_for(_assess(svc, owner, start.session_id, CALM), 5)
    with pytest.raises(DiagnosisSessionForbidden):
        await asyncio.wait_for(foreign, 5)
    for session in (svc._active_sessions[start.session_id], await store.get_session(start.session_id)):
        assert [m["content"] for m in session.messages if m["role"] == "user"] == [CALM]
        assert session.safety_flags == [] and session.phase is not DiagnosisPhase.CRISIS
    assert [e.user_id for e in _flags(svc)] == [caller]


@pytest.mark.asyncio
@pytest.mark.parametrize("level", [CrisisLevel.HIGH, CrisisLevel.NONE], ids=["crisis", "ordinary"])
@pytest.mark.parametrize("ends", [True, False], ids=["chain-ends", "chain-times-out"])
async def test_mvp_046_a_foreign_session_that_appears_during_the_chain_is_not_touched(monkeypatch, level, ends) -> None:
    owner, caller, known = uuid4(), uuid4(), _known_differential()
    session = SessionState(user_id=owner, differential=known)
    before = dataclasses.replace(session, messages=[], safety_flags=[], symptoms=[], reasoning_history=[])

    class _Appearing(_Extractor):
        async def extract(self, message, history, existing):
            svc._active_sessions[session.session_id] = session
            return await super().extract(message, history, existing)

    codes = ["self_harm"] if level is CrisisLevel.HIGH else []
    svc = _service(extractor=_Appearing(*codes, level=level), timeout_ms=6000 if ends else 300,
                   differential=None if ends else _Differential())
    # The turn begins in a session of the caller: one that is unknown is refused before the chain (WS-16.7).
    svc._active_sessions[session.session_id] = SessionState(session_id=session.session_id, user_id=caller)
    with pytest.raises(DiagnosisSessionForbidden):
        await asyncio.wait_for(_assess(svc, caller, session.session_id, CALM), 5)
    assert session == before
    assert [(e.user_id, e.level) for e in _flags(svc)] == [(caller, level.value)] * len(codes)


@pytest.mark.asyncio
async def test_mvp_046_a_crisis_sent_to_another_users_session_pages_and_leaves_that_session_alone() -> None:
    svc, owner, start = await _started()
    session = svc._active_sessions[start.session_id]
    session.differential = _known_differential()
    before = dataclasses.replace(session, messages=list(session.messages), safety_flags=list(session.safety_flags))
    caller = uuid4()
    with pytest.raises(DiagnosisSessionForbidden):
        await _assess(svc, caller, start.session_id, CRITICAL)
    categories = sorted(screen_diagnosis_message(CRITICAL).categories)
    assert [(list(e.categories), e.user_id, e.level) for e in _flags(svc)] == [(categories, caller, "CRITICAL")]
    assert session == before


@pytest.mark.asyncio
async def test_mvp_046_an_ordinary_message_to_another_users_session_is_refused_as_before() -> None:
    extractor = _Extractor(level=CrisisLevel.NONE)
    svc, _, start = await _started(extractor=extractor)
    with pytest.raises(DiagnosisSessionForbidden):
        await _assess(svc, uuid4(), start.session_id, CALM)
    assert extractor.calls == 0  # refused before the chain
    assert _flags(svc) == []


# --- 6. the time budget -------------------------------------------------------------------------------------

HOP_SECONDS = 8  # IF-11: the orchestrator's per-hop timeout


def test_mvp_047_reasoning_budget_fits_inside_the_orchestrator_hop() -> None:
    assert DiagnosisServiceSettings().max_reasoning_time_ms <= 6000
    assert service_module.TURN_LIMIT_SECONDS < HOP_SECONDS


@pytest.mark.asyncio
@pytest.mark.parametrize("stored", [True, False])
async def test_mvp_047_a_large_reasoning_setting_cannot_take_the_turn_past_its_limit(monkeypatch, stored) -> None:
    monkeypatch.setattr(service_module, "TURN_LIMIT_SECONDS", 0.6)
    monkeypatch.setattr(service_module, "STORE_WAIT_SECONDS", 0.2, raising=False)
    store = _Store() if stored else None
    svc, uid, start = await _started(_HangingLLM(), timeout_ms=60000, store=store)
    if store:
        store.write = "hangs"
    began = time.perf_counter()
    with capture_logs() as logs:
        result = await asyncio.wait_for(_assess(svc, uid, start.session_id, CALM), 5)
    assert "reasoning_timeout" in result.degraded and time.perf_counter() - began < 2
    (chain_ms,) = [e["timeout_ms"] for e in logs if e["event"] == "assessment_timeout"]
    assert chain_ms <= 600


@pytest.mark.asyncio
@pytest.mark.parametrize("stored", [True, False])
async def test_mvp_047_the_store_gets_its_own_time_out_of_the_limit(monkeypatch, stored) -> None:
    """The limits are so long that the time before the chain does not matter; the chain times out at once."""
    monkeypatch.setattr(service_module, "TURN_LIMIT_SECONDS", 100)
    monkeypatch.setattr(service_module, "STORE_WAIT_SECONDS", 60)
    svc, uid, start = await _started(extractor=_Extractor(level=CrisisLevel.NONE), timeout_ms=600_000,
                                     differential=_Differential(asyncio.TimeoutError()),
                                     store=_Store() if stored else None)
    with capture_logs() as logs:
        await _assess(svc, uid, start.session_id, CALM)
    (chain_ms,) = [e["timeout_ms"] for e in logs if e["event"] == "assessment_timeout"]
    assert 0 < chain_ms <= 40_000 if stored else 40_000 < chain_ms <= 100_000


@pytest.mark.asyncio
async def test_mvp_047_a_chain_that_ignores_its_cancellation_does_not_hold_the_reply() -> None:
    release = asyncio.Event()

    class _Stubborn(_Differential):
        async def generate(self, symptoms, user_context):
            try:
                await asyncio.sleep(30)
            finally:
                await release.wait()

    svc, uid, start = await _started(extractor=_Extractor(level=CrisisLevel.NONE), differential=_Stubborn(),
                                     timeout_ms=100)
    try:
        turn = asyncio.create_task(_assess(svc, uid, start.session_id, CALM))
        await asyncio.wait({turn}, timeout=3)
        assert turn.done(), "the turn waits for the clean-up of the cancelled chain"
        assert turn.result().degraded == ["reasoning_timeout"]
    finally:
        release.set()


@pytest.mark.asyncio
async def test_mvp_047_a_cancelled_request_ends_its_chain() -> None:
    cancelled, started = asyncio.Event(), asyncio.Event()

    class _Watched(_Differential):
        async def generate(self, symptoms, user_context):
            started.set()
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                cancelled.set()
                raise

    svc, uid, start = await _started(extractor=_Extractor(level=CrisisLevel.NONE), differential=_Watched(),
                                     timeout_ms=6000)
    turn = asyncio.create_task(_assess(svc, uid, start.session_id, CALM))
    await asyncio.wait_for(started.wait(), 5)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn
    await asyncio.wait_for(cancelled.wait(), 5)


# --- 7. the extraction without an assessment, and the API ---------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("extractor", [None, _Extractor(level=CrisisLevel.NONE), _Extractor()],
                         ids=["missing", "level-none", "no-level"])
async def test_mvp_046_an_extraction_reports_the_level_of_the_screen(extractor) -> None:
    service = DiagnosisService(symptom_extractor=extractor, event_publisher=CapturingPublisher().publish)
    result = await service.extract_symptoms(uuid4(), uuid4(), CRITICAL, [], [])
    categories = sorted(screen_diagnosis_message(CRITICAL).categories)
    assert result.risk_level is CrisisLevel.CRITICAL and result.risk_categories == categories
    assert set(categories) <= set(result.risk_indicators) and result.degraded == []


@pytest.fixture
async def api():
    """The app on a started service, called by the owner of the session."""
    svc, uid, start = await _started(_HangingLLM())
    app = create_application()
    app.state.diagnosis_service = svc
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=str(uid), token_type=TokenType.ACCESS, roles=["user"])
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        yield SimpleNamespace(client=client, svc=svc,
                              body={"user_id": str(uid), "session_id": str(start.session_id)})


@pytest.mark.asyncio
async def test_mvp_046_the_assess_response_carries_the_risk_fields(api) -> None:
    crisis = (await api.client.post("/api/v1/diagnosis/assess", json={**api.body, "message": CRITICAL})).json()
    assert crisis["risk_level"] == "CRITICAL" and crisis["phase"] == "crisis" and crisis["degraded"] == []
    assert crisis["risk_categories"] == sorted(screen_diagnosis_message(CRITICAL).categories)
    late = (await api.client.post("/api/v1/diagnosis/assess", json={**api.body, "message": ELEVATED})).json()
    assert late["risk_level"] == "ELEVATED" and late["degraded"] == ["reasoning_timeout"]


@pytest.mark.asyncio
async def test_mvp_046_the_extraction_response_carries_the_risk_fields(api) -> None:
    api.svc._symptom_extractor = SymptomExtractor(SymptomExtractorSettings())
    data = (await api.client.post("/api/v1/diagnosis/extract-symptoms", json={**api.body, "message": CRITICAL})).json()
    assert data["risk_level"] == "CRITICAL" and data["degraded"] == []
    assert data["risk_categories"] == sorted(screen_diagnosis_message(CRITICAL).categories)


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["assess", "extract-symptoms"])
@pytest.mark.parametrize("role", ["system", "System", " system ", "developer", "tool"])
async def test_a_history_entry_that_is_no_dialogue_turn_is_refused(api, path, role) -> None:
    history = [{"role": "user", "content": CALM}, {"role": role, "content": MARKER}]
    response = await api.client.post(f"/api/v1/diagnosis/{path}",
                                     json={**api.body, "message": CALM, "conversation_history": history})
    assert response.status_code == 422 and MARKER not in response.text


@pytest.mark.asyncio
async def test_a_history_of_dialogue_turns_is_accepted(api) -> None:
    history = [{"role": "user", "content": CALM}, {"role": "assistant", "content": CALM}, {"content": CALM}]
    response = await api.client.post("/api/v1/diagnosis/assess",
                                     json={**api.body, "message": CRITICAL, "conversation_history": history})
    assert response.status_code == 200
