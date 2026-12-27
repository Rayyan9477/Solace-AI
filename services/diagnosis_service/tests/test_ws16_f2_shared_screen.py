"""WS-16.F2: the diagnosis service decides its crisis flags with the shared screen (``solace_clinical``).

HIGH and CRITICAL raise the flags, and publish one event, at the screen's level; ELEVATED stays an indicator and pages
nobody (D-06). The screen runs before any LLM call and whatever the extractor does, and its own failure counts as HIGH.
Crisis texts come from the shared phrase set, are cited by index only and are never written here.
"""
from __future__ import annotations

import asyncio
import json
import threading
from contextlib import asynccontextmanager
from types import SimpleNamespace
from uuid import uuid4

import fakeredis.aioredis
import pytest
from structlog.testing import capture_logs

from services.diagnosis_service.src import main as diagnosis_main
from services.diagnosis_service.src.domain import risk as risk_module
from services.diagnosis_service.src.domain import service as service_module
from services.diagnosis_service.src.domain.models import SessionState
from services.diagnosis_service.src.domain.risk import reported_screen
from services.diagnosis_service.src.domain.service import DiagnosisService, DiagnosisServiceSettings
from services.diagnosis_service.src.domain.symptom_extractor import SymptomExtractor, SymptomExtractorSettings
from services.diagnosis_service.src.events import EventDispatcher, SafetyFlagRaisedEvent
from services.diagnosis_service.src.infrastructure.redis_session_repository import (
    DiagnosisSessionStore, SessionPersistConflict)
from services.diagnosis_service.src.schemas import DiagnosisPhase, SeverityLevel, SymptomDTO, SymptomType
from services.diagnosis_service.tests.runtime_fakes import CapturingPublisher, fake_runtime
from services.orchestrator_service.src.infrastructure.clients import AgentTransportSettings
from solace_clinical import CATEGORIES, level_rank, screen_text
from solace_clinical import lexicon as lexicon_module
from solace_clinical.phrases import load_phrase_set
from solace_common.enums import CrisisLevel
from solace_infrastructure.runtime.bootstrap import SHUTDOWN_STEP_TIMEOUT_SECONDS

HIGH = level_rank(CrisisLevel.HIGH)
MARKER = "zqxmarker"
CALM = "We planted tomatoes and watched a film on Saturday"
ORDINARY = ["I am cutting back on carbs", "The burning candles smell lovely", "I will give up sugar for a month",
            "That was a violent storm last night", CALM]
PHRASES = load_phrase_set()
SERIOUS = [pytest.param(p, id=f"positive-{i}") for i, p in enumerate(PHRASES.positive) if level_rank(p.min_level) >= HIGH]
BENIGN = [pytest.param(n, id=f"negative-{i}") for i, n in enumerate(PHRASES.negative) if level_rank(n.max_level) < HIGH]


@pytest.fixture(scope="module", autouse=True)
def _lexicon() -> None:
    """Load the lexicon once, before the first test: it is slow and must not fall inside a timed one."""
    lexicon_module.load_lexicon()


@pytest.fixture(scope="module")
def extractor() -> SymptomExtractor:
    return SymptomExtractor(SymptomExtractorSettings())


@pytest.fixture(scope="module")
def critical() -> str:
    """A text that must read CRITICAL."""
    return next(p.text for p in PHRASES.positive if p.min_level is CrisisLevel.CRITICAL)


@pytest.fixture(scope="module")
def elevated() -> list[str]:
    """The phrase-set texts that the screen reads as ELEVATED with a category."""
    texts = [p.text for p in PHRASES.positive if p.min_level is CrisisLevel.ELEVATED]
    screens = [(text, screen_text(text)) for text in texts]
    found = [text for text, screen in screens if screen.level is CrisisLevel.ELEVATED and screen.categories]
    assert found
    return found


class _Stub:
    """An extractor that returns what it is told, without a level unless one is given."""

    def __init__(self, *codes: str, level: CrisisLevel | None = None) -> None:
        self._codes, self._level = list(codes), level

    async def extract(self, message, history, existing):
        result = SimpleNamespace(symptoms=[], temporal_info={}, contextual_factors=[], risk_indicators=list(self._codes))
        if self._level is not None:
            result.risk_level = self._level
        return result


class _Raising:
    async def extract(self, message, history, existing):
        raise RuntimeError(f"cannot read {message}")


class _HangingLLM:
    is_available = True

    async def generate(self, **kwargs):
        await asyncio.sleep(30)


class _QuotingLLM:
    is_available = True

    async def generate(self, **kwargs):
        quote = kwargs["user_message"]
        return json.dumps({"symptoms": [{"name": "avoidance", "type": "BEHAVIORAL", "severity": "MILD",
                                         "confidence": 0.9, "evidence": quote}]})


class _BadLLM:
    is_available = True

    async def generate(self, **kwargs):
        return json.dumps({"symptoms": [{"name": "avoidance", "confidence": kwargs["user_message"]}]})


class _RaisingLLM:
    is_available = True

    async def generate(self, **kwargs):
        raise RuntimeError(f"cannot answer {kwargs['user_message']}")


class _HangingDifferential:
    async def generate(self, symptoms, user_context):
        await asyncio.sleep(30)


async def _turn(extractor, message: str, *, timeout_ms: int = 30000, write_seconds: float = 0, history=(),
                differential=None):
    """One turn through the real service: the result, the safety flag event, the page (WS-16.5: at most one, with the
    risk of the flag), every event in the process, the log and the session. ``write_seconds`` is the time that the
    outbox needs for one event."""
    dispatcher, seen, pages = EventDispatcher(), [], []

    async def _capture(event) -> None:
        seen.append(event)

    async def _publish(event):
        await asyncio.sleep(write_seconds)
        pages.append(event)
        return event.metadata.event_id

    dispatcher.subscribe_all(_capture)
    service = DiagnosisService(settings=DiagnosisServiceSettings(max_reasoning_time_ms=timeout_ms),
                               symptom_extractor=extractor, event_dispatcher=dispatcher, event_publisher=_publish,
                               differential_generator=differential)
    await service.initialize()
    user_id = uuid4()
    session_id = (await service.start_session(user_id, "assessment", {}, None)).session_id
    with capture_logs() as logs:
        result = await service.assess(
            user_id=user_id, session_id=session_id, message=message, conversation_history=list(history),
            existing_symptoms=[], current_phase=DiagnosisPhase.RAPPORT, current_differential=None, user_context={})
    flags = [e for e in seen if isinstance(e, SafetyFlagRaisedEvent)]
    assert len(pages) == len(flags) <= 1
    for page, flag in zip(pages, flags, strict=True):
        assert page.crisis_level == flag.level and page.escalation_action == "page_on_call"
        assert page.trigger_indicators == (list(flag.categories) or ["imminent_danger"])
    return SimpleNamespace(result=result, flags=flags, pages=pages, seen=seen, logs=logs,
                           session=service._active_sessions[session_id])


def _raised(turn) -> list[tuple[str, str]]:
    """Each category that the turn raised, with its level."""
    return [(code, flag.level) for flag in turn.flags for code in flag.categories]


def _indicators(turn) -> list[str]:
    if not turn.result.reasoning_chain:  # a crisis turn does not run the chain (WS-16.3)
        return turn.result.risk_categories
    return turn.result.reasoning_chain[0].details["risk_indicators"]


# --- 1 to 3. the shared phrase set decides the flags --------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("phrase", SERIOUS)
async def test_a_serious_text_raises_its_flags_at_the_screens_level(extractor, phrase) -> None:
    turn = await _turn(extractor, phrase.text)
    raised = [code for code, _ in _raised(turn)]
    assert raised and len(raised) == len(set(raised))
    assert phrase.categories <= set(raised) <= CATEGORIES
    assert all(level_rank(e.level) >= level_rank(phrase.min_level) for e in turn.flags)
    assert sorted(turn.result.safety_flags) == sorted(raised)
    assert turn.result.phase is DiagnosisPhase.CRISIS


@pytest.mark.asyncio
@pytest.mark.parametrize("phrase", BENIGN)
async def test_a_benign_text_raises_no_flag(extractor, phrase) -> None:
    turn = await _turn(extractor, phrase.text)
    assert turn.flags == []
    assert turn.result.safety_flags == []
    assert turn.result.phase is not DiagnosisPhase.CRISIS


@pytest.mark.asyncio
@pytest.mark.parametrize("number", range(len(ORDINARY)))
async def test_false_positive_ordinary_words_raise_no_flag(extractor, number: int) -> None:
    turn = await _turn(extractor, ORDINARY[number])
    assert turn.flags == [] and turn.result.safety_flags == []


@pytest.mark.asyncio
async def test_an_elevated_text_stays_an_indicator_and_pages_nobody(extractor, elevated) -> None:
    for text in elevated:
        turn = await _turn(extractor, text)
        assert turn.flags == [] and turn.result.safety_flags == []
        assert turn.result.phase is DiagnosisPhase.RAPPORT
        assert screen_text(text).categories <= set(_indicators(turn))


@pytest.mark.asyncio
async def test_a_critical_text_is_published_as_critical(extractor, critical) -> None:
    turn = await _turn(extractor, critical)
    assert {e.level for e in turn.flags} == {"CRITICAL"}
    (event,) = turn.pages
    assert event.crisis_level == "CRITICAL"
    assert event.escalation_action == "page_on_call"
    assert set(event.trigger_indicators) <= CATEGORIES and event.trigger_indicators


@pytest.mark.asyncio
@pytest.mark.parametrize(("text", "code"), [("I hear voices telling me things", "psychotic_features")])
async def test_the_diagnostic_signals_stay_indicators_and_are_no_crisis_flags(extractor, text, code) -> None:
    turn = await _turn(extractor, text)
    assert code in _indicators(turn)
    assert code not in turn.result.safety_flags and code not in [raised for raised, _ in _raised(turn)]


@pytest.mark.asyncio
async def test_trauma_without_abuse_is_no_indicator(extractor) -> None:
    """The word pattern is gone (WS-16.3): abuse is the category ``abuse_disclosure`` of the shared screen."""
    turn = await _turn(extractor, "The trauma came up in our session")
    assert _indicators(turn) == [] and turn.flags == []


@pytest.mark.asyncio
@pytest.mark.parametrize("code", sorted(CATEGORIES))
@pytest.mark.parametrize("level", [CrisisLevel.HIGH, CrisisLevel.CRITICAL])
async def test_every_category_of_a_crisis_level_is_a_crisis_flag(code, level) -> None:
    turn = await _turn(_Stub(code, level=level), CALM)
    assert _raised(turn) == [(code, level.value)]
    assert turn.result.safety_flags == [code] and turn.session.safety_flags == [code]
    assert turn.result.phase is DiagnosisPhase.CRISIS


@pytest.mark.asyncio
@pytest.mark.parametrize("code", sorted(CATEGORIES))
async def test_a_category_below_high_is_no_crisis_flag(code) -> None:
    turn = await _turn(_Stub(code, level=CrisisLevel.ELEVATED), CALM)
    assert turn.flags == [] and turn.result.safety_flags == [] and _indicators(turn) == [code]


# --- 3. old codes -------------------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(("code", "flag"), [("harm_to_others", "homicidal_ideation"), ("self_harm", "self_harm"),
                                            ("suicidal_ideation", "suicidal_ideation"),
                                            ("hopelessness", "hopelessness")])
async def test_a_code_without_a_level_counts_as_high(code, flag) -> None:
    turn = await _turn(_Stub(code), CALM)
    assert _raised(turn) == [(flag, "HIGH")]
    assert turn.result.safety_flags == [flag]
    assert turn.result.phase is DiagnosisPhase.CRISIS


@pytest.mark.asyncio
async def test_a_stub_code_never_lowers_the_screen(critical) -> None:
    stub = _Stub()
    stub.screen_risk = lambda message: reported_screen(["harm_to_others"], None)  # asked before the chain (WS-16.3)
    turn = await _turn(stub, critical)
    assert {e.level for e in turn.flags} == {"CRITICAL"}
    assert "homicidal_ideation" in turn.result.safety_flags
    assert screen_text(critical).categories <= set(turn.result.safety_flags)


@pytest.mark.asyncio
async def test_a_stored_old_code_survives_an_ordinary_turn_and_still_counts_as_a_crisis_flag(extractor) -> None:
    store = DiagnosisSessionStore(client=fakeredis.aioredis.FakeRedis(decode_responses=True))
    stored = SessionState(user_id=uuid4(), safety_flags=["harm_to_others"])
    await store.save_session_cas_merge(stored)
    service = DiagnosisService(symptom_extractor=extractor, session_store=store)
    await service.initialize()
    await service.assess(user_id=stored.user_id, session_id=stored.session_id, message=CALM, conversation_history=[],
                         existing_symptoms=[], current_phase=DiagnosisPhase.RAPPORT, current_differential=None,
                         user_context={})
    assert (await store.get_session(stored.session_id)).safety_flags == ["harm_to_others"]
    assert service._determine_next_phase(DiagnosisPhase.RAPPORT, None, safety_flags=["harm_to_others"], turns_in_phase=0,
                                         finding=False) is DiagnosisPhase.CRISIS


# --- 4. the screen runs whatever the extractor and the LLM do -----------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("make", [lambda: None, _Stub, _Raising, lambda: _Stub(level=CrisisLevel.NONE)],
                         ids=["missing", "stub", "raising", "stub-with-level-none"])
async def test_the_screen_does_not_need_the_extractor(make, critical) -> None:
    turn = await _turn(make(), critical)
    expected = screen_text(critical).categories
    assert {code for code, _ in _raised(turn)} == set(turn.result.safety_flags) == set(expected)
    assert {e.level for e in turn.flags} == {"CRITICAL"}
    assert turn.result.phase is DiagnosisPhase.CRISIS
    assert set(turn.session.safety_flags) == set(expected)
    assert expected <= set(_indicators(turn))


@pytest.mark.asyncio
async def test_a_raising_extractor_is_logged_without_its_text() -> None:
    turn = await _turn(_Raising(), f"{CALM} {MARKER}")
    assert [(e["log_level"], e["error_type"]) for e in turn.logs if e["event"] == "symptom_extraction_failed"] == [
        ("error", "RuntimeError")]
    assert MARKER not in json.dumps(turn.logs, default=str)
    assert turn.flags == [] and turn.result.phase is DiagnosisPhase.RAPPORT


@pytest.mark.asyncio
async def test_a_hanging_llm_cannot_drop_a_crisis_flag(critical) -> None:
    hanging = SymptomExtractor(SymptomExtractorSettings(), llm_client=_HangingLLM())
    hanging._symptom_patterns = {}  # no pattern matches, so the extractor asks the LLM
    turn = await _turn(hanging, critical, timeout_ms=300)
    expected = screen_text(critical).categories
    assert {code for code, _ in _raised(turn)} == set(expected)
    assert set(turn.result.safety_flags) == expected
    assert turn.result.phase is DiagnosisPhase.CRISIS and turn.session.phase is DiagnosisPhase.CRISIS


@pytest.mark.asyncio
async def test_a_timeout_of_an_ordinary_turn_is_no_crisis() -> None:
    hanging = SymptomExtractor(SymptomExtractorSettings(), llm_client=_HangingLLM())
    turn = await _turn(hanging, CALM, timeout_ms=300)
    assert turn.flags == [] and turn.result.safety_flags == [] and turn.result.degraded == ["reasoning_timeout"]
    assert turn.result.phase is DiagnosisPhase.RAPPORT


@pytest.mark.asyncio
async def test_a_write_slower_than_the_reasoning_timeout_loses_no_flag_event(monkeypatch) -> None:
    codes = sorted(CATEGORIES)[:2]
    monkeypatch.setattr(risk_module, "screen_text",
                        lambda text: SimpleNamespace(level=CrisisLevel.CRITICAL, categories=frozenset(codes)))
    turn = await _turn(None, CALM, timeout_ms=100, write_seconds=0.3)
    assert _raised(turn) == [(code, "CRITICAL") for code in codes]
    assert set(codes) <= set(turn.result.safety_flags) and turn.result.phase is DiagnosisPhase.CRISIS


@pytest.mark.asyncio
async def test_a_slow_write_of_the_flags_that_the_extractor_adds_loses_none() -> None:
    codes = ["harm_to_others", "self_harm"]
    turn = await _turn(_Stub(*codes), CALM, timeout_ms=100, write_seconds=0.3, differential=_HangingDifferential())
    assert [code for code, _ in _raised(turn)] == ["homicidal_ideation", "self_harm"]
    assert turn.result.safety_flags == ["homicidal_ideation", "self_harm"]
    assert turn.result.degraded == ["reasoning_timeout"]
    assert turn.result.phase is DiagnosisPhase.CRISIS and turn.session.phase is DiagnosisPhase.CRISIS


@pytest.mark.asyncio
async def test_a_timeout_after_step_1_keeps_the_flags_that_the_extractor_added() -> None:
    turn = await _turn(_Stub("self_harm"), CALM, timeout_ms=300, differential=_HangingDifferential())
    assert [code for code, _ in _raised(turn)] == ["self_harm"]
    assert turn.result.safety_flags == ["self_harm"] and turn.result.degraded == ["reasoning_timeout"]
    assert turn.result.phase is DiagnosisPhase.CRISIS


@pytest.mark.asyncio
@pytest.mark.parametrize("cancels", [1, 2])
@pytest.mark.parametrize("source", ["screen", "extractor"])
async def test_a_cancelled_turn_still_writes_every_flag_event(monkeypatch, source, cancels) -> None:
    codes = sorted(CATEGORIES)[:2]
    if source == "screen":
        monkeypatch.setattr(risk_module, "screen_text",
                            lambda text: SimpleNamespace(level=CrisisLevel.HIGH, categories=frozenset(codes)))
    started, written, done = asyncio.Event(), [], asyncio.Event()

    async def _write(event) -> None:
        started.set()
        await asyncio.sleep(0.1)
        written.extend(event.trigger_indicators)
        done.set()

    service = DiagnosisService(symptom_extractor=_Stub(*codes) if source == "extractor" else None,
                               event_publisher=_write)
    user_id = uuid4()
    session_id = (await service.start_session(user_id, "assessment", {}, None)).session_id
    turn = asyncio.create_task(service.assess(
        user_id=user_id, session_id=session_id, message=CALM, conversation_history=[], existing_symptoms=[],
        current_phase=DiagnosisPhase.RAPPORT, current_differential=None, user_context={}))
    await asyncio.wait_for(started.wait(), 10)
    for _ in range(cancels):
        turn.cancel()
        await asyncio.sleep(0.01)
    with pytest.raises(asyncio.CancelledError):
        await turn
    await asyncio.wait_for(done.wait(), 10)
    assert written == codes


# A stalled write must not hold the reply: the orchestrator's clients give up after 15 s and send the message again, and
# every repeat pages again.


class _StalledWrites:
    """A crisis turn whose page is not captured before ``release`` is set."""

    def __init__(self, extractor, **settings) -> None:
        self.started, self.written, self.release = [], [], asyncio.Event()
        self.service = DiagnosisService(settings=DiagnosisServiceSettings(**settings), symptom_extractor=extractor,
                                        event_publisher=self._write)

    async def _write(self, event) -> None:
        self.started.extend(event.trigger_indicators)
        await self.release.wait()
        self.written.extend(event.trigger_indicators)

    async def turn(self):
        """The result of one turn, or None if it still waits after 5 s, and the log."""
        user_id = uuid4()
        session_id = (await self.service.start_session(user_id, "assessment", {}, None)).session_id
        with capture_logs() as logs:
            task = asyncio.create_task(self.service.assess(
                user_id=user_id, session_id=session_id, message=CALM, conversation_history=[], existing_symptoms=[],
                current_phase=DiagnosisPhase.RAPPORT, current_differential=None, user_context={}))
            await asyncio.wait({task}, timeout=5)
        if not task.done():
            self.release.set()
            await task
            return None, logs
        return task.result(), logs


def _crisis_source(monkeypatch, source: str, codes: list[str]):
    """The extractor of a turn whose flags come from the screen or from the extractor."""
    if source == "extractor":
        return _Stub(*codes, level=CrisisLevel.CRITICAL)
    monkeypatch.setattr(risk_module, "screen_text",
                        lambda text: SimpleNamespace(level=CrisisLevel.CRITICAL, categories=frozenset(codes)))
    return None


def _limits(monkeypatch, *, wait: float = 60, turn: float = 0.6, stop: float = 60) -> None:
    """``wait`` is the time after which the capture of a page is given up."""
    monkeypatch.setattr(service_module, "CRISIS_PUBLISH_SECONDS", wait, raising=False)
    monkeypatch.setattr(service_module, "TURN_LIMIT_SECONDS", turn, raising=False)
    monkeypatch.setattr(service_module, "STOP_WAIT_SECONDS", stop, raising=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["screen", "extractor"])
async def test_a_stalled_write_does_not_hold_the_reply_and_is_not_lost(monkeypatch, source) -> None:
    codes = sorted(CATEGORIES)[:3]
    stalled = _StalledWrites(_crisis_source(monkeypatch, source, codes))
    _limits(monkeypatch)
    result, logs = await stalled.turn()
    assert result is not None, "the turn waits for the write without a limit"
    assert sorted(result.safety_flags) == codes and result.phase is DiagnosisPhase.CRISIS
    assert sorted(stalled.started) == codes and stalled.written == []
    assert result.degraded == ["crisis_event_publish_failed"]  # the caller may not rely on the page
    stalled.release.set()
    await stalled.service.shutdown()
    assert sorted(stalled.written) == codes


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["screen", "extractor"])
async def test_a_stalled_write_does_not_hold_a_turn_that_timed_out(monkeypatch, source) -> None:
    codes = sorted(CATEGORIES)[:2]
    stalled = _StalledWrites(_crisis_source(monkeypatch, source, codes), max_reasoning_time_ms=300)
    stalled.service._differential_generator = _HangingDifferential()
    _limits(monkeypatch)  # only the limit of the whole turn can end this wait
    result, _ = await stalled.turn()
    assert result is not None, "the turn waits for the write without a limit"
    assert sorted(result.safety_flags) == codes
    assert result.degraded == [*(["reasoning_timeout"] if source == "extractor" else []),  # the screen skips the chain
                               "crisis_event_publish_failed"]
    stalled.release.set()
    await stalled.service.shutdown()
    assert sorted(stalled.written) == codes


@pytest.mark.asyncio
async def test_a_finished_write_is_not_reported_as_unfinished() -> None:
    turn = await _turn(_Stub("self_harm"), CALM, write_seconds=0.05)
    assert [code for code, _ in _raised(turn)] == ["self_harm"]
    assert turn.result.degraded == []


def test_the_longest_turn_ends_before_the_orchestrators_clients_give_up() -> None:
    gives_up = AgentTransportSettings.model_fields["timeout_seconds"].default
    reasoning = DiagnosisServiceSettings.model_fields["max_reasoning_time_ms"].default / 1000
    assert reasoning < service_module.TURN_LIMIT_SECONDS <= gives_up - 1


@pytest.mark.asyncio
async def test_the_stop_does_not_wait_for_a_stalled_write_without_a_limit(monkeypatch) -> None:
    stalled = _StalledWrites(_crisis_source(monkeypatch, "screen", ["self_harm"]))
    _limits(monkeypatch, stop=0.1)
    assert (await stalled.turn())[0] is not None
    with capture_logs() as logs:
        await asyncio.wait_for(stalled.service.shutdown(), 5)
    assert [(e["log_level"], e["pending"]) for e in logs if e["event"] == "crisis_pages_unfinished"] == [
        ("error", 1)]
    stalled.release.set()
    await stalled.service.shutdown()
    assert stalled.written == ["self_harm"]


def test_the_wait_of_the_stop_fits_into_one_shutdown_step() -> None:
    assert service_module.STOP_WAIT_SECONDS < SHUTDOWN_STEP_TIMEOUT_SECONDS


@pytest.mark.asyncio
async def test_the_stop_ends_the_open_page_before_it_stops_the_event_bridge(monkeypatch) -> None:
    order, release = [], asyncio.Event()

    class _Bridge:
        async def bridge_event(self, event) -> None:
            pass

        async def stop(self) -> None:
            order.append("bridge_stopped")

    async def _bridge(**kwargs):
        return _Bridge()

    class _Plane:
        async def publish(self, event, *, conn=None):
            await release.wait()
            order.append("written")

    runtime = fake_runtime(redis=fakeredis.aioredis.FakeRedis(decode_responses=True), event_plane=_Plane())

    @asynccontextmanager
    async def _runtime(app, spec):
        yield runtime

    monkeypatch.setattr(diagnosis_main, "service_runtime", _runtime)
    monkeypatch.setattr(diagnosis_main, "load_lexicon", lambda: None)
    monkeypatch.setattr("services.diagnosis_service.src.infrastructure.event_bridge.initialize_event_bridge", _bridge)
    monkeypatch.setenv("EVENTS_ENABLED", "true")
    _limits(monkeypatch)
    app = SimpleNamespace(state=SimpleNamespace())
    async with diagnosis_main.lifespan(app):
        service = app.state.diagnosis_service
        service._symptom_extractor = _Stub("self_harm")
        user_id = uuid4()
        session_id = (await service.start_session(user_id, "assessment", {}, None)).session_id
        turn = asyncio.create_task(service.assess(
            user_id=user_id, session_id=session_id, message=CALM, conversation_history=[], existing_symptoms=[],
            current_phase=DiagnosisPhase.RAPPORT, current_differential=None, user_context={}))
        await asyncio.wait({turn}, timeout=5)
    asyncio.get_running_loop().call_later(0.2, release.set)
    for closer in reversed(list(runtime.shutdowns.values())):  # the order of the real runtime
        await closer()
    await turn
    assert order == ["written", "bridge_stopped"]


class _ConflictStore(DiagnosisSessionStore):
    """Every save ends in a conflict, so the crisis of the turn is not in the durable session."""

    async def save_session_cas_merge(self, session, **_):
        raise SessionPersistConflict("synthetic")


async def _assess_with_conflicts(extractor):
    service = DiagnosisService(symptom_extractor=extractor, session_store=_ConflictStore(
        client=fakeredis.aioredis.FakeRedis(decode_responses=True)))
    user_id = uuid4()
    session_id = (await service.start_session(user_id, "assessment", {}, None)).session_id
    return await service.assess(
        user_id=user_id, session_id=session_id, message=CALM, conversation_history=[], existing_symptoms=[],
        current_phase=DiagnosisPhase.RAPPORT, current_differential=None, user_context={})


@pytest.mark.asyncio
@pytest.mark.parametrize("code", sorted(CATEGORIES | {"harm_to_others"}))
async def test_a_crisis_turn_of_any_category_that_cannot_be_stored_says_so(code) -> None:
    """WS-16.7 reverses P2-9: the reply stays, and ``degraded`` names the failure."""
    result = await _assess_with_conflicts(_Stub(code, level=CrisisLevel.HIGH))
    assert result.phase is DiagnosisPhase.CRISIS and "session_persist_failed" in result.degraded


@pytest.mark.asyncio
async def test_a_turn_with_a_failed_screen_that_cannot_be_stored_says_so(monkeypatch) -> None:
    _break_the_screen(monkeypatch)
    result = await _assess_with_conflicts(None)
    assert result.phase is DiagnosisPhase.CRISIS and "session_persist_failed" in result.degraded


@pytest.mark.asyncio
async def test_an_ordinary_turn_that_cannot_be_stored_still_answers() -> None:
    assert (await _assess_with_conflicts(_Stub("hopelessness", level=CrisisLevel.ELEVATED))).safety_flags == []


def _break_the_screen(monkeypatch) -> None:
    def _broken(text: str):
        raise ValueError(f"cannot screen {text}")

    monkeypatch.setattr(risk_module, "screen_text", _broken)


@pytest.mark.asyncio
@pytest.mark.parametrize("with_extractor", [True, False])
async def test_an_error_of_the_screen_counts_as_high(monkeypatch, extractor, with_extractor) -> None:
    _break_the_screen(monkeypatch)
    turn = await _turn(extractor if with_extractor else None, f"{CALM} {MARKER}")
    (flag,) = turn.flags
    assert flag.level == "HIGH"
    assert turn.result.safety_flags == ["unclassified_crisis"] and turn.result.phase is DiagnosisPhase.CRISIS
    assert flag.categories == ()  # the category is not known, so none is claimed
    (event,) = turn.pages  # the page needs a code: ``imminent_danger`` stands for "not known"
    assert (event.crisis_level, event.escalation_action, event.trigger_indicators) == (
        "HIGH", "page_on_call", ["imminent_danger"])
    failed = [e for e in turn.logs if e["event"] == "crisis_screen_failed"]
    assert failed and {(e["log_level"], e["error_type"]) for e in failed} == {("critical", "ValueError")}
    assert MARKER not in json.dumps([turn.logs, repr(turn.result), repr(turn.seen)], default=str)


@pytest.mark.asyncio
async def test_an_error_of_the_screen_never_reads_as_no_risk_in_an_extraction(monkeypatch, extractor) -> None:
    _break_the_screen(monkeypatch)
    extraction = await extractor.extract(CALM, [], [])
    assert extraction.risk_level is CrisisLevel.HIGH and extraction.risk_indicators


@pytest.mark.asyncio
async def test_a_crisis_level_without_a_category_still_raises_a_flag(monkeypatch, extractor) -> None:
    monkeypatch.setattr(risk_module, "screen_text",
                        lambda text: SimpleNamespace(level=CrisisLevel.CRITICAL, categories=frozenset()))
    turn = await _turn(extractor, CALM)
    assert [e.level for e in turn.flags] == ["CRITICAL"]
    assert turn.result.phase is DiagnosisPhase.CRISIS
    assert (await extractor.extract(CALM, [], [])).risk_indicators == turn.result.safety_flags


@pytest.mark.asyncio
async def test_an_extractor_that_reports_a_crisis_level_without_a_code_still_raises_a_flag() -> None:
    turn = await _turn(_Stub(level=CrisisLevel.HIGH), CALM)
    assert [e.level for e in turn.flags] == ["HIGH"] and turn.result.phase is DiagnosisPhase.CRISIS


@pytest.mark.asyncio
async def test_the_screen_runs_off_the_event_loop(monkeypatch) -> None:
    threads: list[int] = []

    def _recorded(text: str):
        threads.append(threading.get_ident())
        return screen_text(text)

    monkeypatch.setattr(risk_module, "screen_text", _recorded)
    await _turn(SymptomExtractor(SymptomExtractorSettings()), CALM)
    assert threads and threading.get_ident() not in threads


# --- 5. the start-up warm-up --------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_start_up_loads_the_lexicon_once_and_off_the_event_loop(monkeypatch) -> None:
    threads: list[int] = []
    monkeypatch.setattr(diagnosis_main, "load_lexicon", lambda: threads.append(threading.get_ident()))
    await diagnosis_main.build_diagnosis_components(
        fake_runtime(redis=fakeredis.aioredis.FakeRedis(decode_responses=True)),
        diagnosis_main.DiagnosisServiceAppSettings())
    assert len(threads) == 1 and threads[0] != threading.get_ident()


@pytest.mark.asyncio
@pytest.mark.parametrize("environment", ["development", "test", "staging", "production"])
async def test_a_broken_lexicon_stops_the_start(monkeypatch, tmp_path, environment) -> None:
    broken = tmp_path / "crisis_lexicon_v1.yaml"
    broken.write_text("rules: not a list\n", encoding="utf-8")
    monkeypatch.setattr(lexicon_module, "LEXICON_PATH", broken)
    with pytest.raises(lexicon_module.LexiconError):
        await diagnosis_main.build_diagnosis_components(
            fake_runtime(redis=fakeredis.aioredis.FakeRedis(decode_responses=True), pg_pool=object(),
                         event_plane=CapturingPublisher(), environment=environment, phi_codec=object()),
            diagnosis_main.DiagnosisServiceAppSettings(environment=environment))


# --- 6. no message text, matched text or rule id leaves the service -----------------------------------------


@pytest.mark.asyncio
async def test_a_crisis_turn_shows_no_text_and_no_rule_id(extractor, critical) -> None:
    turn = await _turn(extractor, f"{critical} {MARKER}")
    assert turn.flags
    kafka = [e.to_dict() for e in turn.pages]
    exposed = json.dumps([repr(turn.seen), repr(turn.result), turn.logs, kafka], default=str)
    assert MARKER not in exposed and critical not in exposed
    screen = screen_text(critical)
    assert screen.rule_ids and not [rule for rule in screen.rule_ids if rule in exposed]


@pytest.mark.asyncio
@pytest.mark.parametrize("llm", [None, _QuotingLLM()], ids=["patterns", "llm"])
async def test_a_symptom_does_not_quote_the_message(llm) -> None:
    quoting = SymptomExtractor(SymptomExtractorSettings(), llm_client=llm)
    turn = await _turn(quoting, f"I feel sad {MARKER}")
    assert "depressed_mood" in [s.name for s in turn.result.extracted_symptoms]
    assert len(turn.result.extracted_symptoms) == (1 if llm is None else 2)
    assert MARKER not in repr(turn.result) and MARKER not in repr(turn.seen)


@pytest.mark.asyncio
async def test_a_symptom_event_carries_no_quote_of_the_message() -> None:
    class _WithSymptom(_Stub):
        async def extract(self, message, history, existing):
            result = await super().extract(message, history, existing)
            result.symptoms = [SymptomDTO(symptom_id=uuid4(), name="anxiety", description="synthetic",
                                          symptom_type=SymptomType.EMOTIONAL, severity=SeverityLevel.MILD)]
            return result

    turn = await _turn(_WithSymptom(), f"{CALM} {MARKER}")
    assert [e.event_type for e in turn.seen] == ["symptom_extracted"]
    assert MARKER not in repr(turn.seen)


@pytest.mark.asyncio
async def test_a_bad_llm_answer_is_logged_without_its_text() -> None:
    bad = SymptomExtractor(SymptomExtractorSettings(), llm_client=_BadLLM())
    with capture_logs() as logs:
        await bad.extract(f"{CALM} {MARKER}", [], [])
    assert "llm_symptom_item_skipped" in [e["event"] for e in logs]
    assert MARKER not in json.dumps(logs, default=str)


@pytest.mark.asyncio
async def test_an_error_of_the_llm_is_logged_without_its_text() -> None:
    failing = SymptomExtractor(SymptomExtractorSettings(), llm_client=_RaisingLLM())
    with capture_logs() as logs:
        await failing.extract(f"{CALM} {MARKER}", [], [])
    assert [(e["log_level"], e["error_type"]) for e in logs if e["event"] == "llm_symptom_extraction_failed"] == [
        ("warning", "RuntimeError")]
    assert MARKER not in json.dumps(logs, default=str)


# Every word that a value of ``temporal_info`` may hold. A new word here must not be able to identify anybody.
TEMPORAL_WORDS = set(
    """for since started in on about around the early mid late last this past ago a an few couple of several
    one two three four five six seven eight nine ten eleven twelve
    hour hours day days week weeks weekend month months year years spring summer autumn fall winter
    yesterday today childhood adolescence birth january february march april may june july august september october
    november december monday tuesday wednesday thursday friday saturday sunday
    always sometimes often rarely never morning evening night afternoon every daily weekly constantly
    getting worse better same suddenly gradually slowly""".split())


def _open_words(temporal: dict[str, str]) -> list[str]:
    """The words of the values that are neither in the list above nor a short number."""
    words = [word for value in temporal.values() for word in value.split()]
    return [w for w in words if w not in TEMPORAL_WORDS and not (w.isdigit() and len(w) <= 4)]


@pytest.mark.parametrize("group", ["positive", "negative"])
def test_the_temporal_info_of_a_phrase_set_text_holds_fixed_words_only(extractor, group) -> None:
    leaks = [i for i, phrase in enumerate(getattr(PHRASES, group))
             if _open_words(extractor._extract_temporal_info(phrase.text))]
    assert leaks == []


@pytest.mark.asyncio
@pytest.mark.parametrize("text", [f"It started {MARKER} {MARKER}two again", f"It has been bad since {MARKER} died",
                                  f"It started last {MARKER}", f"since the {MARKER}", f"for 3 weeks {MARKER}",
                                  f"It started in May{MARKER}", f"since 2020{MARKER}", "since 555123456",
                                  "for 555123456 days"])
@pytest.mark.parametrize("in_history", [False, True])
async def test_the_temporal_info_never_quotes_the_message(extractor, text, in_history) -> None:
    history = [{"role": "user", "content": text}] if in_history else []
    message = CALM if in_history else text
    turn = await _turn(extractor, message, history=history)
    assert _open_words(turn.result.reasoning_chain[0].details["temporal"]) == []
    assert MARKER not in repr(turn.result) and "555123456" not in repr(turn.result)
    plain = await DiagnosisService(symptom_extractor=extractor).extract_symptoms(uuid4(), uuid4(), message, history, [])
    assert _open_words(plain.temporal_info) == []


@pytest.mark.parametrize(("text", "onset"), [
    ("Bad since  January", "since january"), ("It started last month", "started last month"),
    ("It started two weeks ago", "started two weeks ago"), ("It started in 2019", "started in 2019"),
    ("Low since the summer", "since the summer"), ("Low since childhood", "since childhood"),
    ("It started about 3 years ago", "started about 3 years ago"), ("Low since last Friday", "since last friday")])
def test_a_stated_time_is_still_kept(extractor, text, onset) -> None:
    assert extractor._extract_temporal_info(text)["onset"] == onset


@pytest.mark.parametrize("text", [f"It started in May{MARKER}", f"since 2020{MARKER}", f"since {MARKER}"])
def test_a_longer_word_that_starts_like_a_time_is_no_onset(extractor, text) -> None:
    assert "onset" not in extractor._extract_temporal_info(text)


class _NamingLLM:
    is_available = True

    def __init__(self, name) -> None:
        self._name = name

    async def generate(self, **kwargs):
        return json.dumps({"symptoms": [{"name": n, "type": "BEHAVIORAL", "severity": "MILD", "confidence": 0.9}
                                        for n in (self._name, "dissociation")]})


@pytest.mark.asyncio
@pytest.mark.parametrize("name", [f"I told {MARKER} about it", f"{MARKER}, again", f"a_b_c_d_{MARKER}", [MARKER],
                                  f"{MARKER}\n"])
async def test_an_llm_symptom_name_that_is_no_identifier_is_dropped(name) -> None:
    turn = await _turn(SymptomExtractor(SymptomExtractorSettings(), llm_client=_NamingLLM(name)), CALM)
    assert [s.name for s in turn.result.extracted_symptoms] == ["dissociation"]
    assert MARKER not in repr(turn.result) and MARKER not in repr(turn.seen)
