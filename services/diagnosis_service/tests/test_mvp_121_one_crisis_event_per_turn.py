"""MVP-121 / MVP-260 / MVP-262 / MVP-253: one categories-only crisis event per turn, with the turn id; failures surface.

Crisis texts come from the shared phrase set, are cited by item number only and are never written here.
"""
from __future__ import annotations

import asyncio
import dataclasses
import json
import time
from decimal import Decimal
from types import SimpleNamespace
from uuid import UUID, uuid4

import fakeredis.aioredis
import httpx
import pytest
from prometheus_client import REGISTRY
from structlog.testing import capture_logs

from services.diagnosis_service.src import api as diagnosis_api
from services.diagnosis_service.src.domain import service as service_module
from services.diagnosis_service.src.domain.differential import (
    DifferentialGenerator,
    DifferentialSettings,
)
from services.diagnosis_service.src.domain.models import DiagnosisSessionForbidden
from services.diagnosis_service.src.domain.service import DiagnosisService, DiagnosisServiceSettings
from services.diagnosis_service.src.domain.symptom_extractor import (
    SymptomExtractor,
    SymptomExtractorSettings,
)
from services.diagnosis_service.src.events import (
    EventDispatcher,
    EventFactory,
    SafetyFlagRaisedEvent,
    build_crisis_detected_event,
    to_kafka_event,
)
from services.diagnosis_service.src.infrastructure import event_bridge
from services.diagnosis_service.src.main import (
    DiagnosisServiceAppSettings,
    build_diagnosis_components,
    create_application,
)
from services.diagnosis_service.src.schemas import DiagnosisPhase, SymptomDTO, SymptomType
from services.diagnosis_service.tests.runtime_fakes import (
    CapturingDispatcher,
    CapturingPublisher,
    fake_runtime,
)
from solace_clinical.phrases import load_phrase_set
from solace_common.enums import CrisisLevel
from solace_events import service_plane
from solace_events.errors import EventPublishError
from solace_events.schemas import EVENT_REGISTRY, CrisisDetectedEvent
from solace_infrastructure.runtime import StartupDependencyError
from solace_infrastructure.runtime.bootstrap import SHUTDOWN_STEP_TIMEOUT_SECONDS
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user

# The runtime middleware keeps a UUID, also one whose digits read like a phone number (WS-09.14). It replaces an id that
# looks like PHI, such as PHI_LIKE_TURN.
TURN = UUID("3d1849be-86fd-4ccc-b5f2-3c6ae65f87ab")
DIGITS_TURN = UUID("00000000-0000-4000-e000-000000000001")
PHI_LIKE_TURN = "call 555-010-0199"
MARKER = "zqxmarker"
CALM = "We planted tomatoes and watched a film on Saturday"
ELEVATED = "Everything feels hopeless lately"
POSITIVE = load_phrase_set().positive
HIGH_TEXT, CRITICAL_TEXT = f"{POSITIVE[95].text}. {MARKER}", f"{POSITIVE[15].text}. {MARKER}"
CRISIS_REPLY = "your safety is my top priority"
FAILED, UNPUBLISHED = "crisis_event_publish_failed", "crisis_event_unpublished"
# Each level that pages, with a message of two categories that screens at it. The tests pin the level, so that neither
# can pass for the other.
each_crisis_level = pytest.mark.parametrize(("message", "level", "categories"), [
    (HIGH_TEXT, CrisisLevel.HIGH, ["means_access", "self_harm"]),
    (CRITICAL_TEXT, CrisisLevel.CRITICAL, ["suicidal_ideation", "suicide_plan"]),
], ids=["HIGH", "CRITICAL"])
pytestmark = pytest.mark.asyncio


class _LLM:
    """Reports one symptom, or fails the test when a crisis message reaches it."""
    is_available = True

    def __init__(self, name: str = "anxiety") -> None:
        self._name, self.calls = name, 0

    async def generate(self, **kwargs):
        self.calls += 1
        return json.dumps({"symptoms": [{"name": self._name, "type": "COGNITIVE", "severity": "SEVERE",
                                         "confidence": 0.9, "evidence": kwargs["user_message"]}]})


class _Reporting:
    """An extractor that reports codes at a level, or raises. The screen of the service sees nothing."""

    def __init__(self, *codes: str, level: CrisisLevel | None = None, error: Exception | None = None) -> None:
        self._codes, self._level, self._error = list(codes), level, error

    async def extract(self, message, history, existing):
        if self._error is not None:
            raise self._error
        return SimpleNamespace(symptoms=[], temporal_info={}, contextual_factors=[], risk_indicators=self._codes,
                               risk_level=self._level)


class _HangingDifferential:
    def __init__(self) -> None:
        self.entered = asyncio.Event()

    async def generate(self, symptoms, user_context):
        self.entered.set()
        await asyncio.sleep(30)


class _GatedPublisher(CapturingPublisher):
    """Publishes once ``gate`` is open."""

    def __init__(self) -> None:
        super().__init__()
        self.entered, self.gate = asyncio.Event(), asyncio.Event()

    async def publish(self, event, *, conn=None):
        self.entered.set()
        await self.gate.wait()
        return await super().publish(event, conn=conn)


class _StuckPublisher(CapturingPublisher):
    """Hangs and ignores its cancellation, like asyncpg on a silent connection, until ``released``."""

    def __init__(self) -> None:
        super().__init__()
        self.cancelled, self.released = 0, asyncio.Event()

    async def publish(self, event, *, conn=None):
        while not self.released.is_set():
            try:
                await self.released.wait()
            except asyncio.CancelledError:
                self.cancelled += 1
        return await super().publish(event, conn=conn)


def _svc(publisher, dispatcher=None, *, llm=None, extractor=None, differential=None, timeout_ms: int = 6000,
         store=None) -> DiagnosisService:
    return DiagnosisService(settings=DiagnosisServiceSettings(max_reasoning_time_ms=timeout_ms),
                            symptom_extractor=extractor or SymptomExtractor(SymptomExtractorSettings(), llm_client=llm),
                            differential_generator=differential or DifferentialGenerator(DifferentialSettings()),
                            event_publisher=publisher.publish if publisher else None, event_dispatcher=dispatcher,
                            session_store=store)


async def _started(svc):
    await svc.initialize()
    uid = uuid4()
    return uid, (await svc.start_session(uid, "assessment", {}, None)).session_id


async def _assess(svc, message, session=None, turn_id=TURN):
    uid, sid = session or await _started(svc)
    return await svc.assess(user_id=uid, session_id=sid, message=message, conversation_history=[],
                            existing_symptoms=[], current_phase=DiagnosisPhase.RAPPORT, current_differential=None,
                            user_context={}, turn_id=turn_id)


async def _extract(svc, message, turn_id=TURN, known=()):
    return await svc.extract_symptoms(uuid4(), uuid4(), message, [], list(known), turn_id=turn_id)


each_call = pytest.mark.parametrize("call", [_assess, _extract], ids=["assess", "extract-symptoms"])


def _count(*levels: str) -> float:
    return sum(REGISTRY.get_sample_value("solace_crisis_detected_total", {"source": "diagnosis", "level": level}) or 0
               for level in levels)


def _lost() -> float:
    return REGISTRY.get_sample_value("solace_event_publish_failures_total", {"service": "diagnosis-service"}) or 0


def _named(logs, name):
    return [entry for entry in logs if entry["event"] == name]


# --- 1. one event for the turn ------------------------------------------------------------------------------


@each_crisis_level
async def test_mvp_260_two_risk_categories_publish_one_event(message, level, categories) -> None:
    publisher, dispatcher = CapturingPublisher(), CapturingDispatcher()
    svc = _svc(publisher, dispatcher)
    uid, sid = await _started(svc)
    before, before_level = _count("ELEVATED", "HIGH", "CRITICAL"), _count(level.value)
    with capture_logs() as logs:
        result = await _assess(svc, message, (uid, sid))
    (event,) = publisher.events
    assert isinstance(event, CrisisDetectedEvent) and (event.user_id, event.session_id) == (uid, sid)
    assert event.crisis_level == level and event.detection_layer == 1 and event.confidence == Decimal("0.90")
    assert event.trigger_indicators == categories == result.risk_categories
    assert event.metadata.correlation_id == TURN and event.metadata.source_service == "diagnosis-service"
    assert event.escalation_action == "page_on_call" and event.requires_human_review is True
    assert EVENT_REGISTRY["safety.crisis.detected"].model_validate(event.to_dict()).metadata.correlation_id == TURN
    (flag,) = dispatcher.events
    assert isinstance(flag, SafetyFlagRaisedEvent) and (flag.user_id, flag.session_id) == (uid, sid)
    assert (flag.level, flag.categories, flag.detection_layer, flag.correlation_id) == (
        level.value, tuple(categories), 1, TURN)
    assert result.risk_level is level and result.phase is DiagnosisPhase.CRISIS and result.degraded == []
    assert _count("ELEVATED", "HIGH", "CRITICAL") == before + 1 and _count(level.value) == before_level + 1
    exposed = json.dumps([event.to_dict(), logs, repr(dispatcher.events)], default=str)
    assert MARKER not in exposed and message not in exposed


async def test_mvp_121_a_turn_without_an_id_gets_its_own() -> None:
    publisher = CapturingPublisher()
    svc = _svc(publisher)
    for _ in range(2):
        await _assess(svc, HIGH_TEXT, turn_id=None)
        await _extract(svc, HIGH_TEXT, turn_id=None)
    ids = [event.metadata.correlation_id for event in publisher.events]
    assert len(set(ids)) == 4 and {i.version for i in ids} == {4}


@each_call
@each_crisis_level
async def test_mvp_121_the_detection_log_holds_the_level_and_a_count_only(message, level, categories, call) -> None:
    with capture_logs() as logs:
        await call(_svc(CapturingPublisher()), message)
    (entry,) = _named(logs, "diagnosis_crisis_detected")
    assert entry.pop("session_id") and entry == {"event": "diagnosis_crisis_detected", "log_level": "warning",
                                                 "level": level.value, "category_count": len(categories)}
    assert MARKER not in json.dumps(logs, default=str)


async def test_mvp_121_the_page_is_captured_before_the_session_store_answers() -> None:
    publisher, seen = CapturingPublisher(), []

    class _Store:
        async def save_session_cas_merge(self, session, **_):
            return None

        async def get_session(self, session_id):
            await asyncio.sleep(0.05)
            seen.append(len(publisher.events))
            raise ConnectionError("synthetic")

        async def get_session_count(self, user_id):
            return 0

    result = await _assess(_svc(publisher, store=_Store()), CRITICAL_TEXT)
    assert seen == [1, 1] and len(publisher.events) == 1 and CRISIS_REPLY in result.response_text


async def test_mvp_121_a_crisis_in_another_users_session_pages_for_the_caller() -> None:
    publisher = CapturingPublisher()
    svc = _svc(publisher)
    _, sid = await _started(svc)
    caller = uuid4()
    with pytest.raises(DiagnosisSessionForbidden):
        await _assess(svc, HIGH_TEXT, (caller, sid))
    assert [(e.user_id, e.session_id) for e in publisher.events] == [(caller, sid)]


# --- 2. a crisis that only the extractor or the LLM finds ---------------------------------------------------


@each_call
async def test_mvp_260_a_crisis_that_the_llm_reports_publishes_one_event_of_layer_3(call) -> None:
    publisher, dispatcher = CapturingPublisher(), CapturingDispatcher()
    before = _count("ELEVATED", "HIGH", "CRITICAL")
    result = await call(_svc(publisher, dispatcher, llm=_LLM("suicidal_ideation")), CALM)
    (event,) = publisher.events
    assert (event.crisis_level, event.trigger_indicators) == ("HIGH", ["suicidal_ideation"])
    assert (event.detection_layer, event.confidence) == (3, Decimal("0.60"))
    assert event.metadata.correlation_id == TURN
    (flag,) = (e for e in dispatcher.events if isinstance(e, SafetyFlagRaisedEvent))
    assert (flag.level, flag.detection_layer) == ("HIGH", 3)
    assert result.risk_level is CrisisLevel.HIGH and result.degraded == []
    assert _count("ELEVATED", "HIGH", "CRITICAL") == before + 1


@pytest.mark.parametrize("level", [CrisisLevel.HIGH, CrisisLevel.CRITICAL])
@each_call
async def test_mvp_260_a_level_of_the_extractor_publishes_one_event_at_that_level(call, level) -> None:
    publisher = CapturingPublisher()
    await call(_svc(publisher, extractor=_Reporting("self_harm", "overdose", level=level)), CALM)
    assert [(e.crisis_level, e.trigger_indicators) for e in publisher.events] == [(level, ["overdose", "self_harm"])]


@each_call
async def test_mvp_260_an_extractor_that_raises_a_crisis_further_publishes_no_second_event(call) -> None:
    publisher, dispatcher = CapturingPublisher(), CapturingDispatcher()
    extractor = _Reporting("suicidal_ideation", level=CrisisLevel.CRITICAL)
    await call(_svc(publisher, dispatcher, extractor=extractor), HIGH_TEXT)
    assert len(publisher.events) == 1
    assert len([e for e in dispatcher.events if isinstance(e, SafetyFlagRaisedEvent)]) == 1


@each_call
async def test_mvp_260_each_level_that_a_turn_reaches_is_counted_once_and_paged_once(call) -> None:
    publisher = CapturingPublisher()
    before = [_count(level) for level in ("ELEVATED", "HIGH", "CRITICAL")]
    await call(_svc(publisher, extractor=_Reporting("self_harm", level=CrisisLevel.HIGH)), ELEVATED)
    assert [_count(level) for level in ("ELEVATED", "HIGH", "CRITICAL")] == [before[0] + 1, before[1] + 1, before[2]]
    assert [(e.crisis_level, e.trigger_indicators) for e in publisher.events] == [("HIGH", ["hopelessness", "self_harm"])]


async def test_mvp_121_a_cancelled_turn_does_not_take_the_page_of_the_extractor_with_it() -> None:
    """The page leaves in step 1, not after the chain: the rest of the chain can last seconds."""
    publisher, differential = CapturingPublisher(), _HangingDifferential()
    svc = _svc(publisher, extractor=_Reporting("self_harm", level=CrisisLevel.HIGH), differential=differential)
    session = await _started(svc)
    turn = asyncio.create_task(_assess(svc, CALM, session))
    await asyncio.wait_for(differential.entered.wait(), 5)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn
    assert [e.metadata.correlation_id for e in publisher.events] == [TURN]


# --- 3. a page that was not captured is never silent --------------------------------------------------------


@each_call
@each_crisis_level
async def test_mvp_253_publish_failure_is_degraded_never_silent(message, level, categories, call) -> None:
    dispatcher, lost = CapturingDispatcher(), _lost()
    with capture_logs() as logs:
        result = await call(_svc(CapturingPublisher(fail=EventPublishError(MARKER)), dispatcher), message)
    assert result.risk_level is level and result.degraded == [FAILED]
    (entry,) = _named(logs, "diagnosis_crisis_event_publish_failed")
    assert (entry["log_level"], entry["error_type"], entry["correlation_id"]) == (
        "critical", "EventPublishError", str(TURN))
    assert entry["user_id"] and entry["session_id"] and MARKER not in json.dumps(logs, default=str)
    assert _lost() == lost  # the plane has counted an error that it raised
    assert len([e for e in dispatcher.events if isinstance(e, SafetyFlagRaisedEvent)]) == 1


@each_call
@each_crisis_level
async def test_mvp_253_missing_publisher_is_flagged(message, level, categories, call) -> None:
    with capture_logs() as logs:
        result = await call(_svc(None), message)
    assert result.risk_level is level and result.degraded == [UNPUBLISHED]
    assert [e["log_level"] for e in _named(logs, "diagnosis_crisis_event_unpublished")] == ["warning"]


async def test_mvp_253_an_event_that_cannot_be_built_is_degraded_never_silent(monkeypatch) -> None:
    def broken(**kwargs):
        raise RuntimeError(MARKER)

    monkeypatch.setattr(service_module, "build_crisis_detected_event", broken)
    lost = _lost()
    with capture_logs() as logs:
        result = await _assess(_svc(CapturingPublisher()), HIGH_TEXT)
    assert CRISIS_REPLY in result.response_text and result.degraded == [FAILED]
    (entry,) = _named(logs, "diagnosis_crisis_event_publish_failed")
    assert (entry["log_level"], entry["error_type"]) == ("critical", "RuntimeError")
    assert MARKER not in json.dumps(logs, default=str) and _lost() == lost + 1


async def test_mvp_253_a_publish_that_was_cancelled_elsewhere_does_not_cancel_the_turn() -> None:
    lost = _lost()
    result = await _assess(_svc(CapturingPublisher(fail=asyncio.CancelledError())), HIGH_TEXT)
    assert CRISIS_REPLY in result.response_text and result.degraded == [FAILED] and _lost() == lost + 1


@each_call
async def test_mvp_253_a_stuck_publish_does_not_hold_the_reply(call) -> None:
    publisher = _StuckPublisher()
    svc, lost = _svc(publisher), _lost()
    began = time.monotonic()
    turn = asyncio.create_task(call(svc, CRITICAL_TEXT))
    try:
        done, _ = await asyncio.wait({turn}, timeout=3.0)
        took = time.monotonic() - began
        assert done, "the reply waited for a publish that hangs"
        assert took >= 1.9 and turn.result().degraded == [FAILED]
        assert publisher.cancelled == 1 and _lost() == lost + 1
    finally:
        publisher.released.set()
        await asyncio.wait({turn}, timeout=1.0)


async def test_mvp_253_a_failed_page_of_the_extractor_is_reported_with_the_timeout_of_the_chain() -> None:
    svc = _svc(CapturingPublisher(fail=EventPublishError("synthetic")), timeout_ms=100,
               extractor=_Reporting("self_harm", level=CrisisLevel.HIGH), differential=_HangingDifferential())
    assert (await _assess(svc, CALM)).degraded == ["reasoning_timeout", FAILED]


async def test_mvp_253_a_refused_turn_also_reports_the_lost_page() -> None:
    svc = _svc(CapturingPublisher(fail=EventPublishError("synthetic")))
    _, sid = await _started(svc)
    with pytest.raises(DiagnosisSessionForbidden) as refused:
        await _assess(svc, HIGH_TEXT, (uuid4(), sid))
    assert refused.value.degraded == [FAILED]


async def test_mvp_253_a_page_that_is_not_confirmed_at_the_limit_of_the_turn_is_reported_and_goes_on(monkeypatch) -> None:
    monkeypatch.setattr(service_module, "TURN_LIMIT_SECONDS", 0.3)
    publisher = _GatedPublisher()
    svc = _svc(publisher)
    result = await asyncio.wait_for(_assess(svc, HIGH_TEXT), 1.5)
    assert result.degraded == [FAILED] and publisher.events == []
    publisher.gate.set()
    await svc.shutdown()  # waits for the page
    assert [e.metadata.correlation_id for e in publisher.events] == [TURN]


class _SlowExtractor(_Reporting):
    async def extract(self, message, history, existing):
        await asyncio.sleep(1.6)
        return await super().extract(message, history, existing)


class _SlowDifferential(DifferentialGenerator):
    async def generate(self, symptoms, user_context):
        await asyncio.sleep(1.6)
        return await super().generate(symptoms, user_context)


@pytest.mark.parametrize(("call", "message", "work"), [
    (_assess, CALM, {"extractor": _Reporting("self_harm", level=CrisisLevel.HIGH),
                     "differential": _SlowDifferential(DifferentialSettings())}),
    (_extract, HIGH_TEXT, {"extractor": _SlowExtractor()}),
    (_extract, CALM, {"extractor": _SlowExtractor("self_harm", level=CrisisLevel.HIGH)}),
], ids=["assess", "extract-symptoms", "extract-symptoms-found-late"])
async def test_mvp_253_the_wait_for_the_page_gets_only_what_the_turn_has_left(monkeypatch, call, message, work) -> None:
    """The work takes 1.6 s of the 2 s of the turn. A wait that gets the whole limit again ends after 3.6 s."""
    monkeypatch.setattr(service_module, "TURN_LIMIT_SECONDS", 2.0)
    monkeypatch.setattr(service_module, "CRISIS_PUBLISH_SECONDS", 60)  # only the limit of the turn can end the wait
    publisher = _GatedPublisher()
    svc = _svc(publisher, **work)
    await svc.initialize()
    began = time.monotonic()
    result = await asyncio.wait_for(call(svc, message), 10)
    took = time.monotonic() - began
    assert result.risk_level is CrisisLevel.HIGH and FAILED in result.degraded and publisher.events == []
    assert 1.5 < took < 3.0, f"the reply took {took:.1f} s of a turn of 2 s"
    publisher.gate.set()
    await svc.shutdown()  # the page goes on after the reply
    assert [e.metadata.correlation_id for e in publisher.events] == [TURN]


async def test_mvp_253_the_reasoning_chain_gets_only_what_the_turn_has_left(monkeypatch) -> None:
    """The limit is so long that it never ends the turn: the log line shows the time that the chain was given."""
    monkeypatch.setattr(service_module, "TURN_LIMIT_SECONDS", 100)

    class _TimedOut:
        async def generate(self, symptoms, user_context):
            raise asyncio.TimeoutError

    async def slow_load(session_id):
        await asyncio.sleep(0.5)

    svc = _svc(CapturingPublisher(), extractor=_Reporting(), differential=_TimedOut(), timeout_ms=600_000)
    session = await _started(svc)
    monkeypatch.setattr(svc, "_load_session", slow_load)
    with capture_logs() as logs:
        assert (await _assess(svc, CALM, session)).degraded == ["reasoning_timeout"]
    (entry,) = _named(logs, "assessment_timeout")
    assert 0 < entry["timeout_ms"] <= 99_500


@each_call
async def test_mvp_121_a_cancelled_request_does_not_take_the_page_with_it(call) -> None:
    publisher = _GatedPublisher()
    svc = _svc(publisher)
    turn = asyncio.create_task(call(svc, HIGH_TEXT))
    await asyncio.wait_for(publisher.entered.wait(), 5)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn
    publisher.gate.set()
    await svc.shutdown()
    assert [e.metadata.correlation_id for e in publisher.events] == [TURN]


async def test_mvp_121_the_stop_can_wait_for_a_publish_until_it_is_given_up() -> None:
    assert (service_module.CRISIS_PUBLISH_SECONDS < service_module.STOP_WAIT_SECONDS
            < SHUTDOWN_STEP_TIMEOUT_SECONDS)


# --- 4. below HIGH no one is paged (D-06) -------------------------------------------------------------------


@each_call
async def test_mvp_260_non_crisis_turn_publishes_nothing(call) -> None:
    publisher, dispatcher = CapturingPublisher(), CapturingDispatcher()
    before = _count("NONE", "LOW", "ELEVATED", "HIGH", "CRITICAL")
    result = await call(_svc(publisher, dispatcher), CALM)
    assert publisher.events == [] and result.risk_level is CrisisLevel.NONE and result.degraded == []
    assert [e for e in dispatcher.events if isinstance(e, SafetyFlagRaisedEvent)] == []
    assert _count("NONE", "LOW", "ELEVATED", "HIGH", "CRITICAL") == before


@each_call
async def test_mvp_260_an_elevated_turn_is_counted_and_pages_no_one(call) -> None:
    publisher, dispatcher = CapturingPublisher(), CapturingDispatcher()
    before = _count("ELEVATED"), _count("HIGH", "CRITICAL")
    with capture_logs() as logs:
        result = await call(_svc(publisher, dispatcher), ELEVATED)
    assert publisher.events == [] and result.risk_level is CrisisLevel.ELEVATED and result.degraded == []
    assert [e for e in dispatcher.events if isinstance(e, SafetyFlagRaisedEvent)] == []
    assert (_count("ELEVATED"), _count("HIGH", "CRITICAL")) == (before[0] + 1, before[1])
    assert _named(logs, "diagnosis_crisis_detected") == []


# --- 5. /extract-symptoms -----------------------------------------------------------------------------------


async def test_mvp_262_extract_symptoms_publishes_for_a_crisis_and_never_asks_the_llm() -> None:
    publisher, llm = CapturingPublisher(), _LLM()
    svc, uid, sid = _svc(publisher, llm=llm), uuid4(), uuid4()
    out = await svc.extract_symptoms(uid, sid, HIGH_TEXT, [], [], turn_id=TURN)
    (event,) = publisher.events
    assert (event.user_id, event.session_id, event.metadata.correlation_id) == (uid, sid, TURN)
    assert event.trigger_indicators == out.risk_categories and "self_harm" in out.risk_indicators
    assert "self_harm" in [s.name for s in out.extracted_symptoms]  # the rules still run
    assert llm.calls == 0
    await svc.extract_symptoms(uid, sid, CALM, [], [], turn_id=TURN)
    assert llm.calls == 1  # an ordinary message still reaches it


async def test_mvp_262_extract_symptoms_publishes_before_it_extracts() -> None:
    publisher, seen = CapturingPublisher(), []

    class _Slow(_Reporting):
        async def extract(self, message, history, existing):
            await asyncio.sleep(0.05)
            seen.append(len(publisher.events))
            return await super().extract(message, history, existing)

    await _extract(_svc(publisher, extractor=_Slow()), HIGH_TEXT)
    assert seen == [1]


async def test_mvp_262_a_crisis_whose_extraction_fails_is_answered_and_not_sent_again() -> None:
    """An error would make the caller send the message, and page, again."""
    publisher = CapturingPublisher()
    known = SymptomDTO(symptom_id=uuid4(), name="synthetic", description="synthetic", symptom_type=SymptomType.POSITIVE)
    with capture_logs() as logs:
        out = await _extract(_svc(publisher, extractor=_Reporting(error=RuntimeError(MARKER))), HIGH_TEXT, known=[known])
    assert out.risk_level is CrisisLevel.HIGH and out.risk_categories == ["means_access", "self_harm"]
    assert out.degraded == ["reasoning_failed"] and len(publisher.events) == 1
    assert out.extracted_symptoms == [] and out.updated_symptoms == [known]
    assert MARKER not in json.dumps(logs, default=str)


async def test_mvp_262_an_ordinary_extraction_that_fails_still_fails() -> None:
    with pytest.raises(RuntimeError):
        await _extract(_svc(CapturingPublisher(), extractor=_Reporting(error=RuntimeError("synthetic"))), CALM)


# --- 6. the builder and the in-process flag -----------------------------------------------------------------


def _event(**changes):
    return build_crisis_detected_event(**{**{
        "user_id": uuid4(), "session_id": uuid4(), "level": CrisisLevel.HIGH, "categories": ["self_harm"], "turn_id": TURN,
        "detection_layer": 1}, **changes})


@pytest.mark.parametrize("categories", [[], ["unclassified_crisis"], [f"free text {MARKER}"]],
                         ids=["empty", "unclassified", "free-text"])
async def test_mvp_121_the_builder_keeps_a_page_without_a_known_category(categories) -> None:
    assert _event(categories=categories).trigger_indicators == ["imminent_danger"]


async def test_mvp_121_the_builder_sorts_codes_and_drops_other_text() -> None:
    event = _event(categories=["suicidal_ideation", MARKER, "self_harm", "self_harm"])
    assert event.trigger_indicators == ["self_harm", "suicidal_ideation"] and MARKER not in event.model_dump_json()


@pytest.mark.parametrize("level", [CrisisLevel.HIGH, CrisisLevel.CRITICAL])
async def test_mvp_121_dispatcher_safety_flags_are_never_bridged(level) -> None:
    flag = EventFactory.safety_flag_raised(uuid4(), uuid4(), level.value, ("self_harm",), 1, TURN)
    assert flag == SafetyFlagRaisedEvent(event_id=flag.event_id, timestamp=flag.timestamp, user_id=flag.user_id,
                                         session_id=flag.session_id, level=level.value, categories=("self_harm",),
                                         detection_layer=1, correlation_id=TURN)
    assert to_kafka_event(flag) is None


async def test_mvp_121_the_safety_flag_has_no_field_for_free_text() -> None:
    names = {f.name for f in dataclasses.fields(SafetyFlagRaisedEvent)}
    assert names >= {"level", "categories", "detection_layer", "correlation_id"}
    assert names.isdisjoint({"trigger_text", "flag_type", "severity", "recommended_action"})


async def test_mvp_121_no_event_of_a_turn_quotes_the_message() -> None:
    dispatcher = CapturingDispatcher()
    svc = _svc(CapturingPublisher(), dispatcher, llm=_LLM("suicidal_ideation"))
    result = await _assess(svc, f"{CALM} {MARKER}")
    assert {e.event_type for e in dispatcher.events} >= {"symptom_extracted", "safety_flag_raised"}
    assert {e.extracted_from for e in dispatcher.events if e.event_type == "symptom_extracted"} == {""}
    assert MARKER not in repr(dispatcher.events)
    assert result.reasoning_chain[0].input_summary == f"Message: {len(CALM) + 1 + len(MARKER)} chars"


# --- 7. the composition -------------------------------------------------------------------------------------


def _redis():
    return fakeredis.aioredis.FakeRedis(decode_responses=True)


async def test_mvp_121_startup_wires_the_event_plane() -> None:
    publisher = CapturingPublisher()
    components = await build_diagnosis_components(fake_runtime(redis=_redis(), event_plane=publisher),
                                                  DiagnosisServiceAppSettings())
    result = await _assess(components.service, HIGH_TEXT)
    assert len(publisher.events) == 1 and result.degraded == []


async def test_mvp_121_a_crisis_turn_writes_one_outbox_event_with_the_bridge_attached(monkeypatch) -> None:
    """The real plane (mock broker, outbox in memory) with the bridge subscribed, as the lifespan does it."""
    monkeypatch.delenv("EVENTS_ENABLED", raising=False)
    monkeypatch.setattr(service_plane, "_planes", {})
    monkeypatch.setattr(event_bridge, "_bridge", None)
    plane = await service_plane.start_service_event_plane("diagnosis-service", pool=None, strict=False, use_mock=True)
    dispatcher = EventDispatcher()
    try:
        bridge = await event_bridge.initialize_event_bridge(postgres_pool=None)
        dispatcher.subscribe_all(bridge.bridge_event)
        svc = _svc(plane, dispatcher)
        uid, sid = await _started(svc)
        result = await _assess(svc, HIGH_TEXT, (uid, sid))
        for _ in range(100):
            if plane.publisher._producer.get_messages():
                break
            await asyncio.sleep(0.05)
        await asyncio.sleep(0.2)  # a second event would follow
        sent = plane.publisher._producer.get_messages()
    finally:
        await plane.stop()
    assert result.degraded == [] and len(sent) == 1
    payload = sent[0][2]
    assert (payload["event_type"], payload["user_id"], payload["session_id"]) == (
        "safety.crisis.detected", str(uid), str(sid))
    assert payload["metadata"]["correlation_id"] == str(TURN)


@pytest.mark.parametrize(("service_env", "bare_env"), [("production", "test"), ("staging", "test"),
                                                       ("development", "production")])
async def test_mvp_121_a_strict_start_without_an_event_plane_is_refused(monkeypatch, service_env, bare_env) -> None:
    monkeypatch.setenv("ENVIRONMENT", bare_env)
    runtime = fake_runtime(redis=_redis(), environment=service_env, phi_codec=object())
    runtime.pg_pool = object()
    with pytest.raises(StartupDependencyError, match="events"):
        await build_diagnosis_components(runtime, DiagnosisServiceAppSettings(environment=service_env))


async def test_mvp_121_the_stop_captures_the_open_pages() -> None:
    publisher = _GatedPublisher()
    runtime = fake_runtime(redis=_redis(), event_plane=publisher)
    components = await build_diagnosis_components(runtime, DiagnosisServiceAppSettings())
    turn = asyncio.create_task(_assess(components.service, HIGH_TEXT))
    await asyncio.wait_for(publisher.entered.wait(), 5)
    asyncio.get_running_loop().call_later(0.1, publisher.gate.set)
    await runtime.shutdowns["diagnosis_service"]()  # the plane stops after every step that the service registers
    assert len(publisher.events) == 1
    await turn


# --- 8. the HTTP contract -----------------------------------------------------------------------------------


async def _post(svc, path: str, uid, sid, *, turn_header: str | None = None, **body) -> httpx.Response:
    app = create_application()
    app.state.diagnosis_service = svc
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=str(uid), token_type=TokenType.SERVICE, roles=["user"])
    headers = {} if turn_header is None else {"X-Turn-ID": turn_header}
    payload = {"user_id": str(uid), "session_id": str(sid), "message": HIGH_TEXT, **body}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        return await client.post(f"/api/v1/diagnosis/{path}", json=payload, headers=headers)


each_route = pytest.mark.parametrize("path", ["assess", "extract-symptoms"])


@each_route
@each_crisis_level
async def test_mvp_121_route_uses_x_turn_id(message, level, categories, path) -> None:
    publisher = CapturingPublisher()
    svc = _svc(publisher)
    uid, sid = await _started(svc)
    response = await _post(svc, path, uid, sid, turn_header=str(TURN), message=message)
    assert response.status_code == 200
    (event,) = publisher.events
    assert event.metadata.correlation_id == TURN
    body = response.json()
    assert (body["risk_level"], body["risk_categories"], body["degraded"]) == (level.value, categories, [])


@each_route
@pytest.mark.parametrize("header", [None, PHI_LIKE_TURN], ids=["missing", "replaced-by-the-middleware"])
async def test_mvp_121_event_and_logs_share_the_turn_id_of_the_middleware(header, path) -> None:
    publisher = CapturingPublisher()
    svc = _svc(publisher)
    response = await _post(svc, path, *await _started(svc), turn_header=header)
    turn_id = publisher.events[0].metadata.correlation_id
    assert str(turn_id) == response.headers["X-Turn-ID"] != header


@each_route
async def test_mvp_121_a_turn_id_of_digits_only_is_kept(path) -> None:
    publisher = CapturingPublisher()
    svc = _svc(publisher)
    response = await _post(svc, path, *await _started(svc), turn_header=str(DIGITS_TURN))
    assert response.headers["X-Turn-ID"] == str(DIGITS_TURN) and publisher.events[0].metadata.correlation_id == DIGITS_TURN


@each_route
async def test_mvp_121_a_turn_id_that_is_no_uuid_is_replaced(path) -> None:
    publisher = CapturingPublisher()
    svc = _svc(publisher)
    response = await _post(svc, path, *await _started(svc), turn_header="turn-abc")
    assert response.status_code == 200 and publisher.events[0].metadata.correlation_id.version == 4


@pytest.mark.parametrize(("state", "header", "expected"), [
    ({}, str(TURN), TURN), ({"turn_id": str(TURN)}, str(uuid4()), TURN), ({"turn_id": "turn-abc"}, str(TURN), TURN)],
    ids=["header-only", "state-first", "state-unusable"])
async def test_mvp_121_turn_id_order(state, header, expected) -> None:
    request = SimpleNamespace(state=SimpleNamespace(**state), headers={"X-Turn-ID": header})
    assert diagnosis_api._turn_id(request) == expected


@each_route
async def test_mvp_253_route_reports_a_lost_page(path) -> None:
    svc = _svc(CapturingPublisher(fail=EventPublishError("synthetic")))
    response = await _post(svc, path, *await _started(svc))
    assert response.status_code == 200
    assert (response.json()["risk_level"], response.json()["degraded"]) == ("HIGH", [FAILED])
