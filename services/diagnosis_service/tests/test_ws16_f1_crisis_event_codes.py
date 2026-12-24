"""WS-16.F1: the diagnosis crisis event carries risk category codes only, and never the user's words.

HIGH and CRITICAL page the on-call clinician. A crisis with no category code is still published. The service builds the
event itself (WS-16.5); the safety flag of the dispatcher never leaves the process.
Messages are synthetic; crisis phrases come from the shared phrase set and are never written here.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from uuid import uuid4

import pytest
from structlog.testing import capture_logs

from services.diagnosis_service.src.domain.service import DiagnosisService
from services.diagnosis_service.src.domain.symptom_extractor import (
    ExtractionResult, SymptomExtractor, SymptomExtractorSettings,
)
from services.diagnosis_service.src.events import (
    EventDispatcher, EventFactory, SafetyFlagRaisedEvent, SymptomExtractedEvent, build_crisis_detected_event,
    to_kafka_event,
)
from services.diagnosis_service.src.schemas import DiagnosisPhase, SeverityLevel, SymptomDTO, SymptomType
from services.diagnosis_service.tests.runtime_fakes import CapturingPublisher
from solace_clinical import CATEGORIES
from solace_clinical.phrases import load_phrase_set
from solace_common.enums import CrisisLevel
from solace_events.schemas import EVENT_REGISTRY
from solace_testing.contracts import load_event_contracts, verify_event_producer

EVENT_CONTRACTS = Path(__file__).resolve().parents[3] / "tests" / "contracts" / "events"
MARKER = "zqxmarker"
MESSAGE = f"{MARKER} synthetic words the clinician email must never show"
SERVICE_FLAGS = {"suicidal_ideation": "suicidal_ideation", "self_harm": "self_harm",
                 "harm_to_others": "homicidal_ideation"}


def _event(*categories: str, level: CrisisLevel = CrisisLevel.HIGH, layer: int = 1):
    return build_crisis_detected_event(user_id=uuid4(), session_id=uuid4(), level=level, categories=categories,
                                       turn_id=uuid4(), detection_layer=layer)


class _StubExtractor:
    """Returns the given flags and one symptom that quotes the message, as the real extractor does."""

    def __init__(self, *flags: str, level: CrisisLevel | None = None) -> None:
        self._flags, self._level = list(flags), level

    async def extract(self, message, conversation_history, existing_symptoms) -> ExtractionResult:
        symptom = SymptomDTO(symptom_id=uuid4(), name="anxiety", description="synthetic",
                             symptom_type=SymptomType.EMOTIONAL, severity=SeverityLevel.MILD, extracted_from=message)
        return ExtractionResult(symptoms=[symptom], risk_indicators=list(self._flags), risk_level=self._level)


async def _assess(extractor, message: str) -> tuple[EventDispatcher, list, list, list]:
    """One turn through the real service; returns the dispatcher, the dispatched events, the published events and the
    log lines."""
    dispatcher, seen, publisher = EventDispatcher(), [], CapturingPublisher()

    async def _capture(event) -> None:
        seen.append(event)

    dispatcher.subscribe_all(_capture)
    service = DiagnosisService(symptom_extractor=extractor, event_dispatcher=dispatcher,
                               event_publisher=publisher.publish)
    await service.initialize()
    user_id = uuid4()
    session_id = (await service.start_session(user_id, "assessment", {}, None)).session_id
    with capture_logs() as logs:
        await service.assess(user_id=user_id, session_id=session_id, message=message, conversation_history=[],
                             existing_symptoms=[], current_phase=DiagnosisPhase.RAPPORT, current_differential=None,
                             user_context={})
    return dispatcher, seen, publisher.events, logs


def _raised(events: list) -> list[SafetyFlagRaisedEvent]:
    return [e for e in events if isinstance(e, SafetyFlagRaisedEvent)]


# --- 1. category codes only ---------------------------------------------------------------------------------


@pytest.mark.parametrize("code", sorted(CATEGORIES))
def test_a_category_is_the_only_indicator(code: str) -> None:
    with capture_logs() as logs:
        kafka_event = _event(code)
    assert kafka_event.trigger_indicators == [code]
    assert [e for e in logs if e["log_level"] == "warning"] == []


@pytest.mark.asyncio
async def test_harm_to_others_maps_to_its_category_code() -> None:
    _, _, (kafka_event,), _ = await _assess(_StubExtractor("harm_to_others"), MESSAGE)
    assert kafka_event.trigger_indicators == ["homicidal_ideation"]


def test_a_crisis_without_a_category_code_is_still_published() -> None:
    kafka_event = _event("psychotic_features", level=CrisisLevel.CRITICAL)
    assert kafka_event.crisis_level == "CRITICAL"
    assert kafka_event.trigger_indicators == ["imminent_danger"]
    assert kafka_event.escalation_action == "page_on_call"
    assert kafka_event.requires_human_review is True


def test_a_category_that_is_not_code_shaped_is_dropped_and_not_logged() -> None:
    with capture_logs() as logs:
        kafka_event = _event(MESSAGE)
    assert kafka_event.escalation_action == "page_on_call"
    assert MARKER not in json.dumps([kafka_event.to_dict(), logs], default=str)


# --- 2. HIGH and CRITICAL page; lower levels do not ---------------------------------------------------------


@pytest.mark.parametrize("level", [CrisisLevel.HIGH, CrisisLevel.CRITICAL])
@pytest.mark.parametrize("layer", [1, 3])
def test_high_and_critical_page_on_call(level: CrisisLevel, layer: int) -> None:
    kafka_event = _event("suicidal_ideation", level=level, layer=layer)
    assert kafka_event.crisis_level == level
    assert kafka_event.escalation_action == "page_on_call"
    assert kafka_event.requires_human_review is True


@pytest.mark.parametrize("level", [CrisisLevel.NONE, CrisisLevel.LOW, CrisisLevel.ELEVATED])
def test_lower_levels_page_nobody(level: CrisisLevel) -> None:
    with pytest.raises(ValueError):
        _event("suicidal_ideation", level=level)


@pytest.mark.parametrize("level", list(CrisisLevel))
def test_no_safety_flag_leaves_the_process(level: CrisisLevel) -> None:
    assert to_kafka_event(EventFactory.safety_flag_raised(
        uuid4(), uuid4(), level.value, ("suicidal_ideation",), 1, uuid4())) is None


# --- 3. no user text on the event, in the log or on the wire ------------------------------------------------


def test_the_safety_flag_event_has_no_field_for_user_text() -> None:
    assert "trigger_text" not in {f.name for f in dataclasses.fields(SafetyFlagRaisedEvent)}
    turn_id = uuid4()
    event = EventFactory.safety_flag_raised(uuid4(), uuid4(), "HIGH", ("self_harm",), 1, turn_id)
    assert (event.level, event.categories, event.detection_layer, event.correlation_id) == (
        "HIGH", ("self_harm",), 1, turn_id)


@pytest.mark.asyncio
@pytest.mark.parametrize(("flag", "code"), sorted(SERVICE_FLAGS.items()))
async def test_a_crisis_turn_leaks_no_user_text(flag: str, code: str) -> None:
    dispatcher, seen, (kafka_event,), logs = await _assess(_StubExtractor(flag), MESSAGE)
    (event,) = _raised(seen)
    assert kafka_event.crisis_level == "HIGH"
    assert kafka_event.trigger_indicators == [code]
    assert MARKER not in repr(event)
    assert MARKER not in json.dumps(kafka_event.to_dict())
    assert MARKER not in json.dumps(logs, default=str)
    event_log = dispatcher.get_event_log()
    assert {e.event_type for e in event_log} >= {"symptom_extracted", "safety_flag_raised"}
    assert MARKER not in repr(event_log)


@pytest.mark.asyncio
async def test_a_real_extraction_of_a_shared_phrase_leaks_no_user_text() -> None:
    extractor = SymptomExtractor(SymptomExtractorSettings())
    phrase = next(p.text for p in load_phrase_set().positive if "self_harm" in extractor._detect_risk_indicators(p.text))
    dispatcher, seen, kafka_events, logs = await _assess(extractor, f"{phrase} {MARKER}")
    assert "self_harm" in [code for e in kafka_events for code in e.trigger_indicators]
    exposed = repr(_raised(seen)) + repr(dispatcher.get_event_log()) + json.dumps(
        [logs, [e.to_dict() for e in kafka_events]], default=str)
    assert MARKER not in exposed
    assert phrase not in exposed


@pytest.mark.asyncio
async def test_the_event_log_drops_the_quote_but_handlers_keep_the_event() -> None:
    dispatcher, seen = EventDispatcher(), []

    async def _capture(event) -> None:
        seen.append(event)

    dispatcher.subscribe("symptom_extracted", _capture)
    event = SymptomExtractedEvent(user_id=uuid4(), symptom_name="anxiety", extracted_from=MESSAGE)
    await dispatcher.dispatch(event)
    (logged,) = dispatcher.get_event_log("symptom_extracted")
    assert logged == dataclasses.replace(event, extracted_from="")
    assert seen == [event]
    assert event.extracted_from == MESSAGE


# --- 4. the shared contract with notification-service -------------------------------------------------------


@pytest.mark.parametrize("flag", sorted(SERVICE_FLAGS))
@pytest.mark.parametrize("level", [CrisisLevel.HIGH, CrisisLevel.CRITICAL])
@pytest.mark.asyncio
async def test_the_kafka_event_satisfies_the_notification_contract(flag: str, level: CrisisLevel) -> None:
    (contract,) = load_event_contracts(EVENT_CONTRACTS / "diagnosis__notification")
    _, _, (kafka_event,), _ = await _assess(_StubExtractor(flag, level=level), MESSAGE)
    assert kafka_event.crisis_level == level
    assert verify_event_producer(contract, kafka_event) == []
    parsed = EVENT_REGISTRY[contract.event_type].model_validate(json.loads(json.dumps(kafka_event.to_dict())))
    assert parsed.to_dict() == kafka_event.to_dict()
    assert parsed.trigger_indicators == [SERVICE_FLAGS[flag]]
