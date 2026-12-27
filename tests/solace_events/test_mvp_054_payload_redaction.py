"""MVP-054 (WS-06.12): events carry ids and category codes only (D-24), and dead-letter errors carry no input values.

The producers send codes already. ``solace_events.payload_policy`` is the net below them: it acts on the payload that the
publisher stores or sends, and it never refuses an event, because a crisis page must not be lost over a payload defect.
"""
from __future__ import annotations

import ast
import json
import types
import typing
from copy import deepcopy
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from prometheus_client import REGISTRY
from pydantic import BaseModel, ValidationError
from structlog.testing import capture_logs

from solace_clinical import CATEGORIES
from solace_common.enums import SeverityLevel
from solace_events.dead_letter import DeadLetterHandler, DeadLetterRecord, RetryPolicy
from solace_events.errors import safe_error_message
from solace_events.payload_policy import redact_free_text, redact_payload
from solace_events.publisher import EventPublisher, InMemoryOutboxStore, MockKafkaProducerAdapter
from solace_events.schemas import (
    EVENT_REGISTRY,
    AssessmentCompletedEvent,
    BaseEvent,
    ClinicalHypothesis,
    Confidence,
    CrisisDetectedEvent,
    CrisisLevel,
    CrisisResolvedEvent,
    DiagnosisCompletedEvent,
    ErrorOccurredEvent,
    EscalationResolvedEvent,
    EscalationTriggeredEvent,
    HomeworkAssignedEvent,
    IncidentCreatedEvent,
    IncidentResolvedEvent,
    InterventionDeliveredEvent,
    MemoryStoredEvent,
    MemoryTier,
    NotificationFailedKafkaEvent,
    OutputFilteredEvent,
    ProgressMilestoneEvent,
    RetentionCategory,
    RiskFactor,
    RiskLevelChangedEvent,
    SafetyAssessmentEvent,
    SafetyPlanActivatedEvent,
    SafetyPlanCreatedEvent,
    SafetyPlanUpdatedEvent,
    SessionStartedEvent,
    TherapyModality,
    TherapySessionStartedEvent,
    TreatmentResponseEvent,
    UserCreatedKafkaEvent,
    UserDeletedKafkaEvent,
)

TEXT = "Synthetic words of a patient"
REDACTIONS = "solace_event_payload_redactions_total"


def _crisis(**fields: Any) -> CrisisDetectedEvent:
    values: dict[str, Any] = {
        "user_id": uuid4(), "session_id": uuid4(), "crisis_level": CrisisLevel.CRITICAL,
        "trigger_indicators": ["suicidal_ideation"], "detection_layer": 1, "confidence": Decimal("0.9"),
        "escalation_action": "page_on_call"}
    return CrisisDetectedEvent(**{**values, **fields})


def _escalation(reason: str) -> EscalationTriggeredEvent:
    return EscalationTriggeredEvent(user_id=uuid4(), escalation_reason=reason, priority="CRITICAL")


def _hypothesis(text: str = TEXT) -> ClinicalHypothesis:
    return ClinicalHypothesis(condition_code=text, condition_name=text, confidence=Confidence.HIGH,
                              evidence_summary=text, severity="SEVERE")


def _assessment(evidence: str, protective: str) -> SafetyAssessmentEvent:
    return SafetyAssessmentEvent(
        user_id=uuid4(), risk_level=CrisisLevel.HIGH, risk_score=Decimal("0.8"),
        risk_factors=[RiskFactor(factor_type="keyword", severity=Decimal("0.8"), evidence=evidence,
                                 confidence=Decimal("0.7"))],
        protective_factors=[protective], detection_layer=1, recommended_action="review")


def _at(payload: Any, path: str) -> list[Any]:
    """Every value of ``payload`` at ``path`` (``a.b``, ``a[*].b``)."""
    found = [payload]
    for part in path.split("."):
        found = [value[part.removesuffix("[*]")] for value in found]
        if part.endswith("[*]"):
            found = [item for value in found for item in value]
    return found


async def _publisher(service: str = "svc-054r", **options: Any) -> tuple[EventPublisher, InMemoryOutboxStore]:
    store = InMemoryOutboxStore(source_service=service)
    pub = EventPublisher(MockKafkaProducerAdapter(), store, **options)
    await pub.start()
    return pub, store


def _redactions(service: str, event_type: str) -> float:
    return REGISTRY.get_sample_value(REDACTIONS, {"service": service, "event_type": event_type}) or 0.0


# --- The table ------------------------------------------------------------------------------------------------------

_U = {"user_id": uuid4()}
# event with text in every field of the rule, {path: what is stored instead}
TABLE: list[tuple[BaseEvent, dict[str, Any]]] = [
    (_crisis(trigger_indicators=[TEXT]), {"trigger_indicators[*]": "uncategorized"}),
    (_assessment(TEXT, TEXT), {"risk_factors[*].evidence": "uncategorized", "protective_factors[*]": "uncategorized"}),
    (_escalation(f"Triggers: {TEXT}"), {"escalation_reason": "unspecified"}),
    (UserCreatedKafkaEvent(**_U, email="person@example.invalid", display_name=TEXT, role="user"),
     {"email": "", "display_name": ""}),
    (UserDeletedKafkaEvent(**_U, reason=TEXT), {"reason": "redacted"}),
    (ErrorOccurredEvent(**_U, error_code="E1", error_category="application", severity="HIGH", message=TEXT,
                        stack_trace=TEXT), {"message": "redacted", "stack_trace": None}),
    (IncidentCreatedEvent(**_U, incident_id=uuid4(), severity="HIGH", crisis_level=CrisisLevel.HIGH, description=TEXT),
     {"description": "redacted"}),
    (IncidentResolvedEvent(**_U, incident_id=uuid4(), resolution_notes=TEXT), {"resolution_notes": "redacted"}),
    (EscalationResolvedEvent(**_U, escalation_id=uuid4(), resolved_by=uuid4(), resolution_notes=TEXT),
     {"resolution_notes": "redacted"}),
    (CrisisResolvedEvent(**_U, crisis_level=CrisisLevel.HIGH, resolution_notes=TEXT), {"resolution_notes": None}),
    (RiskLevelChangedEvent(**_U, previous_level=CrisisLevel.LOW, new_level=CrisisLevel.HIGH, change_reason=TEXT),
     {"change_reason": None}),
    (SafetyPlanActivatedEvent(**_U, plan_id=uuid4(), activation_reason=TEXT), {"activation_reason": "redacted"}),
    (SafetyPlanCreatedEvent(**_U, plan_id=uuid4(), crisis_level=CrisisLevel.HIGH, plan_components=[TEXT, "maria"]),
     {"plan_components[*]": "redacted"}),
    (SafetyPlanUpdatedEvent(**_U, plan_id=uuid4(), updated_components=[TEXT, "555-0100"], update_reason=TEXT),
     {"updated_components[*]": "redacted", "update_reason": ""}),
    (OutputFilteredEvent(**_U, filter_reason=TEXT), {"filter_reason": "redacted"}),
    (DiagnosisCompletedEvent(**_U, assessment_id=uuid4(), primary_hypothesis=_hypothesis(),
                             differential_hypotheses=[_hypothesis(), _hypothesis()], stepped_care_level=2,
                             assessment_instruments_used=[TEXT]),
     {"assessment_instruments_used[*]": "redacted",
      **{f"{where}.{field}": "redacted" for where in ("primary_hypothesis", "differential_hypotheses[*]")
         for field in ("condition_code", "condition_name", "evidence_summary")}}),
    (AssessmentCompletedEvent(**_U, instrument_code=TEXT, total_score=15, severity_category="Major depressive disorder",
                              subscale_scores={TEXT: 5}, clinical_flags=[TEXT, "f32.1"]),
     {"instrument_code": "redacted", "severity_category": "redacted", "subscale_scores": {},
      "clinical_flags[*]": "redacted"}),
    (SessionStartedEvent(**_U, session_number=1, client_info={"device": TEXT, TEXT: "x"}), {"client_info": {}}),
    (TherapySessionStartedEvent(**_U, session_number=1, planned_focus=[TEXT, "maria"]),
     {"planned_focus[*]": "redacted"}),
    (InterventionDeliveredEvent(**_U, intervention_id=uuid4(), technique="journaling", modality=TherapyModality.CBT,
                                selection_rationale={TEXT: Decimal("0.5")}),
     {"technique": "redacted", "selection_rationale": {}}),
    (ProgressMilestoneEvent(**_U, milestone_type="goal", milestone_description=TEXT, sessions_to_milestone=1,
                            improvement_metrics={TEXT: Decimal("0.5")}),
     {"milestone_description": "redacted", "improvement_metrics": {}}),
    (MemoryStoredEvent(**_U, memory_id=uuid4(), memory_tier=MemoryTier.SESSION, content_type=TEXT,
                       retention_category=RetentionCategory.SHORT_TERM), {"content_type": "redacted"}),
    (HomeworkAssignedEvent(**_U, homework_description=TEXT, technique_name="journaling"),
     {"homework_description": "redacted", "technique_name": "redacted"}),
    (TreatmentResponseEvent(**_U, technique_name="journaling", response_rating=3, notes=TEXT),
     {"technique_name": "redacted", "notes": ""}),
    (NotificationFailedKafkaEvent(**_U, notification_id=uuid4(), channel="email", error_message=TEXT),
     {"error_message": "redacted"}),
]
_table = pytest.mark.parametrize(("event", "stored"), TABLE, ids=lambda v: getattr(v, "event_type", ""))


@_table
async def test_mvp_054_no_text_of_the_table_reaches_the_outbox(event, stored):
    service = f"svc-{uuid4().hex[:6]}"
    pub, store = await _publisher(service)
    with capture_logs() as logs:
        await pub.publish(event)
    (record,) = store._records.values()
    assert TEXT not in json.dumps(record.event_payload) and "example.invalid" not in json.dumps(record.event_payload)
    for path, value in stored.items():
        found = _at(record.event_payload, path)
        assert found and found == [value] * len(found), path
    # Consumers read it with the same schema, and nothing else changed.
    parsed = type(event).model_validate(json.loads(json.dumps(record.event_payload)))
    touched = {path.split(".")[0].removesuffix("[*]") for path in stored}
    assert parsed.model_dump(exclude=touched) == event.model_dump(exclude=touched)
    # Counted and logged once for the event: the type and the field paths, never a value.
    assert _redactions(service, event.event_type) == 1
    (line,) = (line for line in logs if line["event"] == "event_payload_redacted")
    assert line["event_type"] == event.event_type and sorted(line["fields"]) == sorted(stored)
    assert set(line) == {"event", "log_level", "event_type", "fields"}
    assert TEXT not in repr(logs) and "example.invalid" not in repr(logs)


@_table
def test_mvp_054_redaction_is_done_once_and_leaves_the_callers_payload_alone(event, stored):
    payload = event.to_dict()
    before = deepcopy(payload)
    clean, paths = redact_payload(event.event_type, payload)
    assert payload == before and sorted(paths) == sorted(stored)
    assert redact_payload(event.event_type, clean) == (clean, [])


async def test_mvp_054_raw_trigger_text_never_reaches_the_outbox():
    pub, store = await _publisher("diagnosis-service")
    await pub.publish(_crisis(trigger_indicators=[TEXT, "suicidal_ideation"]))
    (record,) = store._records.values()
    assert record.event_payload["trigger_indicators"] == ["uncategorized", "suicidal_ideation"]


async def test_mvp_054_a_direct_publish_sends_no_text_either():
    pub, _ = await _publisher("svc-direct", use_outbox=False)
    await pub.publish(_crisis(trigger_indicators=[TEXT]))
    ((_, _, sent),) = pub._producer.get_messages()
    assert sent["trigger_indicators"] == ["uncategorized"]
    assert _redactions("svc-direct", "safety.crisis.detected") == 1


@pytest.mark.parametrize("use_outbox", [True, False])
async def test_mvp_054_an_event_of_another_import_root_is_redacted_too(use_outbox):
    """It is no pydantic model of this package: only ``to_dict()`` and the three attributes are there (WS-10.3)."""
    real = _crisis(trigger_indicators=[TEXT])

    class _OtherRoot:
        event_type, user_id, metadata = real.event_type, real.user_id, real.metadata

        def to_dict(self) -> dict[str, Any]:
            return real.to_dict()

    pub, store = await _publisher(use_outbox=use_outbox)
    await pub.publish(_OtherRoot())  # type: ignore[arg-type]
    payload = (next(iter(store._records.values())).event_payload if use_outbox
               else pub._producer.get_messages()[0][2])
    assert payload["trigger_indicators"] == ["uncategorized"]


# --- What stays -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("event", [
    _crisis(trigger_indicators=sorted(CATEGORIES)),
    _crisis(trigger_indicators=[]),
    _assessment("self_harm", "hopelessness"),
    _escalation("auto:CRITICAL:suicidal_ideation"),
    _escalation("manual:HIGH"),
    _escalation("unspecified"),
    _escalation(""),  # the pager reads a blank reason as "none", any other unknown one as text it dropped
    UserDeletedKafkaEvent(**_U, reason="user_request"),
    UserDeletedKafkaEvent(**_U),
    UserCreatedKafkaEvent(**_U, email="", display_name="", role="user"),
    CrisisResolvedEvent(**_U, crisis_level=CrisisLevel.HIGH),
    DiagnosisCompletedEvent(**_U, assessment_id=uuid4(), stepped_care_level=2),
    OutputFilteredEvent(**_U),
    SessionStartedEvent(**_U, session_number=1),
    SafetyPlanCreatedEvent(**_U, plan_id=uuid4(), crisis_level=CrisisLevel.HIGH),
    TherapySessionStartedEvent(**_U, session_number=1),
    AssessmentCompletedEvent(**_U, instrument_code="PHQ-9", total_score=15, severity_category="MODERATELY_SEVERE"),
    DiagnosisCompletedEvent(**_U, assessment_id=uuid4(), stepped_care_level=2,
                            assessment_instruments_used=["PHQ-9", "GAD-7", "PHQ-15", "PCL-5", "C-SSRS", "AUDIT", "MDQ",
                                                         "ASRS"]),
    InterventionDeliveredEvent(**_U, intervention_id=uuid4(), technique="withheld", modality=TherapyModality.CBT),
    HomeworkAssignedEvent(**_U, homework_description="", technique_name="withheld"),
    TreatmentResponseEvent(**_U, technique_name="withheld", response_rating=3),
    MemoryStoredEvent(**_U, memory_id=uuid4(), memory_tier=MemoryTier.SESSION, content_type="message",
                      retention_category=RetentionCategory.SHORT_TERM),
], ids=lambda e: e.event_type)
async def test_mvp_054_a_payload_without_text_is_stored_as_it_is(event):
    service = f"svc-{uuid4().hex[:6]}"
    pub, store = await _publisher(service)
    with capture_logs() as logs:
        await pub.publish(event)
    (record,) = store._records.values()
    assert record.event_payload == event.to_dict()
    assert _redactions(service, event.event_type) == 0
    assert "event_payload_redacted" not in [line["event"] for line in logs]


async def test_crisis_review_f10_escalation_reason_codes_survive_and_text_does_not():
    pub, store = await _publisher("safety-service")
    for reason in ("auto:CRITICAL:suicidal_ideation", f"Triggers: {TEXT}", "auto:CRITICAL:not_a_category",
                   "auto:CRITICAL:suicidal_ideation\n"):
        await pub.publish(_escalation(reason))
    assert [r.event_payload["escalation_reason"] for r in store._records.values()] == [
        "auto:CRITICAL:suicidal_ideation", "unspecified", "unspecified", "unspecified"]


@pytest.mark.parametrize(("reason", "stored"), [
    ("user_request", "user_request"), ("gdpr:art-17", "gdpr:art-17"), ("a" * 64, "a" * 64),
    ("a" * 65, "redacted"), ("user_request\n", "redacted"), ("Moved away", "redacted"), (None, None), ("", ""),
])
def test_mvp_054_only_a_code_is_kept_as_the_reason_of_a_deletion(reason, stored):
    clean, _ = redact_payload("user.deleted", {"reason": reason})
    assert clean == {"reason": stored}


@pytest.mark.parametrize("severity", [level.value for level in SeverityLevel])
def test_mvp_054_the_severity_of_an_assessment_is_one_of_the_known_levels(severity):
    payload = {"severity_category": severity}
    assert redact_payload("diagnosis.assessment.completed", payload) == (payload, [])


# Diagnoses, a name and a phone number that have the shape of a code or of the name of an instrument.
_CODE_SHAPED = ["PTSD", "F32", "F32-1", "MDD", "MARIA", "ptsd", "f32.1", "major_depressive_disorder", "maria",
                "555-0100"]
# The readiness ruling of the task keeps any code here; its producer sends constants, and no client can set it.
_ANY_CODE = {("user.deleted", "reason")}


@pytest.mark.parametrize("word", _CODE_SHAPED)
@pytest.mark.parametrize(("event", "path", "stored"), [
    pytest.param(event, path, value, id=f"{event.event_type}-{path}")
    for event, stored in TABLE for path, value in stored.items() if (event.event_type, path) not in _ANY_CODE])
def test_mvp_054_a_diagnosis_or_a_name_with_the_shape_of_a_code_does_not_stay(event, path, stored, word):
    payload = event.to_dict()
    _put(payload, path.split("."), {word: 3} if stored == {} else [word] if path.endswith("[*]") else word)
    clean, paths = redact_payload(event.event_type, payload)
    found = _at(clean, path)
    assert found and found == [stored] * len(found) and path in paths


@pytest.mark.parametrize("number", [5, 0.5, str(Decimal("0.75")), str(Decimal(0.1))],
                         ids=["int", "float", "short", "long"])
@pytest.mark.parametrize(("event_type", "field"), [
    ("diagnosis.assessment.completed", "subscale_scores"), ("therapy.intervention.delivered", "selection_rationale"),
    ("therapy.progress.milestone", "improvement_metrics")])
def test_mvp_054_a_table_of_scores_has_no_agreed_names_so_no_number_stays(event_type, field, number):
    """However the number is written: ``Decimal(0.1)`` has 55 digits in JSON."""
    assert redact_payload(event_type, {field: {"mood": number}}) == ({field: {}}, [field])


@pytest.mark.parametrize("content_type", [
    "message", "fact", "session_summary",  # what the memory service stores
    "user_message", "assistant_message", "system_message", "user_fact", "therapeutic_event", "crisis_event",
    "assessment_result"])  # the rest of its ``ContentType``
def test_mvp_054_the_type_of_a_memory_is_one_of_the_known_ones(content_type):
    payload = {"content_type": content_type}
    assert redact_payload("memory.stored", payload) == (payload, [])


_SERVICES = Path(__file__).resolve().parents[2] / "services"


def _nodes(service: str) -> list[ast.AST]:
    return [node for path in sorted((_SERVICES / service / "src").rglob("*.py"))
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))]


def test_mvp_054_every_questionnaire_that_the_diagnosis_service_scores_keeps_its_name():
    """Read from its source, so a new questionnaire without a place in the policy turns this red.

    A name that is no literal fails here as well: then this test has to learn where the name comes from.
    """
    scored = [ast.literal_eval(next(k.value for k in node.keywords if k.arg == "questionnaire"))
              for node in _nodes("diagnosis_service")
              if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "QuestionnaireResult"]
    assert "PHQ-9" in scored
    payload = {"assessment_instruments_used": scored}
    assert redact_payload("diagnosis.completed", payload) == (payload, [])
    for name in scored:
        assert redact_payload("diagnosis.assessment.completed", {"instrument_code": name}) == (
            {"instrument_code": name}, [])


def test_mvp_054_every_content_type_that_the_memory_service_names_is_kept():
    """Read from its source: the literals that it stores, and its ``ContentType``."""
    nodes = _nodes("memory_service")
    stored = {k.value.value for node in nodes if isinstance(node, ast.Call) for k in node.keywords
              if k.arg == "content_type" and isinstance(k.value, ast.Constant)}
    members = {item.value.value for node in nodes if isinstance(node, ast.ClassDef) and node.name == "ContentType"
               for item in node.body if isinstance(item, ast.Assign) and isinstance(item.value, ast.Constant)}
    assert "fact" in stored and "user_fact" in members
    kept = {name for name in stored | members
            if redact_payload("memory.stored", {"content_type": name}) == ({"content_type": name}, [])}
    assert kept == stored | members


_TECHNIQUE = [("therapy.intervention.delivered", "technique"), ("homework.assigned", "technique_name"),
              ("treatment.response", "technique_name")]


@pytest.mark.parametrize(("event_type", "field"), _TECHNIQUE)
@pytest.mark.parametrize("name", ["Thought Record", "grounding", "GROUNDING_TECHNIQUES", "withheld\n", "Withheld",
                                  "withheld: grounding", "6f1e2d3c-0000-4000-8000-000000000005"])
def test_ws_15_f4_no_name_of_a_technique_and_no_id_of_one_stays(event_type, field, name):
    assert redact_payload(event_type, {field: name}) == ({field: "redacted"}, [field])


async def test_ws_15_f4_what_the_therapy_service_sends_passes_as_it_is():
    """The real event of its bridge: another word there turns this red."""
    from services.therapy_service.src.events import InterventionCompletedEvent, to_kafka_event

    event = to_kafka_event(InterventionCompletedEvent.create(uuid4(), uuid4(), uuid4(), "Zebra Technique", 0.8))
    pub, store = await _publisher("therapy-service")
    before = _redactions("therapy-service", event.event_type)
    await pub.publish(event)
    (record,) = store._records.values()
    assert record.event_payload == event.to_dict() and record.event_payload["technique"] == "withheld"
    assert _redactions("therapy-service", event.event_type) == before


def test_mvp_054_an_unknown_event_type_is_unchanged():
    payload = {"event_type": "custom.event", "message": TEXT}
    assert redact_payload("custom.event", payload) == (payload, [])


def test_mvp_054_the_memory_services_own_event_classes_have_rules_as_well():
    """They are not in ``EVENT_REGISTRY``: the names of a query and of a knowledge graph entity are the user's words."""
    assert redact_payload("memory.retrieved", {"query_text": TEXT}) == ({"query_text": "redacted"}, ["query_text"])
    assert redact_payload("memory.knowledge_graph.updated", {"entities_affected": [TEXT, TEXT]}) == (
        {"entities_affected": ["redacted", "redacted"]}, ["entities_affected[*]"])


# --- No payload can stop an event -----------------------------------------------------------------------------------

_WRONG = [None, 7, True, {}, {"a": TEXT}, [], [{"a": TEXT}], [[TEXT]], [None, 7], TEXT, (TEXT,)]


def _put(payload: dict[str, Any], keys: list[str], value: Any) -> None:
    """Set ``value`` at the end of ``keys``, in every element of a list on the way."""
    name = keys[0].removesuffix("[*]")
    if len(keys) == 1:
        payload[name] = value
        return
    for child in payload[name] if keys[0].endswith("[*]") else [payload[name]]:
        _put(child, keys[1:], value)


def _wrong_payloads() -> list[Any]:
    cases = []
    for event, stored in TABLE:
        for path in stored:
            keys = path.split(".")
            for depth in range(1, len(keys) + 1):
                cases += [pytest.param(event, keys[:depth], wrong, id=f"{event.event_type}-{'.'.join(keys[:depth])}-{i}")
                          for i, wrong in enumerate(_WRONG)]
    return cases


@pytest.mark.parametrize(("event", "keys", "wrong"), _wrong_payloads())
def test_mvp_054_a_value_of_the_wrong_type_is_replaced_and_never_raises(event, keys, wrong):
    payload = event.to_dict()
    _put(payload, keys, wrong)
    clean, _ = redact_payload(event.event_type, payload)
    assert TEXT not in json.dumps(clean)
    # Still an event that its consumers can read: a crisis page is not lost over it.
    assert type(event).model_validate(clean).event_type == event.event_type


@pytest.mark.parametrize(("indicators", "stored", "paths"), [
    (TEXT, ["uncategorized"], ["trigger_indicators[*]"]),  # the page still says that something was reported
    (None, ["uncategorized"], ["trigger_indicators[*]"]),
    ("self_harm", ["self_harm"], ["trigger_indicators[*]"]),
    (("self_harm",), ("self_harm",), []),
    (("self_harm", TEXT), ["self_harm", "uncategorized"], ["trigger_indicators[*]"]),
])
def test_mvp_054_crisis_indicators_that_are_no_list_keep_their_codes(indicators, stored, paths):
    assert redact_payload("safety.crisis.detected", {"trigger_indicators": indicators}) == (
        {"trigger_indicators": stored}, paths)


def test_mvp_054_a_payload_without_the_field_is_unchanged():
    for event_type in {event.event_type for event, _ in TABLE}:
        assert redact_payload(event_type, {"event_type": event_type}) == ({"event_type": event_type}, [])


# --- redact_free_text -----------------------------------------------------------------------------------------------


def test_mvp_054_redact_free_text_gives_an_event_back():
    event = _assessment(TEXT, "hopelessness")
    clean, paths = redact_free_text(event)
    assert paths == ["risk_factors[*].evidence"]
    assert isinstance(clean, SafetyAssessmentEvent) and clean.risk_factors[0].evidence == "uncategorized"
    assert clean.metadata == event.metadata and event.risk_factors[0].evidence == TEXT
    assert redact_free_text(clean) == (clean, [])
    assert redact_free_text(event.model_copy(update={"event_type": "custom.event"}))[1] == []


def test_mvp_054_redact_free_text_gives_an_object_that_is_no_model_back_unchanged():
    """An event of another import root (WS-10.3) cannot be rebuilt; the publisher redacts its payload instead."""
    real = _crisis(trigger_indicators=[TEXT])

    class _OtherRoot:
        event_type, user_id, metadata = real.event_type, real.user_id, real.metadata

        def to_dict(self) -> dict[str, Any]:
            return real.to_dict()

    other = _OtherRoot()
    clean, paths = redact_free_text(other)  # type: ignore[type-var]
    assert clean is other and paths == []


@pytest.mark.filterwarnings("ignore:Pydantic serializer warnings")
@pytest.mark.parametrize("invalid", [
    {"detection_layer": 99},  # a field that has no rule
    {"risk_factors": [RiskFactor.model_construct(factor_type="keyword", severity=Decimal(7), evidence=TEXT,
                                                 confidence=Decimal("0.7"))]},
    {"risk_factors": None},
], ids=["other-field", "same-field", "wrong-shape"])
def test_mvp_054_redact_free_text_does_not_raise_for_an_event_that_is_invalid(invalid):
    """``model_copy`` does not validate, so such an event can exist."""
    event = _assessment(TEXT, TEXT).model_copy(update=invalid)
    clean, paths = redact_free_text(event)
    assert isinstance(clean, SafetyAssessmentEvent) and paths
    assert TEXT not in json.dumps(clean.to_dict())
    assert clean.protective_factors == ["uncategorized"] and clean.detection_layer == event.detection_layer


# --- A new text field is a decision ---------------------------------------------------------------------------------

# The string fields that pass unchanged: codes, names of our own things and ids of a provider. A field that a user or a
# clinician can fill with words must not be added here; it needs a rule in ``payload_policy``. The same goes for a list or
# a dict that no producer fills yet: the two here (``sources_used``, ``stores``) hold constants of the memory service and
# table names.
CODES_ONLY: dict[str, set[str]] = {
    "session.started": {"channel"},
    "session.message.received": {"content_hash", "detected_language"},
    "session.response.generated": {"model_used"},
    "safety.assessment.completed": {"recommended_action", "risk_factors[*].factor_type"},
    "safety.crisis.detected": {"escalation_action"},
    "safety.trajectory.alert": {"alert_type"},
    "therapy.progress.milestone": {"milestone_type"},
    "memory.context.assembled": {"sources_used[*]"},
    "personality.style.generated": {"target_module"},
    "personality.trait.changed": {"trait_name"},
    "notification.sent": {"channel", "category", "external_message_id", "provider"},
    "notification.delivered": {"channel"},
    "notification.failed": {"channel", "error_code"},
    "user.created": {"role"},
    "user.erasure.completed": {"service_name", "stores"},
    "user.consent_changed": {"consent_type"},
    "system.health": {"service_name"},
    "system.error": {"error_code"},
    "homework.assigned": {"due_date"},
}


def _string_paths(annotation: Any, path: str) -> set[str]:
    """The paths below ``annotation`` that can hold any string."""
    if annotation is str or annotation is Any:
        return {path}
    origin, args = typing.get_origin(annotation), typing.get_args(annotation)
    if origin in (typing.Union, types.UnionType):
        return set().union(*(_string_paths(arg, path) for arg in args))
    if origin in (list, set, tuple):
        return set().union(*(_string_paths(arg, f"{path}[*]") for arg in args))
    if origin is dict:
        return {path}  # its keys are strings
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return set().union(*(_string_paths(field.annotation, f"{path}.{name}" if path else name)
                             for name, field in annotation.model_fields.items()))
    return set()


def test_mvp_054_every_string_field_of_the_registry_has_a_rule_or_is_a_code():
    ruled = {event.event_type: set(stored) for event, stored in TABLE}
    without_rule = {
        event_type: free for event_type, cls in EVENT_REGISTRY.items()
        if (free := _string_paths(cls, "") - {"event_type", "metadata.source_service"} - ruled.get(event_type, set()))}
    assert without_rule == CODES_ONLY
    assert set(ruled) <= set(EVENT_REGISTRY)


# --- Errors ---------------------------------------------------------------------------------------------------------


class _Note(BaseModel):
    layer: int


def _validation_error() -> ValidationError:
    """Its text is short: the value stands within the first 200 characters."""
    with pytest.raises(ValidationError) as caught:
        _Note.model_validate({"layer": TEXT})
    assert TEXT in str(caught.value)[:200]
    return caught.value


def test_mvp_054_validation_errors_lose_their_input_values():
    assert safe_error_message(_validation_error()) == "ValidationError: 1 error(s) at layer"


@pytest.mark.parametrize("error", [
    RuntimeError(f"rejected: {_validation_error()}"),
    RuntimeError(f"rejected: {_validation_error().errors()}"),
    RuntimeError("rejected: " + _validation_error().json(indent=None)),
    RuntimeError(f"rejected: duplicate key\nDETAIL:  Key (note)=({TEXT}) already exists."),
    RuntimeError(f"rejected: null value\nCONTEXT:  COPY notes, line 1: {TEXT}"),
    RuntimeError(f"rejected: Failing row contains ({TEXT})."),
    RuntimeError(f"rejected: invalid input for query argument $1: {TEXT!r} (expected int)"),
    RuntimeError(f'rejected: invalid input syntax for type uuid: "{TEXT}"'),
], ids=["pydantic", "errors()", "json()", "detail", "context", "failing-row", "asyncpg-argument", "pg-syntax"])
def test_mvp_054_an_error_text_is_cut_before_the_value_it_quotes(error):
    message = safe_error_message(error)
    assert TEXT not in message and "patient" not in message
    assert message.startswith("RuntimeError: rejected:")


def test_mvp_054_the_error_message_is_cut_after_200_characters_of_what_is_left():
    assert safe_error_message(RuntimeError("x" * 150 + "input_value=" + TEXT)) == "RuntimeError: " + "x" * 150
    assert safe_error_message(RuntimeError("x" * 500)) == "RuntimeError: " + "x" * 200


def test_mvp_054_the_locations_of_a_validation_error_are_bounded():
    """A location can hold a key of the payload."""
    class _Scores(BaseModel):
        scores: dict[str, int]

    with pytest.raises(ValidationError) as caught:
        _Scores.model_validate({"scores": {"k" * 500: "x"}})
    expected = "ValidationError: " + ("1 error(s) at scores." + "k" * 500)[:200]
    assert safe_error_message(caught.value) == expected


@pytest.mark.parametrize("character", ["\x00", "\ud800"])
def test_mvp_054_the_limit_holds_after_the_escape_of_what_postgres_refuses(character):
    class _Scores(BaseModel):
        scores: dict[str, int]

    with pytest.raises(ValidationError) as caught:
        _Scores.model_validate({"scores": {character * 150: "x"}})
    for error in (caught.value, RuntimeError(character * 150)):
        name, _, text = safe_error_message(error).partition(": ")
        assert name == type(error).__name__ and len(text) == 200 and character not in text


def test_mvp_054_a_dead_letter_of_a_failed_event_holds_no_text():
    event, error = _crisis(trigger_indicators=[TEXT]), RuntimeError(f"rejected: {_validation_error()}")
    try:
        raise error
    except RuntimeError as raised:
        record = DeadLetterRecord.from_failed_event(event, "solace.safety", "g-054", raised)
        assert record.stack_trace is None and TEXT not in record.model_dump_json()
        record.increment_retry(raised, RetryPolicy())
    assert TEXT not in record.model_dump_json()
    assert record.error_message.startswith("RuntimeError: rejected:")
    assert record.original_event is not None and record.original_event["trigger_indicators"] == ["uncategorized"]


async def test_mvp_054_a_failed_retry_logs_no_text():
    handler = DeadLetterHandler(consumer_group="g-054")

    async def fails(_event: BaseEvent) -> bool:
        raise RuntimeError(f"rejected: {_validation_error()}")

    handler.register_retry_handler("safety.crisis.detected", fails)
    record = await handler.handle_failure(_crisis(), "solace.safety", RuntimeError("synthetic"))
    with capture_logs() as logs:
        await handler.retry_record(record)
    assert "DLQ retry failed" in [line["event"] for line in logs]
    assert TEXT not in repr(logs) and TEXT not in record.model_dump_json()
