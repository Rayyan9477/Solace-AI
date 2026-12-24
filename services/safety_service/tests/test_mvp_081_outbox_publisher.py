"""MVP-081: the safety publisher writes each event to the outbox before it returns, and events carry category codes only.

B-3: there is no queue to lose at shutdown, and an outbox failure reaches the caller.
"""
from __future__ import annotations

import traceback
from decimal import Decimal
from uuid import uuid4

import pytest
from structlog.testing import capture_logs

import services.safety_service.src.events as events_mod
from services.safety_service.src.events import (
    AuditEventHandler,
    CrisisDetectedEvent,
    EscalationResolvedEvent,
    EscalationTriggeredEvent,
    EventType,
    SafetyCheckCompletedEvent,
    SafetyEvent,
    SafetyEventPublisher,
    to_kafka_event,
)
from services.safety_service.src.infrastructure import event_bridge
from solace_events import service_plane
from solace_events.errors import EventPlaneNotStartedError, EventPublishError
from solace_events.publisher import InMemoryOutboxStore
from solace_events.service_plane import start_service_event_plane

SERVICE = "safety-service"
FREE_TEXT = "synthetic free text that must not leave the service"


class _FakePlane:
    def __init__(self, fail=False):
        self.fail, self.published = fail, []

    async def publish(self, event, *, conn=None):
        if self.fail:
            raise EventPublishError("outbox insert failed")
        self.published.append((event, conn))
        return event.metadata.event_id


def _crisis(turn=None, **changes):
    return CrisisDetectedEvent(**{
        "user_id": uuid4(), "crisis_level": "CRITICAL", "risk_score": Decimal("0.85"),
        "trigger_indicators": ["suicidal_ideation", f"CRITICAL_KEYWORD:{FREE_TEXT}"], "detection_layers": [1],
        "requires_escalation": True, "requires_human_review": True, "correlation_id": turn or uuid4(), **changes})


def _escalation(reason="auto:CRITICAL:suicidal_ideation", **changes):
    return EscalationTriggeredEvent(**{
        "user_id": uuid4(), "escalation_id": uuid4(), "priority": "CRITICAL", "crisis_level": "CRITICAL",
        "reason": reason, **changes})


def _check(**changes):
    return SafetyCheckCompletedEvent(**{
        "user_id": uuid4(), "check_type": "pre_check", "is_safe": False, "crisis_level": "HIGH",
        "risk_score": Decimal("0.7"), **changes})


@pytest.fixture(autouse=True)
def _clean_process_state(monkeypatch):
    """No plane, bridge or publisher of another test."""
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.delenv("EVENTS_ENABLED", raising=False)
    monkeypatch.setattr(service_plane, "_planes", {})
    monkeypatch.setattr(event_bridge, "_notification_bridge", None)
    monkeypatch.setattr(events_mod, "_publisher", None)


@pytest.fixture
def plane(monkeypatch):
    fake = _FakePlane()
    monkeypatch.setattr(events_mod, "get_service_event_plane", lambda: fake, raising=False)
    return fake


@pytest.fixture
def lost():
    """How many events safety has lost since the test began, by the platform's counter."""
    counter = service_plane.EVENT_PUBLISH_FAILURES.labels(service=SERVICE)
    before = counter._value.get()
    return lambda: counter._value.get() - before


# ------------------------------------------------------------------------------------------ publishing


@pytest.mark.asyncio
async def test_mvp_081_publish_surfaces_outbox_failure(monkeypatch):
    monkeypatch.setattr(events_mod, "get_service_event_plane", lambda: _FakePlane(fail=True), raising=False)
    with pytest.raises(EventPublishError):
        await SafetyEventPublisher().publish(_crisis())


@pytest.mark.asyncio
async def test_mvp_081_publish_is_synchronous_and_queue_free(plane):
    publisher = SafetyEventPublisher()
    await publisher.start()
    for count in range(1, 4):
        event = _crisis()
        assert await publisher.publish(event) == event.event_id
        assert len(plane.published) == count  # captured before publish() returns: a shutdown has nothing to drain
    await publisher.stop()
    assert len(plane.published) == 3 and not hasattr(publisher, "_event_queue")


@pytest.mark.asyncio
async def test_mvp_081_publish_joins_the_callers_transaction(plane):
    sentinel = object()
    await SafetyEventPublisher().publish(_crisis(), conn=sentinel)
    assert plane.published[0][1] is sentinel


@pytest.mark.asyncio
async def test_mvp_081_a_given_plane_is_used_instead_of_the_registered_one(plane):
    given = _FakePlane()
    await SafetyEventPublisher(plane=given).publish(_crisis())
    assert len(given.published) == 1 and plane.published == []


@pytest.mark.asyncio
async def test_mvp_081_a_failed_outbox_save_reaches_the_caller_and_is_counted_once(monkeypatch, lost):
    async def fail(self, record, *, conn=None):
        raise RuntimeError(FREE_TEXT)

    monkeypatch.setattr(InMemoryOutboxStore, "save", fail)
    running = await start_service_event_plane(SERVICE, pool=None, strict=False, use_mock=True)
    try:
        with capture_logs() as logs, pytest.raises(EventPublishError) as error:
            await SafetyEventPublisher().publish(_crisis())
    finally:
        await running.stop()
    assert lost() == 1 and FREE_TEXT not in str(error.value)
    assert not [entry for entry in logs if entry["event"] == "safety_event_published"]


@pytest.mark.asyncio
async def test_mvp_081_without_a_running_plane_the_loss_is_raised_and_counted(lost):
    with pytest.raises(EventPlaneNotStartedError):
        await SafetyEventPublisher().publish(_crisis())
    assert lost() == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("event", [
    _crisis(user_id=None), _escalation(user_id=None), _check(user_id=None),
    EscalationResolvedEvent(escalation_id=uuid4(), resolved_by=uuid4(), resolution_notes="synthetic"),
    _crisis(crisis_level=FREE_TEXT), _escalation(priority=FREE_TEXT),
], ids=["crisis-no-user", "escalation-no-user", "check-no-user", "resolved-no-user", "crisis-level", "priority"])
async def test_mvp_081_an_event_that_cannot_be_mapped_is_raised_and_counted(plane, lost, event):
    """Without this a caller commits its escalation row while the event that pages a human is gone."""
    with pytest.raises(EventPublishError) as error:
        await SafetyEventPublisher().publish(event)
    assert plane.published == [] and lost() == 1
    # No value in the text, nor in the traceback that a caller may log: a validation error quotes its input.
    assert FREE_TEXT not in "".join(traceback.format_exception(error.value))


@pytest.mark.asyncio
@pytest.mark.parametrize("event", [_crisis(), _escalation()], ids=["crisis", "escalation"])
async def test_mvp_081_a_paging_event_never_loses_its_mapping_silently(monkeypatch, plane, event):
    monkeypatch.setattr(events_mod, "to_kafka_event", lambda event: None)
    with pytest.raises(EventPublishError):
        await SafetyEventPublisher().publish(event)


@pytest.mark.asyncio
async def test_mvp_081_an_unmapped_event_type_returns_none(plane, lost):
    event = SafetyEvent(event_type=EventType.SAFETY_PLAN_UPDATED, user_id=uuid4())
    assert await SafetyEventPublisher().publish(event) is None
    assert plane.published == [] and lost() == 0


@pytest.mark.asyncio
async def test_mvp_081_the_bridge_neither_doubles_an_event_nor_loses_one_after_its_stop():
    """The runtime stops the bridge before the publisher, and its own plane last (B-3)."""
    running = await start_service_event_plane(SERVICE, pool=None, strict=False, use_mock=True)
    try:
        publisher = events_mod.get_event_publisher()
        await publisher.start()
        bridge = await event_bridge.initialize_notification_bridge(use_mock=True)
        first, second = _crisis(), _crisis()
        await publisher.publish(first)
        await bridge.stop()
        await publisher.publish(second)
        await publisher.stop()
        records = running.publisher._outbox_store._records.values()
        assert [r.aggregate_id for r in records] == [first.user_id, second.user_id]
    finally:
        await running.stop()


@pytest.mark.asyncio
async def test_mvp_081_registered_handlers_are_ignored_and_logged_once(plane):
    publisher, handler, called = SafetyEventPublisher(), AuditEventHandler(), []

    async def callback(event):
        called.append(event)

    with capture_logs() as logs:
        publisher.register_handler(EventType.CRISIS_DETECTED, handler)
        publisher.register_handler(EventType.ESCALATION_TRIGGERED, handler)
        publisher.register_callback(callback)
    assert [entry["event"] for entry in logs] == ["safety_event_handler_ignored"]
    await publisher.publish(_crisis())
    assert handler.get_audit_log() == [] and called == [] and len(plane.published) == 1


# ------------------------------------------------------------------------------------------ payloads (IF-06)


def test_if06_crisis_payload_carries_category_codes_only():
    turn = uuid4()
    kafka = to_kafka_event(_crisis(turn))
    assert kafka.trigger_indicators == ["suicidal_ideation"]
    assert kafka.escalation_action == "page_on_call" and kafka.requires_human_review is True
    assert kafka.metadata.correlation_id == turn and kafka.metadata.source_service == SERVICE
    assert FREE_TEXT not in str(kafka.to_dict())


def test_if06_every_crisis_pages_a_human():
    """Also when the local flags are unset."""
    kafka = to_kafka_event(_crisis(requires_escalation=False, requires_human_review=False))
    assert kafka.escalation_action == "page_on_call" and kafka.requires_human_review is True


@pytest.mark.asyncio
@pytest.mark.parametrize("indicators", [[], [FREE_TEXT]], ids=["none", "free-text-only"])
async def test_if06_a_crisis_without_a_category_is_still_published(plane, indicators):
    await SafetyEventPublisher().publish(_crisis(trigger_indicators=indicators))
    [(kafka, _)] = plane.published
    assert kafka.trigger_indicators == [] and kafka.escalation_action == "page_on_call"


@pytest.mark.parametrize("layers, expected", [([1, 4], 4), ([2], 2), ([], 1)])
def test_if06_crisis_layer_is_the_one_the_check_response_reports(layers, expected):
    assert to_kafka_event(_crisis(detection_layers=layers)).detection_layer == expected


def test_if06_the_crisis_event_has_no_field_for_message_text():
    assert "content_preview" not in CrisisDetectedEvent.model_fields
    assert FREE_TEXT not in _crisis(trigger_indicators=[], content_preview=FREE_TEXT).to_json()


@pytest.mark.parametrize("reason, expected", [
    ("auto:CRITICAL:suicidal_ideation", "auto:CRITICAL:suicidal_ideation"),
    ("manual:HIGH", "manual:HIGH"),
    (f"Triggers: {FREE_TEXT}", "unspecified"),
    ("auto:CRITICAL:not_a_code", "unspecified"),
    ("", "unspecified"),
])
def test_if06_escalation_reason_is_the_if06_format_or_unspecified(reason, expected):
    assert to_kafka_event(_escalation(reason)).escalation_reason == expected


def test_if06_assessment_carries_the_layer_and_the_category_codes():
    kafka = to_kafka_event(_check(detection_layer=4, categories=["suicidal_ideation", FREE_TEXT, "suicide_plan"]))
    assert kafka.detection_layer == 4
    assert [(f.factor_type, f.evidence) for f in kafka.risk_factors] == [
        ("suicidal_ideation", "suicidal_ideation"), ("suicide_plan", "suicide_plan")]
    assert {f.severity for f in kafka.risk_factors} == {Decimal("0.7")}
    assert to_kafka_event(_check()).risk_factors == []
