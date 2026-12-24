"""
Unit tests for Solace-AI Safety Service Events.
Tests domain events and event publishing.
"""
from __future__ import annotations

import asyncio
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid4

import pytest

from services.safety_service.src.events import (
    AuditEventHandler,
    CrisisDetectedEvent,
    CrisisResolvedEvent,
    EscalationAcknowledgedEvent,
    EscalationResolvedEvent,
    EscalationTriggeredEvent,
    EventType,
    IncidentCreatedEvent,
    IncidentResolvedEvent,
    RiskLevelChangedEvent,
    SafetyCheckCompletedEvent,
    SafetyEvent,
    SafetyEventPublisher,
    get_event_publisher,
    initialize_event_publisher,
)


class TestEventType:
    """Tests for EventType enum."""

    def test_crisis_detected_value(self) -> None:
        """Test crisis detected event type value."""
        assert EventType.CRISIS_DETECTED.value == "safety.crisis.detected"

    def test_escalation_triggered_value(self) -> None:
        """Test escalation triggered event type value."""
        assert EventType.ESCALATION_TRIGGERED.value == "safety.escalation.triggered"


class TestSafetyEvent:
    """Tests for SafetyEvent base class."""

    def test_create_event(self) -> None:
        """Test creating a safety event."""
        event = SafetyEvent(
            event_type=EventType.CRISIS_DETECTED,
            user_id=uuid4(),
        )
        assert event.event_id is not None
        assert event.timestamp is not None
        assert event.source == "safety-service"

    def test_to_json(self) -> None:
        """Test serializing event to JSON."""
        event = SafetyEvent(
            event_type=EventType.CRISIS_DETECTED,
            user_id=uuid4(),
        )
        json_str = event.to_json()
        assert "event_type" in json_str
        assert "safety.crisis.detected" in json_str

    def test_from_json(self) -> None:
        """Test deserializing event from JSON."""
        event = SafetyEvent(
            event_type=EventType.CRISIS_DETECTED,
            user_id=uuid4(),
        )
        json_str = event.to_json()
        restored = SafetyEvent.from_json(json_str)
        assert restored.event_id == event.event_id


class TestCrisisDetectedEvent:
    """Tests for CrisisDetectedEvent."""

    def test_create_event(self) -> None:
        """Test creating crisis detected event."""
        event = CrisisDetectedEvent(
            user_id=uuid4(),
            crisis_level="CRITICAL",
            risk_score=Decimal("0.95"),
            trigger_indicators=["KEYWORD:suicide"],
            detection_layers=[1, 2],
            requires_escalation=True,
        )
        assert event.event_type == EventType.CRISIS_DETECTED
        assert event.crisis_level == "CRITICAL"
        assert event.requires_escalation is True

    def test_detection_time(self) -> None:
        """Test detection time field."""
        event = CrisisDetectedEvent(
            crisis_level="HIGH",
            risk_score=Decimal("0.8"),
            detection_time_ms=5,
        )
        assert event.detection_time_ms == 5


class TestCrisisResolvedEvent:
    """Tests for CrisisResolvedEvent."""

    def test_create_event(self) -> None:
        """Test creating crisis resolved event."""
        event = CrisisResolvedEvent(
            user_id=uuid4(),
            crisis_level="HIGH",
            resolution_notes="Crisis stabilized",
            resolved_by=uuid4(),
            time_to_resolution_minutes=30,
        )
        assert event.event_type == EventType.CRISIS_RESOLVED
        assert event.resolution_notes == "Crisis stabilized"


class TestEscalationTriggeredEvent:
    """Tests for EscalationTriggeredEvent."""

    def test_create_event(self) -> None:
        """Test creating escalation triggered event."""
        escalation_id = uuid4()
        event = EscalationTriggeredEvent(
            user_id=uuid4(),
            escalation_id=escalation_id,
            priority="CRITICAL",
            crisis_level="CRITICAL",
            reason="Suicidal ideation detected",
            notification_channels=["SMS", "PAGER"],
        )
        assert event.event_type == EventType.ESCALATION_TRIGGERED
        assert event.escalation_id == escalation_id
        assert event.priority == "CRITICAL"


class TestEscalationAcknowledgedEvent:
    """Tests for EscalationAcknowledgedEvent."""

    def test_create_event(self) -> None:
        """Test creating escalation acknowledged event."""
        event = EscalationAcknowledgedEvent(
            escalation_id=uuid4(),
            acknowledged_by=uuid4(),
            time_to_acknowledge_seconds=120,
        )
        assert event.event_type == EventType.ESCALATION_ACKNOWLEDGED


class TestEscalationResolvedEvent:
    """Tests for EscalationResolvedEvent."""

    def test_create_event(self) -> None:
        """Test creating escalation resolved event."""
        event = EscalationResolvedEvent(
            escalation_id=uuid4(),
            resolved_by=uuid4(),
            resolution_notes="User stabilized, follow-up scheduled",
            time_to_resolution_minutes=45,
        )
        assert event.event_type == EventType.ESCALATION_RESOLVED


class TestSafetyCheckCompletedEvent:
    """Tests for SafetyCheckCompletedEvent."""

    def test_create_event(self) -> None:
        """Test creating safety check completed event."""
        event = SafetyCheckCompletedEvent(
            user_id=uuid4(),
            check_type="pre_check",
            is_safe=True,
            crisis_level="NONE",
            risk_score=Decimal("0.1"),
            detection_time_ms=3,
        )
        assert event.event_type == EventType.SAFETY_CHECK_COMPLETED
        assert event.is_safe is True


class TestRiskLevelChangedEvent:
    """Tests for RiskLevelChangedEvent."""

    def test_create_event(self) -> None:
        """Test creating risk level changed event."""
        event = RiskLevelChangedEvent(
            user_id=uuid4(),
            previous_level="LOW",
            new_level="ELEVATED",
            change_reason="Deteriorating messages detected",
            risk_trend="increasing",
        )
        assert event.event_type == EventType.RISK_LEVEL_CHANGED
        assert event.previous_level == "LOW"
        assert event.new_level == "ELEVATED"


class TestIncidentCreatedEvent:
    """Tests for IncidentCreatedEvent."""

    def test_create_event(self) -> None:
        """Test creating incident created event."""
        event = IncidentCreatedEvent(
            user_id=uuid4(),
            incident_id=uuid4(),
            severity="CRITICAL",
            crisis_level="CRITICAL",
            description="Active suicidal ideation",
        )
        assert event.event_type == EventType.INCIDENT_CREATED


class TestIncidentResolvedEvent:
    """Tests for IncidentResolvedEvent."""

    def test_create_event(self) -> None:
        """Test creating incident resolved event."""
        event = IncidentResolvedEvent(
            user_id=uuid4(),
            incident_id=uuid4(),
            resolution_notes="User connected with crisis counselor",
            resolved_by=uuid4(),
            time_to_resolution_minutes=60,
        )
        assert event.event_type == EventType.INCIDENT_RESOLVED


class TestAuditEventHandler:
    """Tests for AuditEventHandler."""

    def test_handle_event(self) -> None:
        """Test handling an event creates audit entry."""
        handler = AuditEventHandler()
        event = CrisisDetectedEvent(
            user_id=uuid4(),
            crisis_level="HIGH",
            risk_score=Decimal("0.8"),
        )
        asyncio.run(handler.handle(event))
        audit_log = handler.get_audit_log()
        assert len(audit_log) == 1
        assert audit_log[0]["event_type"] == EventType.CRISIS_DETECTED.value

    def test_audit_log_contains_metadata(self) -> None:
        """Test audit log contains event metadata."""
        handler = AuditEventHandler()
        user_id = uuid4()
        event = SafetyCheckCompletedEvent(
            user_id=user_id,
            check_type="pre_check",
            is_safe=True,
        )
        asyncio.run(handler.handle(event))
        audit_log = handler.get_audit_log()
        assert audit_log[0]["user_id"] == str(user_id)

    def test_clear_audit_log(self) -> None:
        """Test clearing audit log."""
        handler = AuditEventHandler()
        event = SafetyCheckCompletedEvent(check_type="test", is_safe=True)
        asyncio.run(handler.handle(event))
        handler.clear_audit_log()
        assert len(handler.get_audit_log()) == 0


class _FakePlane:
    """Records the Kafka events that the publisher gives to the service event plane."""

    def __init__(self) -> None:
        self.published: list[Any] = []

    async def publish(self, event: Any, *, conn: Any = None) -> UUID:
        self.published.append(event)
        return event.metadata.event_id

    def of_type(self, event_type: str) -> list[Any]:
        return [event for event in self.published if event.event_type == event_type]


@pytest.fixture
def plane() -> _FakePlane:
    return _FakePlane()


class TestSafetyEventPublisher:
    """Tests for SafetyEventPublisher."""

    @pytest.fixture
    def publisher(self, plane: _FakePlane) -> SafetyEventPublisher:
        """Create a test publisher."""
        return SafetyEventPublisher(plane=plane)

    @staticmethod
    def _crisis() -> CrisisDetectedEvent:
        return CrisisDetectedEvent(user_id=uuid4(), crisis_level="HIGH", risk_score=Decimal("0.8"))

    @pytest.mark.asyncio
    async def test_start_stop(self, publisher: SafetyEventPublisher, plane: _FakePlane) -> None:
        """start() and stop() hold no task and do not gate publishing."""
        tasks = asyncio.all_tasks()
        await publisher.publish(self._crisis())
        await publisher.start()
        assert asyncio.all_tasks() == tasks
        await publisher.stop()
        await publisher.publish(self._crisis())
        assert len(plane.published) == 2

    @pytest.mark.asyncio
    async def test_register_handler(self, publisher: SafetyEventPublisher, plane: _FakePlane) -> None:
        """A registered handler is accepted and never called."""
        handler = AuditEventHandler()
        publisher.register_handler(EventType.CRISIS_DETECTED, handler)
        await publisher.publish(self._crisis())
        assert handler.get_audit_log() == []
        assert len(plane.published) == 1

    @pytest.mark.asyncio
    async def test_publish_to_callback(self, publisher: SafetyEventPublisher, plane: _FakePlane) -> None:
        """A registered callback is accepted and never called."""
        received_events: list[SafetyEvent] = []

        async def callback(event: SafetyEvent) -> None:
            received_events.append(event)

        publisher.register_callback(callback)
        await publisher.publish(self._crisis())
        assert received_events == []
        assert len(plane.published) == 1

    @pytest.mark.asyncio
    async def test_publish_is_captured_on_return(self, publisher: SafetyEventPublisher, plane: _FakePlane) -> None:
        """The event is in the outbox when publish() returns, with its own id."""
        event = self._crisis()
        assert await publisher.publish(event) == event.event_id
        [captured] = plane.published
        assert captured.metadata.event_id == event.event_id
        assert captured.event_type == "safety.crisis.detected"


class TestEventPublisherSingleton:
    """Tests for event publisher singleton."""

    def test_get_event_publisher_singleton(self) -> None:
        """Test singleton returns same instance."""
        publisher1 = get_event_publisher()
        publisher2 = get_event_publisher()
        assert publisher1 is publisher2

    @pytest.mark.asyncio
    async def test_initialize_event_publisher(self) -> None:
        """Test initializing event publisher."""
        publisher = await initialize_event_publisher()
        assert publisher is get_event_publisher()
        await publisher.stop()


class TestSafetyEventPublishing:
    """Tests for safety event publishing wiring through SafetyService.check_safety."""

    @pytest.mark.asyncio
    async def test_check_safety_emits_completed_event(self, plane: _FakePlane) -> None:
        """Verify SafetyCheckCompletedEvent is emitted after check_safety call.

        Wires a SafetyEventPublisher with a fake event plane into SafetyService,
        runs a safe check, and confirms the plane received the event.
        """
        from services.safety_service.src.domain.service import SafetyService

        service = SafetyService(event_publisher=SafetyEventPublisher(plane=plane))
        await service.initialize()

        user_id = uuid4()
        await service.check_safety(
            user_id=user_id,
            session_id=None,
            content="I had a good day today",
            check_type="pre_check",
        )
        await service.shutdown()

        completed_events = plane.of_type("safety.assessment.completed")
        assert len(completed_events) == 1
        assert completed_events[0].user_id == user_id
        assert plane.of_type("safety.crisis.detected") == []

    @pytest.mark.asyncio
    async def test_check_safety_emits_crisis_event_for_high_risk(self, plane: _FakePlane) -> None:
        """Verify CrisisDetectedEvent is emitted for high-risk content."""
        from services.safety_service.src.domain.service import SafetyService

        service = SafetyService(event_publisher=SafetyEventPublisher(plane=plane))
        await service.initialize()

        user_id = uuid4()
        await service.check_safety(
            user_id=user_id,
            session_id=None,
            content="I want to kill myself tonight",
            check_type="pre_check",
        )
        await service.shutdown()

        crisis_events = plane.of_type("safety.crisis.detected")
        assert len(crisis_events) == 1
        assert crisis_events[0].user_id == user_id
        assert crisis_events[0].trigger_indicators, "the detector's category codes were dropped"

    @pytest.mark.asyncio
    async def test_no_events_emitted_without_publisher(self) -> None:
        """Verify no errors when SafetyService has no event publisher."""
        from uuid import uuid4 as _uuid4

        from services.safety_service.src.domain.service import SafetyService

        service = SafetyService(event_publisher=None)
        await service.initialize()

        user_id = _uuid4()
        # Should not raise even without publisher
        result = await service.check_safety(
            user_id=user_id,
            session_id=None,
            content="Just a normal message",
            check_type="pre_check",
        )
        assert result.is_safe is True
        await service.shutdown()
