"""
Solace-AI Safety Service - Domain Events.
Safety domain events for inter-service communication and audit logging.
"""
from __future__ import annotations
import json
from abc import ABC, abstractmethod
from collections.abc import Callable, Awaitable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum
from typing import TYPE_CHECKING, Any, Generic, TypeVar
from uuid import UUID, uuid4
from pydantic import BaseModel, Field
import structlog

from solace_clinical import CATEGORIES, parse_escalation_reason
from solace_events.errors import EventPlaneNotStartedError, EventPublishError
from solace_events.schemas import (
    EventMetadata as KafkaMetadata,
    CrisisLevel as KafkaCrisisLevel,
    CrisisDetectedEvent as KafkaCrisisDetected,
    CrisisResolvedEvent as KafkaCrisisResolved,
    RiskFactor as KafkaRiskFactor,
    SafetyAssessmentEvent as KafkaSafetyAssessment,
    EscalationTriggeredEvent as KafkaEscalationTriggered,
    EscalationAcknowledgedEvent as KafkaEscalationAcknowledged,
    EscalationResolvedEvent as KafkaEscalationResolved,
    RiskLevelChangedEvent as KafkaRiskLevelChanged,
    IncidentCreatedEvent as KafkaIncidentCreated,
    IncidentResolvedEvent as KafkaIncidentResolved,
    SafetyPlanCreatedEvent as KafkaSafetyPlanCreated,
    SafetyPlanActivatedEvent as KafkaSafetyPlanActivated,
    SafetyPlanUpdatedEvent as KafkaSafetyPlanUpdated,
    OutputFilteredEvent as KafkaOutputFiltered,
    TrajectoryAlertEvent as KafkaTrajectoryAlert,
)
from solace_events.service_plane import ServiceEventPlane, get_service_event_plane, record_publish_failure

if TYPE_CHECKING:  # pragma: no cover - static typing only
    import asyncpg

logger = structlog.get_logger(__name__)
SERVICE_NAME = "safety-service"
T = TypeVar("T", bound="SafetyEvent")


class EventType(str, Enum):
    """Safety event types."""
    CRISIS_DETECTED = "safety.crisis.detected"
    CRISIS_RESOLVED = "safety.crisis.resolved"
    ESCALATION_TRIGGERED = "safety.escalation.triggered"
    ESCALATION_ACKNOWLEDGED = "safety.escalation.acknowledged"
    ESCALATION_RESOLVED = "safety.escalation.resolved"
    SAFETY_CHECK_COMPLETED = "safety.check.completed"
    SAFETY_PLAN_CREATED = "safety.plan.created"
    SAFETY_PLAN_ACTIVATED = "safety.plan.activated"
    SAFETY_PLAN_UPDATED = "safety.plan.updated"
    RISK_LEVEL_CHANGED = "safety.risk.level_changed"
    INCIDENT_CREATED = "safety.incident.created"
    INCIDENT_RESOLVED = "safety.incident.resolved"
    OUTPUT_FILTERED = "safety.output.filtered"
    TRAJECTORY_ALERT = "safety.trajectory.alert"


class SafetyEvent(BaseModel):
    """Base class for all safety domain events."""
    event_id: UUID = Field(default_factory=uuid4)
    event_type: EventType
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    user_id: UUID | None = Field(default=None)
    session_id: UUID | None = Field(default=None)
    correlation_id: UUID = Field(default_factory=uuid4)
    source: str = Field(default="safety-service")
    version: str = Field(default="1.0.0")
    metadata: dict[str, Any] = Field(default_factory=dict)

    def to_json(self) -> str:
        """Serialize event to JSON."""
        return self.model_dump_json()

    @classmethod
    def from_json(cls, data: str) -> SafetyEvent:
        """Deserialize event from JSON."""
        return cls.model_validate_json(data)


class CrisisDetectedEvent(SafetyEvent):
    """Event fired when a crisis is detected."""
    event_type: EventType = Field(default=EventType.CRISIS_DETECTED)
    crisis_level: str = Field(...)
    risk_score: Decimal = Field(...)
    trigger_indicators: list[str] = Field(default_factory=list)
    detection_layers: list[int] = Field(default_factory=list)
    detection_time_ms: int = Field(default=0, ge=0)
    requires_escalation: bool = Field(default=False)
    requires_human_review: bool = Field(default=False)


class CrisisResolvedEvent(SafetyEvent):
    """Event fired when a crisis is resolved."""
    event_type: EventType = Field(default=EventType.CRISIS_RESOLVED)
    crisis_level: str = Field(...)
    resolution_notes: str | None = Field(default=None)
    resolved_by: UUID | None = Field(default=None)
    time_to_resolution_minutes: int | None = Field(default=None)


class EscalationTriggeredEvent(SafetyEvent):
    """Event fired when an escalation is triggered."""
    event_type: EventType = Field(default=EventType.ESCALATION_TRIGGERED)
    escalation_id: UUID = Field(...)
    priority: str = Field(...)
    crisis_level: str = Field(...)
    reason: str = Field(...)
    assigned_clinician_id: UUID | None = Field(default=None)
    notification_channels: list[str] = Field(default_factory=list)
    estimated_response_minutes: int | None = Field(default=None)


class EscalationAcknowledgedEvent(SafetyEvent):
    """Event fired when an escalation is acknowledged."""
    event_type: EventType = Field(default=EventType.ESCALATION_ACKNOWLEDGED)
    escalation_id: UUID = Field(...)
    acknowledged_by: UUID = Field(...)
    time_to_acknowledge_seconds: int | None = Field(default=None)


class EscalationResolvedEvent(SafetyEvent):
    """Event fired when an escalation is resolved."""
    event_type: EventType = Field(default=EventType.ESCALATION_RESOLVED)
    escalation_id: UUID = Field(...)
    resolved_by: UUID = Field(...)
    resolution_notes: str = Field(...)
    time_to_resolution_minutes: int | None = Field(default=None)


class SafetyCheckCompletedEvent(SafetyEvent):
    """Event fired when a safety check is completed."""
    event_type: EventType = Field(default=EventType.SAFETY_CHECK_COMPLETED)
    check_type: str = Field(...)
    is_safe: bool = Field(...)
    crisis_level: str = Field(default="NONE")
    risk_score: Decimal = Field(default=Decimal("0.0"))
    detection_layer: int = Field(default=1, ge=1, le=4)
    categories: list[str] = Field(default_factory=list)
    detection_time_ms: int = Field(default=0, ge=0)


class RiskLevelChangedEvent(SafetyEvent):
    """Event fired when user's risk level changes."""
    event_type: EventType = Field(default=EventType.RISK_LEVEL_CHANGED)
    previous_level: str = Field(...)
    new_level: str = Field(...)
    change_reason: str | None = Field(default=None)
    risk_trend: str = Field(default="stable")


class IncidentCreatedEvent(SafetyEvent):
    """Event fired when a safety incident is created."""
    event_type: EventType = Field(default=EventType.INCIDENT_CREATED)
    incident_id: UUID = Field(...)
    severity: str = Field(...)
    crisis_level: str = Field(...)
    description: str = Field(...)


class IncidentResolvedEvent(SafetyEvent):
    """Event fired when a safety incident is resolved."""
    event_type: EventType = Field(default=EventType.INCIDENT_RESOLVED)
    incident_id: UUID = Field(...)
    resolution_notes: str = Field(...)
    resolved_by: UUID | None = Field(default=None)
    time_to_resolution_minutes: int | None = Field(default=None)


class SafetyPlanCreatedEvent(SafetyEvent):
    """Event fired when a safety plan is created for a user."""
    event_type: EventType = Field(default=EventType.SAFETY_PLAN_CREATED)
    plan_id: UUID = Field(...)
    crisis_level: str = Field(...)
    plan_components: list[str] = Field(default_factory=list)


class SafetyPlanActivatedEvent(SafetyEvent):
    """Event fired when a safety plan is activated."""
    event_type: EventType = Field(default=EventType.SAFETY_PLAN_ACTIVATED)
    plan_id: UUID = Field(...)
    activation_reason: str = Field(...)


class SafetyPlanUpdatedEvent(SafetyEvent):
    """Event fired when a safety plan is updated."""
    event_type: EventType = Field(default=EventType.SAFETY_PLAN_UPDATED)
    plan_id: UUID = Field(...)
    updated_components: list[str] = Field(default_factory=list)
    update_reason: str = Field(default="")


class OutputFilteredEvent(SafetyEvent):
    """Event fired when AI output is filtered for safety."""
    event_type: EventType = Field(default=EventType.OUTPUT_FILTERED)
    modifications_count: int = Field(default=0, ge=0)
    filter_reason: str = Field(default="")
    resources_appended: bool = Field(default=False)


class TrajectoryAlertEvent(SafetyEvent):
    """Event fired when risk trajectory analysis detects concerning patterns."""
    event_type: EventType = Field(default=EventType.TRAJECTORY_ALERT)
    alert_type: str = Field(...)
    trend: str = Field(default="worsening")
    message_count_analyzed: int = Field(default=0, ge=0)
    risk_score_delta: Decimal = Field(default=Decimal("0.0"))


def _category_codes(values: list[str]) -> list[str]:
    """The values that are risk category codes. Anything else, message text included, stays in the service."""
    return [value for value in values if value in CATEGORIES]


def to_kafka_event(event: SafetyEvent) -> Any:
    """Convert local safety event to canonical Kafka event for inter-service messaging.

    Crisis, escalation and assessment events carry category codes, never message text (IF-06).
    Returns a canonical BaseEvent subclass, or None if no mapping exists or the event has no user.
    """
    if not event.user_id:
        return None

    meta = KafkaMetadata(
        event_id=event.event_id, timestamp=event.timestamp,
        correlation_id=event.correlation_id, source_service=SERVICE_NAME,
    )
    base: dict[str, Any] = {"user_id": event.user_id, "session_id": event.session_id, "metadata": meta}

    if isinstance(event, CrisisDetectedEvent):
        return KafkaCrisisDetected(
            **base, crisis_level=KafkaCrisisLevel(event.crisis_level),
            trigger_indicators=_category_codes(event.trigger_indicators),
            detection_layer=max(event.detection_layers, default=1),
            confidence=event.risk_score,
            escalation_action="page_on_call",
            requires_human_review=True,
        )

    if isinstance(event, CrisisResolvedEvent):
        return KafkaCrisisResolved(
            **base, crisis_level=KafkaCrisisLevel(event.crisis_level),
            resolution_notes=event.resolution_notes, resolved_by=event.resolved_by,
            time_to_resolution_minutes=event.time_to_resolution_minutes,
        )

    if isinstance(event, EscalationTriggeredEvent):
        return KafkaEscalationTriggered(
            **base,
            escalation_reason=event.reason if parse_escalation_reason(event.reason) else "unspecified",
            priority=event.priority,
            assigned_clinician_id=event.assigned_clinician_id,
            notification_sent=bool(event.notification_channels),
        )

    if isinstance(event, EscalationAcknowledgedEvent):
        return KafkaEscalationAcknowledged(
            **base, escalation_id=event.escalation_id,
            acknowledged_by=event.acknowledged_by,
            time_to_acknowledge_seconds=event.time_to_acknowledge_seconds,
        )

    if isinstance(event, EscalationResolvedEvent):
        return KafkaEscalationResolved(
            **base, escalation_id=event.escalation_id,
            resolved_by=event.resolved_by, resolution_notes=event.resolution_notes,
            time_to_resolution_minutes=event.time_to_resolution_minutes,
        )

    if isinstance(event, SafetyCheckCompletedEvent):
        return KafkaSafetyAssessment(
            **base, risk_level=KafkaCrisisLevel(event.crisis_level),
            risk_score=event.risk_score, detection_layer=event.detection_layer,
            risk_factors=[
                KafkaRiskFactor(factor_type=code, severity=event.risk_score, evidence=code,
                                confidence=event.risk_score)
                for code in _category_codes(event.categories)
            ],
            recommended_action="monitor" if event.is_safe else "review",
        )

    if isinstance(event, RiskLevelChangedEvent):
        valid_trends = {"improving", "stable", "worsening"}
        trend = event.risk_trend if event.risk_trend in valid_trends else "stable"
        return KafkaRiskLevelChanged(
            **base, previous_level=KafkaCrisisLevel(event.previous_level),
            new_level=KafkaCrisisLevel(event.new_level),
            change_reason=event.change_reason, risk_trend=trend,
        )

    if isinstance(event, IncidentCreatedEvent):
        return KafkaIncidentCreated(
            **base, incident_id=event.incident_id, severity=event.severity,
            crisis_level=KafkaCrisisLevel(event.crisis_level), description=event.description,
        )

    if isinstance(event, IncidentResolvedEvent):
        return KafkaIncidentResolved(
            **base, incident_id=event.incident_id,
            resolution_notes=event.resolution_notes, resolved_by=event.resolved_by,
            time_to_resolution_minutes=event.time_to_resolution_minutes,
        )

    if isinstance(event, SafetyPlanCreatedEvent):
        return KafkaSafetyPlanCreated(
            **base, plan_id=event.plan_id,
            crisis_level=KafkaCrisisLevel(event.crisis_level),
            plan_components=event.plan_components,
        )

    if isinstance(event, SafetyPlanActivatedEvent):
        return KafkaSafetyPlanActivated(
            **base, plan_id=event.plan_id,
            activation_reason=event.activation_reason,
        )

    if isinstance(event, SafetyPlanUpdatedEvent):
        return KafkaSafetyPlanUpdated(
            **base, plan_id=event.plan_id,
            updated_components=event.updated_components,
            update_reason=event.update_reason,
        )

    if isinstance(event, OutputFilteredEvent):
        return KafkaOutputFiltered(
            **base, modifications_count=event.modifications_count,
            filter_reason=event.filter_reason,
            resources_appended=event.resources_appended,
        )

    if isinstance(event, TrajectoryAlertEvent):
        valid_trends = {"improving", "stable", "worsening"}
        trend = event.trend if event.trend in valid_trends else "worsening"
        return KafkaTrajectoryAlert(
            **base, alert_type=event.alert_type, trend=trend,
            message_count_analyzed=event.message_count_analyzed,
            risk_score_delta=event.risk_score_delta,
        )

    logger.debug("no_kafka_mapping_for_event", event_type=event.event_type.value)
    return None


class SafetyEventHandler(ABC):
    """Abstract base class for event handlers."""

    @abstractmethod
    async def handle(self, event: SafetyEvent) -> None:
        """Handle a safety event."""
        pass


# These events page a human, so one that has no Kafka mapping is an error, never a skip.
_PAGING_EVENT_TYPES = frozenset({EventType.CRISIS_DETECTED, EventType.ESCALATION_TRIGGERED})


class SafetyEventPublisher:
    """Writes safety domain events to the service's transactional outbox (MVP-081).

    ``publish`` returns once the event is in the outbox, so there is no queue to lose at shutdown, and a
    failure reaches the caller.
    """

    def __init__(self, plane: ServiceEventPlane | None = None) -> None:
        self._plane = plane
        self._ignored_handler_logged = False

    async def start(self) -> None:
        """Nothing to start: the event plane has its own lifecycle."""

    async def stop(self) -> None:
        """Nothing to stop or to drain."""

    def register_handler(self, event_type: EventType, handler: SafetyEventHandler) -> None:
        """Deprecated, has no effect: events go to the outbox only."""
        self._log_ignored_handler()

    def register_callback(self, callback: Callable[[SafetyEvent], Awaitable[None]]) -> None:
        """Deprecated, has no effect: events go to the outbox only."""
        self._log_ignored_handler()

    def _log_ignored_handler(self) -> None:
        if not self._ignored_handler_logged:
            self._ignored_handler_logged = True
            logger.warning("safety_event_handler_ignored")

    async def publish(self, event: SafetyEvent, *, conn: asyncpg.Connection | None = None) -> UUID | None:
        """Write ``event`` to the outbox. With ``conn`` the row joins the caller's open transaction.

        Returns the event id, or None for an event type that has no Kafka mapping.

        Raises:
            EventPublishError: the event could not be mapped or captured.
            EventPlaneNotStartedError: the event plane does not run.

        Both are already counted in ``solace_event_publish_failures_total``.
        """
        try:
            kafka_event = to_kafka_event(event)
        except Exception as e:
            record_publish_failure(SERVICE_NAME)
            # Type only, and no cause: a validation error quotes the event (PHI).
            raise EventPublishError(
                f"{event.event_type.value} could not be mapped: {type(e).__name__}") from None
        if kafka_event is None:
            if event.user_id is None or event.event_type in _PAGING_EVENT_TYPES:
                record_publish_failure(SERVICE_NAME)
                raise EventPublishError(f"{event.event_type.value} has no user or no Kafka mapping")
            logger.debug("safety_event_not_mapped", event_type=event.event_type.value)
            return None
        plane = self._plane
        if plane is None:
            try:
                plane = get_service_event_plane()
            except EventPlaneNotStartedError:
                record_publish_failure(SERVICE_NAME)
                raise
        event_id = await plane.publish(kafka_event, conn=conn)
        logger.info("safety_event_published", event_type=event.event_type.value,
                    event_id=str(event_id), user_id=str(event.user_id))
        return event_id


class AuditEventHandler(SafetyEventHandler):
    """Handler that logs all safety events for audit purposes."""

    def __init__(self) -> None:
        self._audit_log: list[dict[str, Any]] = []

    async def handle(self, event: SafetyEvent) -> None:
        """Log event for audit trail."""
        audit_entry = {
            "event_id": str(event.event_id),
            "event_type": event.event_type.value,
            "timestamp": event.timestamp.isoformat(),
            "user_id": str(event.user_id) if event.user_id else None,
            "session_id": str(event.session_id) if event.session_id else None,
            "correlation_id": str(event.correlation_id),
            "data": event.model_dump(exclude={"event_id", "timestamp", "user_id",
                                              "session_id", "correlation_id"}),
        }
        self._audit_log.append(audit_entry)
        logger.info("safety_event_audited", event_type=event.event_type.value,
                    event_id=str(event.event_id))

    def get_audit_log(self) -> list[dict[str, Any]]:
        """Get the audit log."""
        return self._audit_log.copy()

    def clear_audit_log(self) -> None:
        """Clear the audit log."""
        self._audit_log.clear()


_publisher: SafetyEventPublisher | None = None


def get_event_publisher() -> SafetyEventPublisher:
    """Get singleton event publisher."""
    global _publisher
    if _publisher is None:
        _publisher = SafetyEventPublisher()
    return _publisher


async def initialize_event_publisher() -> SafetyEventPublisher:
    """Initialize and start the event publisher."""
    publisher = get_event_publisher()
    await publisher.start()
    return publisher
