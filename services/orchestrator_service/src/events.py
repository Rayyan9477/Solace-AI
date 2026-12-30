"""
Solace-AI Orchestrator Service - Events.
Domain events for orchestrator lifecycle and agent coordination.
"""
from __future__ import annotations
import asyncio
import inspect
from collections import deque
from collections.abc import Iterable, Sequence
from contextvars import Context
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum
from typing import Any, Awaitable, Callable, Literal, Union
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5
import structlog
from solace_clinical import CATEGORIES
from solace_common.enums import CrisisLevel
from solace_common.request_context import acting_as_user
from solace_events.publish_retry import EventPublishRetrier, event_ids, publish_within
from solace_events.schemas import (
    CrisisDetectedEvent as KafkaCrisisDetected,
    ErrorOccurredEvent as KafkaErrorOccurred,
    EventMetadata as KafkaMetadata,
    MessageReceivedEvent as KafkaMessageReceived,
    ResponseGeneratedEvent as KafkaResponseGenerated,
    SessionEndedEvent as KafkaSessionEnded,
    SessionStartedEvent as KafkaSessionStarted,
)
from solace_events.service_plane import ServiceEventPlane
from solace_infrastructure.gdpr.erasure import run_within

logger = structlog.get_logger(__name__)

SERVICE_NAME = "orchestrator-service"


class EventType(str, Enum):
    """Types of orchestrator events."""
    SESSION_STARTED = "session_started"
    SESSION_ENDED = "session_ended"
    MESSAGE_RECEIVED = "message_received"
    MESSAGE_PROCESSED = "message_processed"
    AGENT_STARTED = "agent_started"
    AGENT_COMPLETED = "agent_completed"
    AGENT_FAILED = "agent_failed"
    CRISIS_DETECTED = "crisis_detected"
    SAFETY_ESCALATION = "safety_escalation"
    ROUTING_DECISION = "routing_decision"
    AGGREGATION_COMPLETE = "aggregation_complete"
    CHECKPOINT_SAVED = "checkpoint_saved"
    CHECKPOINT_RESTORED = "checkpoint_restored"
    ERROR_OCCURRED = "error_occurred"


@dataclass(frozen=True)
class OrchestratorEvent:
    """Base event for orchestrator domain events."""
    event_id: UUID
    event_type: EventType
    timestamp: datetime
    session_id: UUID
    user_id: UUID
    payload: dict[str, Any]
    correlation_id: UUID | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "event_id": str(self.event_id),
            "event_type": self.event_type.value,
            "timestamp": self.timestamp.isoformat(),
            "session_id": str(self.session_id),
            "user_id": str(self.user_id),
            "payload": self.payload,
            "correlation_id": str(self.correlation_id) if self.correlation_id else None,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OrchestratorEvent:
        """Create from dictionary."""
        return cls(
            event_id=UUID(data["event_id"]),
            event_type=EventType(data["event_type"]),
            timestamp=datetime.fromisoformat(data["timestamp"]),
            session_id=UUID(data["session_id"]),
            user_id=UUID(data["user_id"]),
            payload=data.get("payload", {}),
            correlation_id=UUID(data["correlation_id"]) if data.get("correlation_id") else None,
            metadata=data.get("metadata", {}),
        )


class EventFactory:
    """Factory for creating orchestrator events."""

    @staticmethod
    def session_started(
        session_id: UUID, user_id: UUID, correlation_id: UUID | None = None, *, session_number: int = 1,
        channel: str = "web",
    ) -> OrchestratorEvent:
        return OrchestratorEvent(
            event_id=uuid4(), event_type=EventType.SESSION_STARTED, timestamp=datetime.now(timezone.utc),
            session_id=session_id, user_id=user_id,
            payload={"action": "start", "session_number": session_number, "channel": channel},
            correlation_id=correlation_id,
        )

    @staticmethod
    def session_ended(
        session_id: UUID,
        user_id: UUID,
        reason: str = "system",
        duration_seconds: int = 0,
        message_count: int | None = None,
        correlation_id: UUID | None = None,
    ) -> OrchestratorEvent:
        """``reason`` is one that the schema knows. ``message_count`` is None when nobody has counted them."""
        return OrchestratorEvent(
            event_id=uuid4(), event_type=EventType.SESSION_ENDED, timestamp=datetime.now(timezone.utc),
            session_id=session_id, user_id=user_id,
            payload={"reason": reason, "duration_seconds": duration_seconds, "message_count": message_count},
            correlation_id=correlation_id,
        )

    @staticmethod
    def message_received(session_id: UUID, user_id: UUID, message_length: int) -> OrchestratorEvent:
        return OrchestratorEvent(
            event_id=uuid4(), event_type=EventType.MESSAGE_RECEIVED, timestamp=datetime.now(timezone.utc),
            session_id=session_id, user_id=user_id, payload={"message_length": message_length},
        )

    @staticmethod
    def message_processed(
        session_id: UUID, user_id: UUID, processing_time_ms: float, intent: str | None = None, *,
        response_length: int = 0, correlation_id: UUID | None = None,
    ) -> OrchestratorEvent:
        """A reply was made: how long that took, and how many characters it has."""
        return OrchestratorEvent(
            event_id=uuid4(), event_type=EventType.MESSAGE_PROCESSED, timestamp=datetime.now(timezone.utc),
            session_id=session_id, user_id=user_id,
            payload={"processing_time_ms": processing_time_ms, "intent": intent, "response_length": response_length},
            correlation_id=correlation_id,
        )

    @staticmethod
    def agent_started(session_id: UUID, user_id: UUID, agent_type: str) -> OrchestratorEvent:
        return OrchestratorEvent(
            event_id=uuid4(), event_type=EventType.AGENT_STARTED, timestamp=datetime.now(timezone.utc),
            session_id=session_id, user_id=user_id, payload={"agent_type": agent_type},
        )

    @staticmethod
    def agent_completed(session_id: UUID, user_id: UUID, agent_type: str, confidence: float, processing_time_ms: float) -> OrchestratorEvent:
        return OrchestratorEvent(
            event_id=uuid4(), event_type=EventType.AGENT_COMPLETED, timestamp=datetime.now(timezone.utc),
            session_id=session_id, user_id=user_id,
            payload={"agent_type": agent_type, "confidence": confidence, "processing_time_ms": processing_time_ms},
        )

    @staticmethod
    def agent_failed(session_id: UUID, user_id: UUID, agent_type: str, error: str) -> OrchestratorEvent:
        return OrchestratorEvent(
            event_id=uuid4(), event_type=EventType.AGENT_FAILED, timestamp=datetime.now(timezone.utc),
            session_id=session_id, user_id=user_id, payload={"agent_type": agent_type, "error": error},
        )

    @staticmethod
    def crisis_detected(
        session_id: UUID,
        user_id: UUID,
        risk_level: str,
        crisis_type: str | None,
        *,
        categories: Iterable[str] | None = None,
        detection_layer: int | None = None,
        confidence: float | None = None,
        turn_id: UUID | None = None,
    ) -> OrchestratorEvent:
        """A crisis. Without all four keyword fields it stays internal: ``to_kafka_event`` makes none of them up."""
        return OrchestratorEvent(
            event_id=uuid4(), event_type=EventType.CRISIS_DETECTED, timestamp=datetime.now(timezone.utc),
            session_id=session_id, user_id=user_id,
            payload={
                "risk_level": risk_level,
                "crisis_type": crisis_type,
                "categories": None if categories is None else list(categories),
                "detection_layer": detection_layer,
                "confidence": confidence,
                "turn_id": None if turn_id is None else str(turn_id),
            },
            correlation_id=turn_id,
        )

    @staticmethod
    def safety_escalation(session_id: UUID, user_id: UUID, reason: str, escalation_level: str) -> OrchestratorEvent:
        return OrchestratorEvent(
            event_id=uuid4(), event_type=EventType.SAFETY_ESCALATION, timestamp=datetime.now(timezone.utc),
            session_id=session_id, user_id=user_id, payload={"reason": reason, "escalation_level": escalation_level},
        )

    @staticmethod
    def error_occurred(session_id: UUID, user_id: UUID, error_type: str, error_message: str) -> OrchestratorEvent:
        return OrchestratorEvent(
            event_id=uuid4(), event_type=EventType.ERROR_OCCURRED, timestamp=datetime.now(timezone.utc),
            session_id=session_id, user_id=user_id, payload={"error_type": error_type, "error_message": error_message},
        )


def session_uuid(raw: str) -> UUID:
    """The UUID of a client session id (IF-06): a UUID string is itself, any other id is mapped."""
    try:
        return UUID(raw)
    except ValueError:
        return uuid5(NAMESPACE_URL, "solace:session:" + raw)


def _crisis_level(level: CrisisLevel | str) -> CrisisLevel:
    """Read a level or one of its aliases. A value that names no level counts as HIGH: it must not lose the page."""
    try:
        return CrisisLevel.from_string(level)
    except (ValueError, AttributeError):
        logger.error("crisis_event_level_unreadable", assumed=CrisisLevel.HIGH.value)
        return CrisisLevel.HIGH


def _confidence(value: float) -> Decimal:
    """``value`` limited to 0..1; NaN counts as 0."""
    confidence = Decimal(str(value))
    return Decimal(0) if confidence.is_nan() else min(max(confidence, Decimal(0)), Decimal(1))


def build_crisis_detected_event(
    *,
    user_id: str | UUID,
    session_id: str,
    turn_id: UUID,
    level: CrisisLevel | str,
    categories: Iterable[str],
    detection_layer: int,
    confidence: float,
) -> KafkaCrisisDetected:
    """The ``safety.crisis.detected`` event of one turn (IF-06), which pages a clinician.

    ``trigger_indicators`` holds category codes only, never message text; a crisis without a known category is
    ``imminent_danger`` (D-05). A layer or confidence out of range is limited, so that it does not lose the page.

    Raises:
        ValueError: ``user_id`` is not a UUID. A made-up user would send the clinician to nobody.
    """
    codes = sorted({code for code in categories if isinstance(code, str) and code in CATEGORIES})
    return KafkaCrisisDetected(
        user_id=UUID(str(user_id)),
        session_id=session_uuid(session_id),
        metadata=KafkaMetadata(correlation_id=turn_id, source_service=SERVICE_NAME),
        crisis_level=_crisis_level(level),
        trigger_indicators=codes or ["imminent_danger"],
        detection_layer=min(max(detection_layer, 1), 4),
        confidence=_confidence(confidence),
        escalation_action="page_on_call",
        requires_human_review=True,
    )


_REQUIRED_CRISIS_FIELDS = ("categories", "detection_layer", "confidence", "turn_id")


def to_kafka_event(event: OrchestratorEvent) -> Any:
    """Convert local orchestrator event to canonical Kafka event for inter-service messaging.

    Maps session lifecycle and error events to canonical schemas.
    Returns None for internal-only events, and for a crisis event without its real fields.
    """
    meta = KafkaMetadata(
        event_id=event.event_id, timestamp=event.timestamp,
        correlation_id=event.correlation_id or event.event_id,
        source_service=SERVICE_NAME,
    )
    base: dict[str, Any] = {"user_id": event.user_id, "session_id": event.session_id, "metadata": meta}

    if event.event_type == EventType.SESSION_STARTED:
        return KafkaSessionStarted(
            **base,
            session_number=int(event.payload.get("session_number", 1)),
            channel=event.payload.get("channel", "web"),
        )

    if event.event_type == EventType.SESSION_ENDED:
        return KafkaSessionEnded(
            **base, duration_seconds=int(event.payload.get("duration_seconds", 0)),
            message_count=event.payload.get("message_count"),
            end_reason=event.payload.get("reason", "user_initiated"),
        )

    if event.event_type == EventType.MESSAGE_RECEIVED:
        return KafkaMessageReceived(
            **base, message_id=event.event_id,
            content_length=int(event.payload.get("message_length", 0)),
            content_hash="",
        )

    if event.event_type == EventType.MESSAGE_PROCESSED:
        return KafkaResponseGenerated(
            **base, response_id=event.event_id, response_length=int(event.payload.get("response_length", 0)),
            generation_time_ms=int(event.payload.get("processing_time_ms", 0)),
            model_used=event.payload.get("model", "unknown"),
        )

    if event.event_type == EventType.ERROR_OCCURRED:
        return KafkaErrorOccurred(
            **base, error_code=event.payload.get("error_type", "UNKNOWN"),
            error_category="application", severity="HIGH",
            message=event.payload.get("error_message", "Unknown error"),
        )

    if event.event_type == EventType.CRISIS_DETECTED:
        # M1-gate R2 (P0): forward orchestrator-detected crises onto the shared
        # safety.crisis.detected topic so the notification consumer alerts a clinician.
        missing = [name for name in _REQUIRED_CRISIS_FIELDS if event.payload.get(name) is None]
        if missing:
            logger.error("crisis_event_incomplete", event_id=str(event.event_id), missing=missing)
            return None
        crisis = build_crisis_detected_event(
            user_id=event.user_id,
            session_id=str(event.session_id),
            turn_id=UUID(str(event.payload["turn_id"])),
            level=event.payload.get("risk_level"),
            categories=event.payload["categories"],
            detection_layer=event.payload["detection_layer"],
            confidence=event.payload["confidence"],
        )
        same_event = {"event_id": event.event_id, "timestamp": event.timestamp}
        return crisis.model_copy(update={"metadata": crisis.metadata.model_copy(update=same_event)})

    return None


@dataclass(frozen=True)
class CrisisPublishOutcome:
    """What became of one crisis publish. ``error_code`` is the exception type, never its message."""
    status: Literal["published", "failed"]
    event_id: UUID | None
    error_code: str | None


# How long the first publish may take before the retrier gets the page; the same as the default of a retry.
_FIRST_PUBLISH_TIMEOUT_SECONDS = 10.0


async def publish_crisis_event(
    plane: ServiceEventPlane, event: KafkaCrisisDetected, *, retrier: CrisisPublishRetrier | None = None
) -> CrisisPublishOutcome:
    """Capture a crisis event in the outbox and report the outcome. A failure goes to ``retrier`` and is not raised.

    A publish that hangs is given up and counts as a failure. A cancelled call also goes to ``retrier``, and the
    cancellation then propagates. Either may have captured the event, but a duplicate has the same ``event_id``, so
    the consumer drops it.
    """
    error_type: str | None = asyncio.CancelledError.__name__
    try:
        error_type = await publish_within(
            lambda crisis: plane.publish(crisis), event, _FIRST_PUBLISH_TIMEOUT_SECONDS, service_name=SERVICE_NAME)
    finally:
        if error_type is not None:
            logger.critical("orchestrator_crisis_event_publish_failed", error_type=error_type, **event_ids(event))
            if retrier is not None:
                retrier.submit(event)
    if error_type is not None:
        return CrisisPublishOutcome(status="failed", event_id=None, error_code=error_type)
    logger.info("orchestrator_crisis_event_emitted", **event_ids(event))
    return CrisisPublishOutcome(status="published", event_id=event.metadata.event_id, error_code=None)


class CrisisPublishRetrier(EventPublishRetrier):
    """The shared retrier (``solace_events.publish_retry``) on ``plane``, with the names of this service."""

    def __init__(self, plane: ServiceEventPlane, **limits: Any) -> None:
        super().__init__(lambda event: plane.publish(event), service_name=SERVICE_NAME,
                         log_prefix="orchestrator_crisis", **limits)


SyncHandler = Callable[[OrchestratorEvent], None]
AsyncHandler = Callable[[OrchestratorEvent], Awaitable[None]]
EventHandler = Union[SyncHandler, AsyncHandler]


class EventBus:
    """In-process event bus for orchestrator events.

    Supports both sync and async handlers. Async handlers are awaited
    concurrently via asyncio.gather with error isolation per handler.
    """

    def __init__(self) -> None:
        self._handlers: dict[EventType, list[EventHandler]] = {}
        self._global_handlers: list[EventHandler] = []
        self._event_history: list[OrchestratorEvent] = []
        self._max_history: int = 1000

    def subscribe(self, event_type: EventType, handler: EventHandler) -> None:
        """Subscribe to specific event type."""
        if event_type not in self._handlers:
            self._handlers[event_type] = []
        self._handlers[event_type].append(handler)
        logger.debug("event_handler_subscribed", event_type=event_type.value)

    def subscribe_all(self, handler: EventHandler) -> None:
        """Subscribe to all events."""
        self._global_handlers.append(handler)
        logger.debug("global_event_handler_subscribed")

    def unsubscribe(self, event_type: EventType, handler: EventHandler) -> None:
        """Unsubscribe from event type."""
        if event_type in self._handlers and handler in self._handlers[event_type]:
            self._handlers[event_type].remove(handler)

    async def publish(self, event: OrchestratorEvent) -> None:
        """Publish event to all subscribers (async-aware).

        Collects all handlers, invokes them concurrently, and logs
        individual failures without affecting other handlers.
        """
        self._event_history.append(event)
        if len(self._event_history) > self._max_history:
            self._event_history = self._event_history[-self._max_history:]

        logger.info("event_published", event_type=event.event_type.value, event_id=str(event.event_id))

        handlers: list[EventHandler] = list(self._global_handlers)
        if event.event_type in self._handlers:
            handlers.extend(self._handlers[event.event_type])

        if not handlers:
            return

        tasks = [self._safe_invoke(handler, event) for handler in handlers]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error(
                    "event_handler_error",
                    event_type=event.event_type.value,
                    handler=getattr(handlers[i], "__name__", str(handlers[i])),
                    error_type=type(result).__name__,
                )

    async def _safe_invoke(self, handler: EventHandler, event: OrchestratorEvent) -> None:
        """Invoke handler with error isolation. Supports sync and async.

        Sync handlers are run in an executor thread to avoid blocking the
        event loop (T4.5).
        """
        try:
            if inspect.iscoroutinefunction(handler):
                await handler(event)
            else:
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(None, handler, event)
        except Exception as e:
            logger.error(
                "event_handler_error",
                event_type=event.event_type.value,
                error_type=type(e).__name__,  # never its text: it can quote the event
            )

    def get_history(self, event_type: EventType | None = None, limit: int = 100) -> list[OrchestratorEvent]:
        """Get event history, optionally filtered by type."""
        filtered = self._event_history if event_type is None else [e for e in self._event_history if e.event_type == event_type]
        return filtered[-limit:]

    def purge_user(self, user_id: UUID) -> int:
        """Forget the events of an erased user. Returns their number."""
        kept = [event for event in self._event_history if event.user_id != user_id]
        purged = len(self._event_history) - len(kept)
        self._event_history = kept
        return purged

    def clear_history(self) -> None:
        """Clear event history."""
        self._event_history.clear()


_event_bus: EventBus | None = None


def get_event_bus() -> EventBus:
    """Get singleton event bus instance."""
    global _event_bus
    if _event_bus is None:
        _event_bus = EventBus()
    return _event_bus


# How long one event for analytics may take, and how many may wait: only counts are lost beyond that.
USAGE_PUBLISH_SECONDS = 10.0
MAX_WAITING_USAGE_EVENTS = 1000


class UsageEvents:
    """
    Sends what analytics counts, sessions and replies, one event after the other in the background (WS-11.F7).

    No answer waits for it, and it costs none: an event that fails, or takes too long, is logged and lost. One at a time,
    because the pages of a crisis use the same connections to the database.

    ``erase`` deletes what is stored of a user. It runs after an event whose user was erased while it went out: the
    erasure may have deleted their rows before this one was there.
    """

    def __init__(
        self, publish: Callable[[OrchestratorEvent], Awaitable[Any]], erase: Callable[[UUID], Awaitable[Any]],
        limit: int = MAX_WAITING_USAGE_EVENTS,
    ) -> None:
        self._publish, self._erase, self._limit = publish, erase, limit
        self._waiting: deque[OrchestratorEvent] = deque()
        self._erased: deque[UUID] = deque(maxlen=MAX_WAITING_USAGE_EVENTS)  # the users who were erased last
        self._sender: asyncio.Task[None] | None = None

    def add(self, made: Sequence[OrchestratorEvent]) -> None:
        """Queue ``made`` in this order, as far as there is room. Needs a running event loop, and never raises."""
        made = [event for event in made if event.user_id not in self._erased]
        taken = made[:max(0, self._limit - len(self._waiting))]
        self._waiting.extend(taken)
        if len(taken) < len(made):
            logger.warning("orchestrator_usage_events_dropped", count=len(made) - len(taken))
        if self._waiting and self._sender is None:
            # Not in the context of this request: the events of others go out in the same task.
            self._sender = asyncio.create_task(self._send(), context=Context())

    async def _send(self) -> None:
        try:
            while self._waiting:
                event = self._waiting.popleft()
                with acting_as_user(event.user_id):
                    error_type = await publish_within(self._publish, event, USAGE_PUBLISH_SECONDS,
                                                      service_name=SERVICE_NAME)
                    if event.user_id in self._erased:  # also after a failure: it may be stored all the same
                        await self._erase_again(event.user_id)
                if error_type is not None:
                    logger.warning("orchestrator_usage_event_lost", event_type=event.event_type.value,
                                   error_type=error_type)
        finally:  # empty, or the event loop is closing
            self._sender = None
            self._waiting.clear()

    async def _erase_again(self, user_id: UUID) -> None:
        try:
            await run_within(self._erase(user_id), USAGE_PUBLISH_SECONDS)
        except Exception as e:
            # The retention removes them.
            logger.error("orchestrator_usage_event_rows_not_erased", error_type=type(e).__name__)

    def purge_user(self, user_id: UUID) -> int:
        """Forget the waiting events of an erased user, and take no more of them: a turn can end after the erasure.
        Call it before the stored events of the user are deleted. Returns how many were forgotten."""
        if user_id not in self._erased:  # an erasure calls this twice, and may be repeated
            self._erased.append(user_id)
        waiting = len(self._waiting)
        self._waiting = deque(event for event in self._waiting if event.user_id != user_id)
        return waiting - len(self._waiting)

    async def finish(self, timeout_seconds: float) -> None:
        """At a stop: give the events that wait a moment."""
        if self._sender is not None:
            await asyncio.wait({self._sender}, timeout=timeout_seconds)
        if self._waiting:
            logger.warning("orchestrator_usage_events_left_at_stop", count=len(self._waiting))
