"""
Solace-AI Orchestrator Service - Events.
Domain events for orchestrator lifecycle and agent coordination.
"""
from __future__ import annotations
import asyncio
import inspect
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum
from time import monotonic
from typing import Any, Awaitable, Callable, Literal, Union
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5
import structlog
from solace_clinical import CATEGORIES, level_rank
from solace_common.enums import CrisisLevel
from solace_events.schemas import (
    CrisisDetectedEvent as KafkaCrisisDetected,
    ErrorOccurredEvent as KafkaErrorOccurred,
    EventMetadata as KafkaMetadata,
    MessageReceivedEvent as KafkaMessageReceived,
    ResponseGeneratedEvent as KafkaResponseGenerated,
    SessionEndedEvent as KafkaSessionEnded,
    SessionStartedEvent as KafkaSessionStarted,
)
from solace_events.service_plane import ServiceEventPlane, record_publish_failure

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
    def session_started(session_id: UUID, user_id: UUID, correlation_id: UUID | None = None) -> OrchestratorEvent:
        return OrchestratorEvent(
            event_id=uuid4(), event_type=EventType.SESSION_STARTED, timestamp=datetime.now(timezone.utc),
            session_id=session_id, user_id=user_id, payload={"action": "start"}, correlation_id=correlation_id,
        )

    @staticmethod
    def session_ended(
        session_id: UUID,
        user_id: UUID,
        reason: str = "normal",
        duration_seconds: int = 0,
        message_count: int = 0,
    ) -> OrchestratorEvent:
        return OrchestratorEvent(
            event_id=uuid4(), event_type=EventType.SESSION_ENDED, timestamp=datetime.now(timezone.utc),
            session_id=session_id, user_id=user_id,
            payload={"reason": reason, "duration_seconds": duration_seconds, "message_count": message_count},
        )

    @staticmethod
    def message_received(session_id: UUID, user_id: UUID, message_length: int) -> OrchestratorEvent:
        return OrchestratorEvent(
            event_id=uuid4(), event_type=EventType.MESSAGE_RECEIVED, timestamp=datetime.now(timezone.utc),
            session_id=session_id, user_id=user_id, payload={"message_length": message_length},
        )

    @staticmethod
    def message_processed(session_id: UUID, user_id: UUID, processing_time_ms: float, intent: str) -> OrchestratorEvent:
        return OrchestratorEvent(
            event_id=uuid4(), event_type=EventType.MESSAGE_PROCESSED, timestamp=datetime.now(timezone.utc),
            session_id=session_id, user_id=user_id, payload={"processing_time_ms": processing_time_ms, "intent": intent},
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
            message_count=int(event.payload.get("message_count", 0)),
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
            **base, response_id=event.event_id, response_length=0,
            generation_time_ms=int(event.payload.get("processing_time_ms", 0)),
            model_used=event.payload.get("model", "unknown"), tokens_used=0,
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


def _turn_ids(event: KafkaCrisisDetected) -> dict[str, str]:
    """The log fields with which an operator finds the turn and the user."""
    return {
        "event_id": str(event.metadata.event_id),
        "correlation_id": str(event.metadata.correlation_id),
        "user_id": str(event.user_id),
        "session_id": str(event.session_id),
    }


# How long the first publish may take before the retrier gets the page; the same as the default of a retry.
_FIRST_PUBLISH_TIMEOUT_SECONDS = 10.0

# The running publishes, also those that were given up and still clean up: a task needs a strong reference.
_publishes: set[asyncio.Task[UUID]] = set()


def _publish_ended(task: asyncio.Task[UUID]) -> None:
    _publishes.discard(task)
    if not task.cancelled():
        task.exception()  # retrieved, so that asyncio does not log the error of a given-up publish with its text


async def _publish_within(plane: ServiceEventPlane, event: KafkaCrisisDetected, timeout_seconds: float) -> str | None:
    """Publish ``event``; return None, or the type name of the error.

    At the timeout, or when the caller is cancelled, the publish is cancelled, counted as a failure and left behind.
    Its clean-up is not awaited: on a silent database connection that takes until TCP gives up, about 15 minutes, and
    the pool does not get the connection back before that.
    """
    async def publish() -> UUID:
        return await plane.publish(event)

    task = asyncio.create_task(publish())
    _publishes.add(task)
    task.add_done_callback(_publish_ended)
    try:
        await asyncio.wait({task}, timeout=timeout_seconds)
    finally:
        if task.cancelled() or not task.done():
            task.cancel()
            record_publish_failure(SERVICE_NAME)  # the plane counts only the errors that it raises
    if not task.done():
        return TimeoutError.__name__
    if task.cancelled():
        return asyncio.CancelledError.__name__
    error = task.exception()
    return None if error is None else type(error).__name__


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
        error_type = await _publish_within(plane, event, _FIRST_PUBLISH_TIMEOUT_SECONDS)
    finally:
        if error_type is not None:
            logger.critical("orchestrator_crisis_event_publish_failed", error_type=error_type, **_turn_ids(event))
            if retrier is not None:
                retrier.submit(event)
    if error_type is not None:
        return CrisisPublishOutcome(status="failed", event_id=None, error_code=error_type)
    logger.info("orchestrator_crisis_event_emitted", **_turn_ids(event))
    return CrisisPublishOutcome(status="published", event_id=event.metadata.event_id, error_code=None)


@dataclass
class _PendingPublish:
    """A crisis event that waits for its next attempt, on the monotonic clock."""
    event: KafkaCrisisDetected
    next_attempt_at: float
    backoff: float
    attempt: asyncio.Task[bool] | None = None  # the last one of run_once


class CrisisPublishRetrier:
    """Publishes the crisis events whose first publish failed again, until the outbox takes them (crisis-review F2).

    One entry per turn, in memory only: call ``flush`` before the event plane stops. Every attempt sends the same
    event object, so a late duplicate has the ``event_id`` that the consumer already knows. ``record_publish_failure``
    counts an attempt that is given up; the plane counts one that fails.
    """

    # Limits the running attempts, not the connections: an attempt that is given up leaves its slot at once, but on a
    # silent connection it keeps that connection. When every pooled connection is silent, the attempts use up the pool,
    # and the pages wait until TCP gives up (about 15 minutes), until WS-06.F1 bounds the release in the outbox store.
    _MAX_CONCURRENT_ATTEMPTS = 4

    def __init__(
        self,
        plane: ServiceEventPlane,
        *,
        max_pending: int = 10_000,
        base_backoff_seconds: float = 1.0,
        max_backoff_seconds: float = 60.0,
        attempt_timeout_seconds: float = 10.0,
    ) -> None:
        self._plane = plane
        self._max_pending = max_pending
        self._base_backoff = base_backoff_seconds
        self._max_backoff = max_backoff_seconds
        self._attempt_timeout = attempt_timeout_seconds
        self._pending: dict[UUID, _PendingPublish] = {}
        self._slots = asyncio.Semaphore(self._MAX_CONCURRENT_ATTEMPTS)

    def submit(self, event: KafkaCrisisDetected) -> bool:
        """Queue ``event``, due at once. False when the queue is full and the event was not taken.

        A turn has one entry, which keeps the higher level: a raise replaces it, anything else adds nothing.
        """
        turn_id = event.metadata.correlation_id
        known = self._pending.get(turn_id)
        if known is not None and level_rank(event.crisis_level) <= level_rank(known.event.crisis_level):
            return True
        if known is None and len(self._pending) >= self._max_pending:
            logger.critical("orchestrator_crisis_publish_retry_full", pending=len(self._pending), **_turn_ids(event))
            return False
        self._pending[turn_id] = _PendingPublish(event, monotonic(), min(self._base_backoff, self._max_backoff))
        return True

    def pending(self) -> int:
        """How many turns still wait for their page to be captured."""
        return len(self._pending)

    async def run_once(self) -> int:
        """Attempt every due entry once, but none that is being attempted already; return how many were published."""
        now = monotonic()
        due = [entry for entry in self._pending.values()
               if entry.next_attempt_at <= now and (entry.attempt is None or entry.attempt.done())]
        for entry in due:
            entry.attempt = asyncio.create_task(self._attempt_in_slot(entry))
        return sum(await asyncio.gather(*(entry.attempt for entry in due)))

    async def run(self, *, interval_seconds: float = 1.0) -> None:
        """Start a ``run_once`` at every interval until cancelled. None waits for the slow attempts of another."""
        passes: set[asyncio.Task[None]] = set()
        try:
            while True:
                started = asyncio.create_task(self._run_pass())
                passes.add(started)
                started.add_done_callback(passes.discard)
                await asyncio.sleep(interval_seconds)
        finally:
            unfinished = list(passes)
            for task in unfinished:
                task.cancel()
            await asyncio.gather(*unfinished, return_exceptions=True)

    async def _run_pass(self) -> None:
        try:
            await self.run_once()
        except Exception as e:
            logger.critical("orchestrator_crisis_publish_retry_error", error_type=type(e).__name__)

    async def flush(self, *, timeout_seconds: float = 4.0) -> int:
        """A last attempt at every entry, due or not, for shutdown; return how many are still pending.

        The attempts run all at once, and none takes longer than ``timeout_seconds``. What is pending after that is
        lost with the process, so each entry is logged with its turn and user, also when this call is cancelled. The
        default timeout is within the 5 seconds that the runtime gives a shutdown closer.
        """
        limit = min(timeout_seconds, self._attempt_timeout)
        try:
            await asyncio.gather(*(self._attempt(entry, limit) for entry in list(self._pending.values())))
        finally:
            for entry in self._pending.values():
                logger.critical("orchestrator_crisis_publish_retry_abandoned", **_turn_ids(entry.event))
        return self.pending()

    async def _attempt_in_slot(self, entry: _PendingPublish) -> bool:
        async with self._slots:
            if self._pending.get(entry.event.metadata.correlation_id) is not entry:
                return False  # replaced by a higher level, or published by flush, while it waited
            return await self._attempt(entry, self._attempt_timeout)

    async def _attempt(self, entry: _PendingPublish, timeout_seconds: float) -> bool:
        error_type = await _publish_within(self._plane, entry.event, timeout_seconds)
        if error_type is not None:
            entry.next_attempt_at = monotonic() + entry.backoff
            entry.backoff = min(entry.backoff * 2, self._max_backoff)
            logger.error("orchestrator_crisis_publish_retry_failed", error_type=error_type, **_turn_ids(entry.event))
            return False
        turn_id = entry.event.metadata.correlation_id
        if self._pending.get(turn_id) is entry:  # a higher level may have replaced it during the attempt
            del self._pending[turn_id]
        logger.info("orchestrator_crisis_event_emitted", retried=True, **_turn_ids(entry.event))
        return True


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
                    error=str(result),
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
                error=str(e),
            )

    def get_history(self, event_type: EventType | None = None, limit: int = 100) -> list[OrchestratorEvent]:
        """Get event history, optionally filtered by type."""
        filtered = self._event_history if event_type is None else [e for e in self._event_history if e.event_type == event_type]
        return filtered[-limit:]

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
