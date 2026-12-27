"""
Solace-AI Analytics Service - Event Consumer.

Consumes events from all Solace topics and feeds them to the analytics aggregator.
Implements event routing, filtering, and batch processing.

Architecture Layer: Infrastructure
Principles: Event-Driven Architecture, Consumer Groups, At-Least-Once Delivery
"""
from __future__ import annotations

import asyncio
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum
from typing import Any, Callable, Awaitable
from uuid import UUID, uuid5

from pydantic import BaseModel, Field, ConfigDict
import structlog

from solace_clinical import level_rank
from solace_common.enums import CrisisLevel
from solace_events.errors import NonRetryableEventError
from solace_events.schemas import EVENT_REGISTRY, BaseEvent

try:
    from .aggregations import AnalyticsAggregator, as_utc
except ImportError:
    from aggregations import AnalyticsAggregator, as_utc

logger = structlog.get_logger(__name__)

EventHandler = Callable[["AnalyticsEvent"], Awaitable[None]]

# How many turns the consumer remembers to count a notice and its assessment once. An older one counts twice.
MAX_REMEMBERED_TURNS = 10_000

# Log contract (MVP-109): a failure line carries event_type, event_id, error_type and counts only.
# No payload value, identifier value or exception text is logged.
# The aggregator gets the safe type too: it logs it, and keeps it as a metric name, a label and a total.


def safe_event_type(value: Any) -> str:
    """An event type that may be logged or counted: a registered name. Anything else is the sender's own text."""
    return value if isinstance(value, str) and value in EVENT_REGISTRY else "unregistered"


def _safe_event_id(value: Any) -> str:
    """An event id that may be logged: a parsed UUID, or the nil UUID."""
    try:
        return str(UUID(str(value)))
    except ValueError:
        return str(UUID(int=0))


def _severity(level: str) -> int:
    """The rank of ``level``. One that is not known ranks above CRITICAL: it may be a crisis."""
    try:
        return level_rank(CrisisLevel.from_string(level))
    except ValueError:
        return level_rank(CrisisLevel.CRITICAL) + 1


def _is_notice(level: str) -> bool:
    """Whether a detection of ``level`` is below HIGH. A level that is not known is not: it counts as a crisis."""
    return _severity(level) < level_rank(CrisisLevel.HIGH)


def _raw_event_id(event_data: Any) -> str:
    """The loggable id of an event that has not been normalised, whatever its shape."""
    metadata = event_data.get("metadata") if isinstance(event_data, dict) else None
    return _safe_event_id(metadata.get("event_id") if isinstance(metadata, dict) else None)


class EventCategory(str, Enum):
    """Categories of events consumed."""
    SESSION = "session"
    SAFETY = "safety"
    DIAGNOSIS = "diagnosis"
    THERAPY = "therapy"
    MEMORY = "memory"
    PERSONALITY = "personality"
    SYSTEM = "system"


@dataclass(frozen=True)
class AnalyticsEvent:
    """Normalized event for analytics processing."""
    event_id: UUID
    event_type: str
    category: EventCategory
    user_id: UUID
    session_id: UUID | None
    timestamp: datetime
    correlation_id: UUID
    source_service: str
    payload: dict[str, Any]

    _NIL_UUID = UUID("00000000-0000-0000-0000-000000000000")

    @classmethod
    def _safe_uuid(cls, value: Any, field_name: str = "unknown") -> UUID:
        """Parse UUID safely, returning nil UUID on failure."""
        if isinstance(value, UUID):
            return value
        try:
            return UUID(str(value))
        except (ValueError, AttributeError):
            logger.warning("invalid_uuid_in_event", field=field_name)
            return cls._NIL_UUID

    @classmethod
    def from_raw(cls, data: dict[str, Any]) -> AnalyticsEvent:
        """Create AnalyticsEvent from raw event data."""
        metadata = data.get("metadata", {})
        event_type = data.get("event_type", "unknown")
        category = cls._determine_category(event_type)

        session_id_raw = data.get("session_id")
        session_id = cls._safe_uuid(session_id_raw, "session_id") if session_id_raw else None

        return cls(
            event_id=cls._safe_uuid(metadata.get("event_id"), "event_id"),
            event_type=event_type,
            category=category,
            user_id=cls._safe_uuid(data.get("user_id"), "user_id"),
            session_id=session_id,
            timestamp=as_utc(datetime.fromisoformat(metadata.get("timestamp", datetime.now(timezone.utc).isoformat()))),
            correlation_id=cls._safe_uuid(metadata.get("correlation_id"), "correlation_id"),
            source_service=metadata.get("source_service", "unknown"),
            payload=data,
        )

    @staticmethod
    def _determine_category(event_type: str) -> EventCategory:
        """Determine event category from event type."""
        prefix_map = {
            "session.": EventCategory.SESSION,
            "safety.": EventCategory.SAFETY,
            "diagnosis.": EventCategory.DIAGNOSIS,
            "therapy.": EventCategory.THERAPY,
            "memory.": EventCategory.MEMORY,
            "personality.": EventCategory.PERSONALITY,
            "system.": EventCategory.SYSTEM,
        }
        for prefix, category in prefix_map.items():
            if event_type.startswith(prefix):
                return category
        return EventCategory.SYSTEM


class ConsumerConfig(BaseModel):
    """Configuration for analytics event consumer."""
    group_id: str = Field(default="analytics-service")
    topics: list[str] = Field(default_factory=lambda: [
        "solace.sessions",
        "solace.safety",
        "solace.assessments",
        "solace.therapy",
        "solace.memory",
        "solace.personality",
        "solace.analytics",
    ])
    batch_size: int = Field(default=100, ge=1, le=1000)
    batch_timeout_ms: int = Field(default=5000, ge=100, le=60000)
    max_retries: int = Field(default=3, ge=0, le=10)
    retry_delay_ms: int = Field(default=1000, ge=100, le=30000)
    model_config = ConfigDict(frozen=True)


@dataclass
class ConsumerMetrics:
    """Metrics for consumer monitoring."""
    events_received: int = 0
    events_processed: int = 0
    events_failed: int = 0
    events_skipped: int = 0
    batches_processed: int = 0
    last_event_at: datetime | None = None
    processing_time_ms_total: int = 0
    events_by_category: dict[str, int] = field(default_factory=dict)

    def record_event(self, category: EventCategory, processing_time_ms: int) -> None:
        """Record processed event."""
        self.events_received += 1
        self.events_processed += 1
        self.processing_time_ms_total += processing_time_ms
        self.last_event_at = datetime.now(timezone.utc)
        cat_key = category.value
        self.events_by_category[cat_key] = self.events_by_category.get(cat_key, 0) + 1

    def record_failure(self) -> None:
        """Record failed event."""
        self.events_received += 1
        self.events_failed += 1
        self.last_event_at = datetime.now(timezone.utc)

    def record_skip(self) -> None:
        """Record skipped event."""
        self.events_received += 1
        self.events_skipped += 1

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "events_received": self.events_received,
            "events_processed": self.events_processed,
            "events_failed": self.events_failed,
            "events_skipped": self.events_skipped,
            "batches_processed": self.batches_processed,
            "last_event_at": self.last_event_at.isoformat() if self.last_event_at else None,
            "avg_processing_time_ms": (
                self.processing_time_ms_total / max(1, self.events_processed)
            ),
            "events_by_category": self.events_by_category,
        }


class EventFilter:
    """Filters events based on configurable criteria."""

    def __init__(
        self,
        include_categories: list[EventCategory] | None = None,
        exclude_event_types: list[str] | None = None,
        sample_rate: float = 1.0,
    ) -> None:
        self._include_categories = set(include_categories) if include_categories else None
        self._exclude_event_types = set(exclude_event_types) if exclude_event_types else set()
        self._sample_rate = max(0.001, min(1.0, sample_rate))
        self._sample_counter = 0

    def should_process(self, event: AnalyticsEvent) -> bool:
        """Determine if event should be processed."""
        if self._include_categories and event.category not in self._include_categories:
            return False
        if event.event_type in self._exclude_event_types:
            return False
        if self._sample_rate < 1.0:
            self._sample_counter += 1
            if (self._sample_counter % int(1 / self._sample_rate)) != 0:
                return False
        return True


@dataclass(frozen=True)
class _CountedTurn:
    """The assessment that was counted for a turn: where the store holds it, and what it stands for."""
    level: str
    labels: dict[str, str]
    counted_at: datetime
    # A notice was counted, and the assessment that the safety service publishes for the same turn has not come yet.
    notice_only: bool


class AnalyticsEventProcessor:
    """Processes events and feeds them to the aggregator."""

    def __init__(self, aggregator: AnalyticsAggregator) -> None:
        self._aggregator = aggregator
        self._handlers: dict[str, list[EventHandler]] = {}
        self._default_handlers: list[EventHandler] = []
        self._lock = asyncio.Lock()
        # The turns with a counted assessment, the oldest first. In memory only, as the counts are.
        # The key is made of the user and the turn, and names neither; the entry says what the store says too, a level and a
        # time. An erasure has nothing to remove here.
        self._counted_turns: OrderedDict[UUID, _CountedTurn] = OrderedDict()
        self._counting = asyncio.Lock()

    def register_handler(self, event_type: str, handler: EventHandler) -> None:
        """Register handler for specific event type."""
        if event_type not in self._handlers:
            self._handlers[event_type] = []
        self._handlers[event_type].append(handler)
        logger.debug("handler_registered", event_type=event_type)

    def register_default_handler(self, handler: EventHandler) -> None:
        """Register default handler for unhandled events."""
        self._default_handlers.append(handler)

    async def process(self, event: AnalyticsEvent) -> None:
        """Process a single analytics event."""
        handlers = self._handlers.get(event.event_type, []) or self._default_handlers

        for handler in handlers:
            await handler(event)

        await self._route_to_aggregator(event)

    async def _route_to_aggregator(self, event: AnalyticsEvent) -> None:
        """Route event to appropriate aggregator method."""
        if event.category == EventCategory.SESSION:
            await self._handle_session_event(event)
        elif event.category == EventCategory.SAFETY:
            await self._handle_safety_event(event)
        elif event.category == EventCategory.THERAPY:
            await self._handle_therapy_event(event)
        elif event.category == EventCategory.DIAGNOSIS:
            await self._handle_diagnosis_event(event)
        elif event.category == EventCategory.MEMORY:
            await self._handle_memory_event(event)
        elif event.category == EventCategory.PERSONALITY:
            await self._handle_personality_event(event)
        elif event.category == EventCategory.SYSTEM:
            await self._handle_system_event(event)
        else:
            logger.debug("unhandled_event_category", category=event.category.value,
                         event_type=safe_event_type(event.event_type))

    async def _handle_session_event(self, event: AnalyticsEvent) -> None:
        """Handle session-related events."""
        metadata = {
            "duration_seconds": event.payload.get("duration_seconds"),
            "generation_time_ms": event.payload.get("generation_time_ms"),
            "model_used": event.payload.get("model_used"),
            "tokens_used": event.payload.get("tokens_used"),
        }
        metadata = {k: v for k, v in metadata.items() if v is not None}
        await self._aggregator.track_session_event(
            event_type=safe_event_type(event.event_type),
            user_id=event.user_id,
            session_id=event.session_id,
            metadata=metadata,
            timestamp=event.timestamp,
        )

    async def _handle_safety_event(self, event: AnalyticsEvent) -> None:
        """Route safety events to per-metric counters by canonical event type.

        Each safety metric is counted from exactly ONE canonical event so a single
        incident (which emits BOTH assessment.completed AND crisis.detected) is not
        double-counted, and every safety.* event is not miscounted as an assessment:
          safety.assessments  <- safety.assessment.completed
          safety.crisis_events <- safety.crisis.detected of HIGH, CRITICAL or an unknown level
          safety.escalations   <- safety.escalation.triggered (the authoritative "an
                                   escalation was actually triggered" event, emitted by
                                   both auto-escalation and the /escalate endpoint)
        A safety.crisis.detected below HIGH is a notice: the orchestrator sends it when it got no answer from the safety
        service. It counts as an assessment, once with the safety.assessment.completed of its turn (WS-13.F8).
        """
        payload = event.payload
        try:
            detection_layer = int(payload.get("detection_layer", 1) or 1)
        except (TypeError, ValueError):
            detection_layer = 1

        if event.event_type == "safety.crisis.detected":
            level = payload.get("crisis_level") or payload.get("risk_level")
            if level and _is_notice(str(level)):
                await self._count_assessment(event, str(level), detection_layer, notice=True)
                return
            crisis_level = str(level or "NONE")
            await self._aggregator.track_crisis_event(crisis_level, detection_layer, timestamp=event.timestamp)
        elif event.event_type == "safety.escalation.triggered":
            crisis_level = payload.get("crisis_level")
            await self._aggregator.track_escalation(
                priority=str(payload.get("priority", "unknown")),
                crisis_level=None if crisis_level is None else str(crisis_level),
                timestamp=event.timestamp,
            )
        elif event.event_type == "safety.assessment.completed":
            risk_level = str(payload.get("risk_level") or payload.get("crisis_level") or "NONE")
            await self._count_assessment(event, risk_level, detection_layer, notice=False)
        else:
            # Other safety.* events (crisis.resolved, incident.*, plan.*,
            # risk.level_changed, ...) are not clinical counters here — ignore them so
            # they don't inflate the assessment count.
            logger.debug("safety_event_not_counted", event_type=safe_event_type(event.event_type))

    async def _count_assessment(self, event: AnalyticsEvent, level: str, detection_layer: int, *, notice: bool) -> None:
        """Count one assessment, but a notice and an assessment of the same user and turn only once, in either order.

        The one count has the higher level of the two. Two assessments of a turn both count, as the message and the reply
        are two checks; the notice stands for the first.
        """
        if AnalyticsEvent._NIL_UUID in (event.user_id, event.correlation_id):  # an id that could not be read names no turn
            await self._aggregator.track_safety_assessment(level, detection_layer, timestamp=event.timestamp)
            return
        turn = uuid5(event.correlation_id, str(event.user_id))
        async with self._counting:
            known = self._counted_turns.get(turn)
            notice_only = notice and (known is None or known.notice_only)
            own_check = known is not None and not notice and not known.notice_only
            if known is None or own_check or _severity(level) > _severity(known.level):
                # Counted before the lower level is taken out: an event that fails here changes nothing and is tried again.
                await self._aggregator.track_safety_assessment(level, detection_layer, timestamp=event.timestamp)
                if own_check:
                    return
                # The store reads a time in the future as now.
                counted_at = min(as_utc(event.timestamp), datetime.now(timezone.utc))
                labels = self._aggregator.store.stored_labels(
                    "safety.assessments", {"risk_level": level, "detection_layer": str(detection_layer)})
                counted = _CountedTurn(level, labels, counted_at, notice_only)
                if known is None or self._replace_count(known, counted):
                    known = counted
            else:
                logger.debug("safety_assessment_already_counted", event_type=safe_event_type(event.event_type))
            self._counted_turns[turn] = replace(known, notice_only=notice_only)
            if len(self._counted_turns) > MAX_REMEMBERED_TURNS:
                self._counted_turns.popitem(last=False)

    def _replace_count(self, lower: _CountedTurn, higher: _CountedTurn) -> bool:
        """Take the count of ``lower`` out of the store. Not when the store did not keep ``higher``: a turn is never lost."""
        store = self._aggregator.store
        if store.find_bucket("safety.assessments", higher.labels, higher.counted_at) is None:
            return False
        store.remove_count("safety.assessments", lower.labels, lower.counted_at)
        return True

    async def _handle_therapy_event(self, event: AnalyticsEvent) -> None:
        """Count a started session and a delivered intervention, each from its own event."""
        if event.event_type == "therapy.session.started":
            await self._aggregator.track_therapy_session_started(timestamp=event.timestamp)
            return
        if event.event_type != "therapy.intervention.delivered":
            logger.debug("therapy_event_not_counted", event_type=safe_event_type(event.event_type))
            return
        modality = event.payload.get("modality", "unknown")
        technique = event.payload.get("technique", "unknown")
        engagement = event.payload.get("user_engagement_score")
        engagement_decimal = Decimal(str(engagement)) if engagement is not None else None
        await self._aggregator.track_therapy_event(
            modality=str(modality),
            technique=str(technique),
            engagement_score=engagement_decimal,
            timestamp=event.timestamp,
        )

    async def _handle_diagnosis_event(self, event: AnalyticsEvent) -> None:
        """Handle diagnosis-related events."""
        primary = event.payload.get("primary_hypothesis", {})
        severity = primary.get("severity", "unknown") if isinstance(primary, dict) else "unknown"
        stepped_care = event.payload.get("stepped_care_level", 0)
        await self._aggregator.track_diagnosis_event(
            assessment_type=safe_event_type(event.event_type),
            severity=str(severity),
            stepped_care_level=int(stepped_care),
            timestamp=event.timestamp,
        )

    async def _handle_memory_event(self, event: AnalyticsEvent) -> None:
        """Handle memory-related events."""
        metadata = {
            "memory_type": event.payload.get("memory_type", "unknown"),
            "collection": event.payload.get("collection"),
            "importance": event.payload.get("importance"),
        }
        metadata = {k: v for k, v in metadata.items() if v is not None}
        await self._aggregator.track_session_event(
            event_type=safe_event_type(event.event_type),
            user_id=event.user_id,
            session_id=event.session_id,
            metadata=metadata,
            timestamp=event.timestamp,
        )

    async def _handle_personality_event(self, event: AnalyticsEvent) -> None:
        """Handle personality-related events."""
        metadata = {
            "trait_type": event.payload.get("trait_type"),
            "confidence": event.payload.get("confidence"),
            "detection_method": event.payload.get("detection_method"),
        }
        metadata = {k: v for k, v in metadata.items() if v is not None}
        await self._aggregator.track_session_event(
            event_type=safe_event_type(event.event_type),
            user_id=event.user_id,
            session_id=event.session_id,
            metadata=metadata,
            timestamp=event.timestamp,
        )

    async def _handle_system_event(self, event: AnalyticsEvent) -> None:
        """Handle system-level events (health, errors, metrics)."""
        logger.debug("system_event_tracked", event_type=safe_event_type(event.event_type))


class AnalyticsConsumer:
    """Main analytics event consumer."""

    def __init__(
        self,
        aggregator: AnalyticsAggregator,
        config: ConsumerConfig | None = None,
        event_filter: EventFilter | None = None,
    ) -> None:
        self._config = config or ConsumerConfig()
        self._aggregator = aggregator
        self._processor = AnalyticsEventProcessor(aggregator)
        self._filter = event_filter or EventFilter()
        self._metrics = ConsumerMetrics()
        self._running = False
        self._event_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._batch: list[AnalyticsEvent] = []
        self._last_batch_time = datetime.now(timezone.utc)
        self._consume_task: asyncio.Task[None] | None = None
        self._ingestion_ready: Callable[[], bool] = lambda: False
        logger.info("analytics_consumer_initialized", group_id=self._config.group_id)

    @property
    def metrics(self) -> ConsumerMetrics:
        """Get consumer metrics."""
        return self._metrics

    @property
    def processor(self) -> AnalyticsEventProcessor:
        """Get event processor for handler registration."""
        return self._processor

    def bind_ingestion(self, is_ready: Callable[[], bool]) -> None:
        """Set the probe that says whether the event plane delivers events to ``handle_event``."""
        self._ingestion_ready = is_ready

    async def start(self) -> None:
        """Start the consumer."""
        self._running = True
        logger.info("analytics_consumer_started", topics=self._config.topics)
        self._consume_task = asyncio.create_task(self.consume_loop())

    async def stop(self) -> None:
        """Stop the consumer: end its task, then process what it had already taken."""
        self._running = False
        if self._consume_task is not None:
            self._consume_task.cancel()
            # wait(), not await: the task's cancellation is expected, a cancel of stop() is not.
            await asyncio.wait({self._consume_task})
        if self._batch:
            await self._process_batch()
        logger.info("analytics_consumer_stopped", metrics=self._metrics.to_dict())

    async def enqueue_event(self, event_data: dict[str, Any]) -> None:
        """Enqueue an event for processing."""
        await self._event_queue.put(event_data)

    async def process_event(self, event_data: dict[str, Any]) -> bool:
        """Process a single event directly."""
        start_time = datetime.now(timezone.utc)
        try:
            event = AnalyticsEvent.from_raw(event_data)

            if not self._filter.should_process(event):
                self._metrics.record_skip()
                return True

            await self._processor.process(event)
            processing_time = int((datetime.now(timezone.utc) - start_time).total_seconds() * 1000)
            self._metrics.record_event(event.category, processing_time)

            logger.debug(
                "event_processed",
                event_type=safe_event_type(event.event_type),
                category=event.category.value,
                processing_time_ms=processing_time,
            )
            return True

        except Exception as e:
            self._metrics.record_failure()
            # No message and no event: both carry the caller's payload (PHI).
            raw_type = event_data.get("event_type") if isinstance(event_data, dict) else None
            logger.error("event_processing_failed", event_type=safe_event_type(raw_type),
                         event_id=_raw_event_id(event_data), error_type=type(e).__name__)
            return False

    async def handle_event(self, event: BaseEvent) -> None:
        """Count one event delivered by the event plane; a failure is raised to it.

        The plane retries and dead-letters. A retry runs the whole event again, so a failure
        after a first counter counts that one twice (accepted: a staff dashboard, D-18).

        Raises:
            NonRetryableEventError: the event cannot be normalised, so no retry can help.
        """
        start_time = datetime.now(timezone.utc)
        try:
            normalised = AnalyticsEvent.from_raw(event.to_dict())
        except (ValueError, TypeError, KeyError) as e:
            self._record_plane_failure(event, e)
            # Fixed text and no cause: the message is stored in the dead-letter row.
            raise NonRetryableEventError("event could not be normalised for analytics") from None

        if not self._filter.should_process(normalised):
            self._metrics.record_skip()
            return

        try:
            await self._processor.process(normalised)
        except Exception as e:
            self._record_plane_failure(event, e)
            raise
        processing_time = int((datetime.now(timezone.utc) - start_time).total_seconds() * 1000)
        self._metrics.record_event(normalised.category, processing_time)

    def _record_plane_failure(self, event: BaseEvent, error: Exception) -> None:
        """Count a failed plane event, and log nothing of its content (PHI)."""
        self._metrics.record_failure()
        metadata = getattr(event, "metadata", None)
        logger.error("event_processing_failed", event_type=safe_event_type(event.event_type),
                     event_id=_safe_event_id(getattr(metadata, "event_id", None)), error_type=type(error).__name__)

    async def consume_loop(self) -> None:
        """Main consumption loop for batch processing."""
        while self._running:
            try:
                event_data = await asyncio.wait_for(
                    self._event_queue.get(),
                    timeout=self._config.batch_timeout_ms / 1000,
                )
                try:
                    event = AnalyticsEvent.from_raw(event_data)
                    wanted = self._filter.should_process(event)
                except Exception as e:
                    self._metrics.record_failure()
                    logger.error("consume_loop_error", error_type=type(e).__name__)
                    continue

                if wanted:
                    self._batch.append(event)

                if len(self._batch) >= self._config.batch_size:
                    await self._process_batch()

            except asyncio.TimeoutError:
                if self._batch:
                    await self._process_batch()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("consume_loop_error", error_type=type(e).__name__)
                await asyncio.sleep(1)

    async def _process_batch(self) -> None:
        """Process accumulated batch of events."""
        if not self._batch:
            return

        size = len(self._batch)
        self._metrics.batches_processed += 1

        start_time = datetime.now(timezone.utc)
        processed = 0
        failed = 0

        for _ in range(size):
            # Taken one at a time, so that a stop part-way leaves the rest for stop() to process.
            event = self._batch.pop(0)
            try:
                await self._processor.process(event)
                processing_time = int((datetime.now(timezone.utc) - start_time).total_seconds() * 1000)
                self._metrics.record_event(event.category, processing_time // size)
                processed += 1
            except asyncio.CancelledError:
                self._metrics.record_failure()
                raise
            except Exception as e:
                self._metrics.record_failure()
                failed += 1
                logger.error("batch_event_failed", error_type=type(e).__name__)

        total_time = int((datetime.now(timezone.utc) - start_time).total_seconds() * 1000)
        logger.info(
            "batch_processed",
            batch_size=size,
            processed=processed,
            failed=failed,
            total_time_ms=total_time,
        )

    async def get_statistics(self) -> dict[str, Any]:
        """Get consumer statistics.

        ``running`` is the state of Kafka ingestion (the event plane), as /ready sees it. The queue and
        batch figures belong to the in-process queue.
        """
        return {
            "config": {
                "group_id": self._config.group_id,
                "topics": self._config.topics,
                "batch_size": self._config.batch_size,
            },
            "metrics": self._metrics.to_dict(),
            "running": self._ingestion_ready(),
            "queue_size": self._event_queue.qsize(),
            "current_batch_size": len(self._batch),
        }


def create_analytics_consumer(
    aggregator: AnalyticsAggregator,
    config: ConsumerConfig | None = None,
) -> AnalyticsConsumer:
    """Factory function to create analytics consumer."""
    return AnalyticsConsumer(aggregator=aggregator, config=config)
