"""Solace-AI Event Consumer - Consumer group management with offset tracking."""

from __future__ import annotations
import asyncio
import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import TYPE_CHECKING, Any, Awaitable, Callable, TypeVar
from uuid import UUID
from pydantic import BaseModel, ConfigDict, Field, ValidationError
import structlog

from .config import ConsumerSettings, KafkaSettings, SolaceTopic
from .dead_letter import DeadLetterRecord, DeadLetterStore, DLQStore, payload_event_type
from .errors import MalformedEventError, NonRetryableEventError, safe_error_message
from .schemas import BaseEvent, deserialize_event

if TYPE_CHECKING:
    from .publisher import IdempotencyStore

logger = structlog.get_logger(__name__)
T = TypeVar("T", bound=BaseEvent)
EventHandler = Callable[[BaseEvent], Awaitable[None]]
DeadLetterCallback = Callable[[BaseEvent | None, str], Awaitable[None]]

# IF-05 ledger calls (``was_processed`` / ``mark_processed``): one try plus this many quick retries.
_LEDGER_RETRIES = 3
_LEDGER_RETRY_SECONDS = 0.05


class ProcessingStatus(str, Enum):
    """Outcome of ``EventConsumer._process_message`` (IF-05).

    - ``SUCCESS``: every handler ran without error. Committable.
    - ``SKIP``: no handler, an unknown event type or a duplicate. Committable.
    - ``FAILED``: the message is durably dead-lettered. Committable.
    - ``RETRY``: the dead-letter write failed. NOT committable: the message must be redelivered.
    """

    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    RETRY = "RETRY"
    SKIP = "SKIP"


@dataclass
class ProcessingResult:
    """Result of processing an event."""

    status: ProcessingStatus
    event_id: UUID
    error: str | None = None
    retry_after_ms: int | None = None


@dataclass
class ConsumerMetrics:
    """Metrics for consumer monitoring."""

    messages_received: int = 0
    messages_processed: int = 0
    messages_failed: int = 0
    messages_retried: int = 0
    messages_skipped_duplicate: int = 0
    last_message_at: datetime | None = None
    processing_time_ms_total: int = 0
    current_lag: int = 0

    def record_success(self, processing_time_ms: int) -> None:
        """Record successful processing."""
        self.messages_received += 1
        self.messages_processed += 1
        self.processing_time_ms_total += processing_time_ms
        self.last_message_at = datetime.now(timezone.utc)

    def record_failure(self) -> None:
        """Record failed processing."""
        self.messages_received += 1
        self.messages_failed += 1
        self.last_message_at = datetime.now(timezone.utc)

    def record_retry(self) -> None:
        """Record retry attempt."""
        self.messages_retried += 1

    def record_duplicate(self) -> None:
        """Record a duplicate (already-processed) event that was skipped."""
        self.messages_received += 1
        self.messages_skipped_duplicate += 1
        self.last_message_at = datetime.now(timezone.utc)

    @property
    def avg_processing_time_ms(self) -> float:
        """Average processing time in milliseconds."""
        return (
            0.0
            if self.messages_processed == 0
            else self.processing_time_ms_total / self.messages_processed
        )

    @property
    def success_rate(self) -> float:
        """Success rate as percentage."""
        return (
            100.0
            if self.messages_received == 0
            else (self.messages_processed / self.messages_received) * 100
        )


class OffsetTracker:
    """Tracks committed offsets per partition."""

    def __init__(self) -> None:
        self._offsets: dict[tuple[str, int], int] = {}
        self._pending: dict[tuple[str, int], set[int]] = {}
        self._processed: dict[tuple[str, int], set[int]] = {}
        self._min_offset: dict[tuple[str, int], int] = {}
        self._max_offset: dict[tuple[str, int], int] = {}
        self._lock = asyncio.Lock()

    async def track_received(self, topic: str, partition: int, offset: int) -> None:
        """Track received message offset."""
        async with self._lock:
            key = (topic, partition)
            if key not in self._pending:
                self._pending[key] = set()
                self._processed[key] = set()
                self._min_offset[key] = offset
            self._pending[key].add(offset)
            self._max_offset[key] = max(self._max_offset.get(key, -1), offset)
            self._min_offset[key] = min(self._min_offset[key], offset)

    async def mark_processed(
        self, topic: str, partition: int, offset: int
    ) -> int | None:
        """Mark offset as processed, return committable offset if available.

        Walks contiguous processed offsets from the lowest tracked to find the
        highest safe commit point.
        """
        async with self._lock:
            key = (topic, partition)
            if key not in self._pending:
                return None
            self._pending[key].discard(offset)
            self._processed[key].add(offset)
            if not self._pending[key]:
                committable = self._max_offset.get(key, offset) + 1
                self._offsets[key] = committable
                return committable
            # Walk contiguous processed offsets from the start
            processed = self._processed[key]
            cursor = self._min_offset[key]
            while cursor in processed:
                cursor += 1
            prev_committed = self._offsets.get(key, self._min_offset[key])
            if cursor > prev_committed:
                self._offsets[key] = cursor
                return cursor
            return None

    async def get_committed(self, topic: str, partition: int) -> int | None:
        """Get last committed offset for partition."""
        async with self._lock:
            return self._offsets.get((topic, partition))

    def get_all_committed(self) -> dict[tuple[str, int], int]:
        """Get all committed offsets."""
        return self._offsets.copy()


class KafkaConsumerAdapter(ABC):
    """Abstract Kafka consumer adapter."""

    @abstractmethod
    async def start(self) -> None: ...

    @abstractmethod
    async def stop(self) -> None: ...

    @abstractmethod
    async def subscribe(self, topics: list[str]) -> None: ...

    @abstractmethod
    async def poll(
        self, timeout_ms: int = 1000
    ) -> list[tuple[str, int, int, dict[str, Any]]]: ...

    @abstractmethod
    async def commit(self, offsets: dict[tuple[str, int], int]) -> None: ...


class AIOKafkaConsumerAdapter(KafkaConsumerAdapter):
    """aiokafka consumer implementation."""

    def __init__(
        self, kafka_settings: KafkaSettings, consumer_settings: ConsumerSettings
    ) -> None:
        self._kafka_settings = kafka_settings
        self._consumer_settings = consumer_settings
        self._consumer: Any = None

    async def start(self) -> None:
        """Start the consumer.

        No ``value_deserializer``: values arrive as raw bytes and ``EventConsumer`` decodes them. A deserializer runs
        inside ``getmany``, so a poison message would raise out of every poll and never reach the DLQ (MVP-134).
        """
        from aiokafka import AIOKafkaConsumer

        params = {
            **self._kafka_settings.get_connection_params(),
            **self._consumer_settings.to_consumer_params(),
        }
        self._consumer = AIOKafkaConsumer(**params)
        await self._consumer.start()
        logger.info("Kafka consumer started", group_id=self._consumer_settings.group_id)

    async def stop(self) -> None:
        """Stop the consumer."""
        if self._consumer:
            await self._consumer.stop()
            logger.info("Kafka consumer stopped")

    async def subscribe(self, topics: list[str]) -> None:
        """Subscribe to topics."""
        if self._consumer:
            self._consumer.subscribe(topics)
            logger.info("Subscribed to topics", topics=topics)

    async def poll(
        self, timeout_ms: int = 1000
    ) -> list[tuple[str, int, int, Any]]:
        """Poll for messages. Each value is the record's raw bytes (``None`` for a tombstone)."""
        if not self._consumer:
            return []
        messages: list[tuple[str, int, int, Any]] = []
        data = await self._consumer.getmany(timeout_ms=timeout_ms)
        for tp, records in data.items():
            for record in records:
                messages.append((tp.topic, tp.partition, record.offset, record.value))
        return messages

    async def commit(self, offsets: dict[tuple[str, int], int]) -> None:
        """Commit offsets."""
        if not self._consumer or not offsets:
            return
        from aiokafka import TopicPartition

        tp_offsets = {TopicPartition(t, p): o for (t, p), o in offsets.items()}
        await self._consumer.commit(tp_offsets)
        logger.debug("Offsets committed", count=len(offsets))


class MockKafkaConsumerAdapter(KafkaConsumerAdapter):
    """Mock consumer for testing without Kafka."""

    def __init__(self) -> None:
        self._messages: list[tuple[str, int, int, dict[str, Any]]] = []
        self._subscribed_topics: list[str] = []
        self._committed_offsets: dict[tuple[str, int], int] = {}
        self._started = False
        self._poll_index = 0

    async def start(self) -> None:
        self._started = True
        logger.info("Mock Kafka consumer started")

    async def stop(self) -> None:
        self._started = False
        logger.info("Mock Kafka consumer stopped")

    async def subscribe(self, topics: list[str]) -> None:
        self._subscribed_topics = topics
        logger.info("Mock subscribed to topics", topics=topics)

    async def poll(
        self, timeout_ms: int = 1000
    ) -> list[tuple[str, int, int, dict[str, Any]]]:
        if not self._started or self._poll_index >= len(self._messages):
            await asyncio.sleep(timeout_ms / 1000)
            return []
        batch_end = min(self._poll_index + 10, len(self._messages))
        messages = self._messages[self._poll_index : batch_end]
        self._poll_index = batch_end
        return messages

    async def commit(self, offsets: dict[tuple[str, int], int]) -> None:
        self._committed_offsets.update(offsets)
        logger.debug("Mock offsets committed", count=len(offsets))

    def add_message(
        self, topic: str, partition: int, offset: int, value: dict[str, Any]
    ) -> None:
        """Add message to mock queue."""
        self._messages.append((topic, partition, offset, value))

    def get_committed_offsets(self) -> dict[tuple[str, int], int]:
        """Get committed offsets."""
        return self._committed_offsets.copy()

    def clear(self) -> None:
        """Clear all messages and reset state."""
        self._messages.clear()
        self._committed_offsets.clear()
        self._poll_index = 0


class EventConsumer:
    """Event consumer with handler registration and offset management.

    Delivery semantics (IF-05):

    - A handler exception (or ``RetryableEventError``) is retried in place: up to ``max_attempts`` attempts, each
      bounded by ``handler_timeout_seconds``, with backoff ``min(retry_base_seconds * 2 ** (n - 1),
      retry_max_seconds)`` after failed attempt *n* (1, 2, 4, 8 s at the defaults). When every attempt failed the
      message is written to ``dlq_store`` (``is_retriable=True``) and is committable.
    - ``NonRetryableEventError``, undecodable or non-object values, a missing ``event_type`` and a schema-invalid
      event go to the DLQ at once (``is_retriable=False``).
    - One message can hold its partition for the backoff sum plus ``max_attempts * handler_timeout_seconds``
      (about 165 s at the defaults).
    - An attempt that outlasts ``handler_timeout_seconds`` is cancelled and the next attempt re-runs every handler
      from the start. A handler's worst case must stay under the bound, and a handler with side effects (a page,
      an email) must not repeat the ones already done for the same ``event_id``.
    - If the DLQ write fails the result is ``RETRY``: not committable, the message must be redelivered.
    - The idempotency ledger is checked before the handlers and written only after they all succeeded, so a
      failed event is never recorded as processed. A ledger outage never stops the handlers from running.
    """

    def __init__(
        self,
        consumer: KafkaConsumerAdapter,
        commit_interval_ms: int = 5000,
        max_poll_records: int = 100,
        idempotency_store: "IdempotencyStore | None" = None,
        consumer_group: str = "",
        *,
        dlq_store: DLQStore | None = None,
        max_attempts: int = 5,
        retry_base_seconds: float = 1.0,
        retry_max_seconds: float = 16.0,
        handler_timeout_seconds: float = 30.0,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if retry_base_seconds < 0 or retry_max_seconds < 0:
            raise ValueError("retry_base_seconds and retry_max_seconds must not be negative")
        if handler_timeout_seconds <= 0:
            raise ValueError("handler_timeout_seconds must be positive")
        self._consumer = consumer
        self._commit_interval_ms = commit_interval_ms
        self._max_poll_records = max_poll_records
        # P2-8 / MVP-138: processed-event ledger. The outbox is at-least-once, so a redelivered event that was
        # already handled is skipped. It is checked before the handlers and written only after they succeeded
        # (never claimed first: a claimed-then-failed crisis event would be skipped on every redelivery).
        # None => no dedup (legacy behaviour).
        self._idempotency_store = idempotency_store
        self._consumer_group = consumer_group
        # MVP-007: where a message lands when its handlers keep failing or it is malformed. The in-memory store
        # is the dev/test default; the service event plane passes a PostgresDLQStore (durable).
        if dlq_store is None:
            logger.warning("consumer_dlq_in_memory", consumer_group=consumer_group,
                           hint="pass dlq_store=PostgresDLQStore(pool) for durable dead letters")
        self._dlq_store: DLQStore = dlq_store if dlq_store is not None else DeadLetterStore()
        self._max_attempts = max_attempts
        self._retry_base_seconds = retry_base_seconds
        self._retry_max_seconds = retry_max_seconds
        self._handler_timeout_seconds = handler_timeout_seconds
        # Test seam: every wait (retry backoff, ledger retry) goes through this coroutine function.
        self._sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep
        self._handlers: dict[str, list[EventHandler]] = {}
        self._default_handlers: list[EventHandler] = []
        self._offset_tracker = OffsetTracker()
        self._metrics = ConsumerMetrics()
        self._running = False
        self._loop_task: asyncio.Task[None] | None = None
        self._last_commit = datetime.now(timezone.utc)
        self._dead_letter_handler: DeadLetterCallback | None = None

    @property
    def metrics(self) -> ConsumerMetrics:
        """Get consumer metrics."""
        return self._metrics

    def register_handler(self, event_type: str, handler: EventHandler) -> None:
        """Register handler for specific event type."""
        if event_type not in self._handlers:
            self._handlers[event_type] = []
        self._handlers[event_type].append(handler)
        logger.info("Handler registered", event_type=event_type)

    def register_default_handler(self, handler: EventHandler) -> None:
        """Register default handler for unmatched events."""
        self._default_handlers.append(handler)
        logger.info("Default handler registered")

    def set_dead_letter_handler(self, handler: DeadLetterCallback) -> None:
        """Set a callback run after a message is durably dead-lettered.

        It receives the validated event (``None`` when the message never validated) and the safe error message
        (``solace_events.errors.safe_error_message``). It runs once per dead-lettered message, after the DLQ
        write succeeded; an exception from it is logged and does not change the outcome.
        """
        self._dead_letter_handler = handler
        logger.info("Dead letter handler set")

    async def start(self, topics: list[str] | list[SolaceTopic]) -> None:
        """Start consuming from topics."""
        await self._consumer.start()
        topic_names = [t.value if isinstance(t, SolaceTopic) else t for t in topics]
        await self._consumer.subscribe(topic_names)
        self._running = True
        logger.info("Event consumer started", topics=topic_names)

    async def stop(self) -> None:
        """Stop the consumer and cancel the running loop task if any."""
        self._running = False
        if self._loop_task and not self._loop_task.done():
            self._loop_task.cancel()
            try:
                await self._loop_task
            except asyncio.CancelledError:
                pass
            self._loop_task = None
        await self._commit_offsets()
        await self._consumer.stop()
        logger.info("Event consumer stopped")

    async def consume_loop(self) -> None:
        """Main consumption loop."""
        self._loop_task = asyncio.current_task()
        while self._running:
            try:
                messages = await self._consumer.poll(timeout_ms=1000)
                for topic, partition, offset, value in messages:
                    await self._offset_tracker.track_received(topic, partition, offset)
                    result = await self._process_message(
                        topic, partition, offset, value
                    )
                    # Advance offset for all terminal statuses (SUCCESS, FAILED,
                    # SKIP). Only RETRY keeps the offset pending for reprocessing.
                    # Without this, a single failed message blocks the entire
                    # partition indefinitely (S-C1).
                    if result.status != ProcessingStatus.RETRY:
                        committable = await self._offset_tracker.mark_processed(
                            topic, partition, offset
                        )
                        if committable:
                            await self._maybe_commit({(topic, partition): committable})
                await self._maybe_commit_periodic()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Consumer loop error", error=str(e))
                await asyncio.sleep(1)

    async def _process_message(
        self, topic: str, partition: int, offset: int, value: dict[str, Any] | bytes
    ) -> ProcessingResult:
        """Process one message: decode, validate, check the ledger, run the handlers with retry, dead-letter.

        Returns ``SUCCESS``, ``SKIP`` or ``FAILED`` (all committable) or ``RETRY`` (the DLQ write failed; not
        committable). See the class docstring for the IF-05 rules.
        """
        start_time = datetime.now(timezone.utc)
        coords = {"topic": topic, "partition": partition, "offset": offset}

        # 1. Decode. Raw bytes are UTF-8 JSON; whatever it is, it must be a JSON object.
        try:
            payload = self._decode(value)
        except MalformedEventError as exc:
            return await self._dead_letter(coords, value=value, event=None, error=exc, attempts=0, retriable=False)

        # 2. Validate. A registry type that fails its schema is dead-lettered with the decoded object.
        event_type = payload.get("event_type")
        if not isinstance(event_type, str) or not event_type:
            return await self._dead_letter(
                coords, value=payload, event=None, attempts=0, retriable=False,
                error=MalformedEventError("message has no string event_type"),
            )
        try:
            event = deserialize_event(payload)
        except ValidationError as exc:
            return await self._dead_letter(coords, value=payload, event=None, error=exc, attempts=0, retriable=False)
        if event is None:
            logger.warning("unknown_event_type_skipped", event_type=event_type[:255], **coords)
            return ProcessingResult(
                status=ProcessingStatus.SKIP,
                event_id=self._get_fallback_event_id(payload, topic, partition, offset),
            )
        event_id = event.metadata.event_id
        log_ctx = {"event_type": event.event_type, "event_id": str(event_id),
                   "consumer_group": self._consumer_group, **coords}

        # 3. Select handlers. Nothing to run: skip, and write no ledger row.
        handlers = self._handlers.get(event.event_type, []) or self._default_handlers
        if not handlers:
            logger.debug("event_without_handler_skipped", **log_ctx)
            return ProcessingResult(status=ProcessingStatus.SKIP, event_id=event_id)

        # 4. Ledger check. A ledger outage counts as "not processed": the handlers still run.
        if await self._ledger_was_processed(event_id, log_ctx):
            self._metrics.record_duplicate()
            logger.info("duplicate_event_skipped", **log_ctx)
            return ProcessingResult(status=ProcessingStatus.SKIP, event_id=event_id)

        # 5. Attempt loop: retried in place, each attempt bounded by the handler timeout.
        last_error: Exception | None = None
        for attempt in range(1, self._max_attempts + 1):
            try:
                await asyncio.wait_for(self._run_handlers(handlers, event), timeout=self._handler_timeout_seconds)
            except NonRetryableEventError as exc:
                logger.error("event_handler_rejected", attempt=attempt, error_type=type(exc).__name__, **log_ctx)
                return await self._dead_letter(
                    coords, value=payload, event=event, error=exc, attempts=attempt, retriable=False
                )
            except Exception as exc:  # IF-05: any other handler error is retried in place
                last_error = exc
                logger.warning(
                    "event_handler_attempt_failed", attempt=attempt, max_attempts=self._max_attempts,
                    error_type=type(exc).__name__, **log_ctx,
                )
                if attempt < self._max_attempts:
                    self._metrics.record_retry()
                    await self._sleep(self._backoff_seconds(attempt))
                continue
            # 6. Ledger write, only after success.
            await self._ledger_mark_processed(event_id, log_ctx)
            processing_time = int((datetime.now(timezone.utc) - start_time).total_seconds() * 1000)
            self._metrics.record_success(processing_time)
            logger.debug("event_processed", attempts=attempt, time_ms=processing_time, **log_ctx)
            return ProcessingResult(status=ProcessingStatus.SUCCESS, event_id=event_id)

        # 7. Every attempt failed: durable dead letter (re-drivable).
        return await self._dead_letter(
            coords, value=payload, event=event, attempts=self._max_attempts, retriable=True,
            error=last_error if last_error is not None else RuntimeError("no handler attempt was made"),
        )

    @staticmethod
    def _decode(value: Any) -> dict[str, Any]:
        """The message value as a JSON object; ``MalformedEventError`` when it is not one."""
        if isinstance(value, bytes | bytearray | memoryview):
            try:
                value = json.loads(bytes(value).decode("utf-8"))
            except (UnicodeDecodeError, ValueError, RecursionError) as exc:
                raise MalformedEventError(f"message value is not UTF-8 JSON ({type(exc).__name__})") from None
        if not isinstance(value, dict):
            raise MalformedEventError(f"message value is not a JSON object (got {type(value).__name__})")
        return value

    @staticmethod
    async def _run_handlers(handlers: list[EventHandler], event: BaseEvent) -> None:
        for handler in handlers:
            await handler(event)

    def _backoff_seconds(self, failed_attempt: int) -> float:
        """Wait after failed attempt *n*: ``min(base * 2 ** (n - 1), max)``."""
        return min(self._retry_base_seconds * 2 ** (failed_attempt - 1), self._retry_max_seconds)

    async def _ledger_was_processed(self, event_id: UUID, log_ctx: dict[str, Any]) -> bool:
        """``was_processed`` with quick retries; an unreachable ledger answers False (run the handlers)."""
        if self._idempotency_store is None:
            return False
        for retry in range(_LEDGER_RETRIES + 1):
            try:
                return bool(await self._idempotency_store.was_processed(event_id, self._consumer_group))
            except Exception as exc:  # a ledger outage must never drop the event
                error_type = type(exc).__name__
            if retry < _LEDGER_RETRIES:
                await self._sleep(_LEDGER_RETRY_SECONDS * (retry + 1))
        logger.warning("idempotency_check_unavailable_processing_anyway", error_type=error_type, **log_ctx)
        return False

    async def _ledger_mark_processed(self, event_id: UUID, log_ctx: dict[str, Any]) -> None:
        """``mark_processed`` after success, with quick retries. A failure is logged; the result stays SUCCESS."""
        if self._idempotency_store is None:
            return
        for retry in range(_LEDGER_RETRIES + 1):
            try:
                await self._idempotency_store.mark_processed(event_id, self._consumer_group)
                return
            except Exception as exc:  # the handlers succeeded; a redelivery is the only cost
                error_type = type(exc).__name__
            if retry < _LEDGER_RETRIES:
                await self._sleep(_LEDGER_RETRY_SECONDS * (retry + 1))
        logger.error("idempotency_mark_failed_event_may_be_redelivered", error_type=error_type, **log_ctx)

    async def _dead_letter(
        self,
        coords: dict[str, Any],
        *,
        value: Any,
        event: BaseEvent | None,
        error: BaseException,
        attempts: int,
        retriable: bool,
    ) -> ProcessingResult:
        """Write the DLQ record. ``FAILED`` once it is stored; ``RETRY`` (not committable) when the write fails."""
        topic, partition, offset = coords["topic"], coords["partition"], coords["offset"]
        message = safe_error_message(error)
        event_id = (
            event.metadata.event_id if event is not None
            else self._get_fallback_event_id(value, topic, partition, offset)
        )
        log_ctx = {
            # A schema-invalid message never became an event; its declared type still names it (W063-CRI-2).
            "event_type": event.event_type if event is not None else payload_event_type(value),
            "event_id": str(event_id), "consumer_group": self._consumer_group,
            "error_type": type(error).__name__, "attempts": attempts, "retriable": retriable, **coords,
        }
        try:
            record = DeadLetterRecord.from_consumer_failure(
                consumer_group=self._consumer_group, topic=topic, partition=partition, offset=offset,
                value=value, error=error, attempts=attempts, retriable=retriable, event=event,
            )
            await self._dlq_store.save(record)
        except Exception as save_exc:  # not stored means not committable
            logger.critical("dead_letter_write_failed_not_committing",
                            dlq_error_type=type(save_exc).__name__, **log_ctx)
            return ProcessingResult(status=ProcessingStatus.RETRY, event_id=event_id, error=message)
        self._metrics.record_failure()
        logger.error("event_dead_lettered", dlq_record_id=str(record.id), **log_ctx)
        if self._dead_letter_handler is not None:
            try:
                await self._dead_letter_handler(event, message)
            except Exception as hook_exc:  # the record is already durable
                logger.error("dlq_handler_failed", hook_error_type=type(hook_exc).__name__, **log_ctx)
        return ProcessingResult(status=ProcessingStatus.FAILED, event_id=event_id, error=message)

    def _get_fallback_event_id(
        self, value: Any, topic: str, partition: int, offset: int
    ) -> UUID:
        """The message's own ``metadata.event_id`` when it has a valid one, else a UUID from its location.

        Accepts any value type (bytes, lists, None): the location ``topic:partition:offset`` gives a
        deterministic, unique fallback instead of ``UUID(int=0)``.
        """
        metadata = value.get("metadata") if isinstance(value, dict) else None
        event_id = metadata.get("event_id") if isinstance(metadata, dict) else None
        if isinstance(event_id, UUID):
            return event_id
        if isinstance(event_id, str):
            try:
                return UUID(event_id)
            except ValueError:
                pass
        location_str = f"{topic}:{partition}:{offset}"
        hash_bytes = hashlib.sha256(location_str.encode()).digest()[:16]
        return UUID(bytes=hash_bytes)

    async def _maybe_commit(self, offsets: dict[tuple[str, int], int]) -> None:
        """Commit offsets if any."""
        if offsets:
            await self._consumer.commit(offsets)

    async def _maybe_commit_periodic(self) -> None:
        """Commit periodically based on interval."""
        now = datetime.now(timezone.utc)
        elapsed = (now - self._last_commit).total_seconds() * 1000
        if elapsed >= self._commit_interval_ms:
            all_offsets = self._offset_tracker.get_all_committed()
            if all_offsets:
                await self._consumer.commit(all_offsets)
                self._last_commit = now

    async def _commit_offsets(self) -> None:
        """Commit all pending offsets."""
        all_offsets = self._offset_tracker.get_all_committed()
        if all_offsets:
            await self._consumer.commit(all_offsets)


def create_consumer(
    group_id: str,
    kafka_settings: KafkaSettings | None = None,
    consumer_settings: ConsumerSettings | None = None,
    use_mock: bool = False,
    idempotency_store: "IdempotencyStore | None" = None,
    dlq_store: DLQStore | None = None,
    max_attempts: int = 5,
    retry_base_seconds: float | None = None,
    handler_timeout_seconds: float = 30.0,
) -> EventConsumer:
    """Factory function to create event consumer.

    Pass ``idempotency_store`` (e.g. ``PostgresIdempotencyStore`` in prod, or
    ``InMemoryIdempotencyStore`` for tests/dev) so a redelivered event that was
    already handled is skipped (P2-8); it is written only after the handlers
    succeeded (MVP-138). ``group_id`` is threaded through as the consumer group so
    the ledger and the DLQ rows are keyed per group.

    ``dlq_store`` receives the messages whose handlers kept failing or that are
    malformed (``PostgresDLQStore`` for durability; in-memory when omitted).
    ``retry_base_seconds`` of ``None`` means 0.0 with ``use_mock=True`` (tests do
    not wait) and 1.0 otherwise (IF-05). ``handler_timeout_seconds`` bounds each
    attempt; a caller whose handler can run longer must raise it (see ``EventConsumer``).
    """
    settings = consumer_settings or ConsumerSettings(group_id=group_id)
    if use_mock:
        adapter: KafkaConsumerAdapter = MockKafkaConsumerAdapter()
    else:
        adapter = AIOKafkaConsumerAdapter(kafka_settings or KafkaSettings(), settings)
    if retry_base_seconds is None:
        retry_base_seconds = 0.0 if use_mock else 1.0
    return EventConsumer(
        adapter,
        idempotency_store=idempotency_store,
        consumer_group=settings.group_id,
        dlq_store=dlq_store,
        max_attempts=max_attempts,
        retry_base_seconds=retry_base_seconds,
        handler_timeout_seconds=handler_timeout_seconds,
    )
