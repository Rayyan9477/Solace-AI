"""Solace-AI Dead Letter Queue - DLQ handling with retry policies."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Awaitable, Callable, Collection, Protocol, Sequence
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field
import structlog

from ._env import is_strict_env
from .config import SolaceTopic
from .errors import EventPlaneConfigError, EventPlaneError, safe_error_message
from .payload_policy import redact_payload
from .schemas import BaseEvent, deserialize_event

logger = structlog.get_logger(__name__)


def _jsonb_object(obj: dict[Any, Any]) -> dict[str, Any] | None:
    """``obj`` as Postgres JSONB would hold it, or None when JSONB cannot (NaN, NUL, lone surrogate, cycle).

    The JSON round trip also gives string keys and JSON values, so the record always validates.
    """
    try:
        text = json.dumps(obj, default=str, allow_nan=False, ensure_ascii=False)
        text.encode("utf-8")
        if "\\u0000" in text:
            return None
        normalized = json.loads(text)
    except (TypeError, ValueError, RecursionError):
        return None
    return normalized if isinstance(normalized, dict) else None


def _payload_bytes(value: Any) -> bytes:
    """The bytes kept in ``raw_payload`` for a value that is not stored as ``original_event``."""
    if isinstance(value, bytes | bytearray | memoryview):
        return bytes(value)
    if isinstance(value, str):
        return value.encode("utf-8", errors="surrogatepass")
    try:
        return json.dumps(value, default=str).encode()
    except Exception:  # a circular or too-deep value must still leave a record
        return f"<unserializable {type(value).__name__}>".encode()


def _split_payload(value: Any) -> tuple[dict[str, Any] | None, bytes | None]:
    """``(original_event, raw_payload)``: a JSONB-safe object is kept as JSON, anything else as bytes."""
    if isinstance(value, dict):
        original_event = _jsonb_object(value)
        if original_event is not None:
            return original_event, None
    return None, _payload_bytes(value)


def payload_event_type(value: Any) -> str | None:
    """The ``event_type`` a message object declares: a printable string of 1 to 255 characters, else None."""
    raw = value.get("event_type") if isinstance(value, dict) else None
    return raw if isinstance(raw, str) and 0 < len(raw) <= 255 and raw.isprintable() else None


def _as_uuid(value: Any) -> UUID | None:
    if isinstance(value, UUID):
        return value
    if isinstance(value, str):
        try:
            return UUID(value)
        except ValueError:
            return None
    return None


class DeadLetterGoneError(EventPlaneError):
    """A dead letter was resolved or deleted since the caller claimed it, so its event is not sent again."""


class RetryStrategy(str, Enum):
    """Retry backoff strategies."""
    FIXED = "FIXED"
    LINEAR = "LINEAR"
    EXPONENTIAL = "EXPONENTIAL"
    DECORRELATED = "DECORRELATED"


class RetryPolicy(BaseModel):
    """Configuration for retry behavior."""

    max_retries: int = Field(default=3, ge=0, le=10)
    initial_delay_ms: int = Field(default=1000, ge=100)
    max_delay_ms: int = Field(default=30000, ge=1000)
    strategy: RetryStrategy = Field(default=RetryStrategy.EXPONENTIAL)
    multiplier: float = Field(default=2.0, ge=1.0, le=5.0)
    jitter_percent: float = Field(default=0.1, ge=0.0, le=0.5)

    model_config = ConfigDict(frozen=True)

    def get_delay_ms(self, attempt: int) -> int:
        """Calculate delay for given attempt number."""
        if attempt <= 0:
            return self.initial_delay_ms
        if self.strategy == RetryStrategy.FIXED:
            delay = self.initial_delay_ms
        elif self.strategy == RetryStrategy.LINEAR:
            delay = self.initial_delay_ms * attempt
        elif self.strategy == RetryStrategy.EXPONENTIAL:
            delay = self.initial_delay_ms * (self.multiplier ** (attempt - 1))
        else:
            import random
            delay = random.uniform(self.initial_delay_ms, min(
                self.max_delay_ms,
                self.initial_delay_ms * (self.multiplier ** attempt)
            ))
        delay = min(delay, self.max_delay_ms)
        # DECORRELATED already incorporates randomness — skip additional jitter
        if self.jitter_percent > 0 and self.strategy != RetryStrategy.DECORRELATED:
            import random
            jitter = delay * self.jitter_percent
            delay += random.uniform(-jitter, jitter)
        return int(max(delay, self.initial_delay_ms))


class DeadLetterRecord(BaseModel):
    """Record of a failed event in DLQ.

    The event fields are optional (slot 010 makes them nullable) so a malformed message is still kept: by its
    decoded ``original_event`` when it was a JSON object, otherwise by its ``raw_payload`` bytes, together with its
    Kafka coordinates (``kafka_partition``, ``kafka_offset``).
    """

    id: UUID = Field(default_factory=uuid4)
    original_topic: str
    dlq_topic: str
    original_event: dict[str, Any] | None = Field(default=None)
    raw_payload: bytes | None = Field(default=None)
    kafka_partition: int | None = Field(default=None)
    kafka_offset: int | None = Field(default=None)
    event_type: str | None = Field(default=None)
    event_id: UUID | None = Field(default=None)
    user_id: UUID | None = Field(default=None)
    consumer_group: str
    error_message: str
    error_type: str
    stack_trace: str | None = Field(default=None)
    retry_count: int = Field(default=0, ge=0)
    redrive_count: int = Field(default=0, ge=0)
    first_failure_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    last_failure_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    dlq_entry_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    next_retry_at: datetime | None = Field(default=None)
    is_retriable: bool = Field(default=True)
    resolved: bool = Field(default=False)
    resolved_at: datetime | None = Field(default=None)
    resolution_notes: str | None = Field(default=None)
    # Set only on the records ``claim_redrivable`` returns: until when the caller holds them. Not stored.
    lease_ends_at: datetime | None = Field(default=None, exclude=True)
    # For ``save`` alone: the store makes the record due so many seconds from now by its own clock, with which it also
    # finds the due ones, whatever ``next_retry_at`` says (WS-06.F3). Not stored.
    retry_in_seconds: float | None = Field(default=None, exclude=True)

    model_config = ConfigDict(frozen=False)

    @classmethod
    def from_consumer_failure(
        cls,
        *,
        consumer_group: str,
        topic: str,
        partition: int,
        offset: int,
        value: Any,
        error: BaseException,
        attempts: int,
        retriable: bool,
        event: BaseEvent | None = None,
    ) -> DeadLetterRecord:
        """Build the DLQ record for a message the consumer could not process (IF-05).

        ``value`` is what the consumer has: the decoded JSON object when decoding worked, otherwise the raw
        message value. An object is kept in ``original_event``; anything else (or an object Postgres JSONB
        cannot hold) is kept as bytes in ``raw_payload``. The event fields come from ``event`` when it validated,
        else best-effort from the object. ``retry_count`` is the number of handler attempts made. The error is
        stored through ``safe_error_message`` and never with a traceback (``stack_trace=None``).
        """
        original_event, raw_payload = _split_payload(value)
        source: dict[str, Any] = value if isinstance(value, dict) else {}
        if event is not None:
            event_type: str | None = event.event_type
            event_id: UUID | None = event.metadata.event_id
            user_id: UUID | None = event.user_id
        else:
            event_type = payload_event_type(source)
            metadata = source.get("metadata")
            event_id = _as_uuid(metadata.get("event_id") if isinstance(metadata, dict) else None)
            user_id = _as_uuid(source.get("user_id"))
        return cls(
            original_topic=topic,
            dlq_topic=get_dlq_topic(topic),
            original_event=original_event,
            raw_payload=raw_payload,
            kafka_partition=partition,
            kafka_offset=offset,
            event_type=event_type,
            event_id=event_id,
            user_id=user_id,
            consumer_group=consumer_group,
            error_message=safe_error_message(error),
            error_type=type(error).__name__,
            stack_trace=None,
            retry_count=max(attempts, 0),
            is_retriable=retriable,
        )

    @classmethod
    def from_failed_event(
        cls,
        event: BaseEvent,
        original_topic: str,
        consumer_group: str,
        error: Exception,
        retry_count: int = 0,
    ) -> DeadLetterRecord:
        """Create DLQ record from failed event, without text in the event or the error (MVP-054)."""
        dlq_topic = f"{original_topic}.dlq"
        return cls(
            original_topic=original_topic,
            dlq_topic=dlq_topic,
            original_event=redact_payload(event.event_type, event.to_dict())[0],
            event_type=event.event_type,
            event_id=event.metadata.event_id,
            user_id=event.user_id,
            consumer_group=consumer_group,
            error_message=safe_error_message(error),
            error_type=type(error).__name__,
            stack_trace=None,
            retry_count=retry_count,
        )

    def increment_retry(self, error: Exception, policy: RetryPolicy) -> bool:
        """Increment retry count. Returns True if more retries allowed."""
        self.retry_count += 1
        self.last_failure_at = datetime.now(timezone.utc)
        self.error_message = safe_error_message(error)
        if self.retry_count >= policy.max_retries:
            self.is_retriable = False
            self.next_retry_at = None
            return False
        delay_ms = policy.get_delay_ms(self.retry_count)
        from datetime import timedelta
        self.next_retry_at = datetime.now(timezone.utc) + timedelta(milliseconds=delay_ms)
        return True


class DLQStore(Protocol):
    """Protocol for DLQ persistence backends."""

    async def save(self, record: DeadLetterRecord) -> None: ...
    async def get(self, record_id: UUID) -> DeadLetterRecord | None: ...
    async def get_retriable(self, topic: str | None = None, limit: int = 100) -> list[DeadLetterRecord]: ...
    async def get_by_topic(self, dlq_topic: str, limit: int = 100) -> list[DeadLetterRecord]: ...
    async def mark_resolved(self, record_id: UUID, notes: str | None = None) -> None: ...
    async def delete(self, record_id: UUID) -> None: ...
    async def count_by_topic(self) -> dict[str, int]: ...
    async def count_unresolved(self) -> int: ...

    async def claim_redrivable(
        self, groups: Sequence[str], limit: int, lease_seconds: float
    ) -> list[DeadLetterRecord]:
        """Lease up to ``limit`` due, unresolved, retriable records of ``groups``, oldest due first.

        A leased record is not due again until ``lease_seconds`` have passed, so two reapers never
        hold the same one; a reaper that dies loses it to the next claim after that. The returned
        records carry the ``next_retry_at`` from before the claim, for ``release_redrivable``, and the end
        of the lease in ``lease_ends_at``, which identifies the claim.
        """
        ...

    async def record_redrive_failure(
        self,
        record_id: UUID,
        error_message: str,
        delay_seconds: float | None,
        park: bool,
        *,
        resolution_notes: str | None = None,
        lease_ends_at: datetime | None = None,
    ) -> None:
        """Count a failed redrive in ``redrive_count`` and make the record due ``delay_seconds`` from now.

        The store adds the delay to its own clock: the clock of the caller can be wrong (WS-06.F3). None is due at once.
        ``park`` ends its redrives instead (``is_retriable=False``): it stays unresolved, and so
        alertable, and ``resolution_notes`` says why. A record that is resolved or already parked
        is left alone: the caller's lease ran out and another reaper settled it. With ``lease_ends_at``
        (of the claimed record), a record that was claimed again since keeps the ``next_retry_at`` it has
        now, so the lease of its new owner stays; the failure is still counted.
        """
        ...

    async def release_redrivable(self, records: Sequence[DeadLetterRecord]) -> None:
        """End the lease of claimed records that were not redriven, where it is still the caller's.

        Each gets the ``next_retry_at`` it had before the claim (the one it carries) and so its
        place in the claim order: due from now, it would go behind the backlog it was ahead of. A record
        that was claimed again since is left alone: it would be handled twice at the same time.
        """
        ...

    async def count_unresolved_by_group(self, groups: Sequence[str]) -> dict[str, int]:
        """Unresolved records (parked ones included) per group; 0 for a group without any."""
        ...

    async def delete_for_user(
        self,
        user_id: UUID,
        groups: Sequence[str],
        *,
        keep_event_types: Collection[str],
        keep_unresolved_event_types: Collection[str],
    ) -> int:
        """Delete the records of ``groups`` about a user, for the user's erasure (MVP-054); returns how many.

        ``keep_event_types`` stay, and ``keep_unresolved_event_types`` until they are resolved: a crisis
        page that nobody got yet is still redriven. A record without an event type goes.
        """
        ...

    async def count_unresolved_for_user(
        self, user_id: UUID, groups: Sequence[str], event_types: Collection[str]
    ) -> int:
        """How many records of ``groups`` and ``event_types`` about a user are unresolved."""
        ...

    async def purge_resolved(self, groups: Sequence[str], older_than: timedelta) -> int:
        """Delete the records of ``groups`` that were resolved longer ago; returns how many."""
        ...


class DeadLetterStore:
    """In-memory store for dead letter records (for testing and development)."""

    def __init__(self) -> None:
        self._records: dict[UUID, DeadLetterRecord] = {}
        self._by_topic: dict[str, list[UUID]] = {}
        self._lock = asyncio.Lock()

    async def save(self, record: DeadLetterRecord) -> None:
        """Save DLQ record."""
        async with self._lock:
            if record.retry_in_seconds is not None:
                record.next_retry_at = datetime.now(timezone.utc) + timedelta(seconds=record.retry_in_seconds)
                record.retry_in_seconds = None  # this store keeps the object, and a second save must not start it again
            self._records[record.id] = record
            if record.dlq_topic not in self._by_topic:
                self._by_topic[record.dlq_topic] = []
            if record.id not in self._by_topic[record.dlq_topic]:
                self._by_topic[record.dlq_topic].append(record.id)
            logger.info("DLQ record saved", record_id=str(record.id),
                        event_type=record.event_type, topic=record.dlq_topic)

    async def get(self, record_id: UUID) -> DeadLetterRecord | None:
        """Get DLQ record by ID."""
        async with self._lock:
            return self._records.get(record_id)

    async def get_retriable(self, topic: str | None = None, limit: int = 100) -> list[DeadLetterRecord]:
        """Get retriable records ready for retry."""
        async with self._lock:
            now = datetime.now(timezone.utc)
            records = list(self._records.values())
            if topic:
                records = [r for r in records if r.original_topic == topic]
            retriable = [
                r for r in records
                if r.is_retriable and not r.resolved
                and (r.next_retry_at is None or r.next_retry_at <= now)
            ]
            retriable.sort(key=lambda r: r.next_retry_at or r.dlq_entry_at)
            return retriable[:limit]

    async def get_by_topic(self, dlq_topic: str, limit: int = 100) -> list[DeadLetterRecord]:
        """Get records for a specific DLQ topic."""
        async with self._lock:
            record_ids = self._by_topic.get(dlq_topic, [])[:limit]
            return [self._records[rid] for rid in record_ids if rid in self._records]

    async def mark_resolved(self, record_id: UUID, notes: str | None = None) -> None:
        """Mark record as resolved."""
        async with self._lock:
            if record_id in self._records:
                self._records[record_id].resolved = True
                self._records[record_id].resolved_at = datetime.now(timezone.utc)
                self._records[record_id].resolution_notes = notes
                logger.info("DLQ record resolved", record_id=str(record_id))

    async def delete(self, record_id: UUID) -> None:
        """Delete DLQ record."""
        async with self._lock:
            if record_id in self._records:
                record = self._records.pop(record_id)
                if record.dlq_topic in self._by_topic:
                    self._by_topic[record.dlq_topic] = [
                        rid for rid in self._by_topic[record.dlq_topic] if rid != record_id
                    ]

    async def count_by_topic(self) -> dict[str, int]:
        """Count records by DLQ topic."""
        async with self._lock:
            return {topic: len(ids) for topic, ids in self._by_topic.items()}

    async def count_unresolved(self) -> int:
        """Count unresolved records."""
        async with self._lock:
            return sum(1 for r in self._records.values() if not r.resolved)

    async def claim_redrivable(
        self, groups: Sequence[str], limit: int, lease_seconds: float
    ) -> list[DeadLetterRecord]:
        """Lease due records for a redrive (see ``DLQStore``). Returns copies, as Postgres does."""
        async with self._lock:
            now = datetime.now(timezone.utc)
            due = [
                r for r in self._records.values()
                if r.consumer_group in groups and r.is_retriable and not r.resolved
                and (r.next_retry_at is None or r.next_retry_at <= now)
            ]
            due.sort(key=lambda r: (r.next_retry_at is not None, r.next_retry_at or r.dlq_entry_at,
                                    r.dlq_entry_at))
            lease_ends_at = now + timedelta(seconds=lease_seconds)
            claimed = [r.model_copy(update={"lease_ends_at": lease_ends_at}) for r in due[:limit]]
            for record in due[:limit]:
                record.next_retry_at = lease_ends_at
            return claimed

    def _open(self, record_id: UUID) -> DeadLetterRecord | None:
        """The record, unless it is resolved or parked."""
        record = self._records.get(record_id)
        return record if record and record.is_retriable and not record.resolved else None

    async def record_redrive_failure(
        self,
        record_id: UUID,
        error_message: str,
        delay_seconds: float | None,
        park: bool,
        *,
        resolution_notes: str | None = None,
        lease_ends_at: datetime | None = None,
    ) -> None:
        """Schedule the next redrive after a failed one, or park the record (see ``DLQStore``)."""
        async with self._lock:
            record = self._open(record_id)
            if record is None:
                return
            record.redrive_count += 1
            record.error_message = error_message
            record.last_failure_at = datetime.now(timezone.utc)
            if lease_ends_at in (None, record.next_retry_at):
                record.next_retry_at = None if park or delay_seconds is None else (
                    datetime.now(timezone.utc) + timedelta(seconds=delay_seconds))
            record.is_retriable = not park
            record.resolution_notes = resolution_notes or record.resolution_notes

    async def release_redrivable(self, records: Sequence[DeadLetterRecord]) -> None:
        """End the lease of records that were not redriven (see ``DLQStore``)."""
        async with self._lock:
            for claimed in records:
                record = self._open(claimed.id)
                if record and claimed.lease_ends_at and record.next_retry_at == claimed.lease_ends_at:
                    record.next_retry_at = claimed.next_retry_at

    async def count_unresolved_by_group(self, groups: Sequence[str]) -> dict[str, int]:
        """Count unresolved records per consumer group."""
        async with self._lock:
            open_groups = [r.consumer_group for r in self._records.values() if not r.resolved]
            return {group: open_groups.count(group) for group in groups}

    async def delete_for_user(
        self,
        user_id: UUID,
        groups: Sequence[str],
        *,
        keep_event_types: Collection[str],
        keep_unresolved_event_types: Collection[str],
    ) -> int:
        """Delete the records of ``groups`` about a user (see ``DLQStore``)."""
        return await self._delete_where(
            lambda r: r.user_id == user_id and r.consumer_group in groups
            and r.event_type not in keep_event_types
            and (r.resolved or r.event_type not in keep_unresolved_event_types)
        )

    async def count_unresolved_for_user(
        self, user_id: UUID, groups: Sequence[str], event_types: Collection[str]
    ) -> int:
        """How many records of ``groups`` and ``event_types`` about a user are unresolved."""
        async with self._lock:
            return sum(r.user_id == user_id and r.consumer_group in groups and r.event_type in event_types
                       and not r.resolved for r in self._records.values())

    async def purge_resolved(self, groups: Sequence[str], older_than: timedelta) -> int:
        """Delete the records of ``groups`` that were resolved longer ago (see ``DLQStore``)."""
        before = datetime.now(timezone.utc) - older_than
        return await self._delete_where(
            lambda r: r.consumer_group in groups and r.resolved
            and r.resolved_at is not None and r.resolved_at < before
        )

    async def _delete_where(self, condition: Callable[[DeadLetterRecord], bool]) -> int:
        """Delete the records that meet ``condition``; returns how many."""
        async with self._lock:
            gone = {record.id for record in self._records.values() if condition(record)}
            for record_id in gone:
                del self._records[record_id]
            for topic, ids in self._by_topic.items():
                self._by_topic[topic] = [record_id for record_id in ids if record_id not in gone]
            return len(gone)

    def clear(self) -> None:
        """Clear all records (for testing)."""
        self._records.clear()
        self._by_topic.clear()


RetryHandler = Callable[[BaseEvent], Awaitable[bool]]


class DeadLetterHandler:
    """Handler for dead letter queue operations."""

    def __init__(
        self,
        store: DLQStore | None = None,
        retry_policy: RetryPolicy | None = None,
        consumer_group: str = "unknown",
    ) -> None:
        self._store: DLQStore = store or DeadLetterStore()
        self._retry_policy = retry_policy or RetryPolicy()
        self._consumer_group = consumer_group
        self._retry_handlers: dict[str, RetryHandler] = {}

    @property
    def store(self) -> DLQStore:
        """Get the DLQ store."""
        return self._store

    def register_retry_handler(self, event_type: str, handler: RetryHandler) -> None:
        """Register handler for retrying specific event type."""
        self._retry_handlers[event_type] = handler
        logger.info("Retry handler registered", event_type=event_type)

    async def handle_failure(
        self,
        event: BaseEvent,
        original_topic: str,
        error: Exception,
        retry_count: int = 0,
    ) -> DeadLetterRecord:
        """Handle a failed event by creating/updating DLQ record."""
        record = DeadLetterRecord.from_failed_event(
            event, original_topic, self._consumer_group, error, retry_count
        )
        can_retry = record.increment_retry(error, self._retry_policy)
        if not can_retry:
            logger.warning("Event exhausted retries, moving to DLQ permanently",
                           event_id=str(event.metadata.event_id),
                           event_type=event.event_type, retries=retry_count)
        await self._store.save(record)
        return record

    async def retry_record(self, record: DeadLetterRecord) -> bool:
        """Attempt to retry a DLQ record."""
        if not record.is_retriable or record.resolved:
            return False
        handler = self._retry_handlers.get(record.event_type)
        if not handler:
            logger.warning("No retry handler for event type", event_type=record.event_type)
            return False
        try:
            event = deserialize_event(record.original_event)
            success = await handler(event)
            if success:
                await self._store.mark_resolved(record.id, "Retry successful")
                logger.info("DLQ record retry successful", record_id=str(record.id))
                return True
            can_retry = record.increment_retry(
                Exception("Retry handler returned False"), self._retry_policy
            )
            await self._store.save(record)
            return can_retry
        except Exception as e:
            can_retry = record.increment_retry(e, self._retry_policy)
            await self._store.save(record)
            logger.error("DLQ retry failed", record_id=str(record.id), error=safe_error_message(e))
            return can_retry

    async def process_retriable(self, topic: str | None = None, limit: int = 10) -> int:
        """Process retriable records. Returns count of successful retries."""
        records = await self._store.get_retriable(topic, limit)
        success_count = 0
        for record in records:
            if await self.retry_record(record):
                success_count += 1
        return success_count

    async def get_dlq_stats(self) -> dict[str, Any]:
        """Get DLQ statistics."""
        counts = await self._store.count_by_topic()
        unresolved = await self._store.count_unresolved()
        return {
            "total_unresolved": unresolved,
            "by_topic": counts,
            "retry_policy": {
                "max_retries": self._retry_policy.max_retries,
                "strategy": self._retry_policy.strategy.value,
            },
        }


def get_dlq_topic(topic: str | SolaceTopic) -> str:
    """Get DLQ topic name for a given topic."""
    if isinstance(topic, SolaceTopic):
        return topic.dlq_topic
    return f"{topic}.dlq"


def create_dead_letter_handler(
    consumer_group: str,
    retry_policy: RetryPolicy | None = None,
    store: DLQStore | None = None,
    postgres_pool: Any = None,
) -> DeadLetterHandler:
    """Factory function to create dead letter handler.

    Args:
        consumer_group: Name of the consumer group for tracking.
        retry_policy: Retry configuration.
        store: Explicit DLQ store override.
        postgres_pool: asyncpg connection pool. When provided and no explicit
            store is given, uses PostgresDLQStore for durable persistence.

    Raises:
        EventPlaneConfigError: in staging and production (MVP-052), when the store would be in memory.
    """
    if is_strict_env() and (isinstance(store, DeadLetterStore) or (store is None and postgres_pool is None)):
        raise EventPlaneConfigError(
            "postgres_pool is required for the dead letters in staging and production: "
            "failed events kept in memory are lost on restart"
        )
    if store is None:
        if postgres_pool is not None:
            from .postgres_stores import PostgresDLQStore
            store = PostgresDLQStore(postgres_pool)
            logger.info("dlq_using_postgres_store", consumer_group=consumer_group)
        else:
            store = DeadLetterStore()
            logger.warning(
                "dlq_using_in_memory_store",
                consumer_group=consumer_group,
                hint="Pass postgres_pool for durable persistence",
            )
    return DeadLetterHandler(
        store=store,
        retry_policy=retry_policy,
        consumer_group=consumer_group,
    )
