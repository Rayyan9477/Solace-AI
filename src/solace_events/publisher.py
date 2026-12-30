"""Solace-AI Event Publisher - Transactional publishing with outbox pattern."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Collection
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import TYPE_CHECKING, Any, Protocol
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field
import structlog

from ._env import is_strict_env
from .config import KafkaSettings, ProducerSettings, SolaceTopic
from .consumer import (
    _METADATA_MAX_AGE_MS,
    _PRODUCER_TASKS,
    KafkaClientDeadError,
    _broker_silent_seconds,
    _cancel_requested,
    _client_background,
    _close_client,
    _dead_client_error,
    _KafkaClientTasks,
    _require_known_broker,
)
from .errors import EventPlaneConfigError, EventPublishError
from .metrics import EVENT_PAYLOAD_REDACTIONS, EVENT_PUBLISH_FAILURES
from .payload_policy import redact_payload
from .schemas import BaseEvent, get_topic_for_event
from .topics import cancel_retention_retries

if TYPE_CHECKING:
    import asyncpg

    from .dead_letter import DLQStore

logger = structlog.get_logger(__name__)


# Default window after which a record left in PUBLISHING (a poller that crashed
# mid-send) is considered stale and re-claimable by another poller. Long enough to
# comfortably exceed a normal send+ack, short enough to bound delivery latency.
# A flush stays inside it: it stops at its first failed send, and sends for at most half of it.
DEFAULT_CLAIM_STALE_SECONDS = 120.0

# P1-6: retry budget + per-record exponential backoff.
# The old default of 3 attempts meant a brief (seconds-long) broker/network blip
# could exhaust the budget and terminally FAIL a CRISIS event. With the backoff below,
# 10 attempts that fail at once span about 3 minutes (2+4+8+16+5x30 = 180 s); an event
# whose broker outage lasts longer goes to the DLQ, and is sent again only when the DLQ
# reaper (``DLQReaper``) re-drives it. This budget alone does not survive a longer outage.
DEFAULT_MAX_RETRIES = 10
# Backoff base/cap for a failed outbox send. next_retry_at = the store's now + base * 2**(n-1),
# capped at DEFAULT_RETRY_MAX_SECONDS, so a flapping producer does not re-attempt
# the same record on every tight poll and burn the retry budget in one loop. The cap
# is also the longest an event waits for its next attempt once the broker is back.
DEFAULT_RETRY_BASE_SECONDS = 2.0
DEFAULT_RETRY_MAX_SECONDS = 30.0
# MVP-136: bound on handing a flush's unsent claims back, so a hung database cannot hold up
# the poller or its stop. Rows it does not reach are reclaimed as stale.
CLAIM_RELEASE_TIMEOUT_SECONDS = 10.0
# MVP-268: a failing poll loop logs at most one ERROR per this many seconds.
POLL_ERROR_LOG_INTERVAL_SECONDS = 60.0
# MVP-268: longest wait of the poller while the broker refuses every send. It is short because
# it also delays the first event after the outage, and a new event of a topic that still works;
# the single-row probes of ``EventPublisher.flush_outbox`` keep the load low, not this wait.
SEND_FAILURE_BACKOFF_MAX_SECONDS = 0.5
# WS-06.7: once a failed send to a failing topic took this long (a request timeout, not a refusal),
# the flush makes no second one, because the healthy topics wait for the whole flush.
SLOW_SEND_SECONDS = 1.0
# WS-06.8: longest one send may take. The client gives a batch up after as long, but a send can also wait
# for metadata or for a full batch before it. An event given up on here can still reach the broker later:
# a duplicate, which consumers drop by ``event_id``.
SEND_TIMEOUT_SECONDS = 10.0
# WS-06.F2: once a send has been in flight this long, or the lanes of the failing topics have taken this long together,
# never-sent events go past them. Short, because sends that fail a little faster, or a slow database, hold up the others as
# well: this and the longest wait of the poller still make about one new event per second.
HELD_UP_AFTER_SECONDS = 0.25
# Sends that go past a hanging one, at most, and how many of them the topics that fail can take. One failing event per
# second that takes ``SEND_TIMEOUT_SECONDS`` needs ten; the rest is for bursts and for the topics that work.
OVERTAKING_SENDS = 20
OVERTAKING_SENDS_FAILING = 16
# Retries that go past a hanging send, at most. They are not counted, see ``EventPublisher.overtake``.
OVERTAKING_RETRIES = 16
# They often end together. So many of them use the store at once, so that the service keeps its database connections.
OVERTAKING_STORE_CALLS = 4
# The pause after a claim for them that failed.
OVERTAKING_ERROR_PAUSE_SECONDS = 1.0
# MVP-053: connecting to the broker. ``start()`` waits this long for the first attempt and then lets it go
# on in the background; one attempt is given up after its own limit; the wait between attempts doubles
# from ``EventPublisher._connect_backoff_base`` up to the cap, forever.
CONNECT_INLINE_SECONDS = 5.0
CONNECT_ATTEMPT_TIMEOUT_SECONDS = 60.0
CONNECT_BACKOFF_MAX_SECONDS = 60.0
# aiokafka flushes when it stops, which a silent broker never lets it finish.
PRODUCER_STOP_TIMEOUT_SECONDS = 1.0
# WS-06.8: how long a failed send makes its topic count as failing. A row that is still unsent is tried
# again well within it (retries every 30 s at most, a dead letter after about 90 s). Without a limit, a
# topic whose row another replica sent would count as failing until this process sends to it again.
SEND_FAILURE_CURRENT_SECONDS = 180.0


def compute_backoff_seconds(retry_count: int, base: float, cap: float) -> float:
    """Exponential backoff delay (seconds) for the ``retry_count``-th attempt.

    ``base * 2**(retry_count - 1)`` capped at ``cap``. A non-positive ``base``
    disables the delay (0s), which callers use to exercise the immediate
    release->retry state machine deterministically in tests.
    """
    if base <= 0 or retry_count <= 0:
        return 0.0
    # The exponent is bounded: a row whose dead letter cannot be written keeps counting.
    delay = base * (2 ** min(retry_count - 1, 62))
    return float(min(delay, cap))


class OutboxStatus(str, Enum):
    """Status of outbox record."""

    PENDING = "PENDING"
    PUBLISHING = "PUBLISHING"  # atomically claimed by a poller, send in flight
    PUBLISHED = "PUBLISHED"
    FAILED = "FAILED"


class OutboxRecord(BaseModel):
    """Record in the transactional outbox."""

    id: UUID = Field(default_factory=uuid4)
    # MVP-133: the service whose poller owns (claims and publishes) this record;
    # event_outbox.source_service. None until a store stamps it with its own name on save.
    source_service: str | None = Field(default=None)
    event_id: UUID
    event_type: str
    event_payload: dict[str, Any]
    aggregate_id: UUID
    topic: str
    partition_key: str
    # When the row was stored: the store sets it at the insert (WS-04.F5). The time of the event is in the payload.
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    published_at: datetime | None = Field(default=None)
    status: OutboxStatus = Field(default=OutboxStatus.PENDING)
    retry_count: int = Field(default=0, ge=0)
    last_error: str | None = Field(default=None)
    # Set when a poller atomically claims the row (status -> PUBLISHING); used to
    # detect and reclaim stale claims left by a crashed poller.
    claimed_at: datetime | None = Field(default=None)
    # MVP-264: identifies the claim (one flush). A transition that carries another token
    # is refused, so a poller whose claim went stale cannot move the new owner's row.
    claim_token: UUID | None = Field(default=None)
    # P1-6: earliest time a PENDING record may be re-claimed. Set to now+backoff
    # after a failed send so the record is not re-attempted on the very next poll.
    # None means immediately claimable.
    next_retry_at: datetime | None = Field(default=None)

    model_config = ConfigDict(frozen=False)

    @classmethod
    def from_event(cls, event: BaseEvent, topic: str | None = None) -> OutboxRecord:
        """Create outbox record from event."""
        resolved_topic = topic or get_topic_for_event(event)
        return cls(
            event_id=event.metadata.event_id,
            event_type=event.event_type,
            event_payload=event.to_dict(),
            aggregate_id=event.user_id,
            topic=resolved_topic,
            partition_key=str(event.user_id),
        )


def claim_order(record: OutboxRecord) -> datetime:
    """Sort key of a claim: when the row became due, by its backoff or its creation (MVP-136).

    A flush stops at its first failed send, so a row may wait only for the rows that were due
    before it. By age alone, old failing rows would hold up every newer row; by retry count, a
    row that failed once would wait for every row that arrives later. The rows of a topic that is
    failing do not count here: ``flush_outbox`` claims them apart.
    """
    return record.next_retry_at or record.created_at


class OutboxStore(Protocol):
    """Protocol for outbox persistence."""

    async def save(
        self, record: OutboxRecord, *, conn: asyncpg.Connection | None = None, dead_letter_id: UUID | None = None
    ) -> None:
        """Save outbox record, on ``conn`` when given so it joins the caller's transaction.

        A store that cannot write on ``conn`` must raise rather than save outside the
        caller's transaction (MVP-132).

        ``dead_letter_id`` names the dead letter of this service whose event is put back. If it is resolved or gone,
        because another reaper settled it or an erasure deleted it (MVP-054), nothing is saved and
        ``DeadLetterGoneError`` is raised.
        """
        ...

    async def get_pending(
        self,
        limit: int = 100,
        stale_after_seconds: float = DEFAULT_CLAIM_STALE_SECONDS,
        *,
        claim_token: UUID | None = None,
        exclude_topics: Collection[str] = (),
        only_topics: Collection[str] | None = None,
        never_sent: bool | None = None,
    ) -> list[OutboxRecord]:
        """Atomically CLAIM up to ``limit`` pending records for publishing.

        Claiming flips PENDING -> PUBLISHING (recording ``claimed_at``) in the same
        atomic step that selects the rows, so two pollers never claim the SAME row
        in the same instant. A PENDING record whose ``next_retry_at`` is in the
        future (backoff after a failed send) is skipped until the window elapses.
        Records left in PUBLISHING longer than ``stale_after_seconds`` (a poller
        that crashed mid-send) are reclaimed.

        Claims, and returns, the rows in the order they became due (``claim_order``): a
        flush stops at its first failed send, so a failed row goes behind the rows that are
        waiting, but not behind those that arrive after its backoff ended (MVP-136).
        ``exclude_topics`` leaves the rows of those topics out, and ``only_topics`` (when not
        None) claims from those topics alone, so that a topic that fails cannot hold up another.
        ``never_sent`` limits the claim to rows without a failed send (True) or to retries (False).

        The claimed rows are stamped with ``claim_token`` (a fresh one when omitted).
        Pass it to the transitions below: each acts only on a row that is PUBLISHING
        under that token, and without a token on any PUBLISHING row (MVP-264).

        NOTE: this is AT-LEAST-ONCE, not exactly-once. The stale-claim reclaim can
        re-publish a record whose owner sent it but died before ``mark_published``,
        so downstream consumers must dedupe on ``event.metadata.event_id`` (see
        ``IdempotencyStore``). ``mark_published`` is claim-conditional so a poller
        whose claim was stolen does not finalize a row it no longer owns.
        """
        ...

    async def mark_published(
        self, record_id: UUID, *, claim_token: UUID | None = None
    ) -> bool:
        """Finalize a record THIS poller still owns (PUBLISHING -> PUBLISHED).

        Conditional on the row still being PUBLISHING: returns True if it was
        marked, False if the claim had been stolen/reset (row no longer owned),
        so the caller does not count a publish another poller will finalize.
        """
        ...

    async def mark_failed(
        self, record_id: UUID, error: str, *, claim_token: UUID | None = None
    ) -> bool:
        """Mark a claimed record as failed. False if the claim is no longer owned."""
        ...

    async def increment_retry(
        self, record_id: UUID, *, claim_token: UUID | None = None
    ) -> int | None:
        """Increment a claimed record's retry count and return the new count.

        None if the claim is no longer owned: the retry budget is then another poller's.
        """
        ...

    async def reset_to_pending(
        self,
        record_id: UUID,
        next_retry_at: datetime | None = None,
        *,
        delay_seconds: float | None = None,
        claim_token: UUID | None = None,
    ) -> bool:
        """Release a claimed record back to PENDING. False if the claim is no longer owned.

        ``delay_seconds`` (when given) delays the next claim to enforce backoff. The store adds it to its own clock,
        with which it also compares the time at the claim: the clock of the caller can be wrong (WS-06.F3).
        ``next_retry_at`` is only for giving a claim back with the time that the store had. With neither, the
        record is immediately claimable again; with both, this raises ``ValueError``.
        """
        ...

    async def pending_stats(self) -> tuple[int, float]:
        """How many of this service's records are unsent, and the age of the oldest in seconds (MVP-353).

        A claimed record counts: nobody has received it yet. The age is 0.0 without a record.
        """
        ...

    async def delete_for_user(
        self,
        user_id: UUID,
        *,
        keep_event_types: Collection[str],
        keep_unsent_event_types: Collection[str],
    ) -> int:
        """Delete this service's records about a user, for the user's erasure (MVP-054); returns how many.

        ``keep_event_types`` stay whatever their status, and ``keep_unsent_event_types`` until they are
        PUBLISHED: a crisis page must still go out. A FAILED one goes once its dead letter is resolved,
        because the event was then put back as a new record.
        """
        ...

    async def count_unsent_for_user(self, user_id: UUID, event_types: Collection[str]) -> int:
        """How many of this service's records of ``event_types`` about a user are not PUBLISHED."""
        ...

    async def purge_published(self, older_than: timedelta) -> int:
        """Delete this service's records that were published longer ago; returns how many."""
        ...

    async def purge_failed(self, older_than: timedelta) -> int:
        """Delete this service's FAILED records whose dead letter was resolved longer ago; returns how many.

        Call it before the purge of the dead letters.
        """
        ...

    async def count_failed_without_dead_letter(self) -> int:
        """How many FAILED records of this service have no dead letter: nothing sends or purges them."""
        ...


class IdempotencyStore(Protocol):
    """Consumer-side dedup SEAM for at-least-once delivery (P2-8).

    The outbox is at-least-once: the stale-claim reclaim can re-publish a crisis
    event whose owning poller died between send and ``mark_published``. Consumers
    MUST guard side effects (e.g. firing a crisis escalation) behind a
    processed-event check keyed on ``event.metadata.event_id`` so a duplicate
    delivery cannot double-fire. ``mark_processed`` is the atomic check-and-set:
    it returns True exactly once per (event_id, consumer_group) — the first
    caller processes, every later duplicate gets False and skips.
    """

    async def mark_processed(self, event_id: UUID, consumer_group: str) -> bool:
        """Atomically record (event_id, consumer_group). True if first-seen."""
        ...

    async def was_processed(self, event_id: UUID, consumer_group: str) -> bool:
        """Whether this (event_id, consumer_group) was already processed."""
        ...

    async def purge(self, groups: Collection[str], older_than: timedelta) -> int:
        """Forget what ``groups`` processed longer ago; returns how many. A later duplicate runs again."""
        ...


class InMemoryIdempotencyStore:
    """In-memory idempotency store for tests/dev (mirrors the Postgres seam)."""

    def __init__(self) -> None:
        self._seen: dict[tuple[str, str], datetime] = {}  # with the time it was processed
        self._lock = asyncio.Lock()

    async def mark_processed(self, event_id: UUID, consumer_group: str) -> bool:
        async with self._lock:
            key = (str(event_id), consumer_group)
            if key in self._seen:
                return False
            self._seen[key] = datetime.now(timezone.utc)
            return True

    async def was_processed(self, event_id: UUID, consumer_group: str) -> bool:
        async with self._lock:
            return (str(event_id), consumer_group) in self._seen

    async def purge(self, groups: Collection[str], older_than: timedelta) -> int:
        async with self._lock:
            before = datetime.now(timezone.utc) - older_than
            old = [key for key, at in self._seen.items() if key[1] in groups and at < before]
            for key in old:
                del self._seen[key]
            return len(old)

    def clear(self) -> None:
        """Clear all records (for testing)."""
        self._seen.clear()


class InMemoryOutboxStore:
    """In-memory outbox store for testing and development.

    Mirrors ``PostgresOutboxStore``'s per-service ownership (MVP-133): ``save`` stamps a
    record that has no ``source_service`` with this store's, and ``get_pending`` claims
    only records whose ``source_service`` matches. Transitions are guarded by the claim
    token in the same way (MVP-264).

    ``dead_letters`` is read for the ``dead_letter_id`` of ``save`` alone; without it every such save is refused.
    """

    def __init__(self, source_service: str = "local", *, dead_letters: DLQStore | None = None) -> None:
        self._source_service = source_service
        self._dead_letters = dead_letters
        self._records: dict[UUID, OutboxRecord] = {}
        self._lock = asyncio.Lock()

    @property
    def source_service(self) -> str:
        """The service whose records this store stamps and claims."""
        return self._source_service

    async def pending_stats(self) -> tuple[int, float]:
        """How many of this service's records are unsent, and the age of the oldest (see ``OutboxStore``)."""
        async with self._lock:
            created = [r.created_at for r in self._records.values() if r.source_service == self._source_service
                       and r.status in (OutboxStatus.PENDING, OutboxStatus.PUBLISHING)]
        if not created:
            return 0, 0.0
        return len(created), max((datetime.now(timezone.utc) - min(created)).total_seconds(), 0.0)

    async def save(
        self, record: OutboxRecord, *, conn: asyncpg.Connection | None = None, dead_letter_id: UUID | None = None
    ) -> None:
        """Save outbox record, stamping an unset ``source_service`` with this store's.

        ``created_at`` is set to the time of this store's clock, as the Postgres store takes it from the database
        (WS-04.F5); a record saved again keeps the first one.

        Refuses ``conn``: a record kept in memory would survive the caller's rollback. ``dead_letter_id``: see
        ``OutboxStore``.
        """
        if conn is not None:
            raise EventPublishError("transactional publish requires the Postgres outbox")
        if dead_letter_id is not None:
            from .dead_letter import DeadLetterGoneError

            letter = None if self._dead_letters is None else await self._dead_letters.get(dead_letter_id)
            if letter is None or letter.resolved or letter.consumer_group != f"outbox:{self._source_service}":
                raise DeadLetterGoneError("the dead letter is resolved or deleted")
        async with self._lock:
            if record.source_service is None:
                record.source_service = self._source_service
            stored = self._records.get(record.id)
            record.created_at = datetime.now(timezone.utc) if stored is None else stored.created_at
            self._records[record.id] = record
            logger.debug("Outbox record saved", record_id=str(record.id))

    async def get_pending(
        self,
        limit: int = 100,
        stale_after_seconds: float = DEFAULT_CLAIM_STALE_SECONDS,
        *,
        claim_token: UUID | None = None,
        exclude_topics: Collection[str] = (),
        only_topics: Collection[str] | None = None,
        never_sent: bool | None = None,
    ) -> list[OutboxRecord]:
        """Atomically claim pending (and reclaim stale) records for publishing.

        Mirrors the Postgres store's claim semantics so unit tests exercise the
        real contract: a claimed record flips to PUBLISHING and is not returned to
        a second concurrent caller; a PUBLISHING record whose ``claimed_at`` is
        older than ``stale_after_seconds`` is reclaimed. Only this store's service's
        records are claimed (MVP-133). Returns copies, as the Postgres store does, so an
        earlier claimant keeps its own token when the record is reclaimed.
        """
        token = claim_token or uuid4()
        async with self._lock:
            now = datetime.now(timezone.utc)
            stale_cutoff = now - timedelta(seconds=stale_after_seconds)

            def _claimable(r: OutboxRecord) -> bool:
                if r.source_service != self._source_service or r.topic in exclude_topics:
                    return False
                if only_topics is not None and r.topic not in only_topics:
                    return False
                if never_sent is not None and (r.retry_count == 0) != never_sent:
                    return False
                if r.status == OutboxStatus.PENDING:
                    # Respect the backoff window: a record scheduled for a future
                    # retry is not yet claimable (P1-6).
                    return r.next_retry_at is None or r.next_retry_at <= now
                return (
                    r.status == OutboxStatus.PUBLISHING
                    and r.claimed_at is not None
                    and r.claimed_at < stale_cutoff
                )

            claimable = [r for r in self._records.values() if _claimable(r)]
            claimable.sort(key=claim_order)
            claimed = claimable[:limit]
            for r in claimed:
                r.status = OutboxStatus.PUBLISHING
                r.claimed_at = now
                r.claim_token = token
            return [r.model_copy() for r in claimed]

    def _owned(self, record_id: UUID, claim_token: UUID | None) -> OutboxRecord | None:
        """The record, if it is PUBLISHING under ``claim_token`` (any claim when None)."""
        record = self._records.get(record_id)
        if record is None or record.status != OutboxStatus.PUBLISHING:
            return None
        if claim_token is not None and record.claim_token != claim_token:
            return None
        return record

    async def mark_published(
        self, record_id: UUID, *, claim_token: UUID | None = None
    ) -> bool:
        """Finalize a record only while THIS poller still owns it (PUBLISHING).

        Conditional so a poller whose claim was stolen by the stale-reclaim sweep
        does not clobber a row another poller now owns (P2-8). Returns whether the
        record was actually marked PUBLISHED.
        """
        async with self._lock:
            record = self._owned(record_id, claim_token)
            if record is None:
                return False
            record.status = OutboxStatus.PUBLISHED
            record.published_at = datetime.now(timezone.utc)
            record.claimed_at = None
            record.claim_token = None
            return True

    async def mark_failed(
        self, record_id: UUID, error: str, *, claim_token: UUID | None = None
    ) -> bool:
        """Mark record as failed. False if the claim is no longer owned."""
        async with self._lock:
            record = self._owned(record_id, claim_token)
            if record is None:
                return False
            record.status = OutboxStatus.FAILED
            record.last_error = error
            record.claimed_at = None
            record.claim_token = None
            return True

    async def increment_retry(
        self, record_id: UUID, *, claim_token: UUID | None = None
    ) -> int | None:
        """Increment a claimed record's retry count. None if the claim is no longer owned."""
        async with self._lock:
            record = self._owned(record_id, claim_token)
            if record is None:
                return None
            record.retry_count += 1
            return record.retry_count

    async def reset_to_pending(
        self,
        record_id: UUID,
        next_retry_at: datetime | None = None,
        *,
        delay_seconds: float | None = None,
        claim_token: UUID | None = None,
    ) -> bool:
        """Release a claimed record back to PENDING, optionally after a backoff."""
        if next_retry_at is not None and delay_seconds is not None:
            raise ValueError("next_retry_at or delay_seconds, not both")
        if delay_seconds is not None:
            next_retry_at = datetime.now(timezone.utc) + timedelta(seconds=delay_seconds)
        async with self._lock:
            record = self._owned(record_id, claim_token)
            if record is None:
                return False
            record.status = OutboxStatus.PENDING
            record.claimed_at = None
            record.claim_token = None
            record.next_retry_at = next_retry_at
            return True

    async def delete_for_user(
        self,
        user_id: UUID,
        *,
        keep_event_types: Collection[str],
        keep_unsent_event_types: Collection[str],
    ) -> int:
        """Delete this service's records about a user (see ``OutboxStore``).

        This does not look at the dead letters, so a FAILED record of ``keep_unsent_event_types`` stays.
        """
        return await self._delete_where(
            lambda r: r.aggregate_id == user_id
            and r.event_type not in keep_event_types
            and (r.event_type not in keep_unsent_event_types or r.status == OutboxStatus.PUBLISHED)
        )

    async def count_unsent_for_user(self, user_id: UUID, event_types: Collection[str]) -> int:
        """How many records of ``event_types`` about a user are not PUBLISHED (see ``OutboxStore``)."""
        async with self._lock:
            return sum(
                r.source_service == self._source_service and r.aggregate_id == user_id
                and r.event_type in event_types and r.status != OutboxStatus.PUBLISHED
                for r in self._records.values()
            )

    async def purge_published(self, older_than: timedelta) -> int:
        """Delete the records that were published longer ago (see ``OutboxStore``)."""
        before = datetime.now(timezone.utc) - older_than
        return await self._delete_where(
            lambda r: r.status == OutboxStatus.PUBLISHED
            and r.published_at is not None and r.published_at < before
        )

    async def purge_failed(self, older_than: timedelta) -> int:
        """Nothing: this does not look at the dead letters. Its records end with the process."""
        return 0

    async def count_failed_without_dead_letter(self) -> int:
        """0: this does not look at the dead letters."""
        return 0

    async def _delete_where(self, condition: Callable[[OutboxRecord], bool]) -> int:
        """Delete this service's records that meet ``condition``; returns how many."""
        async with self._lock:
            gone = [r.id for r in self._records.values()
                    if r.source_service == self._source_service and condition(r)]
            for record_id in gone:
                del self._records[record_id]
            return len(gone)

    def clear(self) -> None:
        """Clear all records (for testing)."""
        self._records.clear()


class KafkaProducerAdapter(ABC):
    """Abstract Kafka producer adapter."""

    @abstractmethod
    async def start(self) -> None:
        """Start the producer."""
        ...

    @abstractmethod
    async def stop(self) -> None:
        """Stop the producer."""
        ...

    @abstractmethod
    async def send(self, topic: str, key: str, value: dict[str, Any]) -> None:
        """Send message to topic."""
        ...

    def broker_silent_seconds(self) -> float:
        """How long no broker has answered; under about 10 while one is there, also without a send."""
        return 0.0

    def dead_client(self) -> KafkaClientDeadError | None:
        """Why the client can never send again, or None. An outage of the broker is no reason: the client rides it out."""
        return None


class AIOKafkaProducerAdapter(KafkaProducerAdapter):
    """aiokafka producer implementation."""

    def __init__(
        self, kafka_settings: KafkaSettings, producer_settings: ProducerSettings
    ) -> None:
        self._kafka_settings = kafka_settings
        self._producer_settings = producer_settings
        self._producer: Any = None
        self._client_tasks: Any = None  # of the current client, never of the one before it
        self._background: dict[str, asyncio.Task[Any]] = {}  # what it cannot work without (WS-06.F9)

    async def start(self) -> None:
        """Start the producer."""
        from aiokafka import AIOKafkaProducer

        params = {
            **self._kafka_settings.get_connection_params(),
            **self._producer_settings.to_producer_params(),
            "value_serializer": lambda v: json.dumps(v, default=str).encode("utf-8"),
            "key_serializer": lambda k: k.encode("utf-8") if k else None,
        }
        # A silent connection is dropped, and made again, once a request has waited this long.
        params["request_timeout_ms"] = min(
            params["request_timeout_ms"], int(SEND_TIMEOUT_SECONDS * 1000)
        )
        params["metadata_max_age_ms"] = min(params["metadata_max_age_ms"], _METADATA_MAX_AGE_MS)
        # WS-06.F2: an idempotent client numbers its batches, and aiokafka also counts one that it gives up while the
        # partition has no leader. The broker then refuses every later batch of that partition, until the process is
        # restarted. Nothing is lost without the numbers: the outbox repeats, and consumers drop duplicates.
        params["enable_idempotence"] = False
        self._producer = AIOKafkaProducer(**params)
        self._client_tasks = _KafkaClientTasks()
        try:
            await self._client_tasks.run(self._producer.start())
            _require_known_broker(self._producer.client)
            self._background = _client_background(self._producer, _PRODUCER_TASKS)
        except BaseException:  # a retried start must not leak one client per attempt
            with contextlib.suppress(Exception):  # nor hide why it ended, least of all a cancellation
                await self.stop()
            raise
        logger.info(
            "Kafka producer started", bootstrap=self._kafka_settings.bootstrap_servers
        )

    async def stop(self) -> None:
        """Stop the producer. A broker that does not answer cannot hold it up."""
        producer, self._producer = self._producer, None
        self._background = {}
        if not producer:
            return
        if not await self._client_tasks.stop(
            producer.stop(), lambda: _close_client(producer.client), PRODUCER_STOP_TIMEOUT_SECONDS
        ):
            logger.warning("kafka_producer_stop_timed_out")
        logger.info("Kafka producer stopped")

    async def send(self, topic: str, key: str, value: dict[str, Any]) -> None:
        """Send message to topic."""
        if not self._producer:
            raise RuntimeError("Producer not started")
        await self._producer.send_and_wait(topic, value=value, key=key)
        logger.debug("Message sent", topic=topic, key=key)

    def broker_silent_seconds(self) -> float:
        """How long no broker has answered; infinite without a client."""
        return _broker_silent_seconds(self._producer.client) if self._producer else float("inf")

    def dead_client(self) -> KafkaClientDeadError | None:
        """Why the client can never send again, or None."""
        return _dead_client_error(self._background)


class MockKafkaProducerAdapter(KafkaProducerAdapter):
    """Mock producer for testing without Kafka."""

    def __init__(self) -> None:
        self._messages: list[tuple[str, str, dict[str, Any]]] = []
        self._started = False

    async def start(self) -> None:
        """Start the producer."""
        self._started = True
        logger.info("Mock Kafka producer started")

    async def stop(self) -> None:
        """Stop the producer."""
        self._started = False
        logger.info("Mock Kafka producer stopped")

    async def send(self, topic: str, key: str, value: dict[str, Any]) -> None:
        """Send message to topic (stores in memory)."""
        if not self._started:
            raise RuntimeError("Producer not started")
        self._messages.append((topic, key, value))
        logger.debug("Mock message sent", topic=topic, key=key)

    def get_messages(self) -> list[tuple[str, str, dict[str, Any]]]:
        """Get all sent messages."""
        return self._messages.copy()

    def clear(self) -> None:
        """Clear stored messages."""
        self._messages.clear()


def _is_unsendable(error: BaseException) -> bool:
    """Whether the event itself cannot be sent (too large, not JSON), whatever the broker does."""
    return isinstance(error, TypeError | ValueError) or type(error).__name__ == "MessageSizeTooLargeError"


class EventPublisher:
    """Transactional event publisher with outbox pattern support.

    ``start()`` succeeds while the broker is down (MVP-053): events are captured in the outbox, and a
    connector in the background keeps trying until the producer is connected.
    """

    def __init__(
        self,
        producer: KafkaProducerAdapter,
        outbox_store: OutboxStore | None = None,
        use_outbox: bool = True,
        max_retries: int = DEFAULT_MAX_RETRIES,
        dlq_store: Any = None,
        retry_base_seconds: float = DEFAULT_RETRY_BASE_SECONDS,
        retry_max_seconds: float = DEFAULT_RETRY_MAX_SECONDS,
        source_service: str | None = None,
    ) -> None:
        """``source_service`` names the service in the metrics; by default it is the outbox store's."""
        self._producer = producer
        self._outbox_store = outbox_store or InMemoryOutboxStore()
        self._use_outbox = use_outbox
        self._max_retries = max_retries
        # P1-6: durable recovery path for a permanently-failed event. When set,
        # a record that exhausts its retry budget is routed here (a retriable DLQ
        # record) instead of dying in a terminal FAILED outbox row with only a log.
        self._dlq_store = dlq_store
        self._retry_base_seconds = retry_base_seconds
        self._retry_max_seconds = retry_max_seconds
        self._started = False
        self._connected = False
        self._connector: asyncio.Task[None] | None = None
        self._connect_backoff_base = 1.0
        self._dead_clients = 0  # replaced ones since a send last worked, for the backoff
        # Whether the last flush stopped on a failed send. ``flush_outbox`` returns normally
        # then, so this is how the poller sees a broker outage (MVP-268).
        self.last_flush_send_failed = False
        # Whether it stopped at a first try of an event that can never be sent. The rows behind it can be fine.
        self.last_flush_met_unsendable = False
        # MVP-136: the topics whose last send failed. Their rows are claimed apart, so they hold up
        # no other topic. Kept per process: after a restart each failing topic costs one failed
        # send to find again.
        self._failing_topics: set[str] = set()
        # WS-06.8, for readiness: when a send to each topic last failed for want of a working broker.
        self._send_failed_at: dict[str, float] = {}
        # WS-06.7: a failing topic has two lanes, its never-sent rows (True) and its retries
        # (False). Per lane: the failing topics that had their turn in the current round. The lane
        # that did not have the last failed send goes first, wherever that send was made.
        self._turns_taken: dict[bool, set[str]] = {True: set(), False: set()}
        self._never_sent_lane_first = True
        # WS-06.F2: how many sends to each topic are in flight for longer than HELD_UP_AFTER_SECONDS. Such a topic
        # is kept apart like a failing one, or a delivery of another partition would let its rows into the batch.
        self._hanging_sends: dict[str, int] = {}
        # Whether a send of the running flush hangs, and whether its lanes take long; the poller then calls ``overtake``.
        self.held_up = self.lanes_slow = False
        # The sends that go past it, and whether each is the first one of its record.
        self._overtaking: dict[asyncio.Task[None], bool] = {}
        self._retry_turns = 0  # how many retries may go past, see ``overtake``
        # The failed events whose first send took no time of the lanes, and when the next retry may go there. See
        # ``_flush_failing_topics``.
        self._turns_owed = 0
        self._next_retry_at = 0.0
        # When a send to any topic last failed, or a claim: while no row can be claimed, no send can fail.
        self._quiet_since = 0.0
        # Whether that wait follows a fast send, and whether the last flush left the retries out for it: the poller
        # must not take such a flush for one that found nothing to send, or the next waits would be shorter.
        self._short_pause = self.retries_paused = False
        # Held from a claim until its first sends have begun, so that the claims of the poller's own line and of those
        # that go past it cannot send newer rows of a user before older ones.
        self._claiming = asyncio.Lock()
        self._overtaking_store_calls = asyncio.Semaphore(OVERTAKING_STORE_CALLS)
        # Claim releases in progress: the event loop itself keeps only weak references.
        self._releases: set[asyncio.Future[None]] = set()
        # MVP-353. Made here, so that it is scraped at 0 first: an alert on increase() misses the first
        # failure of a series that is born at 1. A store stand-in need not have the attribute.
        service = source_service or getattr(self._outbox_store, "source_service", None)
        self._service = service if isinstance(service, str) else "unknown"
        self._publish_failures = EVENT_PUBLISH_FAILURES.labels(service=self._service)

    @property
    def is_connected(self) -> bool:
        """Whether the producer has connected to the broker since ``start()``.

        It stays True when the broker goes away later: aiokafka reconnects by itself, and
        ``topics_not_accepting_sends`` and ``broker_silent_seconds`` show the outage. It is False while a client that
        cannot recover is replaced (WS-06.F9).
        """
        return self._connected

    def broker_silent_seconds(self) -> float:
        """How long no broker has answered the producer, whether or not there was anything to send."""
        return self._producer.broker_silent_seconds()

    @property
    def connector(self) -> asyncio.Task[None] | None:
        """The task that connects the producer, while it is still trying."""
        return self._connector if self._connector and not self._connector.done() else None

    def topics_not_accepting_sends(self) -> tuple[str, ...]:
        """The topics whose last send failed, unless it failed long ago or for the event's own sake."""
        since = time.monotonic() - SEND_FAILURE_CURRENT_SECONDS
        return tuple(sorted(topic for topic, at in self._send_failed_at.items() if at > since))

    async def start(self) -> None:
        """Verify the outbox tables (slot 010; no DDL, MVP-266), then connect the producer.

        Incomplete tables are fatal: no event could be captured. A broker that is down is not
        (MVP-053): the connector goes on in the background, see ``is_connected``.
        """
        if hasattr(self._outbox_store, "ensure_table"):
            await self._outbox_store.ensure_table()
        # P1-6: the DLQ store is the durable recovery path for a permanently-FAILED
        # (crisis) event — its table must be verified too, else routing a failed
        # record to the DLQ is dead-on-arrival (no table to write to).
        if self._dlq_store is not None and hasattr(self._dlq_store, "ensure_table"):
            await self._dlq_store.ensure_table()
        first_attempt_ended = asyncio.Event()
        self._connector = asyncio.create_task(self._connect(first_attempt_ended))
        try:
            await asyncio.wait_for(first_attempt_ended.wait(), timeout=CONNECT_INLINE_SECONDS)
        except TimeoutError:
            logger.warning("kafka_producer_connect_pending", waited_seconds=CONNECT_INLINE_SECONDS)
        except BaseException:
            await self.stop()
            raise
        self._started = True
        logger.info(
            "Event publisher started", use_outbox=self._use_outbox, connected=self._connected
        )

    def _replace_dead_client(self) -> None:
        """Connect again, in the background, once the producer's client cannot recover (WS-06.F9).

        Until then no row is claimed, so no event pays a retry for it. The backoff goes on from the last client that
        died, until a send works.
        """
        dead = self._producer.dead_client()
        if dead is None:
            return
        self._connected = False
        self._dead_clients += 1
        delay = compute_backoff_seconds(self._dead_clients, self._connect_backoff_base, CONNECT_BACKOFF_MAX_SECONDS)
        # Type only: the message can quote the broker address.
        logger.error("kafka_producer_down", client_part=dead.part, error_type=dead.error_type,
                     attempt=self._dead_clients, retry_in_seconds=delay)
        self._connector = asyncio.create_task(self._reconnect(self._dead_clients, delay))

    async def _reconnect(self, failures: int, delay: float) -> None:
        with contextlib.suppress(Exception):  # the dead client raises its error once more
            await self._producer.stop()
        await asyncio.sleep(delay)
        await self._connect(asyncio.Event(), failures)

    async def _connect(self, first_attempt_ended: asyncio.Event, failures: int = 0) -> None:
        """Start the producer, with backoff and without giving up, until it is connected."""
        while True:
            try:
                async with asyncio.timeout(CONNECT_ATTEMPT_TIMEOUT_SECONDS):
                    await self._producer.start()
            except (Exception, asyncio.CancelledError) as e:
                if _cancel_requested():  # stop(), and not a client that raised it by itself
                    raise asyncio.CancelledError from e  # the client may have made another error of it
                failures += 1
                delay = compute_backoff_seconds(
                    failures, self._connect_backoff_base, CONNECT_BACKOFF_MAX_SECONDS
                )
                # Type only: the message quotes the broker address.
                logger.warning(
                    "kafka_producer_connect_failed",
                    error_type=type(e).__name__,
                    attempt=failures,
                    retry_in_seconds=delay,
                )
                first_attempt_ended.set()
                await asyncio.sleep(delay)
            else:
                self._connected = True
                first_attempt_ended.set()
                if failures:
                    logger.info("kafka_producer_connected", attempts=failures + 1)
                return

    async def stop(self) -> None:
        """Stop the publisher: end the connector and release the producer, connected or not.

        It is the last part of an event plane to stop, so it also ends the task of ``ensure_topics`` that may still try
        to shorten a retention (WS-06.F10).
        """
        self._started = self._connected = False
        connector, self._connector = self._connector, None
        retries = cancel_retention_retries()
        try:
            if connector is not None:
                connector.cancel()
                await asyncio.wait({connector})
        finally:
            await self._producer.stop()
        if retries:  # last: a broker that does not answer holds up their end for a second or two
            await asyncio.wait(retries)
        logger.info("Event publisher stopped")

    async def publish(
        self,
        event: BaseEvent,
        topic: str | None = None,
        *,
        conn: asyncpg.Connection | None = None,
    ) -> UUID:
        """Publish event to Kafka, through the outbox when enabled.

        With ``conn`` the outbox row is written on that connection, so it commits or rolls
        back with the caller's transaction (MVP-132), which must already be open.

        Text in the payload is replaced before it is stored or sent (``payload_policy``, MVP-054); the event is
        published all the same.

        Raises:
            EventPublishError: the outbox write failed (the store's error is the cause), the
                producer is not connected yet (direct mode only), or ``conn`` was given and the event cannot join its transaction (none is open
                on it, in-memory outbox, or direct mode without an outbox). Let it
                propagate out of the transaction block, so the caller's rows never commit
                without the event.

        Every error counts once in ``solace_event_publish_failures_total``. A cancellation does not:
        whoever gave the call up decides whether the event is lost.
        """
        try:
            return await self._publish(event, topic, conn)
        except Exception:
            self._publish_failures.inc()
            raise

    async def _publish(
        self, event: BaseEvent, topic: str | None, conn: asyncpg.Connection | None
    ) -> UUID:
        if not self._started:
            raise RuntimeError("Publisher not started")
        resolved_topic = topic or get_topic_for_event(event)
        if self._use_outbox:
            return await self._publish_via_outbox(event, resolved_topic, conn)
        if conn is not None:
            raise EventPublishError("transactional publish requires the outbox (use_outbox=True)")
        return await self._publish_direct(event, resolved_topic)

    def _without_text(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        """``payload`` as it may leave the service; counts and logs what had to be taken out (MVP-054)."""
        payload, paths = redact_payload(event_type, payload)
        if paths:
            EVENT_PAYLOAD_REDACTIONS.labels(service=self._service, event_type=event_type).inc()
            logger.warning("event_payload_redacted", event_type=event_type, fields=paths)
        return payload

    async def _publish_direct(self, event: BaseEvent, topic: str) -> UUID:
        """Publish event directly to Kafka."""
        if self._connected:
            self._replace_dead_client()
        if not self._connected:
            raise EventPublishError("the Kafka producer is not connected, and there is no outbox")
        partition_key = str(event.user_id)
        payload = self._without_text(event.event_type, event.to_dict())
        async with asyncio.timeout(SEND_TIMEOUT_SECONDS):
            await self._producer.send(topic, partition_key, payload)
        logger.info(
            "Event published directly",
            event_id=str(event.metadata.event_id),
            event_type=event.event_type,
            topic=topic,
        )
        return event.metadata.event_id

    async def _publish_via_outbox(
        self, event: BaseEvent, topic: str, conn: asyncpg.Connection | None = None
    ) -> UUID:
        """Publish event via outbox pattern."""
        record = OutboxRecord.from_event(event, topic)
        record.event_payload = self._without_text(record.event_type, record.event_payload)
        try:
            await self._outbox_store.save(record, conn=conn)
        except EventPublishError:
            raise
        except (Exception, asyncio.CancelledError) as e:
            if isinstance(e, asyncio.CancelledError) and _cancel_requested():
                raise  # the caller is being cancelled; the store did not raise it by itself
            # Name the error's type only: a driver message can quote the payload (PHI).
            raise EventPublishError(
                f"outbox write failed for event {event.metadata.event_id} "
                f"({event.event_type}): {type(e).__name__}"
            ) from e
        logger.info(
            "Event queued in outbox",
            event_id=str(event.metadata.event_id),
            event_type=event.event_type,
            outbox_id=str(record.id),
        )
        return event.metadata.event_id

    async def publish_batch(
        self, events: list[BaseEvent], topic: str | None = None
    ) -> list[UUID]:
        """Publish multiple events in parallel for better performance."""
        if not events:
            return []
        # Use asyncio.gather for parallel publishing
        tasks = [self.publish(event, topic) for event in events]
        return list(await asyncio.gather(*tasks))

    async def flush_outbox(self, batch_size: int = 100) -> int:
        """Flush pending outbox records to Kafka; return how many were published.

        Claims nothing and returns 0 while the producer is not connected, so a broker that is down at
        boot costs no event a retry (MVP-053). A producer whose client died is connected again first.

        First sends a batch of the topics that work, then one never-sent row and one due retry of
        the topics whose last send failed; a delivered row returns its topic to the batch. So a
        topic that is down holds up another one by a failed send or two, whatever its backlog, and
        rows that keep failing do not hold up a new event of their own topic (WS-06.7).

        The batch stops at its first failed send: that record is scheduled for its retry (or
        dead-lettered), and the rest is released at no retry cost, so an outage costs at most two
        sends per flush (``last_flush_send_failed`` tells). A send that hangs stops the batch too, and
        the rest is released while it is still in flight (WS-06.F2). However the flush ends, including by
        cancellation, every claimed record it did not settle goes back to PENDING (MVP-136). An
        outbox-store failure propagates.
        """
        if self._connected:
            self._replace_dead_client()
        if not self._use_outbox or not self._connected:
            return 0
        self.last_flush_send_failed = self.last_flush_met_unsendable = self.retries_paused = False
        if not self._overtaking and time.monotonic() - self._quiet_since > SEND_FAILURE_CURRENT_SECONDS:
            self._turns_owed = 0  # that outage is over; another replica may have delivered its events
        _, published_count = await self._flush_claim(
            batch_size, exclude_topics=tuple(self._topics_apart())
        )
        if self._topics_apart() and not self.last_flush_send_failed:
            published_count += await self._flush_failing_topics()
        return published_count

    def _topics_apart(self) -> set[str]:
        """The topics whose last send failed, or that have a send that hangs."""
        return self._failing_topics | self._hanging_sends.keys()

    async def _flush_failing_topics(self) -> int:
        """Send one never-sent row and one due retry of the failing topics; return how many went out.

        Claimed by due time alone, the retries of a failing backlog would go ahead of a new crisis
        event for minutes; without the second lane, new failing rows would hold up every retry.
        After a slow failed send the other lane waits for the next flush, and then goes first.

        New rows that went past the lanes took no time here. The retries must not get it, or an outage
        would spend the retry budgets faster (WS-06.F2). So for each of them a failed retry is followed by
        a pause as long as its own send, with the waits of the poller that belong to such a turn: two after
        a slow send, and one after a fast one, because both lanes share a flush then. An event that is
        delivered owes no turn any more, see ``_send``.
        """
        published = 0

        def slow() -> None:
            self.lanes_slow = True

        timer = asyncio.get_running_loop().call_later(HELD_UP_AFTER_SECONDS, slow)
        try:
            for never_sent in (self._never_sent_lane_first, not self._never_sent_lane_first):
                if not self._topics_apart():
                    break
                started = time.monotonic()
                if not never_sent and started < self._next_retry_at:
                    self.retries_paused = self._short_pause
                    continue
                claimed, sent = await self._flush_lane(never_sent)
                published += sent
                took = time.monotonic() - started
                if claimed and not sent:
                    if never_sent:
                        self._turns_owed += started < self._next_retry_at  # it used the pause of another one
                    elif self._turns_owed:
                        self._turns_owed -= 1
                        self._short_pause = took < SLOW_SEND_SECONDS
                        waits = (1 if self._short_pause else 2) * SEND_FAILURE_BACKOFF_MAX_SECONDS
                        self._next_retry_at = time.monotonic() + took + waits
                if self.last_flush_send_failed and took >= SLOW_SEND_SECONDS:
                    break
        finally:
            timer.cancel()
            self.lanes_slow = False
        return published

    async def _flush_lane(self, never_sent: bool) -> tuple[int, int]:
        """Send one due row of a lane of the failing topics; return how many were claimed and published.

        The topics take turns, so one that recovered does not wait for the backlog of another.
        """
        taken = self._turns_taken[never_sent]
        waiting = tuple(self._topics_apart() - taken)
        if waiting:
            claimed, published = await self._flush_claim(
                1, only_topics=waiting, never_sent=never_sent
            )
            if claimed:
                return claimed, published
        if not taken:
            return 0, 0
        # Nothing is due in the topics whose turn it was: start the next round.
        taken.clear()
        return await self._flush_claim(
            1, only_topics=tuple(self._topics_apart()), never_sent=never_sent
        )

    async def _flush_claim(
        self,
        limit: int,
        *,
        exclude_topics: Collection[str] = (),
        only_topics: Collection[str] | None = None,
        never_sent: bool | None = None,
    ) -> tuple[int, int]:
        """Claim and send up to ``limit`` rows; return how many were claimed and published.

        Stops at the first failed send, at a send that hangs, and, after at least one send, once half
        the stale window has passed, so that no other poller reclaims and resends rows it is still
        working through.
        """
        token = uuid4()
        claim: asyncio.Future[list[OutboxRecord]] | None = None
        settled: set[UUID] = set()
        releases: list[asyncio.Future[None]] = []
        published_count = 0

        def held_up(record: OutboxRecord) -> None:
            """``record`` hangs: the rows behind it need not wait for it."""
            self.held_up = True
            rest = {r.id for r in records} - settled - {record.id}
            if rest and claim is not None:
                releases.append(self._release(claim, settled | {record.id}, token))
                settled.update(rest)

        try:
            async with self._claiming:  # whoever waits for it goes on after the first send below has begun
                send_until = time.monotonic() + DEFAULT_CLAIM_STALE_SECONDS / 2
                # The claim runs in its own task: a cancelled flush must still learn what it claimed.
                claim = asyncio.ensure_future(
                    self._outbox_store.get_pending(
                        limit,
                        claim_token=token,
                        exclude_topics=exclude_topics,
                        only_topics=only_topics,
                        never_sent=never_sent,
                    )
                )
                try:
                    records = await asyncio.shield(claim)
                except (Exception, asyncio.CancelledError):
                    self._quiet_since = time.monotonic()
                    raise
            for record in records:
                error = await self._send(record, held_up)
                if error is not None:
                    self.last_flush_send_failed = True
                    self.last_flush_met_unsendable |= record.retry_count == 0 and _is_unsendable(error)
                    self._turns_taken[record.retry_count == 0].add(record.topic)
                    self._never_sent_lane_first = record.retry_count != 0
                    await self._record_send_failure(record, error, token)
                    settled.add(record.id)
                    break
                # The event was delivered, so a store failure here must not spend its retry
                # budget or dead-letter it. It is released and sent again.
                published_count += await self._mark_published(record, token)
                settled.add(record.id)
                if self.held_up or time.monotonic() >= send_until:
                    break
        finally:
            self.held_up = False
            if claim is not None:
                releases.append(self._release(claim, settled, token))
            await asyncio.shield(asyncio.gather(*releases))
        return len(records), published_count

    async def _send(
        self, record: OutboxRecord, on_hang: Callable[[OutboxRecord], None] | None = None
    ) -> BaseException | None:
        """Send one record; return why it failed, or None. Raises only when the caller is cancelled.

        Keeps the state of the record's topic. ``on_hang`` is called once if the send hangs.
        """
        topic, hangs = record.topic, False

        def hang() -> None:
            nonlocal hangs
            hangs = True
            self._hanging_sends[topic] = self._hanging_sends.get(topic, 0) + 1
            if on_hang is not None:
                on_hang(record)

        timer = asyncio.get_running_loop().call_later(HELD_UP_AFTER_SECONDS, hang)
        try:
            async with asyncio.timeout(SEND_TIMEOUT_SECONDS):
                await self._producer.send(topic, record.partition_key, record.event_payload)
        except (Exception, asyncio.CancelledError) as e:
            if isinstance(e, asyncio.CancelledError) and _cancel_requested():
                raise  # the flush is being cancelled; the client did not raise it by itself
            self._failing_topics.add(topic)
            self._quiet_since = time.monotonic()
            if not _is_unsendable(e):
                self._send_failed_at[topic] = time.monotonic()
            return e
        finally:
            timer.cancel()
            if hangs:
                self._hanging_sends[topic] -= 1
                if not self._hanging_sends[topic]:
                    del self._hanging_sends[topic]
        self._failing_topics.discard(topic)
        self._send_failed_at.pop(topic, None)
        self._dead_clients = 0
        if record.retry_count:  # it had failed, so it can be one of those that owe a turn
            self._turns_owed = max(self._turns_owed - 1, 0)
        for taken in self._turns_taken.values():
            taken.discard(topic)
        return None

    async def _mark_published(self, record: OutboxRecord, token: UUID) -> bool:
        """Finalize a delivered record. False if another poller owns it by now."""
        if await self._outbox_store.mark_published(record.id, claim_token=token):
            logger.debug("Outbox record published", record_id=str(record.id))
            return True
        # Our claim was stolen mid-send (stale-reclaim). Another poller
        # owns this row now and will finalize it — do not count it.
        # Delivery is at-least-once; consumers dedupe on event_id.
        logger.warning(
            "outbox_mark_published_race",
            record_id=str(record.id),
            event_id=str(record.event_id),
        )
        return False

    async def overtake(self) -> bool:
        """Send new events, and some retries, past a flush that is held up (WS-06.F2); False if a claim failed.

        Does not wait for those sends: ``finish_overtaking`` does. The topics that work go first,
        and a backlog of the others cannot take every place.

        The rows that the hanging send held up are released first: newer rows of the same users must
        not be claimed before them.

        For each new event that failed one retry may go, once the lanes are behind by more than one
        turn. Without them, the retry of an event that could be delivered would wait behind all that
        failed meanwhile. They are not counted when they fail: the lanes had no time for them, and an
        outage would spend the retry budgets faster.
        """
        if self._releases:
            await asyncio.wait(set(self._releases))
        apart = tuple(self._topics_apart())
        if not await self._overtake_with(OVERTAKING_SENDS, exclude_topics=apart):
            return False
        if apart and not await self._overtake_with(OVERTAKING_SENDS_FAILING, only_topics=apart):
            return False
        return await self._overtake_with(OVERTAKING_RETRIES, never_sent=False)

    async def _overtake_with(
        self,
        places: int,
        *,
        never_sent: bool = True,
        exclude_topics: Collection[str] = (),
        only_topics: Collection[str] | None = None,
    ) -> bool:
        """Claim a row for each free one of ``places``, and start its send. False if the claim failed."""
        free = places - sum(first is never_sent for first in self._overtaking.values())
        if not never_sent:
            free = min(free, self._retry_turns)
        if free <= 0:
            return True
        async with self._claiming:
            token = uuid4()
            claim = asyncio.ensure_future(
                self._outbox_store.get_pending(
                    free,
                    claim_token=token,
                    exclude_topics=exclude_topics,
                    only_topics=only_topics,
                    never_sent=never_sent,
                )
            )
            try:
                records = await asyncio.shield(claim)
            except (Exception, asyncio.CancelledError) as e:
                if isinstance(e, asyncio.CancelledError) and _cancel_requested():
                    await asyncio.shield(self._release(claim, set(), token))
                    raise
                # Type only: a driver message can quote an event payload (PHI).
                logger.warning("outbox_overtaking_claim_failed", error_type=type(e).__name__)
                return False
            if not never_sent:
                self._retry_turns = max(self._retry_turns - len(records), 0)
            for record in records:
                others = {r.id for r in records} - {record.id}
                # Started eagerly: a task that is cancelled before its first step would not release its
                # claim, and the sends of one user must begin in the order of the claim.
                task = asyncio.Task(
                    self._send_overtaking(record, claim, others, token),
                    loop=asyncio.get_running_loop(),
                    eager_start=True,
                )
                if not task.done():
                    self._overtaking[task] = never_sent
                    task.add_done_callback(self._overtaking.pop)
        return True

    async def _send_overtaking(
        self,
        record: OutboxRecord,
        claim: asyncio.Future[list[OutboxRecord]],
        others: set[UUID],
        token: UUID,
    ) -> None:
        """Send one record and settle it, or hand it back; raises only when cancelled."""
        settled, never_sent = False, record.retry_count == 0
        self._turns_owed += never_sent
        try:
            error = await self._send(record)
            if never_sent and error is None:
                self._turns_owed = max(self._turns_owed - 1, 0)
            elif never_sent and self._turns_owed > 1:
                self._retry_turns = min(self._retry_turns + 1, OVERTAKING_RETRIES)
            async with self._overtaking_store_calls:
                if error is None:
                    await self._mark_published(record, token)
                elif never_sent:
                    await self._record_send_failure(record, error, token)
                else:
                    await self._schedule_retry(record, record.retry_count, error, token)
            settled = True
        except (Exception, asyncio.CancelledError) as e:
            if isinstance(e, asyncio.CancelledError) and _cancel_requested():
                raise
            logger.warning(
                "outbox_overtaking_not_settled",
                record_id=str(record.id),
                error_type=type(e).__name__,
            )
        finally:
            if not settled:
                await asyncio.shield(self._release(claim, others, token))

    async def finish_overtaking(self) -> None:
        """Wait until the sends that ``overtake`` started have ended, and every claim is settled or released.

        A send that is cancelled twice ends before its release does, so the releases are waited for as well.
        """
        while waiting := {*self._overtaking, *self._releases}:
            await asyncio.wait(waiting)

    def cancel_overtaking(self) -> None:
        """Cancel the sends that ``overtake`` started. Their claims are released once ``finish_overtaking`` returns."""
        for task in self._overtaking:
            task.cancel()

    def _release(
        self, claim: asyncio.Future[list[OutboxRecord]], settled: set[UUID], token: UUID
    ) -> asyncio.Future[None]:
        """``_release_claims`` in a task of its own, which goes on when the caller is cancelled."""
        release = asyncio.ensure_future(self._release_claims(claim, settled, token))
        self._releases.add(release)
        release.add_done_callback(self._releases.discard)
        return release

    async def _release_claims(
        self, claim: asyncio.Future[list[OutboxRecord]], settled: set[UUID], token: UUID
    ) -> None:
        """Return the claimed records that are not ``settled`` to PENDING; never raises.

        Each keeps its ``next_retry_at``, which is past, and so its place in ``claim_order``.
        Bounded by ``CLAIM_RELEASE_TIMEOUT_SECONDS``. A record it cannot release is reclaimed
        once its claim is stale.
        """
        if claim.done() and (claim.cancelled() or claim.exception() is not None):
            # The flush raises the reason itself. Rows of a claim whose answer was lost are reclaimed as stale.
            return
        unreleased: int | None = None  # None: the claim itself never answered
        error_type: str | None = None
        try:
            async with asyncio.timeout(CLAIM_RELEASE_TIMEOUT_SECONDS):
                pending = [r for r in await claim if r.id not in settled]
                unreleased = len(pending)
                for record in pending:
                    try:
                        await self._outbox_store.reset_to_pending(
                            record.id, next_retry_at=record.next_retry_at, claim_token=token
                        )
                        unreleased -= 1
                    except (Exception, asyncio.CancelledError) as e:
                        if isinstance(e, asyncio.CancelledError) and _cancel_requested():
                            raise  # the time is up; the store did not raise it by itself
                        error_type = type(e).__name__
        except (Exception, asyncio.CancelledError) as e:
            if isinstance(e, asyncio.CancelledError) and _cancel_requested():
                raise
            error_type = type(e).__name__
        if error_type is not None:
            logger.warning(
                "outbox_claim_release_failed", unreleased=unreleased, error_type=error_type
            )

    async def _record_send_failure(
        self, record: OutboxRecord, error: BaseException, token: UUID
    ) -> None:
        """Schedule the record's retry, or dead-letter it once its retry budget is spent."""
        retry_count = await self._outbox_store.increment_retry(record.id, claim_token=token)
        if retry_count is None:
            # The claim went stale during the send: the row and its budget are another poller's.
            logger.warning(
                "outbox_send_failed_claim_lost",
                record_id=str(record.id),
                event_id=str(record.event_id),
                error_type=type(error).__name__,
            )
        elif retry_count >= self._max_retries and (
            # P1-6: route to the durable DLQ (retriable) BEFORE flipping the outbox row
            # terminal. Nothing selects a FAILED row, so while a wired DLQ cannot take the
            # event it stays in the outbox and is retried below.
            await self._route_to_dlq(record, error, retry_count) or self._dlq_store is None
        ):
            # Here and in the DLQ record, the error's type only: a producer or serialisation
            # error can quote the event payload (PHI).
            marked = await self._outbox_store.mark_failed(
                record.id, type(error).__name__, claim_token=token
            )
            logger.error(
                "outbox_publish_failed_permanently",
                record_id=str(record.id),
                event_id=str(record.event_id),
                retry=retry_count,
                routed_to_dlq=self._dlq_store is not None,
                claim_lost=not marked,
                error_type=type(error).__name__,
            )
        else:
            await self._schedule_retry(record, retry_count, error, token)

    async def _schedule_retry(
        self, record: OutboxRecord, retry_count: int, error: BaseException, token: UUID
    ) -> None:
        """Release the claim with an exponential-backoff window.

        So a flapping producer does not re-attempt on every poll and burn the retry budget in one loop.
        """
        delay = compute_backoff_seconds(
            retry_count, self._retry_base_seconds, self._retry_max_seconds
        )
        await self._outbox_store.reset_to_pending(record.id, delay_seconds=delay, claim_token=token)
        logger.warning(
            "outbox_publish_failed_will_retry",
            record_id=str(record.id),
            retry=retry_count,
            backoff_seconds=delay,
            error_type=type(error).__name__,
        )

    async def _route_to_dlq(
        self, record: OutboxRecord, error: BaseException, retry_count: int
    ) -> bool:
        """Persist a permanently-failed outbox record into the durable DLQ (P1-6).

        Returns whether the DLQ now holds the event; raises only when the flush is cancelled.

        The DLQ record is marked retriable, due after a backoff, in the group
        ``outbox:<source_service>``, so the DLQ reaper of the owning service (``DLQReaper``
        with that ``outbox_group``) puts it back into the outbox, and it remains a
        durable, alertable record of the failed event. If no DLQ store is wired we
        log loudly — a failed crisis event must never disappear silently.
        """
        if self._dlq_store is None:
            logger.error(
                "outbox_permanent_failure_no_dlq_store",
                record_id=str(record.id),
                event_id=str(record.event_id),
                event_type=record.event_type,
                hint="wire a dlq_store so failed events are recoverable/alertable",
            )
            return False
        try:
            from .dead_letter import DeadLetterRecord, get_dlq_topic

            delay = compute_backoff_seconds(
                retry_count, self._retry_base_seconds, self._retry_max_seconds
            )
            dlq_record = DeadLetterRecord(
                original_topic=record.topic,
                dlq_topic=get_dlq_topic(record.topic),
                original_event=record.event_payload,
                event_type=record.event_type,
                event_id=record.event_id,
                user_id=record.aggregate_id,
                # Stamped by the store on save (MVP-133).
                consumer_group=f"outbox:{record.source_service}",
                error_message=type(error).__name__,
                error_type=type(error).__name__,
                retry_count=retry_count,
                is_retriable=True,
                retry_in_seconds=delay,
            )
            await self._dlq_store.save(dlq_record)
            logger.error(
                "outbox_event_routed_to_dlq",
                record_id=str(record.id),
                event_id=str(record.event_id),
                dlq_topic=dlq_record.dlq_topic,
            )
            return True
        except (Exception, asyncio.CancelledError) as dlq_error:
            if isinstance(dlq_error, asyncio.CancelledError) and _cancel_requested():
                raise  # the flush is being cancelled; the store did not raise it by itself
            # Never let a DLQ-write failure mask the original error or crash the
            # poll loop; surface it loudly for alerting.
            logger.error(
                "outbox_dlq_route_failed",
                record_id=str(record.id),
                event_id=str(record.event_id),
                # Type only: asyncpg quotes the start of an argument it cannot encode,
                # and that argument is the event payload (PHI).
                error_type=type(dlq_error).__name__,
            )
            return False


class OutboxPoller:
    """Background service that polls and publishes outbox records.

    While a flush raises (the outbox store is unreachable) the wait doubles from the poll
    interval up to ``error_backoff_max_seconds``; a clean flush resets it (MVP-268). While the
    broker refuses every send the wait doubles too, up to ``SEND_FAILURE_BACKOFF_MAX_SECONDS``;
    a flush that delivered anything, or found nothing to send, ends that (not one that left retries
    out, see ``EventPublisher.retries_paused``). While a send of the flush hangs, or its lanes are slow,
    never-sent events go past it (WS-06.F2). ``stop()`` lets the in-flight flush, and the sends that
    went past it, finish for up to ``stop_timeout_seconds`` (MVP-136). Within that time it sends what was
    stored since: the shutdown closers write their last crisis events just before it (WS-06.F10).
    """

    def __init__(
        self,
        publisher: EventPublisher,
        poll_interval_ms: int = 100,
        batch_size: int = 100,
        error_backoff_max_seconds: float = 30.0,
        stop_timeout_seconds: float = 10.0,
    ) -> None:
        self._publisher = publisher
        self._poll_interval_ms = poll_interval_ms
        self._batch_size = batch_size
        self._error_backoff_max_seconds = error_backoff_max_seconds
        self._stop_timeout_seconds = stop_timeout_seconds
        self._running = False
        self._stopping = asyncio.Event()
        self._last_flush_until = 0.0  # when stop() begins no further flush, on the monotonic clock
        self._may_pass = True  # once stopping, events go past a hanging send one more time for each flush
        self._task: asyncio.Task[None] | None = None
        self.consecutive_failures = 0  # flushes that raised, since the last one that did not

    async def start(self) -> None:
        """Start the poller."""
        self._running = True
        self._stopping.clear()
        self._task = asyncio.create_task(self._poll_loop())
        logger.info("Outbox poller started", interval_ms=self._poll_interval_ms)

    async def stop(self) -> None:
        """Stop the poller once the outbox is flushed a last time, and the sends that went past a hanging one are done.

        After ``stop_timeout_seconds``, or when this call is itself cancelled, they are
        cancelled instead; either way they have released their claims when this returns.
        """
        self._running = False
        self._last_flush_until = time.monotonic() + self._stop_timeout_seconds / 2
        self._may_pass = True
        self._stopping.set()
        if self._task:
            try:
                await asyncio.wait({self._task}, timeout=self._stop_timeout_seconds)
            finally:
                if not self._task.done():
                    logger.warning("outbox_poller_flush_cancelled_on_stop")
                    if not self._task.cancelling():  # by another call: it is releasing its claims
                        self._task.cancel()
                    await asyncio.wait({self._task})
        logger.info("Outbox poller stopped")

    async def _flush(self) -> int:
        """One flush. While one of its sends hangs, or its lanes are slow, never-sent events are sent past it.

        After ``stop()`` once: those that were stored before it must go out, and it must not wait for ever new ones.
        """
        # A publisher stand-in need not have more than ``flush_outbox``.
        publisher = self._publisher if isinstance(self._publisher, EventPublisher) else None
        pause = interval = self._poll_interval_ms / 1000
        flush = asyncio.ensure_future(self._publisher.flush_outbox(self._batch_size))
        try:
            while not (await asyncio.wait({flush}, timeout=pause))[0]:
                if publisher is not None and (publisher.held_up or publisher.lanes_slow) and self._may_pass:
                    self._may_pass = self._running
                    claimed = await publisher.overtake()
                    pause = interval if claimed else OVERTAKING_ERROR_PAUSE_SECONDS
        finally:
            if not flush.done():  # this task is being cancelled
                flush.cancel()
                if publisher is not None:
                    publisher.cancel_overtaking()
                await asyncio.wait({flush})
        return flush.result()

    async def _poll_loop(self) -> None:
        """Poll until ``stop()``, flush a last time, then let the sends that went past a hanging one end."""
        if not isinstance(self._publisher, EventPublisher):
            return await self._poll()
        try:
            await self._poll()
            await self._last_flush(self._publisher)
            await self._publisher.finish_overtaking()
        finally:
            self._publisher.cancel_overtaking()
            await self._publisher.finish_overtaking()

    async def _last_flush(self, publisher: EventPublisher) -> None:
        """Send what was stored since the last poll, for as long as something goes out and there is time.

        A flush ends at its first failed send. When that set another topic apart, or the event itself could not be sent,
        the next flush gets to the events behind it, so a refused one holds up no page. What is left is sent after the next
        start of the service. A broker that is not connected is not waited for.
        """
        try:
            while publisher.is_connected:
                self._may_pass, apart = True, publisher._topics_apart()
                goes_on = bool(await self._flush() or publisher._topics_apart() - apart or publisher.last_flush_met_unsendable)
                if not goes_on or time.monotonic() >= self._last_flush_until:
                    return
        except (Exception, asyncio.CancelledError) as e:
            if isinstance(e, asyncio.CancelledError) and _cancel_requested():
                raise  # stop(), and not a client that raised it by itself
            # Type only: a driver message can quote an event payload (PHI).
            logger.error("outbox_last_flush_failed", error_type=type(e).__name__)

    async def _poll(self) -> None:
        """Main polling loop."""
        interval = self._poll_interval_ms / 1000
        backoff_cap = max(self._error_backoff_max_seconds, interval)
        send_backoff_cap = max(
            min(SEND_FAILURE_BACKOFF_MAX_SECONDS, self._error_backoff_max_seconds), interval
        )
        self.consecutive_failures = 0
        send_failures = 0  # consecutive flushes that delivered nothing and stopped on a failed send
        suppressed = 0  # failures not logged since the last ERROR line
        last_logged: float | None = None
        while self._running:
            delay = interval
            try:
                published = await self._flush()
                self.consecutive_failures = 0
                # getattr: a publisher stand-in need not have the attribute.
                if published == 0 and getattr(self._publisher, "last_flush_send_failed", False) is True:
                    send_failures += 1
                    delay = min(interval * 2 ** min(send_failures - 1, 30), send_backoff_cap)
                elif published > 0 or getattr(self._publisher, "retries_paused", False) is not True:
                    send_failures = 0
                if published > 0:
                    logger.debug("Outbox flush completed", published=published)
            except (Exception, asyncio.CancelledError) as e:
                if isinstance(e, asyncio.CancelledError) and _cancel_requested():
                    raise  # stop(), and not a client that raised it by itself
                self.consecutive_failures += 1
                failures = self.consecutive_failures
                # The exponent is bounded so a long outage cannot overflow the float.
                delay = min(interval * 2 ** min(failures - 1, 30), backoff_cap)
                now = time.monotonic()
                if last_logged is None or now - last_logged >= POLL_ERROR_LOG_INTERVAL_SECONDS:
                    # Type only: a driver message can quote an event payload (PHI).
                    logger.error(
                        "Outbox poll error",
                        error_type=type(e).__name__,
                        consecutive_failures=failures,
                        suppressed=suppressed,
                        retry_in_seconds=delay,
                    )
                    last_logged, suppressed = now, 0
                else:
                    suppressed += 1
            try:
                await asyncio.wait_for(self._stopping.wait(), timeout=delay)
            except TimeoutError:
                pass


def _require_durable(
    use_mock: bool, use_outbox: bool, outbox_store: Any, dlq_store: Any, postgres_pool: Any
) -> None:
    """Refuse a publisher that could lose an event (MVP-052); called in staging and production."""
    from .dead_letter import DeadLetterStore

    if use_mock:
        raise EventPlaneConfigError("a mock Kafka producer is not allowed in staging and production")
    if not use_outbox:
        raise EventPlaneConfigError("staging and production publish through the outbox only")
    for name, store, in_memory in (("event outbox", outbox_store, InMemoryOutboxStore),
                                   ("dead-letter store", dlq_store, DeadLetterStore)):
        if isinstance(store, in_memory) or (store is None and postgres_pool is None):
            raise EventPlaneConfigError(
                f"postgres_pool is required for the {name} in staging and production: "
                "events kept in memory are lost on restart"
            )


def create_publisher(
    kafka_settings: KafkaSettings | None = None,
    producer_settings: ProducerSettings | None = None,
    outbox_store: OutboxStore | None = None,
    use_outbox: bool = True,
    use_mock: bool = False,
    postgres_pool: Any = None,
    dlq_store: Any = None,
    source_service: str | None = None,
) -> EventPublisher:
    """Factory function to create event publisher.

    Args:
        kafka_settings: Kafka connection settings.
        producer_settings: Producer tuning settings.
        outbox_store: Explicit outbox store override.
        use_outbox: Whether to use outbox pattern.
        use_mock: Use mock producer (for testing).
        postgres_pool: asyncpg connection pool. When provided and no explicit
            outbox_store is given, uses PostgresOutboxStore for durable persistence.
            Requires ``source_service``.
        dlq_store: Explicit DLQ store override for the permanent-failure recovery
            path (P1-6). When omitted and ``postgres_pool`` is given, a
            PostgresDLQStore is wired automatically so a permanently-failed event
            lands in a durable, retriable DLQ record instead of a terminal log.
        source_service: The calling service's name (MVP-133). The outbox store
            writes it into every record and claims only that service's records, so
            each service's poller publishes its own outbox rows only. Required with
            ``postgres_pool``; without one it scopes the in-memory store
            (default ``"local"``).

    Raises:
        ValueError: ``postgres_pool`` is given without ``source_service``.
        EventPlaneConfigError: in staging and production (MVP-052), when ``use_mock`` is set or the
            outbox or the dead letters would not be durable.
    """
    if postgres_pool is not None and source_service is None:
        raise ValueError(
            "create_publisher: source_service is required with postgres_pool, so the "
            "service's outbox poller claims only its own event_outbox rows (MVP-133)"
        )
    if is_strict_env():
        _require_durable(use_mock, use_outbox, outbox_store, dlq_store, postgres_pool)
    if use_mock:
        producer: KafkaProducerAdapter = MockKafkaProducerAdapter()
    else:
        producer = AIOKafkaProducerAdapter(
            kafka_settings or KafkaSettings(),
            producer_settings or ProducerSettings(),
        )

    if outbox_store is None and use_outbox:
        if postgres_pool is not None:
            from .postgres_stores import PostgresOutboxStore
            outbox_store = PostgresOutboxStore(postgres_pool, source_service=source_service)
            logger.info("publisher_using_postgres_outbox", source_service=source_service)
        else:
            outbox_store = (
                InMemoryOutboxStore()
                if source_service is None
                else InMemoryOutboxStore(source_service=source_service)
            )
            logger.warning(
                "publisher_using_in_memory_outbox",
                hint="Pass postgres_pool for durable persistence",
            )

    # P1-6: wire a durable DLQ recovery path so a permanently-failed event (e.g. a
    # crisis event) is preserved and retriable, not dropped after the retry budget.
    if dlq_store is None and use_outbox and postgres_pool is not None:
        from .postgres_stores import PostgresDLQStore
        dlq_store = PostgresDLQStore(postgres_pool)
        logger.info("publisher_using_postgres_dlq_recovery")

    return EventPublisher(
        producer, outbox_store, use_outbox, dlq_store=dlq_store, source_service=source_service
    )
