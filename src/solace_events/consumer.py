"""Solace-AI Event Consumer - Consumer group management with offset tracking."""

from __future__ import annotations
import asyncio
import contextlib
import hashlib
import json
import time
from abc import ABC, abstractmethod
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from operator import attrgetter
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Collection, Coroutine, TypeVar
from uuid import UUID
from pydantic import BaseModel, ConfigDict, Field, ValidationError
import structlog

from .config import ConsumerSettings, KafkaSettings, SolaceTopic
from .dead_letter import DeadLetterRecord, DeadLetterStore, DLQStore, payload_event_type
from .errors import MalformedEventError, NonRetryableEventError, safe_error_message
from .metrics import CONSUMER_HANDLER_FAILURES
from .schemas import BaseEvent, deserialize_event

if TYPE_CHECKING:
    from .publisher import IdempotencyStore

logger = structlog.get_logger(__name__)
T = TypeVar("T", bound=BaseEvent)
_R = TypeVar("_R")
EventHandler = Callable[[BaseEvent], Awaitable[None]]
DeadLetterCallback = Callable[[BaseEvent | None, str], Awaitable[None]]

# IF-05 ledger calls (``was_processed`` / ``mark_processed``): one try plus this many quick retries.
_LEDGER_RETRIES = 3
_LEDGER_RETRY_SECONDS = 0.05

# aiokafka retries a commit for as long as the broker is unreachable. Past this bound it counts as failed, so it can
# hold neither its partition nor ``stop()``.
_COMMIT_TIMEOUT_SECONDS = 30.0
# How long ``stop()`` waits for the handler attempts in hand. It must end before the service runtime's 5 s shutdown
# step does, so that the member still commits and leaves its group in order.
_STOP_DRAIN_SECONDS = 4.0
# Bound on closing the aiokafka client, which waits for a silent broker to answer "leave group".
_ADAPTER_STOP_TIMEOUT_SECONDS = 1.0
# Bound on closing the connections of a client whose own stop did not finish (a TLS close waits for the peer).
_CLIENT_CLOSE_TIMEOUT_SECONDS = 1.0
# MVP-353: longest wait for one answer of the broker about offsets.
_LAG_REQUEST_TIMEOUT_MS = 5_000
# How often a client asks the broker for its topics, at the least. A group gets a topic that did not exist when it
# subscribed only then: at aiokafka's 5 minutes, the crisis consumer of a fresh deployment would leave the first events
# unread for that long. The answers also tell an idle client that the broker is still there.
_METADATA_MAX_AGE_MS = 10_000
_POLL_TIMEOUT_MS = 1000
# While partitions are being handled: aiokafka does not wake a waiting poll for records it had already buffered when
# the partition was paused, so a long poll would delay them after the resume.
_BUSY_POLL_TIMEOUT_MS = 100
_POLL_ERROR_PAUSE_SECONDS = 1.0
# WS-06.F9: once every poll has raised for this long, a new client takes over. aiokafka rides out an outage of the broker
# without a poll error, so errors for this long mean that it does not recover. With the time for the handlers in hand it is
# still below ``CONSUMER_POLL_MAX_AGE_SECONDS``.
_POLL_ERRORS_GIVE_UP_SECONDS = 15.0
# Bounds the exponent of the redelivery backoff (a partition can stay uncommittable for days).
_MAX_COUNTED_REDELIVERIES = 32

PartitionKey = tuple[str, int]


class ProcessingStatus(str, Enum):
    """Outcome of ``EventConsumer._process_message`` (IF-05).

    - ``SUCCESS``: every handler ran without error. Committable.
    - ``SKIP``: no handler, an unknown event type or a duplicate. Committable.
    - ``FAILED``: the message is durably dead-lettered. Committable.
    - ``RETRY``: the dead-letter write failed, or ``stop()`` interrupted the retries. NOT committable: the message
      must be redelivered.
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
    # The last poll that raised nothing. The loop survives poll errors, so a live loop task alone does not show that
    # the consumer still reads (WS-06.8 readiness).
    last_poll_at: datetime | None = None
    # The same poll on the monotonic clock: how old it is must not depend on a wall clock that is set (WS-13.F8).
    last_poll_monotonic: float | None = None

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

        Walks contiguous processed offsets from the last commit point (the lowest tracked offset before the first
        commit), never past one still pending. Processed offsets below the commit point are dropped (MVP-265).
        """
        async with self._lock:
            key = (topic, partition)
            if key not in self._pending:
                return None
            pending = self._pending[key]
            processed = self._processed[key]
            pending.discard(offset)
            if not pending:
                committable = self._max_offset.get(key, offset) + 1
                self._offsets[key] = self._min_offset[key] = committable
                processed.clear()
                return committable
            start = self._offsets.get(key, self._min_offset[key])
            if offset >= start:  # a redelivery below the commit point is already covered by it
                processed.add(offset)
            cursor = start
            while cursor in processed:
                cursor += 1
            # A redelivered offset is pending again, possibly below ``start``.
            cursor = min(cursor, min(pending))
            if cursor <= start:
                return None
            processed.difference_update(range(start, cursor))
            self._offsets[key] = self._min_offset[key] = cursor
            return cursor

    async def get_committed(self, topic: str, partition: int) -> int | None:
        """Get last committed offset for partition."""
        async with self._lock:
            return self._offsets.get((topic, partition))

    def get_all_committed(self) -> dict[tuple[str, int], int]:
        """Get all committed offsets."""
        return self._offsets.copy()


class KafkaClientDeadError(Exception):
    """The aiokafka client does not recover any more: only a new one helps (WS-06.F9). It quotes no address.

    ``part`` is the background task that ended, or "poll" when every poll raises.
    """

    def __init__(self, part: str, error_type: str) -> None:
        super().__init__(f"{part}: {error_type}")
        self.part, self.error_type = part, error_type


class NoBrokerKnownError(ConnectionError):
    """The broker answered, but named no broker, itself included: it is still booting."""


# The tasks that an aiokafka client needs for as long as it is open. It never starts one of them again, and says so at best
# with an error of every later call. test_ws06_f9_dead_kafka_client.py holds the names to the installed version.
_CONSUMER_TASKS = {"group": "_coordinator._coordination_task", "fetch": "_fetcher.error_future",
                  "metadata": "_client._sync_task"}
_PRODUCER_TASKS = {"sender": "_sender.sender_task", "metadata": "client._sync_task"}


def _client_background(client: Any, names: dict[str, str]) -> dict[str, asyncio.Task[Any]]:
    """The background tasks of a started client. One that is not found is not watched: the consumer still has to run."""
    background = {}
    for part, name in names.items():
        try:
            task = attrgetter(name)(client)
        except AttributeError:
            task = None
        if task is None:
            logger.warning("kafka_client_task_not_watched", client_part=part)
        else:
            background[part] = task
    return background


def _dead_client_error(background: dict[str, asyncio.Task[Any]]) -> KafkaClientDeadError | None:
    """Why the client cannot recover, or None while all its background tasks run."""
    for part, task in background.items():
        if task.done():
            error = None if task.cancelled() else task.exception()
            # aiokafka wraps what happened in a KafkaError.
            return KafkaClientDeadError(part, type(error.__cause__ or error).__name__ if error else "TaskEnded")
    return None


def _require_known_broker(client: Any) -> None:
    """Refuse an ``AIOKafkaClient`` that started without learning a broker.

    Its consumer ends its group task at the first look for the coordinator, and its producer has nobody to ask once the
    connection it started on is gone. A client that knows a broker never forgets the last one.
    """
    if not client.cluster.brokers():
        raise NoBrokerKnownError("the broker's metadata has no broker yet")


async def _close_client(client: Any) -> None:
    """Close an ``AIOKafkaClient``. Its own ``close()`` raises before the connections when its metadata task has died."""
    try:
        await client.close()
    except Exception:
        for connection in list(client._conns.values()):
            connection.close()


_kafka_client: ContextVar[object] = ContextVar("solace_events_kafka_client", default=None)
# Clean-ups in progress: the event loop itself keeps only weak references.
_client_cleanups: set[asyncio.Task[None]] = set()


class _KafkaClientTasks:
    """Runs the calls that start and stop one aiokafka client, and ends every task they led to.

    aiokafka's own ``stop()`` waits for the broker, and when it is cut short it leaves tasks running, some of which
    only a local variable knows. A task inherits the context of the task that created it, so a mark there finds all.
    """

    def __init__(self) -> None:
        self._context = copy_context()
        self._context.run(_kafka_client.set, self)

    async def run(self, call: Coroutine[Any, Any, _R]) -> _R:
        """Await a call into the client whose tasks belong to it."""
        return await asyncio.create_task(call, context=self._context)

    async def stop(
        self, stop: Coroutine[Any, Any, None], close: Callable[[], Awaitable[None]], timeout: float
    ) -> bool:
        """Await the client's own ``stop``, then end what it left running, also when this call is cancelled.

        Unless ``stop`` succeeded within ``timeout``, ``close`` closes the connections. Its error is raised. Returns
        False when it did not finish.
        """
        stopping = asyncio.create_task(stop, context=self._context)
        try:
            await asyncio.wait({stopping}, timeout=timeout)
        finally:
            finished = stopping.done() and not stopping.cancelled()
            stopped = finished and stopping.exception() is None
            cleanup = asyncio.create_task(self._clean_up(None if stopped else close))
            _client_cleanups.add(cleanup)
            cleanup.add_done_callback(_client_cleanups.discard)
            await asyncio.shield(cleanup)  # a second cancellation must not cut the clean-up off
        if finished:
            stopping.result()
        return finished

    async def _clean_up(self, close: Callable[[], Awaitable[None]] | None) -> None:
        for _ in range(20):  # some tasks wait for another one, or swallow a cancellation
            tasks = [task for task in asyncio.all_tasks() if task.get_context().get(_kafka_client) is self]
            if not tasks:
                break
            for task in tasks:
                task.cancel()
            await _wait_quietly(tasks, timeout=0.05)
        else:
            logger.error("kafka_client_tasks_left_running", count=len(tasks))
        if close is not None:
            closing = asyncio.ensure_future(close())
            await _wait_quietly([closing], timeout=_CLIENT_CLOSE_TIMEOUT_SECONDS)
            closing.cancel()


async def _wait_quietly(tasks: list[asyncio.Future[Any]], timeout: float) -> None:
    """Wait for ``tasks``. Their errors are dropped here, or asyncio would log them with the broker's address."""
    done, _ = await asyncio.wait(tasks, timeout=timeout)
    for task in done:
        if not task.cancelled():
            task.exception()


def _broker_silent_seconds(client: Any) -> float:
    """How long ago any broker last answered this aiokafka client.

    The client asks for metadata every ``_METADATA_MAX_AGE_MS``, also when it is idle. That answer alone is not enough:
    in a cluster, one dead broker can hold the request up for a minute, while the other brokers go on answering the
    fetches, heartbeats and sends.
    """
    # ``abs``: after the clock was set back, the time of the last answer lies in the future until the next one.
    metadata_age = abs(time.time() - client.cluster._last_successful_refresh_ms / 1000)
    # A connection is in ``_conns`` only once its broker has answered, and only answers move ``_last_action``.
    now = time.monotonic()
    return min([metadata_age, *(now - conn._last_action for conn in list(client._conns.values()))])


class ConsumerLagReader:
    """Reads from the broker how far consumer groups are behind (MVP-353), as an async context manager.

    Every partition of a topic counts, whether or not a consumer holds it, so a group whose members are down, stuck or
    without partitions still shows its backlog. It opens two short-lived clients, because aiokafka's admin client
    cannot read the ends of a partition. Neither is a member of a group, and nothing here commits or creates a topic.
    """

    def __init__(self, kafka_settings: KafkaSettings) -> None:
        self._kafka_settings = kafka_settings
        self._partitions: dict[str, list[Any]] = {}

    async def __aenter__(self) -> ConsumerLagReader:
        from aiokafka import AIOKafkaConsumer, TopicPartition
        from aiokafka.admin import AIOKafkaAdminClient

        params = self._kafka_settings.get_connection_params()
        params["request_timeout_ms"] = min(params["request_timeout_ms"], _LAG_REQUEST_TIMEOUT_MS)
        self._tasks = _KafkaClientTasks()
        self._admin = AIOKafkaAdminClient(**params)
        # Without a group id: with one it would join the group and take partitions from the consumer it watches.
        self._offsets = AIOKafkaConsumer(**params, group_id=None, enable_auto_commit=False)
        try:
            await self._tasks.run(self._admin.start())
            await self._tasks.run(self._offsets.start())
            # All topics, never one by name: a broker with auto-creation makes a topic it is asked about, and the
            # crisis topic would get one partition and the default retention.
            for topic in await self._tasks.run(self._admin.describe_topics()):
                self._partitions[topic["topic"]] = [
                    TopicPartition(topic["topic"], partition["partition"]) for partition in topic["partitions"]]
        except BaseException:
            await self._close()
            raise
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self._close()

    async def _close(self) -> None:
        async def stop() -> None:
            await self._offsets.stop()
            await self._admin.close()

        async def close_connections() -> None:
            await asyncio.gather(self._offsets._client.close(), self._admin._client.close())

        with contextlib.suppress(Exception):  # the values are read, or the first error is on its way up
            await self._tasks.stop(stop(), close_connections, _ADAPTER_STOP_TIMEOUT_SECONDS)

    async def lag(self, group_id: str, topics: Collection[str]) -> dict[str, int]:
        """Per topic, the messages the group has not committed. A topic that does not exist is left out.

        Raises when the broker does not answer for every partition.
        """
        partitions = [tp for topic in topics for tp in self._partitions.get(topic, ())]
        if not partitions:
            return {}
        # The ends before the commits: a message that arrives in between, and is handled at once, is no lag.
        ends = await self._tasks.run(self._offsets.end_offsets(partitions))
        commits = await self._tasks.run(self._admin.list_consumer_group_offsets(group_id, partitions=partitions))
        # A partition without a commit is answered with -1. aiokafka drops an error of the whole group (the broker is
        # still loading its offsets), and the answer is then empty: taken for "no commit", the whole topic would count.
        if any(tp not in ends or tp not in commits for tp in partitions):
            raise RuntimeError("the broker did not give the offsets of every partition")
        uncommitted = [tp for tp in partitions if commits[tp].offset < 0]
        starts = await self._tasks.run(self._offsets.beginning_offsets(uncommitted)) if uncommitted else {}
        lag = dict.fromkeys((tp.topic for tp in partitions), 0)
        for tp in partitions:
            lag[tp.topic] += max(ends[tp] - (starts[tp] if commits[tp].offset < 0 else commits[tp].offset), 0)
        return lag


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

    def unknown_topics(self, topics: list[str]) -> list[str]:
        """The ``topics`` the consumer cannot read because it knows no partition of them (yet)."""
        return []

    def broker_silent_seconds(self) -> float:
        """How long no broker has answered; under about 10 while one is there. ``poll`` does not show an outage."""
        return 0.0

    async def lag(self) -> dict[str, int]:
        """Per subscribed topic, the messages the consumer group has not committed yet."""
        raise NotImplementedError(f"{type(self).__name__} does not implement lag")

    async def seek(self, topic: str, partition: int, offset: int) -> None:
        """Make ``offset`` the next message ``poll`` returns for the partition."""
        raise NotImplementedError(f"{type(self).__name__} does not implement seek")

    async def pause(self, topic: str, partition: int) -> None:
        """Stop ``poll`` returning the partition's messages until ``resume``."""
        raise NotImplementedError(f"{type(self).__name__} does not implement pause")

    async def resume(self, topic: str, partition: int) -> None:
        """Let ``poll`` return the partition's messages again."""
        raise NotImplementedError(f"{type(self).__name__} does not implement resume")


class AIOKafkaConsumerAdapter(KafkaConsumerAdapter):
    """aiokafka consumer implementation."""

    def __init__(
        self, kafka_settings: KafkaSettings, consumer_settings: ConsumerSettings
    ) -> None:
        self._kafka_settings = kafka_settings
        self._consumer_settings = consumer_settings
        self._consumer: Any = None
        self._client_tasks: Any = None  # of the current client, never of the one before it
        self._background: dict[str, asyncio.Task[Any]] = {}  # what it cannot work without (WS-06.F9)
        self._topics: list[str] = []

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
        params["metadata_max_age_ms"] = min(params["metadata_max_age_ms"], _METADATA_MAX_AGE_MS)
        self._consumer = AIOKafkaConsumer(**params)
        self._client_tasks = _KafkaClientTasks()
        try:
            await self._client_tasks.run(self._consumer.start())
            _require_known_broker(self._consumer._client)
            self._background = _client_background(self._consumer, _CONSUMER_TASKS)
        except BaseException:  # a retried start must not leak one client per attempt
            with contextlib.suppress(Exception):  # nor hide why it ended, least of all a cancellation
                await self.stop()
            raise
        logger.info("Kafka consumer started", group_id=self._consumer_settings.group_id)

    async def stop(self) -> None:
        """Stop the consumer. A broker that does not answer cannot hold it up."""
        consumer, self._consumer = self._consumer, None
        self._background = {}
        if not consumer:
            return
        if not await self._client_tasks.stop(
            consumer.stop(), lambda: _close_client(consumer._client), _ADAPTER_STOP_TIMEOUT_SECONDS
        ):  # the group drops this member when its session times out
            logger.warning("kafka_consumer_stop_timed_out", group_id=self._consumer_settings.group_id)
        logger.info("Kafka consumer stopped")

    async def subscribe(self, topics: list[str]) -> None:
        """Subscribe to topics."""
        self._topics = list(topics)
        if self._consumer:
            self._consumer.subscribe(topics)
            logger.info("Subscribed to topics", topics=topics)

    def unknown_topics(self, topics: list[str]) -> list[str]:
        """The ``topics`` without a known partition: not created yet, or the client is not connected."""
        return [t for t in topics if not self._consumer or not self._consumer.partitions_for_topic(t)]

    def broker_silent_seconds(self) -> float:
        """How long no broker has answered; infinite without a client."""
        return _broker_silent_seconds(self._consumer._client) if self._consumer else float("inf")

    async def lag(self) -> dict[str, int]:
        """The group's lag as the broker knows it, not only on the partitions of this member (see ``ConsumerLagReader``).

        A topic that does not exist is left out.
        """
        async with ConsumerLagReader(self._kafka_settings) as reader:
            return await reader.lag(self._consumer_settings.group_id, self._topics)

    async def poll(
        self, timeout_ms: int = 1000
    ) -> list[tuple[str, int, int, Any]]:
        """Poll for messages. Each value is the record's raw bytes (``None`` for a tombstone).

        Raises ``KafkaClientDeadError`` as soon as a background task of the client has ended, also while the poll waits:
        a client without its fetcher answers every poll with no messages, and one without its metadata task can wait
        for ever.
        """
        if not self._consumer:
            return []
        messages: list[tuple[str, int, int, Any]] = []
        fetching = asyncio.ensure_future(self._consumer.getmany(
            timeout_ms=timeout_ms, max_records=self._consumer_settings.max_poll_records
        ))
        try:
            await asyncio.wait({fetching, *self._background.values()}, return_when=asyncio.FIRST_COMPLETED)
            dead = _dead_client_error(self._background)
            if dead is not None:
                raise dead
            data = fetching.result()
        finally:
            fetching.cancel()
            await _wait_quietly([fetching], timeout=1.0)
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

    async def seek(self, topic: str, partition: int, offset: int) -> None:
        """Rewind the partition. Raises when it is not assigned to this member."""
        from aiokafka import TopicPartition

        self._consumer.seek(TopicPartition(topic, partition), offset)

    async def pause(self, topic: str, partition: int) -> None:
        """Pause fetching the partition. Raises when it is not assigned to this member."""
        from aiokafka import TopicPartition

        self._consumer.pause(TopicPartition(topic, partition))

    async def resume(self, topic: str, partition: int) -> None:
        """Resume fetching the partition. Raises when it is not assigned to this member."""
        from aiokafka import TopicPartition

        self._consumer.resume(TopicPartition(topic, partition))


class MockKafkaConsumerAdapter(KafkaConsumerAdapter):
    """Mock consumer for testing without Kafka."""

    def __init__(self) -> None:
        self._messages: list[tuple[str, int, int, dict[str, Any]]] = []
        self._subscribed_topics: list[str] = []
        self._committed_offsets: dict[tuple[str, int], int] = {}
        self._started = False
        self._next_index: dict[tuple[str, int], int] = {}  # per partition: first queue index not yet polled
        self._paused: set[tuple[str, int]] = set()
        self._wake = asyncio.Event()  # ends a waiting poll early when messages may have become available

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
        self._wake = asyncio.Event()
        messages: list[tuple[str, int, int, dict[str, Any]]] = []
        for index, message in enumerate(self._messages if self._started else []):
            key = message[:2]
            if key in self._paused or index < self._next_index.get(key, 0):
                continue
            messages.append(message)
            self._next_index[key] = index + 1
            if len(messages) == 10:
                break
        if not messages:
            try:
                await asyncio.wait_for(self._wake.wait(), timeout_ms / 1000)
            except TimeoutError:
                pass
        return messages

    async def commit(self, offsets: dict[tuple[str, int], int]) -> None:
        self._committed_offsets.update(offsets)
        logger.debug("Mock offsets committed", count=len(offsets))

    async def seek(self, topic: str, partition: int, offset: int) -> None:
        self._next_index[(topic, partition)] = next(
            (index for index, message in enumerate(self._messages)
             if message[:2] == (topic, partition) and message[2] >= offset),
            len(self._messages),
        )
        self._wake.set()

    async def pause(self, topic: str, partition: int) -> None:
        self._paused.add((topic, partition))

    async def resume(self, topic: str, partition: int) -> None:
        self._paused.discard((topic, partition))
        self._wake.set()

    def add_message(
        self, topic: str, partition: int, offset: int, value: dict[str, Any]
    ) -> None:
        """Add message to mock queue."""
        self._messages.append((topic, partition, offset, value))
        self._wake.set()

    async def lag(self) -> dict[str, int]:
        """Per subscribed topic, the queued messages that are not committed."""
        lag = dict.fromkeys(self._subscribed_topics, 0)
        for topic, partition, offset, _ in self._messages:
            if topic in lag and offset >= self._committed_offsets.get((topic, partition), 0):
                lag[topic] += 1
        return lag

    def get_committed_offsets(self) -> dict[tuple[str, int], int]:
        """Get committed offsets."""
        return self._committed_offsets.copy()

    def clear(self) -> None:
        """Clear all messages and reset state."""
        self._messages.clear()
        self._committed_offsets.clear()
        self._next_index.clear()
        self._paused.clear()


@dataclass(eq=False)
class _PartitionWorker:
    """One partition's polled batch, handled in offset order by its own task."""

    key: PartitionKey
    messages: list[tuple[int, Any]]
    next_offset: int = field(init=False)  # the first offset without a confirmed commit
    busy: bool = False  # a message is being handled or committed right now
    # Set when the partition was polled again while this worker ran: it was reassigned to us (a rebalance drops the
    # pause) and restarts at this offset. The new messages were dropped, so the worker has to seek.
    refetched_from: int | None = None
    task: asyncio.Task[None] = field(init=False)

    def __post_init__(self) -> None:
        self.next_offset = self.messages[0][0]

    def covers_restart(self, next_offset: int) -> bool:
        """False when the partition restarts outside what this worker handled: another member (or an offset reset)
        moved its committed offset, and a commit of ours would overwrite it."""
        return self.refetched_from is None or self.messages[0][0] <= self.refetched_from <= next_offset

    def take_rewind_target(self) -> int:
        """The offset the partition has to be sought to: the first uncommitted one, or the restart when we do not
        cover it. Clears ``refetched_from``, so a later value means another reassignment."""
        restart, covered = self.refetched_from, self.covers_restart(self.next_offset)
        self.refetched_from = None
        return self.next_offset if restart is None or covered else restart


def _cancel_requested() -> bool:
    """True when somebody cancelled the current task; False for a CancelledError that a callee raised on its own."""
    task = asyncio.current_task()
    return task is not None and task.cancelling() > 0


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

    ``consume_loop`` guarantees:

    - Each partition with polled messages gets one worker, which handles them in offset order and commits each one
      on its own. The partition is paused meanwhile and the others are still polled, so a retried message holds up
      only its own partition. At most ``max_inflight_partitions`` messages (one per partition) are handled at once.
    - A Kafka client that cannot recover ends it with ``KafkaClientDeadError``; ``start()`` then makes a new one. The
      handler attempts in hand get the same time as at ``stop()``. What is not committed by then is redelivered.
    - After a ``RETRY`` or a failed commit the partition is sought back to its first uncommitted offset and resumed
      after the retry backoff. No later message of the partition is committed first: redelivery, never loss.
    - ``stop()`` lets the handler attempts in hand finish, for at most 4 s, and commits the messages that succeeded.
      It interrupts the retry backoff and starts no new attempt: such a message is neither committed nor
      dead-lettered, so it is redelivered. Cancelling the loop task (or ``stop()`` itself) abandons every message
      in hand the same way.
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
        max_inflight_partitions: int = 16,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if max_inflight_partitions < 1:
            raise ValueError("max_inflight_partitions must be at least 1")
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
        self._max_inflight_partitions = max_inflight_partitions
        self._slots = asyncio.Semaphore(max_inflight_partitions)
        self._workers: dict[PartitionKey, _PartitionWorker] = {}
        # Offsets of handled messages whose commit has no answer yet; empty unless a commit was cut off.
        self._unconfirmed: dict[PartitionKey, int] = {}
        self._redeliveries: dict[PartitionKey, int] = {}  # consecutive seek-backs, for the backoff
        self._metrics = ConsumerMetrics()
        self._running = False
        self._stopping = asyncio.Event()
        self._topics: list[str] = []
        self._loop_task: asyncio.Task[None] | None = None
        self._poll_task: asyncio.Task[list[tuple[str, int, int, Any]]] | None = None
        self._last_commit = time.monotonic()
        self._polls_fail_since: float | None = None  # the first error since the last good poll
        self._first_poll_monotonic: float | None = None  # the first good poll of the client of the moment
        self._dead_letter_handler: DeadLetterCallback | None = None

    @property
    def metrics(self) -> ConsumerMetrics:
        """Get consumer metrics."""
        return self._metrics

    def unknown_topics(self) -> list[str]:
        """The subscribed topics that cannot be read yet, because the broker has shown no partition of them."""
        return self._consumer.unknown_topics(self._topics)

    def broker_silent_seconds(self) -> float:
        """How long no broker has answered. ``metrics.last_poll_at`` moves on during an outage."""
        return self._consumer.broker_silent_seconds()

    def polled_well_seconds(self) -> float:
        """How long after its first good poll the client of the moment had its last one. Errors since do not count."""
        first, last = self._first_poll_monotonic, self._metrics.last_poll_monotonic
        return 0.0 if first is None or last is None else last - first

    async def lag(self) -> dict[str, int]:
        """Per topic, the messages the group has not committed yet; their sum goes to ``metrics.current_lag``."""
        lag = await self._consumer.lag()
        self._metrics.current_lag = sum(lag.values())
        return lag

    def register_handler(self, event_type: str, handler: EventHandler) -> None:
        """Register handler for specific event type."""
        if event_type not in self._handlers:
            self._handlers[event_type] = []
        self._handlers[event_type].append(handler)
        # At 0 from the start: increase() misses the first failure of a series that is born at 1.
        CONSUMER_HANDLER_FAILURES.labels(group=self._consumer_group, event_type=event_type)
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
        try:
            await self._consumer.subscribe(topic_names)
        except BaseException:
            await self._consumer.stop()
            raise
        self._topics = topic_names
        self._polls_fail_since = self._first_poll_monotonic = None
        self._stopping.clear()
        self._running = True
        logger.info("Event consumer started", topics=topic_names)

    async def add_topics(self, topics: list[str] | list[SolaceTopic]) -> None:
        """Consume more topics with a started consumer: subscribe to the union, which rebalances the group."""
        if not self._running:
            raise RuntimeError("add_topics needs a started consumer")
        names = [t.value if isinstance(t, SolaceTopic) else t for t in topics]
        union = list(dict.fromkeys([*self._topics, *names]))
        if union != self._topics:
            await self._consumer.subscribe(union)
            self._topics = union

    async def stop(self) -> None:
        """Stop polling, let the handler attempts in hand finish (see the class docstring), then close the adapter.

        The adapter is closed even when the final commit fails or ``stop()`` is cancelled.
        """
        self._running = False
        self._stopping.set()
        if self._poll_task is not None:
            self._poll_task.cancel()
        loop_task, self._loop_task = self._loop_task, None
        try:
            if loop_task is not None and not loop_task.done():
                try:
                    _, unfinished = await asyncio.wait({loop_task}, timeout=_STOP_DRAIN_SECONDS)
                except asyncio.CancelledError:
                    loop_task.cancel()
                    await asyncio.wait({loop_task})
                    raise
                if unfinished:
                    logger.warning("consumer_stop_abandons_running_handlers", consumer_group=self._consumer_group)
                    loop_task.cancel()
                    await asyncio.wait({loop_task})
            await self._commit_offsets()
        finally:
            await self._consumer.stop()
        logger.info("Event consumer stopped")

    async def consume_loop(self) -> None:
        """Poll, and hand each partition's messages to its own worker, until ``stop()``. See the class docstring.

        Raises:
            KafkaClientDeadError: the client has to be replaced; ``stop()`` and ``start()`` do that.
        """
        self._loop_task = asyncio.current_task()
        try:
            while self._running:
                self._poll_task = asyncio.create_task(self._poll())
                try:
                    messages = await self._poll_task
                except asyncio.CancelledError:
                    if _cancel_requested():
                        raise
                    continue  # stop() cancelled the poll
                except KafkaClientDeadError:
                    await self._finish_before_restart()
                    raise
                if self._running:
                    await self._dispatch(messages)
                    await self._maybe_commit_periodic()
            await self._finish_workers(abandon=False)
        finally:
            await self._finish_workers(abandon=True)

    async def _finish_before_restart(self) -> None:
        """Let the handler attempts in hand end as at ``stop()``: the next client gets what they did not commit."""
        self._running = False
        self._stopping.set()
        try:
            await asyncio.wait_for(self._finish_workers(abandon=False), timeout=_STOP_DRAIN_SECONDS)
        except TimeoutError:
            logger.warning("consumer_restart_abandons_running_handlers", consumer_group=self._consumer_group)
            await self._finish_workers(abandon=True)
        self._unconfirmed.clear()  # a commit through the dead client could take another 30 s

    async def _poll(self) -> list[tuple[str, int, int, Any]]:
        """One poll. An error is logged and answered with no messages after a pause.

        It ends the loop only when the client is dead, or no poll was good for ``_POLL_ERRORS_GIVE_UP_SECONDS``.
        """
        try:
            messages = await self._consumer.poll(
                timeout_ms=_BUSY_POLL_TIMEOUT_MS if self._workers else _POLL_TIMEOUT_MS
            )
            self._metrics.last_poll_at = datetime.now(timezone.utc)
            self._metrics.last_poll_monotonic = time.monotonic()
            if self._first_poll_monotonic is None:
                self._first_poll_monotonic = self._metrics.last_poll_monotonic
            self._polls_fail_since = None
            return messages
        except KafkaClientDeadError:
            raise
        except asyncio.CancelledError:
            if _cancel_requested():
                raise
            error_type = "CancelledError"
        except Exception as exc:
            error_type = type(exc).__name__
        logger.error("consumer_poll_failed", error_type=error_type, consumer_group=self._consumer_group)
        now = time.monotonic()
        if self._polls_fail_since is None:
            self._polls_fail_since = now
        elif now - self._polls_fail_since >= _POLL_ERRORS_GIVE_UP_SECONDS:
            raise KafkaClientDeadError("poll", error_type)
        await asyncio.sleep(_POLL_ERROR_PAUSE_SECONDS)
        return []

    async def _dispatch(self, messages: list[tuple[str, int, int, Any]]) -> None:
        """Pause each polled partition and start its worker."""
        batches: dict[PartitionKey, list[tuple[int, Any]]] = {}
        for topic, partition, offset, value in messages:
            batches.setdefault((topic, partition), []).append((offset, value))
        for key, batch in batches.items():
            try:
                await self._consumer.pause(*key)
            except NotImplementedError:
                raise  # without pause and seek a message could be lost: refuse to consume
            except Exception as exc:  # revoked since the poll: the commit fails too, and the new owner redelivers
                logger.warning("partition_pause_failed", error_type=type(exc).__name__, **self._log_key(key))
            worker = self._workers.get(key)
            if worker is None:
                worker = self._workers[key] = _PartitionWorker(key, batch)
                worker.task = asyncio.create_task(self._run_worker(worker))
                continue
            restart = batch[0][0]
            worker.refetched_from = (
                restart if worker.refetched_from is None else min(restart, worker.refetched_from)
            )
            logger.info("partition_reassigned_while_handling", offset=restart, **self._log_key(key))

    async def _finish_workers(self, *, abandon: bool) -> None:
        """Wait for every worker to end. A worker with a message in hand finishes it unless ``abandon`` is set."""
        workers = list(self._workers.values())
        for worker in workers:
            if abandon or not worker.busy:
                worker.task.cancel()
        if workers:
            await asyncio.wait([worker.task for worker in workers])
        self._workers.clear()

    async def _run_worker(self, worker: _PartitionWorker) -> None:
        """Handle the worker's batch, seek back when it was not completed, then resume the partition."""
        try:
            resumable = await self._run_batch(worker)
        finally:
            # Before the resume: messages polled from here on belong to a new worker.
            self._workers.pop(worker.key, None)
        if resumable:
            try:
                await self._consumer.resume(*worker.key)
            except Exception as exc:  # revoked: a later assignment starts unpaused
                logger.warning("partition_resume_failed", error_type=type(exc).__name__, **self._log_key(worker.key))

    async def _run_batch(self, worker: _PartitionWorker) -> bool:
        """True when the partition's position is right again, so that it can be resumed."""
        try:
            completed = await self._handle_messages(worker)
        except asyncio.CancelledError:
            if _cancel_requested():
                raise
            completed = False
        if not self._running:
            return False
        if not completed and worker.refetched_from is None:
            count = min(self._redeliveries.get(worker.key, 0) + 1, _MAX_COUNTED_REDELIVERIES)
            self._redeliveries[worker.key] = count
            if not await self._sleep_unless_stopping(self._backoff_seconds(count)):
                return False
        if completed and worker.refetched_from is None:
            return True
        while True:
            sought = await self._seek_back(worker.key, worker.take_rewind_target())
            if worker.refetched_from is None:
                return sought

    async def _handle_messages(self, worker: _PartitionWorker) -> bool:
        """Handle and commit the batch message by message. False when it was not completed."""
        for offset, value in worker.messages:
            # One slot per message, not per batch: with every slot taken, a waiting partition gets the next free one.
            async with self._slots:
                if not self._running or worker.refetched_from is not None:
                    return False
                worker.busy = True
                try:
                    if not await self._handle_and_commit(worker, offset, value):
                        return False
                finally:
                    worker.busy = False
        return True

    async def _handle_and_commit(self, worker: _PartitionWorker, offset: int, value: Any) -> bool:
        """Process one message and commit ``offset + 1``. False when the message has to be redelivered."""
        topic, partition = worker.key
        try:
            result = await self._process_message(topic, partition, offset, value)
        except Exception as exc:  # not a handler error: those are retried and dead-lettered inside
            logger.error("message_processing_error", error_type=type(exc).__name__, offset=offset,
                         **self._log_key(worker.key))
            result = await self._dead_letter(
                {"topic": topic, "partition": partition, "offset": offset},
                value=value, event=None, error=exc, attempts=0, retriable=True,
            )
        if result.status == ProcessingStatus.RETRY or not worker.covers_restart(offset + 1):
            return False
        self._unconfirmed[worker.key] = offset + 1
        try:
            await self._maybe_commit({worker.key: offset + 1})
        except Exception as exc:  # a rebalance (CommitFailedError), a broker error or no answer in time
            self._unconfirmed.pop(worker.key, None)
            logger.warning("offset_commit_failed_message_will_be_redelivered", error_type=type(exc).__name__,
                           offset=offset, **self._log_key(worker.key))
            return False
        self._unconfirmed.pop(worker.key, None)
        self._redeliveries.pop(worker.key, None)
        worker.next_offset = offset + 1
        return True

    async def _seek_back(self, key: PartitionKey, offset: int) -> bool:
        """Rewind the partition. On failure it must stay paused: resuming would skip the uncommitted message."""
        try:
            await self._consumer.seek(*key, offset)
        except Exception as exc:  # aiokafka: not assigned any more, so the next owner starts at the committed offset
            logger.error("partition_seek_back_failed", error_type=type(exc).__name__, offset=offset,
                         **self._log_key(key))
            return False
        logger.info("partition_sought_back", offset=offset, **self._log_key(key))
        return True

    def _log_key(self, key: PartitionKey) -> dict[str, Any]:
        return {"topic": key[0], "partition": key[1], "consumer_group": self._consumer_group}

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
        # The type of the validated event, never the text the producer sent.
        failures = CONSUMER_HANDLER_FAILURES.labels(group=self._consumer_group, event_type=event.event_type)
        for attempt in range(1, self._max_attempts + 1):
            try:
                await asyncio.wait_for(self._run_handlers(handlers, event), timeout=self._handler_timeout_seconds)
            except NonRetryableEventError as exc:
                failures.inc()
                logger.error("event_handler_rejected", attempt=attempt, error_type=type(exc).__name__, **log_ctx)
                return await self._dead_letter(
                    coords, value=payload, event=event, error=exc, attempts=attempt, retriable=False
                )
            except Exception as exc:  # IF-05: any other handler error is retried in place
                last_error = exc
                failures.inc()
                logger.warning(
                    "event_handler_attempt_failed", attempt=attempt, max_attempts=self._max_attempts,
                    error_type=type(exc).__name__, **log_ctx,
                )
                if attempt < self._max_attempts:
                    self._metrics.record_retry()
                    if not await self._sleep_unless_stopping(self._backoff_seconds(attempt)):
                        logger.warning("event_retries_interrupted_by_stop", attempt=attempt, **log_ctx)
                        return ProcessingResult(
                            status=ProcessingStatus.RETRY, event_id=event_id, error=safe_error_message(exc)
                        )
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
            try:
                await handler(event)
            except asyncio.CancelledError:
                if _cancel_requested():  # the attempt timed out or the consumer is stopping
                    raise
                raise RuntimeError("handler raised CancelledError without being cancelled") from None

    def _backoff_seconds(self, failed_attempt: int) -> float:
        """Wait after failed attempt *n*: ``min(base * 2 ** (n - 1), max)``."""
        return min(self._retry_base_seconds * 2 ** (failed_attempt - 1), self._retry_max_seconds)

    async def _sleep_unless_stopping(self, seconds: float) -> bool:
        """Wait for a backoff. False when ``stop()`` was called before it ended."""
        if self._stopping.is_set():
            return False
        waits = {asyncio.ensure_future(self._sleep(seconds)), asyncio.ensure_future(self._stopping.wait())}
        try:
            await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for wait in waits:
                wait.cancel()
        return not self._stopping.is_set()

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
        # An unreadable message on the crisis topic may be a crisis nobody is paged for: a human has to look.
        unread_crisis = event is None and topic == SolaceTopic.SAFETY.value
        (logger.critical if unread_crisis else logger.error)(
            "event_dead_lettered", dlq_record_id=str(record.id), **log_ctx
        )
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
        """Commit offsets if any, within ``_COMMIT_TIMEOUT_SECONDS``."""
        if offsets:
            await asyncio.wait_for(self._consumer.commit(offsets), timeout=_COMMIT_TIMEOUT_SECONDS)

    async def _maybe_commit_periodic(self) -> None:
        """Every ``commit_interval_ms``, commit what a cut-off commit left unconfirmed."""
        now = time.monotonic()
        elapsed = (now - self._last_commit) * 1000
        if elapsed >= self._commit_interval_ms:
            self._last_commit = now
            await self._commit_offsets()

    async def _commit_offsets(self) -> None:
        """Commit the unconfirmed offsets of idle partitions, once: a failure only means a redelivery.

        Confirmed offsets are not committed again: after a rebalance that could move back what another member
        committed since.
        """
        offsets = {key: offset for key, offset in self._unconfirmed.items() if key not in self._workers}
        for key in offsets:
            del self._unconfirmed[key]
        try:
            await self._maybe_commit(offsets)
        except Exception as exc:
            logger.warning("offset_flush_failed", error_type=type(exc).__name__,
                           partitions=[list(key) for key in offsets], consumer_group=self._consumer_group)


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
