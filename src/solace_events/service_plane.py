"""The event plane of one service (IF-05): the one place that builds, starts and stops its event parts.

MVP-053: a broker that is down never stops a service from booting or from capturing events. MVP-052: staging and
production refuse every configuration that could lose an event. MVP-028: ``EVENTS_ENABLED`` is the one flag.
"""
from __future__ import annotations

import asyncio
import ipaddress
import os
import time
from collections.abc import Awaitable, Callable, Iterable, Sequence
from contextlib import suppress
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from uuid import UUID

import structlog

from ._env import is_strict_env
from .config import KafkaSettings, SolaceTopic
from .consumer import (
    ConsumerLagReader,
    EventConsumer,
    EventHandler,
    KafkaClientDeadError,
    _cancel_requested,
    create_consumer,
)
from .dead_letter import DeadLetterRecord, DeadLetterStore, DLQStore
from .errors import (
    EventPlaneConfigError,
    EventPlaneNotStartedError,
    EventPublishError,
    RetryableEventError,
)
from .metrics import (
    CONSUMER_LAG,
    DLQ_UNRESOLVED,
    EVENT_PUBLISH_FAILURES,
    OUTBOX_OLDEST_PENDING_SECONDS,
    OUTBOX_PENDING,
)
from .postgres_stores import PostgresDLQStore, PostgresIdempotencyStore, PostgresOutboxStore
from .publisher import (
    EventPublisher,
    IdempotencyStore,
    InMemoryIdempotencyStore,
    InMemoryOutboxStore,
    OutboxPoller,
    OutboxStore,
    compute_backoff_seconds,
    create_publisher,
)
from .reaper import OUTBOX_GROUP_PREFIX, DLQReaper, outbox_requeuer
from .retention import CRISIS_PAGE_EVENT_TYPES, PROTOCOL_EVENT_TYPES, RetentionPurger
from .schemas import EVENT_REGISTRY, BaseEvent
from .topics import ensure_topics

if TYPE_CHECKING:
    import asyncpg

logger = structlog.get_logger(__name__)

EVENTS_ENABLED_ENV = "EVENTS_ENABLED"
BOOTSTRAP_ENV = "KAFKA_BOOTSTRAP_SERVERS"
_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})

# A connection to the broker, of a consumer or to create the topics: the wait between attempts doubles up to the cap,
# forever.
CONNECT_BACKOFF_BASE_SECONDS = 1.0
CONNECT_BACKOFF_MAX_SECONDS = 60.0
CONNECT_ATTEMPT_TIMEOUT_SECONDS = 60.0
RESUBSCRIBE_RETRY_SECONDS = 1.0
# ``start()`` waits this long for the first attempt to create the topics, and then lets it go on in the background. With
# the wait for the producer (``CONNECT_INLINE_SECONDS``), a silent broker holds up the boot for less than 10 s.
TOPICS_INLINE_SECONDS = 4.0
# Readiness: a consumer polls about every second, whatever its handlers do.
CONSUMER_POLL_MAX_AGE_SECONDS = 30.0
# WS-06.F9: a new client can poll well for some seconds and then die, every time. Only one that did so for this long ends
# the row of lost clients, and with it the backoff and the "not ready" that begins at the second one. It is longer than the
# poll errors that end a client, and short enough that a consumer which recovered is ready before ``ServiceNotReady`` fires.
CONSUMER_PROVEN_SECONDS = 60.0
CONSUMER_LOST_CLIENTS_NOT_READY = 2
# Readiness: every client asks for metadata at least every 10 s, whether or not there are events. An answer of any
# broker to any request counts (see ``_broker_silent_seconds``): one dead broker of several is no outage by itself.
BROKER_SILENT_NOT_READY_SECONDS = 30.0
# Readiness: a flush that fails once is a blip; this many in a row mean that no event leaves the outbox.
OUTBOX_FAILURES_NOT_READY = 3

# The (consumer group, topic) pairs whose lag every plane exports, whether or not it consumes them: the crisis consumer's
# lag must stay visible while notification-service is down, frozen or without partitions (F13).
CRISIS_LAG_WATCH: tuple[tuple[str, str], ...] = (("solace-group-notifications", SolaceTopic.SAFETY.value),)
# One sample of one source: past this it is given up, and the gauge keeps its last value. A sample must then end soon:
# the Postgres stores and ``ConsumerLagReader`` bound their clean-up.
SAMPLE_TIMEOUT_SECONDS = 10.0
# Each source logs at most one WARNING per this many seconds.
SAMPLE_ERROR_LOG_INTERVAL_SECONDS = 60.0

# The runtime gives the whole ``stop()`` 5 s. Each step ends at its time after the start of the stop, and a step that
# overran is cancelled and gets the grace for its clean-up. What the first step leaves goes to the later ones.
_STOP_HANDLERS_BY_SECONDS = 3.0  # consumers and reaper: the handlers in hand
_STOP_POLLER_BY_SECONDS = 4.0  # the flush in flight
_STOP_PUBLISHER_BY_SECONDS = 4.6
_STOP_GRACE_SECONDS = 0.3
_POLLER_STOP_TIMEOUT_SECONDS = 3.0


def _is_loopback(server: str) -> bool:
    """Whether a ``host[:port]`` of a bootstrap list names this machine."""
    address = server.rpartition("://")[2].strip()
    if address.startswith("["):
        host = address[1:].partition("]")[0]
    elif address.count(":") > 1:
        host = address  # a bare IPv6 address
    else:
        host = address.partition(":")[0]
    host = host.rstrip(".").lower()
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        parsed = ipaddress.ip_address(host)
    except ValueError:
        return False
    return parsed.is_loopback or parsed.is_unspecified


def _events_enabled() -> bool:
    return os.environ.get(EVENTS_ENABLED_ENV, "true").strip().lower() in _TRUE_VALUES


def _check_strict(*, enabled: bool, pool: Any, kafka_settings: KafkaSettings | None, use_mock: bool) -> None:
    """Refuse what staging and production must not run with. The messages name a variable, never its value."""
    if pool is None:
        raise EventPlaneConfigError("a Postgres pool is required in staging and production: an outbox or a "
                                    "dead-letter store in memory loses events on restart")
    if not enabled:
        raise EventPlaneConfigError(f"{EVENTS_ENABLED_ENV} must be true in staging and production")
    if use_mock:
        raise EventPlaneConfigError("a mock Kafka broker is not allowed in staging and production")
    servers = os.environ.get(BOOTSTRAP_ENV, "") if kafka_settings is None else kafka_settings.bootstrap_servers
    addresses = [server for server in servers.split(",") if server.strip()]
    if not addresses:
        raise EventPlaneConfigError(f"{BOOTSTRAP_ENV} is not set; staging and production need the broker's address")
    if any(_is_loopback(address) for address in addresses):
        raise EventPlaneConfigError(f"{BOOTSTRAP_ENV} names this machine, which is not allowed in staging and production")


async def _not_subscribed(event: BaseEvent) -> None:
    raise RetryableEventError("no handler is subscribed for this event type")


class _RedriveHandlers(dict[str, EventHandler]):
    """A group's handlers for the reaper, which parks a row for good when its type has none.

    The service may still be subscribing, so such a row is instead tried again until its redrive budget is spent.
    """

    def get(self, key: str, default: Any = None) -> Any:
        return super().get(key, _not_subscribed)


def _requeue_while_open(outbox: OutboxStore) -> Callable[[DeadLetterRecord], Awaitable[None]]:
    """``outbox_requeuer``, but an event goes back into ``outbox`` only while its dead letter is still open (MVP-054).

    The reaper claims several dead letters at once and can hold the last one for minutes. If the user is erased
    meanwhile, it must not write the event back. It logs that as a ``dlq_redrive_failed`` with ``DeadLetterGoneError``.
    """

    async def requeue(record: DeadLetterRecord) -> None:
        # All that ``outbox_requeuer`` uses of a store is ``save(row)``.
        checked = SimpleNamespace(save=partial(outbox.save, dead_letter_id=record.id))
        await outbox_requeuer(cast(OutboxStore, checked))(record)

    return requeue


class _ConsumerGroup:
    """One consumer group: its subscriptions, its ``EventConsumer`` and the task that connects it and consumes."""

    def __init__(self, group_id: str, max_attempts: int, consumer: EventConsumer) -> None:
        self.group_id = group_id
        self.max_attempts = max_attempts
        self.consumer = consumer
        self.topics: list[str] = []
        self.handlers: dict[str, list[EventHandler]] = {}
        self.task: asyncio.Task[None] | None = None
        self._consuming = False
        self._lost_clients = 0  # in a row: they connected, and died before they had proven themselves
        self._stopping = False
        self._topics_changed = asyncio.Event()

    def add(self, topic: str, event_types: Iterable[str], handler: EventHandler) -> None:
        for event_type in event_types:
            handlers = self.handlers.setdefault(event_type, [])
            if not handlers:
                self.consumer.register_handler(event_type, self.handler_of(event_type))
            if handler not in handlers:  # the same handler on two topics still runs once per event
                handlers.append(handler)
        if topic not in self.topics:
            self.topics.append(topic)
            self._topics_changed.set()

    def handler_of(self, event_type: str) -> EventHandler:
        """One handler that runs all of the type's, for the consumer and the reaper alike."""

        async def run_all(event: BaseEvent) -> None:
            for handler in self.handlers[event_type]:
                await handler(event)

        return run_all

    def start(self) -> None:
        self._stopping = False
        self.task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        """Let the handlers in hand finish and commit (see ``EventConsumer.stop``), then end the task."""
        self._stopping = True
        try:
            if self._consuming:
                await self.consumer.stop()
        finally:
            if self.task is not None:
                self.task.cancel()
        if self.task is not None:
            await asyncio.wait({self.task})

    def problem(self) -> str | None:
        """What keeps the group from consuming, or None."""
        if self.task is None or self.task.done():
            return "not running"
        if not self._consuming:
            return "not connected"
        polled_at = self.consumer.metrics.last_poll_monotonic
        if polled_at is None or time.monotonic() - polled_at > CONSUMER_POLL_MAX_AGE_SECONDS:
            return "not polling"
        # A poll of a broker that is gone just answers with no messages (CR-2).
        if self.consumer.broker_silent_seconds() > BROKER_SILENT_NOT_READY_SECONDS:
            return "cut off from the broker"
        # Its client of the moment can poll well: without this, the restarts would show for a second each.
        if (self._lost_clients >= CONSUMER_LOST_CLIENTS_NOT_READY
                and self.consumer.polled_well_seconds() < CONSUMER_PROVEN_SECONDS):
            return "starting over again and again"
        unknown = self.consumer.unknown_topics()
        if unknown:
            return f"waiting for topic {', '.join(unknown)}"
        return None

    async def _run(self) -> None:
        """Connect, consume, and start over with a new client after a failure, until ``stop()``."""
        failures = 0  # attempts in a row that did not connect
        while not self._stopping:
            try:
                async with asyncio.timeout(CONNECT_ATTEMPT_TIMEOUT_SECONDS):
                    await self.consumer.start(list(self.topics))
                self._consuming = True
                if self._lost_clients or failures:
                    logger.info("event_consumer_connected", consumer_group=self.group_id,
                                attempts=self._lost_clients + failures + 1)
                failures = 0
                failure = await self._consume()
            except (Exception, asyncio.CancelledError) as e:
                if isinstance(e, asyncio.CancelledError) and _cancel_requested():
                    raise
                failure = {"error_type": type(e).__name__}
            finally:
                connected, self._consuming = self._consuming, False
            if self._stopping:
                return
            if not connected:
                failures += 1
            elif self.consumer.polled_well_seconds() < CONSUMER_PROVEN_SECONDS:
                self._lost_clients += 1
            else:
                self._lost_clients = 1
            attempt = self._lost_clients + failures
            delay = compute_backoff_seconds(attempt, CONNECT_BACKOFF_BASE_SECONDS, CONNECT_BACKOFF_MAX_SECONDS)
            # Type only: the message quotes the broker address.
            logger.error("event_consumer_down", consumer_group=self.group_id, attempt=attempt,
                         retry_in_seconds=delay, **failure)
            await asyncio.sleep(delay)

    async def _consume(self) -> dict[str, str]:
        """Run the consume loop, and subscribe to topics added meanwhile; returns why the loop ended, for the log."""
        loop = asyncio.create_task(self.consumer.consume_loop())
        try:
            while not loop.done():
                self._topics_changed.clear()
                retry_after: float | None = None
                try:
                    await self.consumer.add_topics(list(self.topics))
                except Exception as e:
                    if self._stopping:
                        break
                    retry_after = RESUBSCRIBE_RETRY_SECONDS
                    logger.error("event_consumer_subscribe_failed", consumer_group=self.group_id,
                                 error_type=type(e).__name__)
                changed = asyncio.create_task(asyncio.sleep(retry_after) if retry_after is not None
                                              else self._topics_changed.wait())
                try:
                    await asyncio.wait({loop, changed}, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    changed.cancel()
            await asyncio.wait({loop})
        finally:
            if not self._stopping:  # the loop died, or this task was cancelled without ``stop()``
                loop.cancel()
                await asyncio.wait({loop})
                with suppress(Exception):  # a dead client raises its error once more; why the loop ended says more
                    await self.consumer.stop()
        error = None if loop.cancelled() else loop.exception()
        if isinstance(error, KafkaClientDeadError):
            return {"error_type": error.error_type, "client_part": error.part}
        return {"error_type": "ConsumeLoopEnded" if error is None else type(error).__name__}


class ServiceEventPlane:
    """What a service needs to publish and consume events, started and stopped as one.

    It owns the outbox publisher with its connector and poller, one consumer per subscribed group, and the DLQ reaper
    and the retention purge for those groups and the service's own outbox. It creates the topics that the broker does not have. ``start()``
    fails only on a database without the event tables; a broker that is down is retried in the background, and
    ``readiness()`` says so.

    Outside staging and production two reduced planes exist. ``EVENTS_ENABLED=false`` gives a disabled one, which
    keeps published events in memory and sends and consumes nothing. Without a pool, the outbox, the dead letters and
    the ledger are in memory. Neither is ever ready.
    """

    def __init__(
        self,
        service_name: str,
        *,
        pool: asyncpg.Pool | None,
        kafka_settings: KafkaSettings | None = None,
        strict: bool,
        use_mock: bool = False,
        metrics_interval_seconds: float = 15.0,
        reaper_interval_seconds: float = 60.0,
        watch_lag: Sequence[tuple[str, str]] = CRISIS_LAG_WATCH,
    ) -> None:
        """Check the configuration and build the parts; no I/O.

        ``strict`` can only add strictness: staging and production are strict whatever it says.
        Every ``metrics_interval_seconds`` the plane exports its backlog, its dead letters and its groups' lag, and the
        lag of each ``(group, topic)`` of ``watch_lag``. A plane with a mock broker has nothing to watch.

        Raises:
            EventPlaneConfigError: the configuration is not allowed in staging and production.
            ValueError: ``service_name`` is blank.
        """
        if not service_name.strip():
            raise ValueError("service_name must not be blank: it owns the service's outbox rows")
        self.service_name = service_name
        self._pool = pool
        self._enabled = _events_enabled()
        if strict or is_strict_env():
            _check_strict(enabled=self._enabled, pool=pool, kafka_settings=kafka_settings, use_mock=use_mock)
        self._kafka_settings = kafka_settings
        self._use_mock = use_mock
        self._metrics_interval_seconds = metrics_interval_seconds
        self._watch_lag = tuple(watch_lag)
        self._sampler: asyncio.Task[None] | None = None
        self._sample_warned_at: dict[str, float] = {}  # per source
        self._outbox_store: OutboxStore
        self._dlq_store: DLQStore
        self._idempotency_store: IdempotencyStore
        self._in_memory = pool is None or not self._enabled
        if self._in_memory:
            self._dlq_store = DeadLetterStore()
            self._outbox_store = InMemoryOutboxStore(source_service=service_name, dead_letters=self._dlq_store)
            self._idempotency_store = InMemoryIdempotencyStore()
            logger.warning("event_plane_in_memory", service=service_name, events_enabled=self._enabled,
                           hint="events are lost on restart; allowed in development and test only")
        else:
            self._outbox_store = PostgresOutboxStore(pool, source_service=service_name)
            self._dlq_store = PostgresDLQStore(pool)
            self._idempotency_store = PostgresIdempotencyStore(pool)
        self._publisher = create_publisher(
            kafka_settings=kafka_settings,
            outbox_store=self._outbox_store,
            use_mock=use_mock or not self._enabled,
            dlq_store=self._dlq_store,
            source_service=service_name,
        )
        self._groups: dict[str, _ConsumerGroup] = {}
        # Read by the reaper on every run.
        self._redrive_handlers: dict[str, _RedriveHandlers] = {}
        self._reaper = DLQReaper(
            self._dlq_store,
            handlers=self._redrive_handlers,
            outbox_requeue=_requeue_while_open(self._outbox_store),
            outbox_group=f"{OUTBOX_GROUP_PREFIX}{service_name}",
            idempotency_store=self._idempotency_store,
            interval_seconds=reaper_interval_seconds,
        )
        self._retention = RetentionPurger(self)
        self._poller: OutboxPoller | None = None
        self._topics_task: asyncio.Task[None] | None = None
        self._topics_ensured = False
        self._topics_backoff_base = CONNECT_BACKOFF_BASE_SECONDS
        self.publish_failures = 0
        self._started = False
        self._lifecycle = asyncio.Lock()
        self._conn_ignored_logged = False
        self._loop: asyncio.AbstractEventLoop | None = None  # of the last start
        self._registered = False  # by a module function; a restart registers the plane again

    # ----------------------------------------------------------------- lifecycle

    async def start(self) -> None:
        """Start every part. A failure, or a cancellation, stops what was started, and is raised.

        Raises:
            EventPlaneConfigError: this plane was stopped, and the service has another one by now.
        """
        async with self._lifecycle:
            if self._started:
                return
            if self._registered:
                if _registered(self.service_name) not in (None, self):
                    raise EventPlaneConfigError(f"{self.service_name!r} has another event plane in this process")
                _planes[self.service_name] = self
            self._loop = asyncio.get_running_loop()
            try:
                if self._enabled and hasattr(self._idempotency_store, "ensure_table"):
                    await self._idempotency_store.ensure_table()
                if self._has_broker:
                    await self._start_topics()  # first: whoever uses a missing topic can make it with one partition
                await self._publisher.start()
                if self._enabled:
                    self._poller = OutboxPoller(self._publisher, stop_timeout_seconds=_POLLER_STOP_TIMEOUT_SECONDS)
                    await self._poller.start()
                    await self._reaper.start()
                    await self._retention.start()
                    self._sampler = asyncio.create_task(self._sample_metrics())
                    for group in self._groups.values():
                        group.start()
            except BaseException:
                await self._stop_parts()
                raise
            self._started = True
        logger.info("event_plane_started", service=self.service_name, consumer_groups=list(self._groups),
                    ready=self.readiness()[1])

    async def stop(self) -> None:
        """Stop every part within the runtime's 5 s, and leave the registry. Safe to call in any state.

        The handlers in hand and then the flush in flight get to finish. What does not finish in time is cut off
        without a loss: an outbox claim is released, and a message without a commit is delivered again.
        """
        async with self._lifecycle:
            await self._stop_parts()
        logger.info("event_plane_stopped", service=self.service_name)

    async def _stop_parts(self) -> None:
        """Consumers, reaper, purge, sampler and topics, then poller, then connector and producer: each step feeds the next."""
        began = time.monotonic()
        poller = self._poller
        try:
            handlers = [(f"consumer:{name}", group.stop) for name, group in self._groups.items()]
            await _finish_by(began + _STOP_HANDLERS_BY_SECONDS, [
                *handlers, ("dlq_reaper", self._reaper.stop), ("retention_purger", self._retention.stop),
                ("metrics_sampler", self._stop_sampler), ("topics", self._stop_topics)])
            if poller is not None:
                await _finish_by(began + _STOP_POLLER_BY_SECONDS, [("outbox_poller", poller.stop)])
        finally:
            self._started = False
            self._poller = None
            self._topics_task, self._topics_ensured = None, False
            if _planes.get(self.service_name) is self:
                del _planes[self.service_name]
            await _finish_by(began + _STOP_PUBLISHER_BY_SECONDS, [("publisher", self._publisher.stop)])

    # ----------------------------------------------------------------- topics (MVP-269)

    @property
    def _has_broker(self) -> bool:
        return self._enabled and not self._use_mock

    async def _start_topics(self) -> None:
        """Start to create the missing topics, and wait a moment for the first attempt."""
        first_attempt_ended = asyncio.Event()
        self._topics_task = asyncio.create_task(self._ensure_topics(first_attempt_ended))
        try:
            await asyncio.wait_for(first_attempt_ended.wait(), timeout=TOPICS_INLINE_SECONDS)
        except TimeoutError:
            logger.warning("kafka_topics_pending", service=self.service_name, waited_seconds=TOPICS_INLINE_SECONDS)

    async def _ensure_topics(self, first_attempt_ended: asyncio.Event) -> None:
        """Create the missing topics, with backoff and without giving up; ends once every topic exists."""
        failures = 0
        while True:
            try:
                async with asyncio.timeout(CONNECT_ATTEMPT_TIMEOUT_SECONDS):
                    await ensure_topics(self._kafka_settings or KafkaSettings())
            except (Exception, asyncio.CancelledError) as e:
                if _cancel_requested():  # stop(), and not a client that raised it by itself
                    raise asyncio.CancelledError from e
                failures += 1
                delay = compute_backoff_seconds(failures, self._topics_backoff_base, CONNECT_BACKOFF_MAX_SECONDS)
                # Type only: the message quotes the broker address.
                logger.warning("kafka_topics_not_ensured", service=self.service_name, error_type=type(e).__name__,
                               attempt=failures, retry_in_seconds=delay)
                first_attempt_ended.set()
                await asyncio.sleep(delay)
            else:
                self._topics_ensured = True
                first_attempt_ended.set()
                return

    async def _stop_topics(self) -> None:
        if self._topics_task is not None:
            self._topics_task.cancel()
            await asyncio.wait({self._topics_task})

    # ----------------------------------------------------------------- publishing

    async def publish(self, event: BaseEvent, *, conn: asyncpg.Connection | None = None) -> UUID:
        """Capture ``event`` in the outbox, from which the poller sends it; the broker need not be up.

        With ``conn`` the row joins the caller's open transaction: let an ``EventPublishError`` leave the transaction
        block. A plane that keeps events in memory (never in staging or production) cannot do that; it warns once and
        ignores ``conn``, so that development runs the same code.

        Raises:
            EventPlaneNotStartedError: the plane is not started, or was stopped.
            EventPublishError: the event was not captured. ``publish_failures`` counts these.

        ``solace_event_publish_failures_total`` counts both, so a caller must not count them again. It does not count a
        transaction that fails around this call, or a call that is given up: see ``record_publish_failure``.
        """
        if not self._started:
            record_publish_failure(self.service_name)
            raise EventPlaneNotStartedError(f"the event plane of {self.service_name!r} is not started")
        if conn is not None and self._in_memory:
            conn = None
            if not self._conn_ignored_logged:
                self._conn_ignored_logged = True
                logger.warning("event_plane_conn_ignored_in_memory", service=self.service_name,
                               hint="without a Postgres outbox a rollback does not take the event back")
        try:
            # No isinstance check on ``event``: the orchestrator's class comes from another import root.
            return await self._publisher.publish(event, conn=conn)
        except EventPublishError:
            self.publish_failures += 1
            raise
        except Exception as e:
            self.publish_failures += 1
            # Type only: a validation error quotes the event (PHI).
            raise EventPublishError(f"the event could not be captured: {type(e).__name__}") from e

    # ----------------------------------------------------------------- consuming

    def subscribe(
        self,
        topic: str | SolaceTopic,
        event_types: Iterable[str],
        handler: EventHandler,
        *,
        group_id: str,
        max_attempts: int = 5,
    ) -> None:
        """Run ``handler`` for the ``event_types`` on ``topic``, as a member of ``group_id``.

        Allowed before and after ``start()``; a new group then starts at once, and a new topic joins its group's
        running consumer. All subscriptions of a group share one consumer, one offset per partition and one
        ``max_attempts``. The handlers of an event type run in order, whichever topic it came on. The DLQ reaper runs
        them again for the group's dead letters.

        Raises:
            EventPlaneConfigError: the group already has another ``max_attempts``.
            ValueError: ``event_types`` is empty, a plain string, or names a type that no event has: the consumer
                skips such events, so a typo would drop them in silence.
        """
        types = () if isinstance(event_types, str) else tuple(event_types)
        if not types:
            raise ValueError("event_types must be a non-empty collection of event type names")
        unknown = sorted(set(types) - EVENT_REGISTRY.keys())
        if unknown:
            raise ValueError(f"unknown event types: {', '.join(unknown)}")
        group = self._groups.get(group_id)
        if group is not None and group.max_attempts != max_attempts:
            raise EventPlaneConfigError(f"consumer group {group_id!r} already has max_attempts={group.max_attempts}")
        if group is None:
            group = self._groups[group_id] = _ConsumerGroup(group_id, max_attempts, create_consumer(
                group_id,
                kafka_settings=self._kafka_settings,
                use_mock=self._use_mock or not self._enabled,
                idempotency_store=self._idempotency_store,
                dlq_store=self._dlq_store,
                max_attempts=max_attempts,
            ))
        group.add(topic.value if isinstance(topic, SolaceTopic) else topic, types, handler)
        self._redrive_handlers[group_id] = _RedriveHandlers(
            {event_type: group.handler_of(event_type) for event_type in group.handlers})
        if self._started and self._enabled and group.task is None:
            group.start()

    # ----------------------------------------------------------------- metrics (MVP-353)

    async def _sample_metrics(self) -> None:
        """Sample every source in a loop of its own.

        While the broker hangs, the age of the outbox must keep growing: that is when its alert has to fire.
        """
        async with asyncio.TaskGroup() as loops:
            for source, sample in (("outbox", self._sample_outbox), ("dlq", self._sample_dead_letters),
                                   ("lag", self._sample_lag)):
                loops.create_task(self._sample_forever(source, sample))

    async def _sample_forever(self, source: str, sample: Callable[[], Awaitable[None]]) -> None:
        while True:
            try:
                async with asyncio.timeout(SAMPLE_TIMEOUT_SECONDS):
                    await sample()
            except (Exception, asyncio.CancelledError) as e:
                if not _cancel_requested():
                    self._sample_failed(source, type(e).__name__)
            if _cancel_requested():
                # stop() cancels once, and the sample may have lost that: a database connection whose release times
                # out raises a TimeoutError in its place.
                raise asyncio.CancelledError
            await asyncio.sleep(self._metrics_interval_seconds)

    async def _stop_sampler(self) -> None:
        if self._sampler is not None:
            self._sampler.cancel()
            await asyncio.wait({self._sampler})

    def _sample_failed(self, source: str, error_type: str) -> None:
        """Log a failed sample, now and then. The gauge keeps its last value."""
        now, warned_at = time.monotonic(), self._sample_warned_at.get(source)
        if warned_at is None or now - warned_at >= SAMPLE_ERROR_LOG_INTERVAL_SECONDS:
            self._sample_warned_at[source] = now
            # Type only: the message can quote the address of the broker or the database.
            logger.warning("event_metrics_sample_failed", service=self.service_name, source=source,
                           error_type=error_type)

    async def _sample_outbox(self) -> None:
        pending, oldest_seconds = await self._outbox_store.pending_stats()
        OUTBOX_PENDING.labels(service=self.service_name).set(pending)
        OUTBOX_OLDEST_PENDING_SECONDS.labels(service=self.service_name).set(oldest_seconds)

    def _dead_letter_groups(self) -> list[str]:
        """The plane's groups and the one of its outbox: a service that only publishes has that alone."""
        return [*self._groups, f"{OUTBOX_GROUP_PREFIX}{self.service_name}"]

    async def _sample_dead_letters(self) -> None:
        counts = await self._dlq_store.count_unresolved_by_group(self._dead_letter_groups())
        for group_id, unresolved in counts.items():
            DLQ_UNRESOLVED.labels(group=group_id).set(unresolved)

    async def _sample_lag(self) -> None:
        """The lag of the watched pairs and of the plane's own groups, over one pair of clients."""
        if self._use_mock:
            for group in list(self._groups.values()):
                self._export_lag(group.group_id, await group.consumer.lag())
            return
        wanted: dict[str, list[str]] = {}  # the watched groups first: they must not wait for the others
        for group_id, topic in (*self._watch_lag, *((g.group_id, t) for g in self._groups.values() for t in g.topics)):
            topics = wanted.setdefault(group_id, [])
            if topic not in topics:
                topics.append(topic)
        if not wanted:
            return
        async with ConsumerLagReader(self._kafka_settings or KafkaSettings()) as reader:
            for group_id, topics in wanted.items():
                try:
                    lag = await reader.lag(group_id, topics)
                except Exception as e:  # one group that cannot be read must not hide the others
                    if _cancel_requested():  # stop() or the limit of the sample, in the form of another error
                        raise asyncio.CancelledError from e
                    self._sample_failed(f"lag:{group_id}", type(e).__name__)
                    continue
                self._export_lag(group_id, lag)
                if group_id in self._groups:
                    self._groups[group_id].consumer.metrics.current_lag = sum(lag.values())
                missing = [topic for topic in topics if topic not in lag]
                for topic in missing:  # no value, not even the last one: 0 would say that all is well
                    with suppress(KeyError):  # it had none
                        CONSUMER_LAG.remove(group_id, topic)
                if missing:
                    self._sample_failed(f"lag:{group_id}", "TopicNotFound")

    @staticmethod
    def _export_lag(group_id: str, lag: dict[str, int]) -> None:
        for topic, messages in lag.items():
            CONSUMER_LAG.labels(group=group_id, topic=topic).set(messages)

    # ----------------------------------------------------------------- state

    @property
    def publisher(self) -> EventPublisher:
        """The outbox publisher."""
        return self._publisher

    @property
    def poller(self) -> OutboxPoller | None:
        """The outbox poller, while the plane runs and events are enabled."""
        return self._poller

    def consumer_groups(self) -> tuple[str, ...]:
        """The consumer groups this plane consumes for."""
        return tuple(self._groups) if self._enabled else ()

    def long_running_tasks(self) -> dict[str, asyncio.Task[Any]]:
        """The tasks that run until ``stop()``, for ``runtime.register_background_task``: one that ended is a fault."""
        if self._poller is None:
            return {}
        tasks = {"outbox_poller": self._poller._task, "dlq_reaper": self._reaper._task,
                 "retention_purger": self._retention._task, "metrics_sampler": self._sampler,
                 **{f"consumer:{name}": group.task for name, group in self._groups.items()}}
        return {name: task for name, task in tasks.items() if task is not None}

    def background_tasks(self) -> dict[str, asyncio.Task[Any]]:
        """``long_running_tasks()`` and the tasks that end once their work is done, while they run."""
        ending = {"producer_connector": self._publisher.connector, "topics": self._topics_task}
        return {**self.long_running_tasks(),
                **{name: task for name, task in ending.items() if task is not None and not task.done()}}

    def readiness(self) -> tuple[bool, str]:
        """``(True, "ok")`` while events flow, else ``(False, <the first part that does not work>)``.

        An outage of the broker shows once a send has failed (after 10 s at most), and without any event once the
        whole cluster has been silent for ``BROKER_SILENT_NOT_READY_SECONDS``.
        """
        if not self._enabled:
            return False, "events disabled"
        if not self._started or self._poller is None:
            return False, "event plane not started"
        if self._in_memory:
            return False, "in-memory outbox (development/test only)"
        tasks = self.long_running_tasks()
        if not self._publisher.is_connected:
            return False, "kafka producer not connected"
        if tasks["outbox_poller"].done():
            return False, "outbox poller not running"
        if self._poller.consecutive_failures >= OUTBOX_FAILURES_NOT_READY:
            return False, "outbox cannot be read"
        failing = self._publisher.topics_not_accepting_sends()
        if failing:
            return False, f"kafka sends failing: {', '.join(failing)}"
        if self._publisher.broker_silent_seconds() > BROKER_SILENT_NOT_READY_SECONDS:
            return False, "kafka producer cut off from the broker"
        for name, group in self._groups.items():
            problem = group.problem()
            if problem is not None:
                return False, f"consumer {name} {problem}"
        if tasks["dlq_reaper"].done():
            return False, "dlq reaper not running"
        if self._has_broker and not self._topics_ensured:
            return False, "kafka topics: not ensured"
        return True, "ok"


def record_publish_failure(service_name: str) -> None:
    """Count an event that ``service_name`` lost outside ``publish``, in ``solace_event_publish_failures_total``.

    For a transaction with ``publish(conn=)`` in it that failed for another reason, and for a ``publish`` that its
    caller gave up. An error that ``publish`` raised has counted itself.
    """
    EVENT_PUBLISH_FAILURES.labels(service=service_name).inc()


async def _finish_by(deadline: float, steps: list[tuple[str, Callable[[], Awaitable[None]]]]) -> None:
    """Run ``steps`` at the same time until ``deadline``, cancel the ones that overran, and never raise their errors."""

    async def run(step: Callable[[], Awaitable[None]]) -> None:
        await step()

    tasks = {asyncio.create_task(run(step)): name for name, step in steps}
    try:
        _, late = await asyncio.wait(tasks, timeout=max(deadline - time.monotonic(), 0.05))
        for task in late:
            logger.warning("event_plane_part_cut_off_on_stop", part=tasks[task])
            task.cancel()
        if late:
            await asyncio.wait(late, timeout=_STOP_GRACE_SECONDS)
    finally:
        for task, name in tasks.items():
            if not task.done():
                task.cancel()  # this stop is itself being cancelled, or the part ignores its cancellation
            elif not task.cancelled() and task.exception() is not None:
                logger.error("event_plane_part_stop_failed", part=name, error_type=type(task.exception()).__name__)


# --- The planes of this process ------------------------------------------------------------------------------------

_planes: dict[str, ServiceEventPlane] = {}


def _registered(service_name: str) -> ServiceEventPlane | None:
    """The registered plane, unless its event loop is gone: nothing of it can run or be stopped any more."""
    plane = _planes.get(service_name)
    if plane is not None and plane._loop is not None and plane._loop.is_closed():
        logger.warning("event_plane_of_closed_loop_dropped", service=service_name)
        del _planes[service_name]
        return None
    return plane


def _register(plane: ServiceEventPlane) -> ServiceEventPlane:
    plane._registered = True
    _planes[plane.service_name] = plane
    return plane


async def start_service_event_plane(
    service_name: str,
    *,
    pool: asyncpg.Pool | None,
    kafka_settings: KafkaSettings | None = None,
    strict: bool,
    use_mock: bool = False,
) -> ServiceEventPlane:
    """Build, register and start the plane of ``service_name``. A start that fails leaves nothing registered.

    A plane that ``get_or_create_service_event_plane`` made and nobody started yet is the one that is started, with
    the subscriptions it has.

    Raises:
        EventPlaneConfigError: the configuration is unsafe (see ``ServiceEventPlane``), the service already has a
            running plane in this process, or the plane that waits to be started was made with other arguments.
    """
    plane = _registered(service_name)
    if plane is None:
        plane = _register(ServiceEventPlane(
            service_name, pool=pool, kafka_settings=kafka_settings, strict=strict, use_mock=use_mock))
    elif plane._loop is not None:
        raise EventPlaneConfigError(f"the event plane of {service_name!r} is already started in this process")
    else:
        if strict or is_strict_env():
            _check_strict(enabled=plane._enabled, pool=pool, kafka_settings=kafka_settings, use_mock=use_mock)
        different = [name for name, differs in (
            ("pool", plane._pool is not pool),
            ("kafka_settings", (plane._kafka_settings or KafkaSettings()) != (kafka_settings or KafkaSettings())),
            ("use_mock", plane._use_mock != use_mock),
        ) if differs]
        if different:
            raise EventPlaneConfigError(f"the event plane of {service_name!r} was already created with another "
                                        f"{', '.join(different)}")
    await plane.start()
    return plane


def get_or_create_service_event_plane(
    service_name: str,
    *,
    pool: asyncpg.Pool | None,
    kafka_settings: KafkaSettings | None = None,
    use_mock: bool = False,
) -> ServiceEventPlane:
    """The registered plane of ``service_name``, else a new one, registered but not started.

    An existing plane is returned as it is: the other arguments then have no effect.
    """
    return _registered(service_name) or _register(ServiceEventPlane(
        service_name, pool=pool, kafka_settings=kafka_settings, strict=is_strict_env(), use_mock=use_mock))


def get_service_event_plane(service_name: str | None = None) -> ServiceEventPlane:
    """The registered plane of ``service_name``; without a name, the only one there is.

    Raises:
        EventPlaneNotStartedError: there is none, or no name was given and there are several.
    """
    names = [service_name] if service_name is not None else list(_planes)
    planes = [plane for plane in map(_registered, names) if plane is not None]
    if len(planes) == 1:
        return planes[0]
    if service_name is not None:
        raise EventPlaneNotStartedError(f"no event plane is registered for {service_name!r}")
    raise EventPlaneNotStartedError(f"{len(planes)} event planes are registered, name one" if planes
                                    else "no event plane is registered")


async def erase_user_events(user_id: UUID, *, holds_crisis_pages: bool = True) -> int:
    """Delete the event rows this service holds about ``user_id``, and return how many (IF-05, IF-16, MVP-054).

    That is its own outbox rows, and the dead letters of its consumer groups and of its outbox. Two kinds stay: the
    events of the erasure itself (``PROTOCOL_EVENT_TYPES``), and a crisis page that no clinician got yet
    (``CRISIS_PAGE_EVENT_TYPES``). Its outbox row goes with the next call after it was sent, or with the retention
    purge. Its unresolved dead letter stays, payload included, until the reaper sends it or, once it is parked, a person
    resolves it; then it goes in the same two ways, together with the FAILED outbox row of that event. A FAILED row
    without a dead letter stays for good.
    ``holds_crisis_pages=False`` is for a service none of whose groups or events pages anybody (analytics-service): a
    dead letter goes to its own group's handler again, so nobody waits for one of its crisis events, and all go.

    Safe to repeat; an error can leave a part undone, so repeat it then.

    Repeat it later in any case. A consumer, the reaper or the poller can be working on an event of the user at this
    moment: a handler of the service still runs with it, and if that or the send fails, its dead letter is stored after
    this call. The reaper does not write a deleted dead letter back into the outbox.

    Raises:
        EventPlaneNotStartedError: this process has no plane, or several.
    """
    plane = get_service_event_plane()
    outbox, dlq, groups = plane._outbox_store, plane._dlq_store, plane._dead_letter_groups()
    deleted = 0
    pages = CRISIS_PAGE_EVENT_TYPES if holds_crisis_pages else frozenset()
    # Twice: the poller can dead-letter an outbox row in between, and the dead letter of a page can wait for its outbox
    # row. In this order: an event that the reaper put back before its dead letter was deleted is in the outbox by then.
    for _ in range(2):
        deleted += await dlq.delete_for_user(user_id, groups, keep_event_types=PROTOCOL_EVENT_TYPES,
                                             keep_unresolved_event_types=pages)
        deleted += await outbox.delete_for_user(user_id, keep_event_types=PROTOCOL_EVENT_TYPES,
                                                keep_unsent_event_types=pages)
    kept = (await outbox.count_unsent_for_user(user_id, pages)
            + await dlq.count_unresolved_for_user(user_id, groups, pages))
    logger.info("user_event_rows_erased", service=plane.service_name, rows=deleted)
    if kept:
        logger.warning("erasure_kept_unsent_crisis_rows", service=plane.service_name, rows=kept)
    return deleted


async def shutdown_service_event_plane(service_name: str | None = None) -> None:
    """Stop and unregister the plane of ``service_name``, or every plane. Nothing happens when there is none."""
    for name in [service_name] if service_name is not None else list(_planes):
        plane = _registered(name)
        if plane is not None:
            await plane.stop()
