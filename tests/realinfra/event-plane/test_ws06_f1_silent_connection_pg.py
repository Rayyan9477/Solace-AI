"""WS-06.F1 on real PostgreSQL: pooled connections that go silent hold up neither the poller, the reaper, a consumer's
ledger check nor a publish, and no event is lost, wherever in a flush it happens.

The connections go through a TCP proxy. It can drop everything on the open ones, or only the answers, and it keeps
accepting new ones: the state after a failover, a frozen host that came back, or a dropped route.
"""
from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import uuid4

import asyncpg
import pytest
import structlog

from solace_events import postgres_stores as stores
from solace_events.consumer import EventConsumer, MockKafkaConsumerAdapter, ProcessingStatus
from solace_events.dead_letter import DeadLetterRecord
from solace_events.errors import EventPublishError
from solace_events.postgres_stores import (
    PostgresDLQStore,
    PostgresIdempotencyStore,
    PostgresOutboxStore,
)
from solace_events.publisher import (
    EventPublisher,
    MockKafkaProducerAdapter,
    OutboxPoller,
    OutboxRecord,
)
from solace_events.reaper import DLQReaper
from solace_events.schemas import CrisisDetectedEvent, CrisisLevel
from solace_testing.realinfra import _codec_init

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

CRISIS = "safety.crisis.detected"
TOPIC = "test.ws06f1"


def _proxy_of_mvp_353() -> type:
    """By path: this directory is no package, and its name is no module name."""
    path = Path(__file__).with_name("test_mvp_353_lag_and_backlog.py")
    spec = importlib.util.spec_from_file_location("_ws06_f1_mvp_353", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._Proxy


class _Proxy(_proxy_of_mvp_353()):  # type: ignore[misc]
    """The proxy of MVP-353, which can also lose the answers alone, and go silent right after a given answer."""

    def __init__(self, dsn: str) -> None:
        super().__init__(dsn)
        self._open: list[tuple[asyncio.Event, asyncio.Event]] = []
        self.silent_after: bytes | None = None  # the connection that answers with it goes silent, once
        self.delay = 0.0  # seconds before every answer, also while a connection is opened or reset

    async def _accept(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        there_reader, there_writer = await asyncio.open_connection(self._url.hostname, self._url.port)
        self._writers += [writer, there_writer]
        statements, answers = asyncio.Event(), asyncio.Event()
        statements.set()
        answers.set()
        self._open.append((statements, answers))
        self._pumps.add(asyncio.create_task(self._pump(reader, there_writer, statements)))
        self._pumps.add(asyncio.create_task(self._pump_answers(there_reader, writer, statements, answers)))

    async def _pump_answers(self, source: asyncio.StreamReader, target: asyncio.StreamWriter,
                            statements: asyncio.Event, answers: asyncio.Event) -> None:
        with contextlib.suppress(ConnectionError):
            while data := await source.read(65536):
                await asyncio.sleep(self.delay)
                await answers.wait()
                target.write(data)
                if self.silent_after is not None and self.silent_after in data:
                    self.silent_after = None
                    statements.clear()
                    answers.clear()
            await answers.wait()
            target.close()

    def silence_open_connections(self, *, answers_only: bool = False) -> None:
        for statements, answers in self._open:
            answers.clear()
            if not answers_only:
                statements.clear()
        self._open.clear()


@contextlib.asynccontextmanager
async def _pool(pg: Any, *, size: int = 4, min_size: int | None = None) -> AsyncIterator[tuple[_Proxy, asyncpg.Pool]]:
    """A pool behind a proxy, with the settings of ``PostgresClient``."""
    async with _Proxy(pg.dsn_app) as proxy:
        pool = await asyncpg.create_pool(proxy.dsn, min_size=size if min_size is None else min_size, max_size=size,
                                         command_timeout=60, init=_codec_init())
        try:
            yield proxy, pool
        finally:
            pool.terminate()


@pytest.fixture(autouse=True)
async def _no_task_left_behind() -> AsyncIterator[None]:
    """A call that hangs fails its own test only: one cancellation may just move the hang into the release."""
    before = asyncio.all_tasks()
    yield
    for _ in range(20):
        if left := asyncio.all_tasks() - before - {asyncio.current_task()}:
            for task in left:
                task.cancel()
            await asyncio.wait(left, timeout=0.02)


@pytest.fixture
def short_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, seconds in (("STORE_ACQUIRE_TIMEOUT_SECONDS", 3.0), ("STORE_QUERY_TIMEOUT_SECONDS", 1.0),
                          ("STORE_RELEASE_TIMEOUT_SECONDS", 0.5), ("_RESET_TIMEOUT_SECONDS", 1.0)):
        monkeypatch.setattr(stores, name, seconds, raising=False)


def _crisis() -> CrisisDetectedEvent:
    return CrisisDetectedEvent(user_id=uuid4(), session_id=uuid4(), crisis_level=CrisisLevel.CRITICAL,
                               trigger_indicators=["synthetic_indicator"], detection_layer=1,
                               confidence=Decimal("0.9"), escalation_action="page_on_call")


def _service() -> str:
    return f"svc-06f1-{uuid4().hex[:8]}"


async def _within(call: Awaitable[Any], seconds: float) -> Any:
    """The result or the error of ``call``; it fails when that hangs."""
    task = asyncio.ensure_future(call)
    done, _ = await asyncio.wait({task}, timeout=seconds)
    assert done, f"still waiting after {seconds} s"
    return task.result()


async def _wait_until(condition: Callable[[], Any], seconds: float) -> None:
    async with asyncio.timeout(seconds):
        while not condition():
            await asyncio.sleep(0.05)


async def _publisher(pool: asyncpg.Pool, service: str, producer: MockKafkaProducerAdapter | None = None,
                     ) -> tuple[EventPublisher, MockKafkaProducerAdapter]:
    producer = producer or MockKafkaProducerAdapter()
    publisher = EventPublisher(producer, PostgresOutboxStore(pool, source_service=service))
    await publisher.start()
    return publisher, producer


async def _rows(pg: Any, service: str) -> list[Any]:
    return await pg.superuser_fetch(
        "SELECT event_id, status FROM event_outbox WHERE source_service = $1 ORDER BY created_at", service)


def _sent(producer: MockKafkaProducerAdapter) -> list[str]:
    return [value["metadata"]["event_id"] for _, _, value in producer.get_messages()]


# --- with the limits of production ------------------------------------------------------------------------------------


async def test_a_database_that_answers_after_seven_seconds_is_not_cut_off(pg_migrated):
    service = _service()
    publisher, producer = await _publisher(pg_migrated.app_pool, service)
    async with pg_migrated.app_pool.acquire() as blocker:
        transaction = blocker.transaction()
        await transaction.start()
        await blocker.execute("LOCK TABLE event_outbox IN SHARE MODE")  # every write waits
        started = time.monotonic()
        publish = asyncio.create_task(publisher.publish(_crisis(), TOPIC))
        await asyncio.sleep(7.0)
        assert not publish.done()
        await transaction.commit()
    await _within(publish, 5)
    assert time.monotonic() - started >= 7.0
    assert await publisher.flush_outbox() == 1 and len(_sent(producer)) == 1


@pytest.mark.parametrize(("delay", "size", "dropped"), [(1.3, 5, 1), (1.3, 5, 3), (3.5, 2, 0)])
async def test_a_database_that_is_slow_with_every_answer_is_not_cut_off(pg_migrated, delay, size, dropped):
    """The reset at a release is slow too, and a new connection takes nine answers: longer than a call may wait."""
    service, events = _service(), [_crisis() for _ in range(3)]
    async with _pool(pg_migrated, size=size) as (proxy, pool):
        publisher, producer = await _publisher(pool, service)
        held = [await pool.acquire() for _ in range(size)]
        for conn in held:
            await pool.release(conn)
        for conn in [await pool.acquire() for _ in range(dropped)]:
            conn.terminate()  # its empty place is the next one the pool hands out
        proxy.delay = delay
        for event in events:
            await _within(publisher.publish(event, TOPIC), 26)
        assert await _within(publisher.flush_outbox(), 90) == 3
        assert _sent(producer) == [str(e.metadata.event_id) for e in events]
        assert {r["status"] for r in await _rows(pg_migrated, service)} == {"PUBLISHED"}
        # No connection was closed, and the empty places are filled, except the last of several.
        await _wait_until(lambda: pool.get_idle_size() == size - (dropped > 1), 30)


async def test_a_pool_without_connections_fills_up_although_opening_one_takes_longer_than_a_call(pg_migrated):
    async with _pool(pg_migrated, size=2) as (proxy, pool):
        for conn in [await pool.acquire() for _ in range(2)]:
            conn.terminate()
        proxy.delay = 1.3
        store = PostgresOutboxStore(pool, source_service=_service())
        with pytest.raises(TimeoutError):
            await _within(store.get_pending(), 11)
        assert await _within(store.get_pending(), 26) == []


async def test_every_connection_silent_the_queued_crisis_event_and_a_new_publish_go_out(pg_migrated):
    """The addendum of the brief: PostgreSQL is reachable again, but no pooled connection works."""
    service, queued = _service(), _crisis()
    async with _pool(pg_migrated, size=5) as (proxy, pool):
        publisher, producer = await _publisher(pool, service)
        poller = OutboxPoller(publisher)
        proxy.silence_open_connections()
        await PostgresOutboxStore(pg_migrated.app_pool, source_service=service).save(
            OutboxRecord.from_event(queued, TOPIC))
        await poller.start()
        try:
            started = time.monotonic()
            with pytest.raises(EventPublishError):
                await _within(publisher.publish(_crisis(), TOPIC), 20)
            await _wait_until(lambda: poller.consecutive_failures == 0 and producer.get_messages(), 20)
            new = _crisis()
            await _within(publisher.publish(new, TOPIC), 20)
            await _wait_until(lambda: str(new.metadata.event_id) in _sent(producer), 20)
            assert time.monotonic() - started < 30
            assert _sent(producer) == [str(queued.metadata.event_id), str(new.metadata.event_id)]
        finally:
            await _within(poller.stop(), 25)


@pytest.mark.parametrize(("size", "others"), [(1, 0), (5, 1), (5, 4)])
async def test_the_next_publish_works_when_the_host_is_back_although_no_place_is_empty(pg_migrated, size, others):
    """The openings of the outage hang on for a minute. Some are of repositories, which wait without a limit."""
    service, event = _service(), _crisis()

    async def query() -> None:
        async with pool.acquire() as conn:
            await conn.fetchval("SELECT 1")

    async with _pool(pg_migrated, size=size) as (proxy, pool):
        publisher, producer = await _publisher(pool, service)
        for conn in [await pool.acquire() for _ in range(size)]:
            conn.terminate()
        proxy.delay = 3600.0  # the host accepts a connection, and never answers on it
        given_up = [asyncio.create_task(publisher.publish(_crisis(), TOPIC)) for _ in range(size - others)]
        await asyncio.sleep(0.2)
        hanging = [asyncio.create_task(query()) for _ in range(others)]
        results = await _within(asyncio.gather(*given_up, return_exceptions=True), 12)
        assert [type(r) for r in results] == [EventPublishError] * len(given_up)
        proxy.delay = 0.0
        await _within(publisher.publish(event, TOPIC), stores.STORE_ACQUIRE_TIMEOUT_SECONDS)
        assert not any(task.done() for task in hanging)  # nobody made place but the store itself
        assert await _within(publisher.flush_outbox(), 5) == 1
        assert _sent(producer) == [str(event.metadata.event_id)]


async def test_a_host_that_comes_back_slow_gets_a_connection_while_calls_go_on(pg_migrated):
    """Every place holds an opening of the outage, and a new one takes longer than a call may wait. A call that
    waits for a place may not cancel what the call before it began, each time shortly before the end."""
    async with _pool(pg_migrated, size=2) as (proxy, pool):
        for conn in [await pool.acquire() for _ in range(2)]:
            conn.terminate()
        proxy.delay = 3600.0
        store = PostgresOutboxStore(pool, source_service=_service())
        back, saved = time.monotonic() + 30, asyncio.Event()

        async def save() -> None:
            with contextlib.suppress(TimeoutError):
                await store.save(OutboxRecord.from_event(_crisis(), TOPIC))
                saved.set()

        calls = []
        while not saved.is_set() and time.monotonic() < back + 45:
            if time.monotonic() >= back:
                proxy.delay = 1.1  # an opening is nine answers
            calls.append(asyncio.create_task(save()))
            await asyncio.sleep(1.0)
        await _within(asyncio.gather(*calls), 30)
        assert saved.is_set(), "no connection was opened in 45 s"


# --- with short limits ------------------------------------------------------------------------------------------------


async def test_a_flush_on_a_silent_connection_is_a_store_failure_with_backoff(pg_migrated, short_limits):
    service, event = _service(), _crisis()
    async with _pool(pg_migrated, size=1) as (proxy, pool):
        publisher, producer = await _publisher(pool, service)
        proxy.silence_open_connections()
        poller = OutboxPoller(publisher)
        with structlog.testing.capture_logs() as logs:
            await poller.start()
            try:
                await _wait_until(lambda: poller.consecutive_failures == 1, 10)
                await PostgresOutboxStore(pg_migrated.app_pool, source_service=service).save(
                    OutboxRecord.from_event(event, TOPIC))
                await _wait_until(lambda: _sent(producer) == [str(event.metadata.event_id)], 10)
                # The poller resets its counter when the flush ends, a moment after the send.
                await _wait_until(lambda: poller.consecutive_failures == 0, 10)
            finally:
                await _within(poller.stop(), 15)
        (error,) = (e for e in logs if e["event"] == "Outbox poll error")
        assert (error["error_type"], error["retry_in_seconds"]) == ("TimeoutError", 0.1)
        assert pool.get_size() == 1 and pool.get_idle_size() == 1


async def test_callers_with_a_shorter_limit_get_through_a_pool_of_silent_connections(pg_migrated, short_limits):
    """As the crisis retrier of WS-10.3 does: it gives each attempt up before the store does."""
    service, pages = _service(), [OutboxRecord.from_event(_crisis(), TOPIC) for _ in range(3)]
    async with _pool(pg_migrated, size=5) as (proxy, pool):
        store = PostgresOutboxStore(pool, source_service=service)
        proxy.silence_open_connections()

        async def deliver() -> None:
            for page in pages:
                while True:
                    with contextlib.suppress(TimeoutError):
                        async with asyncio.timeout(0.3):
                            await store.save(page)
                        break

        await _within(deliver(), 15)
        assert len(await _rows(pg_migrated, service)) == 3
        await asyncio.sleep(1.5)
        assert pool.get_idle_size() == pool.get_size()  # nothing is held by an attempt that was given up


@pytest.mark.parametrize("silent", ["claim-unanswered", "claimed", "sent", "marking"])
async def test_an_event_is_never_lost_and_sent_at_most_twice(pg_migrated, short_limits, silent):
    service, earlier, event = _service(), _crisis(), _crisis()
    async with _pool(pg_migrated, size=1) as (proxy, pool):

        class _Producer(MockKafkaProducerAdapter):
            async def send(self, topic: str, key: str, value: dict[str, Any]) -> None:
                await super().send(topic, key, value)
                if silent in ("sent", "marking") and len(self.get_messages()) == 2:
                    # "marking": the row is marked in the database, and nobody hears of it.
                    proxy.silence_open_connections(answers_only=silent == "marking")

        publisher, producer = await _publisher(pool, service, _Producer())
        await publisher.publish(earlier, TOPIC)  # now the connection has every statement prepared: one that it
        assert await publisher.flush_outbox() == 1  # still had to prepare would wait for that answer, and not run
        await publisher.publish(event, TOPIC)
        if silent == "claim-unanswered":
            proxy.silence_open_connections(answers_only=True)
        elif silent == "claimed":
            proxy.silent_after = b"UPDATE 1\x00"  # the answer to the claim itself still arrives
        if silent == "claimed":
            assert await _within(publisher.flush_outbox(), 10) == 1
            assert proxy.silent_after is None
        else:
            with pytest.raises(TimeoutError):
                await _within(publisher.flush_outbox(), 10)
        status = {"claim-unanswered": "PUBLISHING", "claimed": "PUBLISHED", "sent": "PENDING", "marking": "PUBLISHED"}
        assert [r["status"] for r in await _rows(pg_migrated, service)] == ["PUBLISHED", status[silent]]
        if silent == "claim-unanswered":  # nobody knows of this claim: it goes stale after two minutes
            assert _sent(producer) == [str(earlier.metadata.event_id)]
            await pg_migrated.superuser_fetch(
                "UPDATE event_outbox SET claimed_at = now() - interval '121 seconds' "
                "WHERE source_service = $1 AND status = 'PUBLISHING'", service)
        await _within(publisher.flush_outbox(), 10)
        assert _sent(producer)[1:] == [str(event.metadata.event_id)] * (2 if silent == "sent" else 1)
        assert [r["status"] for r in await _rows(pg_migrated, service)] == ["PUBLISHED", "PUBLISHED"]


async def test_publish_in_a_callers_transaction_leaves_the_transaction_to_the_caller(pg_migrated, short_limits):
    """A database that is too slow for the insert: publish fails, the caller rolls back, the connection lives on."""
    service = _service()
    async with _pool(pg_migrated, size=1) as (_, pool):
        publisher, _ = await _publisher(pool, service)
        async with pool.acquire() as conn:
            async with pg_migrated.app_pool.acquire() as blocker, blocker.transaction():
                await blocker.execute("LOCK TABLE event_outbox IN SHARE MODE")
                transaction = conn.transaction()
                await transaction.start()
                with pytest.raises(EventPublishError):
                    await _within(publisher.publish(_crisis(), TOPIC, conn=conn), 5)
                assert not conn.is_closed()
                await _within(transaction.rollback(), 5)
            async with conn.transaction():
                await publisher.publish(_crisis(), TOPIC, conn=conn)
        assert [r["status"] for r in await _rows(pg_migrated, service)] == ["PENDING"]


async def test_publish_on_a_callers_silent_connection_fails_in_time(pg_migrated, short_limits):
    service = _service()
    async with _pool(pg_migrated, size=1) as (proxy, pool):
        publisher, _ = await _publisher(pool, service)
        conn = await pool.acquire()
        await conn.transaction().start()
        proxy.silence_open_connections()
        with pytest.raises(EventPublishError):
            await _within(publisher.publish(_crisis(), TOPIC, conn=conn), 5)
        assert not conn.is_closed()  # not the store's to close
        conn.terminate()
    assert await _rows(pg_migrated, service) == []


async def test_stopping_and_closing_the_pool_do_not_wait_for_a_silent_connection(pg_migrated, short_limits):
    async with _pool(pg_migrated, size=2) as (proxy, pool):
        publisher, _ = await _publisher(pool, _service())
        poller = OutboxPoller(publisher, stop_timeout_seconds=0.1)
        proxy.silence_open_connections()
        await poller.start()
        await asyncio.sleep(0.3)
        await _within(poller.stop(), 5)
        assert poller._task is not None and poller._task.done()
        store = PostgresDLQStore(pool)
        await store.count_unresolved()  # on a new connection, which goes silent too
        proxy.silence_open_connections()
        call = asyncio.create_task(store.count_unresolved())
        await asyncio.sleep(0.3)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await _within(call, 0.4)
        await _wait_until(lambda: pool.get_idle_size() == pool.get_size(), 5)  # the pool can be closed


async def test_a_connection_that_goes_silent_while_it_is_set_up_does_not_hold_up_the_call(pg_migrated, short_limits):
    """asyncpg then waits in ``close()`` without a limit, inside ``acquire(timeout=...)``."""
    async with _pool(pg_migrated, size=2, min_size=0) as (proxy, pool):
        store = PostgresOutboxStore(pool, source_service=_service())
        proxy.silent_after = b"server_version"  # connected; the type codecs are next
        with pytest.raises(TimeoutError):
            await _within(store.get_pending(), 6)
        assert proxy.silent_after is None
        assert await _within(store.get_pending(), 6) == []


async def test_a_silent_set_up_gives_its_place_back_to_a_pool_of_one(pg_migrated, short_limits, monkeypatch):
    monkeypatch.setattr(stores, "_OPEN_TIMEOUT_SECONDS", 4.0, raising=False)
    async with _pool(pg_migrated, size=1, min_size=0) as (proxy, pool):
        store = PostgresOutboxStore(pool, source_service=_service())
        proxy.silent_after = b"server_version"
        call = asyncio.create_task(store.get_pending())
        await _wait_until(lambda: proxy.silent_after is None, 5)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await _within(call, 0.4)
        await asyncio.sleep(2.0)
        assert await _within(store.get_pending(), 6) == []


async def test_a_reaper_run_and_a_ledger_check_recover(pg_migrated, short_limits):
    group, handled = f"g-06f1-{uuid4().hex[:8]}", []

    async def handler(event: Any) -> None:
        handled.append(event.metadata.event_id)

    dead, live = _crisis(), _crisis()
    record = DeadLetterRecord(
        original_topic=TOPIC, dlq_topic=f"{TOPIC}.dlq", original_event=dead.to_dict(), event_type=CRISIS,
        event_id=dead.metadata.event_id, user_id=dead.user_id, consumer_group=group, error_message="synthetic",
        error_type="RuntimeError")
    await PostgresDLQStore(pg_migrated.app_pool).save(record)
    async with _pool(pg_migrated, size=1) as (proxy, pool):
        reaper = DLQReaper(PostgresDLQStore(pool), handlers={group: {CRISIS: handler}}, interval_seconds=0.1)
        proxy.silence_open_connections()
        with structlog.testing.capture_logs() as logs:
            await reaper.start()
            try:
                await _wait_until(lambda: handled == [dead.metadata.event_id], 10)
                await asyncio.sleep(0.2)
            finally:
                await _within(reaper.stop(), 5)
        assert [e["error_type"] for e in logs if e["event"] == "dlq_reaper_run_failed"] == ["TimeoutError"]
        assert (await PostgresDLQStore(pg_migrated.app_pool).get(record.id)).resolution_notes == "redriven"

        consumer = EventConsumer(MockKafkaConsumerAdapter(), idempotency_store=PostgresIdempotencyStore(pool),
                                 consumer_group=group)
        consumer.register_handler(CRISIS, handler)
        proxy.silence_open_connections()
        first = await _within(consumer._process_message(TOPIC, 0, 1, live.to_dict()), 10)
        again = await _within(consumer._process_message(TOPIC, 0, 1, live.to_dict()), 10)
        assert (first.status, again.status) == (ProcessingStatus.SUCCESS, ProcessingStatus.SKIP)
        assert handled == [dead.metadata.event_id, live.metadata.event_id]
