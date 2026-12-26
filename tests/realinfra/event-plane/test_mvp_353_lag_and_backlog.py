"""MVP-353 (WS-06.10) on real Kafka and PostgreSQL: a stuck consumer, an outbox that does not drain and the lag of the
crisis group show on ``/metrics``, whichever process still runs.

The planes run with ``strict=False`` because the test broker is published on localhost, which a strict plane refuses.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

import asyncpg
import docker.errors
import pytest
from prometheus_client import REGISTRY

from solace_events import service_plane
from solace_events.config import KafkaSettings
from solace_events.dead_letter import DeadLetterRecord
from solace_events.postgres_stores import PostgresDLQStore, PostgresOutboxStore
from solace_events.publisher import OutboxRecord
from solace_events.schemas import CrisisDetectedEvent, CrisisLevel
from solace_events.service_plane import ServiceEventPlane

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

CRISIS = "safety.crisis.detected"


def _crisis() -> CrisisDetectedEvent:
    return CrisisDetectedEvent(user_id=uuid4(), session_id=uuid4(), crisis_level=CrisisLevel.CRITICAL,
                               trigger_indicators=["synthetic_indicator"], detection_layer=1,
                               confidence=Decimal("0.9"), escalation_action="page_on_call")


async def _wait_until(condition: Callable[[], Any], timeout: float) -> None:
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.05)


def _lag(group: str, topic: str) -> float | None:
    return REGISTRY.get_sample_value("solace_consumer_lag", {"group": group, "topic": topic})


def _plane(service: str, kafka: Any, pg: Any, **kwargs: Any) -> ServiceEventPlane:
    return ServiceEventPlane(service, pool=pg.app_pool, kafka_settings=KafkaSettings(bootstrap_servers=kafka.bootstrap),
                             strict=False, metrics_interval_seconds=1.0, **kwargs)


async def _pause(kafka: Any) -> None:
    """Freeze the broker. On a loaded machine runc may need several tries ("unable to freeze")."""
    for tries_left in reversed(range(20)):
        try:
            return await asyncio.to_thread(kafka.pause)
        except docker.errors.APIError as e:
            if "unable to freeze" not in str(e) or not tries_left:
                raise
        await asyncio.sleep(0.5)


async def test_mvp_353_stuck_consumer_shows_lag(kafka_bootstrap, pg_migrated):
    topic, group, release = f"test.mvp353.{uuid4().hex[:8]}", f"g-353-{uuid4().hex[:6]}", asyncio.Event()
    for _ in range(12):
        await kafka_bootstrap.produce(topic, _crisis())
    plane = _plane(f"svc-353-{uuid4().hex[:6]}", kafka_bootstrap, pg_migrated)

    async def stuck(event: Any) -> None:
        await release.wait()

    plane.subscribe(topic, [CRISIS], stuck, group_id=group)
    await plane.start()
    try:
        await _wait_until(lambda: (_lag(group, topic) or 0) >= 11, timeout=60)
        assert plane._groups[group].consumer.metrics.current_lag >= 11
        release.set()
        await _wait_until(lambda: _lag(group, topic) == 0, timeout=60)
    finally:
        release.set()
        await plane.stop()


async def test_mvp_353_undrained_outbox_ages(kafka_bootstrap, pg_migrated):
    """The broker hangs, and so does every lag sample; the age of the crisis event still grows."""
    service = f"svc-353-{uuid4().hex[:6]}"
    labels = {"service": service}
    plane = _plane(service, kafka_bootstrap, pg_migrated)
    await _pause(kafka_bootstrap)
    try:
        await plane.start()
        await plane.publish(_crisis())
        await asyncio.sleep(6.5)
        assert REGISTRY.get_sample_value("solace_outbox_oldest_pending_seconds", labels) >= 5
        assert REGISTRY.get_sample_value("solace_outbox_pending", labels) == 1
        assert REGISTRY.get_sample_value("solace_dlq_unresolved", {"group": f"outbox:{service}"}) == 0
        started = asyncio.get_running_loop().time()
        await plane.stop()
        assert asyncio.get_running_loop().time() - started < 5.0  # the runtime's limit, with a lag sample in flight
    finally:
        kafka_bootstrap.unpause()
        await plane.stop()


async def test_crisis_review_f13_watched_group_lag_is_sampled_by_a_plane_that_does_not_consume_it(
        kafka_bootstrap, pg_migrated):
    tag = uuid4().hex[:8]
    topic, group, absent = f"test.f13.{tag}", f"g-f13-{tag}", f"test.f13.absent.{tag}"
    await kafka_bootstrap.produce(topic, _crisis())
    before = set(asyncio.all_tasks())
    plane = _plane(f"svc-f13-{tag}", kafka_bootstrap, pg_migrated, watch_lag=((group, topic), (group, absent)))
    await plane.start()
    try:
        await _wait_until(lambda: _lag(group, topic) == 1, timeout=30)
        await kafka_bootstrap.produce(topic, _crisis())
        await _wait_until(lambda: _lag(group, topic) == 2, timeout=30)
        # The watch reads. It neither commits for the group nor creates a topic it asks about.
        assert await kafka_bootstrap.committed_offset(group, topic) is None
        assert absent not in await _topics(kafka_bootstrap)
        assert _lag(group, absent) is None
    finally:
        await plane.stop()
    await _wait_until(lambda: set(asyncio.all_tasks()) <= before, timeout=5)  # no client left a task behind


async def _topics(kafka: Any) -> list[str]:
    from aiokafka.admin import AIOKafkaAdminClient

    admin = AIOKafkaAdminClient(bootstrap_servers=kafka.bootstrap)
    try:
        await admin.start()
        return await admin.list_topics()
    finally:
        await admin.close()


@pytest.fixture(autouse=True)
def _rows_keep_the_age_the_setup_gave_them(monkeypatch: pytest.MonkeyPatch) -> None:
    """The store dates a row by the database's clock (WS-04.F5); the rows these tests seed have an age of their own."""
    save = PostgresOutboxStore.save

    async def seed(self: PostgresOutboxStore, record: OutboxRecord, **kwargs: Any) -> None:
        await save(self, record, **kwargs)
        async with self._pool.acquire() as conn:
            await conn.execute("UPDATE event_outbox SET created_at = $2 WHERE id = $1", record.id, record.created_at)

    monkeypatch.setattr(PostgresOutboxStore, "save", seed)


async def test_mvp_353_pending_stats_reads_only_the_unsent_rows_of_its_own_service(pg_migrated):
    tag = uuid4().hex[:6]
    mine, other = (PostgresOutboxStore(pg_migrated.app_pool, source_service=f"svc-353-{n}-{tag}") for n in "ab")
    assert await mine.pending_stats() == (0, 0.0)
    records = [OutboxRecord.from_event(_crisis(), "test.mvp353") for _ in range(3)]
    records[0].created_at = datetime.now(UTC) - timedelta(seconds=300)
    for record in records:
        await mine.save(record)
    old = OutboxRecord.from_event(_crisis(), "test.mvp353")
    old.created_at = datetime.now(UTC) - timedelta(days=1)
    await other.save(old)
    (claimed,) = await mine.get_pending(limit=1)  # PUBLISHING still counts: nobody has received it
    assert claimed.id == records[0].id
    count, oldest = await mine.pending_stats()
    assert type(count) is int and type(oldest) is float
    assert count == 3 and 300 <= oldest < 360
    await mine.mark_published(claimed.id)
    count, oldest = await mine.pending_stats()
    assert count == 2 and 0.0 <= oldest < 60
    ahead = PostgresOutboxStore(pg_migrated.app_pool, source_service=f"svc-353-c-{tag}")
    future = OutboxRecord.from_event(_crisis(), "test.mvp353")
    future.created_at = datetime.now(UTC) + timedelta(seconds=30)  # the service's clock is ahead of the database's
    await ahead.save(future)
    assert await ahead.pending_stats() == (1, 0.0)


class _Proxy:
    """A TCP proxy before the database whose open connections can go silent, as after a failover or a firewall drop:
    nobody closes them and nothing answers on them. New connections work."""

    def __init__(self, dsn: str) -> None:
        self._url = urlsplit(dsn)
        self._forwarding = asyncio.Event()  # of the connections that open from now on
        self._forwarding.set()
        self._pumps: set[asyncio.Task[None]] = set()
        self._writers: list[asyncio.StreamWriter] = []

    async def __aenter__(self) -> _Proxy:
        self._server = await asyncio.start_server(self._accept, "127.0.0.1", 0)
        port = self._server.sockets[0].getsockname()[1]
        login = self._url.netloc.rpartition("@")[0]
        self.dsn = urlunsplit(self._url._replace(netloc=f"{login}@127.0.0.1:{port}"))
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        self._server.close()
        for pump in self._pumps:
            pump.cancel()
        for writer in self._writers:
            writer.transport.abort()

    async def _accept(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        there_reader, there_writer = await asyncio.open_connection(self._url.hostname, self._url.port)
        self._writers += [writer, there_writer]
        for source, target in ((reader, there_writer), (there_reader, writer)):
            self._pumps.add(asyncio.create_task(self._pump(source, target, self._forwarding)))

    @staticmethod
    async def _pump(source: asyncio.StreamReader, target: asyncio.StreamWriter, forwarding: asyncio.Event) -> None:
        with contextlib.suppress(ConnectionError):
            while data := await source.read(65536):
                await forwarding.wait()
                target.write(data)
            await forwarding.wait()
            target.close()

    def silence_open_connections(self) -> None:
        self._forwarding.clear()
        self._forwarding = asyncio.Event()
        self._forwarding.set()


async def test_mvp_353_a_backlog_shows_after_the_open_database_connections_went_silent(pg_migrated, monkeypatch):
    """The sampler must not wait for a dead connection until TCP gives up: the old 0 would say that all is well."""
    monkeypatch.setattr(service_plane, "SAMPLE_TIMEOUT_SECONDS", 1.0)
    service = f"svc-353-dead-{uuid4().hex[:6]}"
    event = _crisis()

    def seen() -> tuple[float | None, float | None]:
        return (REGISTRY.get_sample_value("solace_outbox_oldest_pending_seconds", {"service": service}),
                REGISTRY.get_sample_value("solace_dlq_unresolved", {"group": f"outbox:{service}"}))

    async with _Proxy(pg_migrated.dsn_app) as proxy:
        pool = await asyncpg.create_pool(proxy.dsn, min_size=4, max_size=4, command_timeout=60)  # as PostgresClient
        plane = ServiceEventPlane(service, pool=pool, strict=False, use_mock=True, metrics_interval_seconds=0.2)
        sampler = asyncio.create_task(plane._sample_metrics())  # not started: its poller would send the event
        try:
            await _wait_until(lambda: seen() == (0, 0), timeout=20)
            proxy.silence_open_connections()
            old = OutboxRecord.from_event(event, "test.mvp353")
            old.created_at = datetime.now(UTC) - timedelta(seconds=600)
            await PostgresOutboxStore(pg_migrated.app_pool, source_service=service).save(old)
            await PostgresDLQStore(pg_migrated.app_pool).save(DeadLetterRecord.from_consumer_failure(
                consumer_group=f"outbox:{service}", topic="test.mvp353", partition=0, offset=0, value=event.to_dict(),
                error=RuntimeError("synthetic failure"), attempts=1, retriable=False, event=event))
            await _wait_until(lambda: (seen()[0] or 0) >= 600 and seen()[1] == 1, timeout=20)
            assert not sampler.done()
        finally:
            sampler.cancel()
            pool.terminate()
            await asyncio.wait({sampler}, timeout=5)


async def test_mvp_353_stop_ends_a_sampler_that_waits_on_silent_database_connections(pg_migrated):
    """The timed-out release replaces the cancellation, and a sampler that goes on would outlive its plane."""
    service = f"svc-353-stop-{uuid4().hex[:6]}"
    async with _Proxy(pg_migrated.dsn_app) as proxy:
        pool = await asyncpg.create_pool(proxy.dsn, min_size=4, max_size=4, command_timeout=60)  # as PostgresClient
        plane = ServiceEventPlane(service, pool=pool, strict=False, use_mock=True, metrics_interval_seconds=0.2)
        plane._sampler = sampler = asyncio.create_task(plane._sample_metrics())  # alone: see the test above
        try:
            await _wait_until(lambda: REGISTRY.get_sample_value(
                "solace_dlq_unresolved", {"group": f"outbox:{service}"}) == 0, timeout=20)
            proxy.silence_open_connections()
            await asyncio.sleep(0.6)  # both database samples now wait for an answer
            assert not sampler.done()
            await asyncio.wait_for(plane._stop_sampler(), timeout=10)
            assert sampler.done()
        finally:
            sampler.cancel()
            pool.terminate()
            await asyncio.wait({sampler}, timeout=5)


class _RecordingPool:
    """Keeps the statement and the arguments that a store sends, and answers with no rows."""

    def __init__(self) -> None:
        self.sent: list[tuple[Any, ...]] = []

    async def acquire(self, *, timeout: float | None = None) -> Any:
        return SimpleNamespace(fetch=self._fetch)

    async def release(self, conn: Any, *, timeout: float | None = None) -> None:
        return None

    async def _fetch(self, *statement: Any) -> list[Any]:
        self.sent.append(statement)
        return []


async def test_ws06_6_handoff_the_claim_reads_its_rows_in_index_order(pg_migrated):
    """After a long outage every poll (ten a second) would otherwise sort the whole backlog of the service.

    The plan is of the statement that the store sends, with the arguments that a flush gives it.
    """
    service = f"svc-353-ix-{uuid4().hex[:6]}"
    recorder = _RecordingPool()
    store = PostgresOutboxStore(recorder, source_service=service)
    await store.get_pending()
    await store.get_pending(exclude_topics=["solace.users"])  # while that topic fails
    for never_sent in (True, False):  # the two lanes of a failing topic
        await store.get_pending(1, only_topics=["test.mvp353"], never_sent=never_sent)
    async with pg_migrated.app_pool.acquire() as conn:
        await conn.execute(
            """INSERT INTO event_outbox (id, source_service, event_id, event_type, event_payload, aggregate_id, topic,
                                         partition_key, created_at, retry_count, next_retry_at)
               SELECT gen_random_uuid(), $1, gen_random_uuid(), 'x', '{}'::jsonb, gen_random_uuid(), 'test.mvp353', 'k',
                      now() - make_interval(secs => n), n % 2, CASE n % 2 WHEN 1 THEN now() END
               FROM generate_series(1, 5000) AS n""", service)
    await pg_migrated.superuser_fetch("ANALYZE event_outbox")
    try:
        for sql, *arguments in recorder.sent:
            (row,) = await pg_migrated.superuser_fetch(f"EXPLAIN (FORMAT JSON) {sql}", *arguments)
            plan = row[0] if isinstance(row[0], str) else json.dumps(row[0])
            assert "ix_event_outbox_claimable" in plan and '"Sort"' not in plan, plan
        assert len(recorder.sent) == 4
    finally:
        await pg_migrated.superuser_fetch("DELETE FROM event_outbox WHERE source_service = $1", service)
