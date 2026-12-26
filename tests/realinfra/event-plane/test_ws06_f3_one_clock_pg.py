"""WS-06.F3 on real PostgreSQL: a service whose clock is wrong delays no event, and a crisis event whose first publish met
a silent database reaches the outbox with its own id.
"""
from __future__ import annotations

import asyncio
import contextlib
import importlib.util
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import uuid4

import asyncpg
import pytest

from solace_events import dead_letter, postgres_stores, publisher, reaper
from solace_events.dead_letter import DeadLetterRecord
from solace_events.postgres_stores import PostgresDLQStore, PostgresOutboxStore
from solace_events.publisher import EventPublisher, MockKafkaProducerAdapter, OutboxRecord
from solace_events.reaper import DLQReaper
from solace_events.schemas import CrisisDetectedEvent, CrisisLevel
from solace_testing.realinfra import _codec_init

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

TEN_MINUTES = timedelta(minutes=10)
# Seconds from the database's now to a column.
FROM_NOW = "EXTRACT(EPOCH FROM {} - clock_timestamp())::float8"


class _Broker(MockKafkaProducerAdapter):
    """Refuses every send while ``down``."""

    down = False

    async def send(self, topic: str, key: str, value: dict[str, Any]) -> None:
        if self.down:
            raise ConnectionError("synthetic")
        await super().send(topic, key, value)


@pytest.fixture(params=[TEN_MINUTES, -TEN_MINUTES, timedelta(0)], ids=["ahead", "behind", "right"])
def service_clock(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> timedelta:
    """The clock of the service is wrong by ten minutes; that of the database is not touched."""

    class _Wrong(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> datetime:  # type: ignore[override]
            return datetime.now(tz) + request.param

    for module in (publisher, postgres_stores, dead_letter, reaper):
        monkeypatch.setattr(module, "datetime", _Wrong, raising=False)
    return request.param


def _crisis() -> CrisisDetectedEvent:
    return CrisisDetectedEvent(user_id=uuid4(), session_id=uuid4(), crisis_level=CrisisLevel.CRITICAL,
                               trigger_indicators=["self_harm"], detection_layer=1, confidence=Decimal("0.9"),
                               escalation_action="page_on_call")


def _service() -> str:
    return f"svc-06f3-{uuid4().hex[:8]}"


async def _outbox(pg: Any, service: str) -> Any:
    (row,) = await pg.superuser_fetch(
        f"SELECT status, {FROM_NOW.format('published_at')} AS published, {FROM_NOW.format('next_retry_at')} AS due "
        "FROM event_outbox WHERE source_service = $1", service)
    return row


async def _letter(pg: Any, group: str) -> Any:
    (row,) = await pg.superuser_fetch(
        f"SELECT resolved, redrive_count, {FROM_NOW.format('next_retry_at')} AS due "
        "FROM event_dead_letter WHERE consumer_group = $1", group)
    return row


async def test_ws06_f3_a_failed_event_is_due_after_its_backoff_whatever_the_service_clock_says(
        pg_migrated: Any, service_clock: timedelta) -> None:
    service, broker = _service(), _Broker()
    store = PostgresOutboxStore(pg_migrated.app_pool, source_service=service)
    events = EventPublisher(broker, store, True, source_service=service, retry_base_seconds=2.0)
    await events.start()
    await store.save(OutboxRecord.from_event(_crisis()))
    broker.down = True
    await events.flush_outbox()
    row = await _outbox(pg_migrated, service)
    assert row["status"] == "PENDING" and row["due"] == pytest.approx(2.0, abs=1.0)
    broker.down = False
    assert await events.flush_outbox() == 0  # its backoff is not over
    await asyncio.sleep(2.1)
    assert await events.flush_outbox() == 1
    row = await _outbox(pg_migrated, service)
    assert row["status"] == "PUBLISHED" and row["published"] == pytest.approx(0.0, abs=1.0)


async def test_ws06_f3_a_dead_letter_is_due_after_its_backoff_whatever_the_service_clock_says(
        pg_migrated: Any, service_clock: timedelta) -> None:
    service, broker = _service(), _Broker()
    store, letters = PostgresOutboxStore(pg_migrated.app_pool, source_service=service), PostgresDLQStore(pg_migrated.app_pool)
    events = EventPublisher(broker, store, True, dlq_store=letters, source_service=service, max_retries=1,
                            retry_base_seconds=2.0)
    await events.start()
    await store.save(OutboxRecord.from_event(_crisis()))
    broker.down = True
    await events.flush_outbox()
    group = f"outbox:{service}"
    assert (await _outbox(pg_migrated, service))["status"] == "FAILED"
    assert (await _letter(pg_migrated, group))["due"] == pytest.approx(2.0, abs=1.0)
    taken: list[DeadLetterRecord] = []

    async def requeue(record: DeadLetterRecord) -> None:
        taken.append(record)
        if len(taken) == 1:
            raise ConnectionError("synthetic")

    dlq_reaper = DLQReaper(letters, handlers={}, outbox_requeue=requeue, outbox_group=group, backoff_base_seconds=2.0)
    assert (await dlq_reaper.run_once()).failed == 0 and taken == []
    await asyncio.sleep(2.1)
    assert (await dlq_reaper.run_once()).failed == 1
    row = await _letter(pg_migrated, group)
    assert (row["resolved"], row["redrive_count"]) == (False, 1) and row["due"] == pytest.approx(2.0, abs=1.0)
    await asyncio.sleep(2.1)
    assert (await dlq_reaper.run_once()).requeued == 1 and (await _letter(pg_migrated, group))["resolved"] is True


async def test_ws06_f3_a_claim_that_is_given_back_keeps_the_time_it_had(pg_migrated: Any, service_clock: timedelta) -> None:
    store = PostgresOutboxStore(pg_migrated.app_pool, source_service=_service())
    await store.save(OutboxRecord.from_event(_crisis()))
    (claimed,) = await store.get_pending()
    assert await store.reset_to_pending(claimed.id, delay_seconds=0.0)
    (again,) = await store.get_pending()
    assert await store.reset_to_pending(again.id, next_retry_at=again.next_retry_at)
    (last,) = await store.get_pending()
    assert last.next_retry_at == again.next_retry_at is not None
    assert abs((last.next_retry_at - datetime.now(UTC)).total_seconds()) < 5


def _proxy() -> type:
    """By path: this directory is no package, and its name is no module name."""
    path = Path(__file__).with_name("test_mvp_353_lag_and_backlog.py")
    spec = importlib.util.spec_from_file_location("_ws06_f3_mvp_353", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._Proxy


@contextlib.asynccontextmanager
async def _pool(pg: Any) -> AsyncIterator[tuple[Any, asyncpg.Pool]]:
    async with _proxy()(pg.dsn_app) as proxy:
        pool = await asyncpg.create_pool(proxy.dsn, min_size=2, max_size=2, command_timeout=60, init=_codec_init())
        try:
            yield proxy, pool
        finally:
            pool.terminate()


async def test_ws06_f3_a_page_that_met_a_silent_database_reaches_the_outbox_with_its_own_id(pg_migrated: Any) -> None:
    """The first try is given up after half a second. The retrier goes on until the host answers again.

    A try that was given up can still arrive then, so there may be more than one row; a consumer drops the second.
    """
    from solace_events.publish_retry import EventPublishRetrier, publish_within

    service, event = _service(), _crisis()
    async with _pool(pg_migrated) as (proxy, pool):
        events = EventPublisher(MockKafkaProducerAdapter(), PostgresOutboxStore(pool, source_service=service), True,
                                source_service=service)
        await events.start()
        retrier = EventPublishRetrier(events.publish, service_name=service, log_prefix="svc_crisis",
                                      base_backoff_seconds=0.1, attempt_timeout_seconds=1.0)
        proxy._forwarding.clear()  # the host is frozen: nothing answers, on new connections either
        assert await publish_within(events.publish, event, 0.5, service_name=service) == "TimeoutError"
        retrier.submit(event)
        task = asyncio.create_task(retrier.run(interval_seconds=0.1))
        await asyncio.sleep(2.5)
        assert retrier.pending() == 1
        proxy._forwarding.set()
        async with asyncio.timeout(60):
            while retrier.pending():
                await asyncio.sleep(0.1)
        task.cancel()
        await asyncio.wait({task})
    rows = await pg_migrated.superuser_fetch(
        "SELECT event_id, status FROM event_outbox WHERE source_service = $1", service)
    assert {row["event_id"] for row in rows} == {event.metadata.event_id}
