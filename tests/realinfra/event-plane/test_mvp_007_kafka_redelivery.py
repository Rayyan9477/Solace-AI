"""MVP-007 / MVP-134 / MVP-135 (WS-06.4) on real Kafka and PostgreSQL: a failed, poison or uncommittable message is
redelivered or durably dead-lettered, never lost, and never holds up another partition.
"""
from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from decimal import Decimal
from typing import Any
from uuid import uuid4

import pytest
from aiokafka.admin import AIOKafkaAdminClient, NewTopic
from aiokafka.errors import CommitFailedError
from aiokafka.partitioner import DefaultPartitioner

from solace_events.config import KafkaSettings
from solace_events.consumer import EventConsumer, create_consumer
from solace_events.postgres_stores import PostgresDLQStore, PostgresIdempotencyStore
from solace_events.schemas import CrisisDetectedEvent, CrisisLevel

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

CRISIS = "safety.crisis.detected"
POISON = b"\x00\x01garbage"


def _crisis() -> CrisisDetectedEvent:
    return CrisisDetectedEvent(user_id=uuid4(), session_id=uuid4(), crisis_level=CrisisLevel.CRITICAL,
                               trigger_indicators=["synthetic_indicator"], detection_layer=1,
                               confidence=Decimal("0.9"), escalation_action="page_on_call")


async def _append(target: list[Any], item: Any) -> None:
    target.append(item)


async def _wait_until_async(probe: Callable[[], Awaitable[Any]], equals: Any, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while (value := await probe()) != equals:
        if time.monotonic() > deadline:
            raise AssertionError(f"expected {equals!r} within {timeout:g}s, last saw {value!r}")
        await asyncio.sleep(0.1)


async def _wait_until(predicate: Callable[[], bool], timeout: float) -> None:
    async def probe() -> bool:
        return predicate()
    await _wait_until_async(probe, True, timeout)


async def _topic_and_group(kafka: Any, partitions: int = 1) -> tuple[str, str]:
    suffix = uuid4().hex[:8]
    topic = f"test.mvp007.{suffix}"
    admin = AIOKafkaAdminClient(bootstrap_servers=kafka.bootstrap)
    await admin.start()
    try:
        await admin.create_topics([NewTopic(name=topic, num_partitions=partitions, replication_factor=1)])
    finally:
        await admin.close()
    return topic, f"g-007-{suffix}"


def _key_for(partition: int, partitions: int) -> str:
    """A key that aiokafka's default partitioner sends to ``partition``."""
    every = list(range(partitions))
    return next(key for key in (f"k{i}" for i in range(1000)) if DefaultPartitioner()(key.encode(), every, every) == partition)


def _consumer(kafka: Any, pg: Any, group: str, handler: Any, *, dlq_store: Any = None, **kwargs: Any) -> EventConsumer:
    consumer = create_consumer(group, kafka_settings=KafkaSettings(_env_file=None, bootstrap_servers=kafka.bootstrap),
                               dlq_store=dlq_store or PostgresDLQStore(pg.app_pool), **kwargs)
    consumer.register_handler(CRISIS, handler)
    return consumer


@asynccontextmanager
async def _consuming(consumer: EventConsumer, topic: str) -> AsyncIterator[asyncio.Task[None]]:
    await consumer.start([topic])
    task = asyncio.create_task(consumer.consume_loop())
    try:
        yield task
    finally:
        task.cancel()
        await consumer.stop()


async def _dlq_rows(pg: Any, group: str) -> list[Any]:
    return await pg.superuser_fetch(
        "SELECT event_id, retry_count, raw_payload, kafka_partition, kafka_offset FROM event_dead_letter "
        "WHERE consumer_group = $1 ORDER BY kafka_partition, kafka_offset", group)


class _DLQDownOnce:
    """The durable store, unreachable for its first save."""

    def __init__(self, pool: Any) -> None:
        self._store, self.failed = PostgresDLQStore(pool), 0

    async def save(self, record: Any) -> Any:
        if not self.failed:
            self.failed += 1
            raise ConnectionError("db down")
        return await self._store.save(record)


async def test_mvp_007_failed_handler_is_not_committed_and_is_redelivered_after_restart(kafka_bootstrap, pg_migrated):
    (topic, group), ev = await _topic_and_group(kafka_bootstrap), _crisis()
    await kafka_bootstrap.produce(topic, ev)
    attempted = asyncio.Event()

    async def failing(event: Any) -> None:
        attempted.set()
        raise RuntimeError("smtp relay unreachable")

    first = _consumer(kafka_bootstrap, pg_migrated, group, failing, retry_base_seconds=1.0)
    async with _consuming(first, topic):
        await asyncio.wait_for(attempted.wait(), 60)
    # left the block: the loop task was cancelled mid-retry, as in a crash
    assert await kafka_bootstrap.committed_offset(group, topic) is None
    handled: list[Any] = []
    second = _consumer(kafka_bootstrap, pg_migrated, group, lambda e: _append(handled, e.metadata.event_id))
    async with _consuming(second, topic):
        await _wait_until_async(lambda: kafka_bootstrap.committed_offset(group, topic), equals=1, timeout=60)
    assert handled == [ev.metadata.event_id]


async def test_mvp_007_dead_letter_row_is_durable_before_commit(kafka_bootstrap, pg_migrated):
    (topic, group), ev = await _topic_and_group(kafka_bootstrap), _crisis()
    await kafka_bootstrap.produce(topic, ev)

    async def failing(event: Any) -> None:
        raise RuntimeError("smtp relay unreachable")

    consumer = _consumer(kafka_bootstrap, pg_migrated, group, failing, max_attempts=5, retry_base_seconds=0.2)
    async with _consuming(consumer, topic):
        deadline = time.monotonic() + 60
        while True:
            offset = await kafka_bootstrap.committed_offset(group, topic)
            rows = await _dlq_rows(pg_migrated, group)          # read after the offset: a commit implies the row
            if offset is not None:
                break
            assert time.monotonic() < deadline, "nothing was committed"
            await asyncio.sleep(0.05)
    assert offset == 1
    assert [(row["event_id"], row["retry_count"]) for row in rows] == [(ev.metadata.event_id, 5)]


async def test_mvp_134_poison_bytes_go_to_the_dlq_and_the_partition_moves_on(kafka_bootstrap, pg_migrated):
    (topic, group), ev, handled = await _topic_and_group(kafka_bootstrap), _crisis(), []
    await kafka_bootstrap.produce(topic, POISON)
    await kafka_bootstrap.produce(topic, ev)
    consumer = _consumer(kafka_bootstrap, pg_migrated, group, lambda e: _append(handled, e.metadata.event_id))
    async with _consuming(consumer, topic):
        await _wait_until_async(lambda: kafka_bootstrap.committed_offset(group, topic), equals=2, timeout=60)
    (row,) = await _dlq_rows(pg_migrated, group)
    assert (row["raw_payload"], row["kafka_offset"], handled) == (POISON, 0, [ev.metadata.event_id])


async def test_mvp_007_b5_uncommittable_poison_is_sought_back_to_and_the_crisis_behind_it_is_delivered(
    kafka_bootstrap, pg_migrated,
):
    """Bug round B-5 with the dead-letter store down for the first save."""
    (topic, group), ev, handled = await _topic_and_group(kafka_bootstrap), _crisis(), []
    await kafka_bootstrap.produce(topic, POISON)
    await kafka_bootstrap.produce(topic, ev)
    dlq = _DLQDownOnce(pg_migrated.app_pool)

    async def handler(event: Any) -> None:
        handled.append((event.metadata.event_id, len(await _dlq_rows(pg_migrated, group))))

    consumer = _consumer(kafka_bootstrap, pg_migrated, group, handler, dlq_store=dlq, retry_base_seconds=0.2)
    async with _consuming(consumer, topic):
        await _wait_until_async(lambda: kafka_bootstrap.committed_offset(group, topic), equals=2, timeout=60)
    assert dlq.failed == 1
    assert handled == [(ev.metadata.event_id, 1)]                # handled once, and only after the poison was stored
    (row,) = await _dlq_rows(pg_migrated, group)
    assert (row["raw_payload"], row["kafka_offset"]) == (POISON, 0)


async def test_mvp_135_failed_commit_is_redelivered_and_the_ledger_prevents_a_second_page(kafka_bootstrap, pg_migrated):
    (topic, group), handled = await _topic_and_group(kafka_bootstrap), []
    events = [_crisis() for _ in range(4)]
    for ev in events:
        await kafka_bootstrap.produce(topic, ev)
    consumer = _consumer(kafka_bootstrap, pg_migrated, group, lambda e: _append(handled, e.metadata.event_id),
                         idempotency_store=PostgresIdempotencyStore(pg_migrated.app_pool), retry_base_seconds=0.2)
    real_commit, attempts = consumer._consumer.commit, []

    async def commit(offsets: dict[tuple[str, int], int]) -> None:
        attempts.append(offsets[(topic, 0)])
        if attempts == [1, 2]:
            raise CommitFailedError("group rebalanced")
        await real_commit(offsets)

    consumer._consumer.commit = commit  # type: ignore[method-assign]
    async with _consuming(consumer, topic):
        await _wait_until_async(lambda: kafka_bootstrap.committed_offset(group, topic), equals=4, timeout=60)
    assert attempts == [1, 2, 2, 3, 4]
    assert handled == [ev.metadata.event_id for ev in events]


async def test_mvp_135_a_rebalance_with_a_message_in_flight_loses_nothing(kafka_bootstrap, pg_migrated):
    """A second member joins while the first holds a message of each partition; both then drain the topic."""
    topic, group = await _topic_and_group(kafka_bootstrap, partitions=2)
    events = [_crisis() for _ in range(12)]
    for i, ev in enumerate(events):
        await kafka_bootstrap.produce(topic, ev, key=_key_for(i % 2, 2))
    started, release, handled = asyncio.Event(), asyncio.Event(), []

    async def held(event: Any) -> None:
        started.set()
        await release.wait()
        handled.append(event.metadata.event_id)

    ledger = PostgresIdempotencyStore(pg_migrated.app_pool)
    first = _consumer(kafka_bootstrap, pg_migrated, group, held, idempotency_store=ledger, retry_base_seconds=0.2)
    second = _consumer(kafka_bootstrap, pg_migrated, group, lambda e: _append(handled, e.metadata.event_id),
                       idempotency_store=ledger, retry_base_seconds=0.2)

    def assigned(consumer: EventConsumer) -> int:
        return len(consumer._consumer._consumer.assignment())

    async with _consuming(first, topic):
        await asyncio.wait_for(started.wait(), 60)
        async with _consuming(second, topic):
            await _wait_until(lambda: (assigned(first), assigned(second)) == (1, 1), 90)
            release.set()
            for partition in (0, 1):
                await _wait_until_async(
                    lambda p=partition: kafka_bootstrap.committed_offset(group, topic, partition=p), equals=6, timeout=90)
    assert set(handled) == {ev.metadata.event_id for ev in events}
    # At least once, and the only repeats are the two messages that were in flight during the rebalance.
    assert len(handled) <= len(events) + 2
    assert await _dlq_rows(pg_migrated, group) == []


async def test_crisis_review_f1_retries_on_one_partition_do_not_block_another_on_kafka(kafka_bootstrap, pg_migrated):
    topic, group = await _topic_and_group(kafka_bootstrap, partitions=2)
    stuck, other, handled, retrying = _crisis(), _crisis(), [], asyncio.Event()
    await kafka_bootstrap.produce(topic, stuck, key=_key_for(0, 2))

    async def handler(event: Any) -> None:
        if event.metadata.event_id == stuck.metadata.event_id:
            retrying.set()
            raise RuntimeError("smtp relay unreachable")
        handled.append(event.metadata.event_id)

    consumer = _consumer(kafka_bootstrap, pg_migrated, group, handler, max_attempts=5, retry_base_seconds=1.0)
    async with _consuming(consumer, topic):
        await asyncio.wait_for(retrying.wait(), 60)              # partition 0 is now held for about 15 s
        await kafka_bootstrap.produce(topic, other, key=_key_for(1, 2))
        await _wait_until_async(
            lambda: kafka_bootstrap.committed_offset(group, topic, partition=1), equals=1, timeout=5)
        assert handled == [other.metadata.event_id]
        assert await kafka_bootstrap.committed_offset(group, topic, partition=0) is None
        await _wait_until_async(
            lambda: kafka_bootstrap.committed_offset(group, topic, partition=0), equals=1, timeout=60)
        (row,) = await _dlq_rows(pg_migrated, group)
    assert (row["event_id"], row["kafka_partition"], row["retry_count"]) == (stuck.metadata.event_id, 0, 5)


async def test_mvp_135_a_topic_added_to_a_running_consumer_is_consumed_and_the_first_one_too(kafka_bootstrap, pg_migrated):
    """aiokafka's subscribe replaces the subscription and rebalances; both topics must be read afterwards."""
    topic, group = await _topic_and_group(kafka_bootstrap)
    added, _ = await _topic_and_group(kafka_bootstrap)
    events, handled = [_crisis() for _ in range(3)], []
    await kafka_bootstrap.produce(topic, events[0])
    consumer = _consumer(kafka_bootstrap, pg_migrated, group, lambda e: _append(handled, e.metadata.event_id))
    async with _consuming(consumer, topic):
        await _wait_until_async(lambda: kafka_bootstrap.committed_offset(group, topic), equals=1, timeout=60)
        await consumer.add_topics([added])
        await kafka_bootstrap.produce(added, events[1])
        await kafka_bootstrap.produce(topic, events[2])
        await _wait_until_async(lambda: kafka_bootstrap.committed_offset(group, added), equals=1, timeout=60)
        await _wait_until_async(lambda: kafka_bootstrap.committed_offset(group, topic), equals=2, timeout=60)
    assert sorted(handled) == sorted(ev.metadata.event_id for ev in events)


async def test_mvp_135_stop_leaves_an_unfinished_message_for_the_next_member(kafka_bootstrap, pg_migrated):
    """An orderly ``stop()`` in the middle of the retries: nothing committed, nothing dead-lettered, then redelivered."""
    (topic, group), ev, handled, attempted = await _topic_and_group(kafka_bootstrap), _crisis(), [], asyncio.Event()
    await kafka_bootstrap.produce(topic, ev)

    async def failing(event: Any) -> None:
        attempted.set()
        raise RuntimeError("smtp relay unreachable")

    first = _consumer(kafka_bootstrap, pg_migrated, group, failing, retry_base_seconds=5.0)
    await first.start([topic])
    loop_task = asyncio.create_task(first.consume_loop())
    try:
        await asyncio.wait_for(attempted.wait(), 60)
        await asyncio.wait_for(first.stop(), 4.5)
    finally:
        loop_task.cancel()
    assert await kafka_bootstrap.committed_offset(group, topic) is None
    assert await _dlq_rows(pg_migrated, group) == []
    second = _consumer(kafka_bootstrap, pg_migrated, group, lambda e: _append(handled, e.metadata.event_id))
    async with _consuming(second, topic):
        await _wait_until_async(lambda: kafka_bootstrap.committed_offset(group, topic), equals=1, timeout=60)
    assert handled == [ev.metadata.event_id]
