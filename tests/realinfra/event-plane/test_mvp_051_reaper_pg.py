"""MVP-051 / MVP-137 (WS-06.7) on real PostgreSQL: the reaper's lease claim, its settling of a row and the requeue of an
outbox dead letter; and a failing topic's never-sent rows go ahead of its retries.
"""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any
from uuid import uuid4

import pytest

from solace_events import reaper as reaper_module
from solace_events.dead_letter import DeadLetterRecord
from solace_events.postgres_stores import (
    PostgresDLQStore,
    PostgresIdempotencyStore,
    PostgresOutboxStore,
)
from solace_events.publisher import EventPublisher, MockKafkaProducerAdapter, OutboxRecord
from solace_events.reaper import DLQReaper, outbox_requeuer
from solace_events.schemas import CrisisDetectedEvent, CrisisLevel

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

CRISIS = "safety.crisis.detected"


def _crisis() -> CrisisDetectedEvent:
    return CrisisDetectedEvent(user_id=uuid4(), session_id=uuid4(), crisis_level=CrisisLevel.CRITICAL,
                               trigger_indicators=["synthetic_indicator"], detection_layer=1,
                               confidence=Decimal("0.9"), escalation_action="page_on_call")


def _dlq(event: Any, *, group: str, **fields: Any) -> DeadLetterRecord:
    values: dict[str, Any] = {
        "original_topic": "solace.safety", "dlq_topic": "solace.safety.dlq", "original_event": event.to_dict(),
        "event_type": event.event_type, "event_id": event.metadata.event_id, "user_id": event.user_id,
        "consumer_group": group, "error_message": "first failure", "error_type": "RuntimeError", **fields}
    return DeadLetterRecord(**values)


def _group() -> str:
    return f"g-051-{uuid4().hex[:6]}"


@pytest.fixture(autouse=True)
def _rows_keep_the_age_the_setup_gave_them(monkeypatch: pytest.MonkeyPatch) -> None:
    """The store dates a row by the database's clock (WS-04.F5); the rows these tests seed have an age of their own."""
    save = PostgresOutboxStore.save

    async def seed(self: PostgresOutboxStore, record: OutboxRecord, **kwargs: Any) -> None:
        await save(self, record, **kwargs)
        async with self._pool.acquire() as conn:
            await conn.execute("UPDATE event_outbox SET created_at = $2 WHERE id = $1", record.id, record.created_at)

    monkeypatch.setattr(PostgresOutboxStore, "save", seed)


async def test_mvp_051_two_reapers_never_redrive_the_same_row_twice(pg_migrated):
    group = _group()
    store = PostgresDLQStore(pg_migrated.app_pool)
    rows = [_dlq(_crisis(), group=group) for _ in range(20)]
    for r in rows:
        await store.save(r)
    seen = []

    async def handler(event):
        seen.append(event.metadata.event_id)
        await asyncio.sleep(0.01)

    r1 = DLQReaper(store, handlers={group: {CRISIS: handler}}, batch_size=10)
    r2 = DLQReaper(store, handlers={group: {CRISIS: handler}}, batch_size=10)
    await asyncio.gather(r1.run_once(), r2.run_once())
    assert sorted(seen) == sorted(r.event_id for r in rows)
    assert (await store.count_unresolved_by_group([group]))[group] == 0
    stored = await store.get(rows[0].id)
    assert stored.resolution_notes == "redriven" and stored.resolved_at is not None


async def test_mvp_137_rows_are_claimed_never_tried_first_then_by_due_time(pg_migrated):
    group, now, store = _group(), datetime.now(UTC), PostgresDLQStore(pg_migrated.app_pool)
    newer, older = (_dlq(_crisis(), group=group, dlq_entry_at=now - timedelta(minutes=m)) for m in (1, 2))
    due_late, due_early = (_dlq(_crisis(), group=group, next_retry_at=now - timedelta(minutes=m)) for m in (3, 4))
    not_due = _dlq(_crisis(), group=group, next_retry_at=now + timedelta(minutes=5))
    resolved, parked = _dlq(_crisis(), group=group, resolved=True), _dlq(_crisis(), group=group, is_retriable=False)
    for r in (due_late, newer, not_due, resolved, parked, due_early, older):
        await store.save(r)
    assert await store.claim_redrivable([], 10, 60.0) == []
    first = await store.claim_redrivable([group], 3, 60.0)
    assert [r.id for r in first] == [older.id, newer.id, due_early.id]
    assert [r.id for r in await store.claim_redrivable([group], 3, 60.0)] == [due_late.id]
    await store.release_redrivable(first[:1])
    assert [r.id for r in await store.claim_redrivable([group], 3, 60.0)] == [older.id]
    assert await store.count_unresolved_by_group([group, "g-051-none"]) == {group: 6, "g-051-none": 0}


async def test_mvp_137_a_released_row_keeps_its_place(pg_migrated):
    group, now, store = _group(), datetime.now(UTC), PostgresDLQStore(pg_migrated.app_pool)
    never_tried = _dlq(_crisis(), group=group, dlq_entry_at=now - timedelta(minutes=9))
    retried = _dlq(_crisis(), group=group, next_retry_at=now - timedelta(minutes=8), redrive_count=1)
    for r in (never_tried, retried):
        await store.save(r)
    claimed = await store.claim_redrivable([group], 2, 60.0)
    newer = _dlq(_crisis(), group=group)
    due_later = _dlq(_crisis(), group=group, next_retry_at=now - timedelta(minutes=1), redrive_count=1)
    for r in (newer, due_later):
        await store.save(r)
    await store.release_redrivable(claimed)
    assert [(await store.get(r.id)).next_retry_at for r in (never_tried, retried)] == [None, retried.next_retry_at]
    assert [r.id for r in await store.claim_redrivable([group], 10, 60.0)] == [
        never_tried.id, newer.id, retried.id, due_later.id]


async def test_mvp_051_a_claim_skips_a_row_another_claim_has_locked(pg_migrated):
    group, store = _group(), PostgresDLQStore(pg_migrated.app_pool)
    locked, free = _dlq(_crisis(), group=group), _dlq(_crisis(), group=group)
    for r in (locked, free):
        await store.save(r)
    async with pg_migrated.app_pool.acquire() as conn, conn.transaction():
        await conn.fetch("SELECT id FROM event_dead_letter WHERE id = $1 FOR UPDATE", locked.id)
        claimed = await asyncio.wait_for(store.claim_redrivable([group], 10, 60.0), timeout=5)
    assert [r.id for r in claimed] == [free.id]


async def test_mvp_051_a_lapsed_lease_frees_the_row(pg_migrated):
    group, store = _group(), PostgresDLQStore(pg_migrated.app_pool)
    rec = _dlq(_crisis(), group=group)
    await store.save(rec)
    assert len(await store.claim_redrivable([group], 1, 0.2)) == 1
    assert await store.claim_redrivable([group], 1, 0.2) == []
    await asyncio.sleep(0.4)
    assert [r.id for r in await store.claim_redrivable([group], 1, 0.2)] == [rec.id]


async def test_mvp_137_a_lost_lease_leaves_the_lease_of_the_new_owner(pg_migrated):
    group, now, store = _group(), datetime.now(UTC), PostgresDLQStore(pg_migrated.app_pool)
    never_tried, retried = _dlq(_crisis(), group=group), _dlq(_crisis(), group=group, next_retry_at=now - timedelta(minutes=8))
    for r in (never_tried, retried):
        await store.save(r)
    lost = await store.claim_redrivable([group], 2, 0.02)
    await asyncio.sleep(0.05)
    assert len(await store.claim_redrivable([group], 2, 60.0)) == 2
    await store.release_redrivable(lost)
    assert await store.claim_redrivable([group], 2, 60.0) == []
    await store.record_redrive_failure(retried.id, "late", 0.0, False, lease_ends_at=lost[1].lease_ends_at)
    assert await store.claim_redrivable([group], 2, 60.0) == []
    assert (await store.get(retried.id)).redrive_count == 1  # the attempt still counts against the budget


async def test_mvp_051_a_reaper_that_overran_its_lease_leaves_the_rows_of_the_next_one_alone(pg_migrated, monkeypatch):
    """The unit test of the same name, on the store's SQL: the third claim must not get rows the second one holds."""
    group, store = _group(), PostgresDLQStore(pg_migrated.app_pool)
    monkeypatch.setattr(reaper_module, "HANDLER_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(reaper_module, "STORE_CALL_TIMEOUT_SECONDS", 0.2)
    entered, let_go = asyncio.Event(), asyncio.Event()
    for _ in range(2):
        await store.save(_dlq(_crisis(), group=group))

    async def overruns(event):
        entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await let_go.wait()
            raise RuntimeError("synthetic") from None

    first = asyncio.create_task(DLQReaper(store, handlers={group: {CRISIS: overruns}}, lease_seconds=1.5,
                                          backoff_base_seconds=0.0).run_once())
    await asyncio.wait_for(entered.wait(), 2)
    async with asyncio.timeout(5):
        while len(await store.claim_redrivable([group], 2, 60.0)) != 2:  # the second reaper, once the lease is over
            await asyncio.sleep(0.02)
    let_go.set()
    assert (await first).failed == 1
    assert await store.claim_redrivable([group], 2, 60.0) == []


async def test_mvp_137_failures_back_off_and_then_park_on_their_own_budget(pg_migrated):
    group, store = _group(), PostgresDLQStore(pg_migrated.app_pool)
    rec = _dlq(_crisis(), group=group, retry_count=10)
    await store.save(rec)

    async def fails(event):
        raise RuntimeError("synthetic failure")

    slow = DLQReaper(store, handlers={group: {CRISIS: fails}}, max_redrives=3)
    await slow.run_once()
    stored = await store.get(rec.id)
    assert (stored.is_retriable, stored.redrive_count, stored.retry_count) == (True, 1, 10)
    assert 50 < (stored.next_retry_at - datetime.now(UTC)).total_seconds() < 70
    assert stored.error_message == "RuntimeError: synthetic failure" and stored.resolution_notes is None
    await store.release_redrivable(  # due again
        [stored.model_copy(update={"next_retry_at": None, "lease_ends_at": stored.next_retry_at})])
    fast = DLQReaper(store, handlers={group: {CRISIS: fails}}, max_redrives=3, backoff_base_seconds=0.0)
    assert [(await fast.run_once()).parked for _ in range(3)] == [0, 1, 0]
    stored = await store.get(rec.id)
    assert (stored.is_retriable, stored.redrive_count, stored.resolved) == (False, 3, False)
    assert (stored.resolution_notes, stored.next_retry_at) == ("redrive budget spent", None)
    await store.record_redrive_failure(rec.id, "late", 0.0, False)  # a reaper that lost its lease
    assert (await store.get(rec.id)).is_retriable is False


async def test_mvp_137_handlerless_rows_do_not_block_the_crisis_row(pg_migrated):
    group, store, handled = _group(), PostgresDLQStore(pg_migrated.app_pool), []
    old = datetime.now(UTC) - timedelta(hours=1)
    for _ in range(10):
        await store.save(_dlq(_crisis(), group=group, event_type="session.started", dlq_entry_at=old))
    crisis = _dlq(_crisis(), group=group)
    await store.save(crisis)

    async def handler(event):
        handled.append(event.metadata.event_id)

    reaper = DLQReaper(store, handlers={group: {CRISIS: handler}}, batch_size=10,
                       idempotency_store=PostgresIdempotencyStore(pg_migrated.app_pool))
    assert (await reaper.run_once()).parked == 10
    assert (await reaper.run_once()).redriven == 1
    assert handled == [crisis.event_id]
    assert await PostgresIdempotencyStore(pg_migrated.app_pool).was_processed(crisis.event_id, group)


class _BrokerDown(MockKafkaProducerAdapter):
    down = True

    async def send(self, topic: str, key: str, value: dict[str, Any]) -> None:
        if self.down:
            raise RuntimeError("broker unavailable")
        await super().send(topic, key, value)


async def test_mvp_051_a_requeued_outbox_dead_letter_is_a_new_pending_row_and_is_sent(pg_migrated):
    """The FAILED row keeps its id, and the insert ignores a known id: reusing it would lose the event."""
    service = f"svc-051-{uuid4().hex[:6]}"
    outbox, dlq = PostgresOutboxStore(pg_migrated.app_pool, source_service=service), PostgresDLQStore(pg_migrated.app_pool)
    producer, ev = _BrokerDown(), _crisis()
    pub = EventPublisher(producer, outbox, max_retries=1, dlq_store=dlq, retry_base_seconds=0.0)
    await pub.start()
    await pub.publish(ev)
    await pub.flush_outbox()
    group = f"outbox:{service}"
    assert await dlq.count_unresolved_by_group([group]) == {group: 1}

    reaper = DLQReaper(dlq, handlers={}, outbox_requeue=outbox_requeuer(outbox), outbox_group=group)
    assert (await reaper.run_once()).requeued == 1
    assert await dlq.count_unresolved_by_group([group]) == {group: 0}
    rows = await pg_migrated.superuser_fetch(
        "SELECT id, status, event_id, topic, partition_key FROM event_outbox WHERE source_service = $1 ORDER BY created_at",
        service)
    assert [r["status"] for r in rows] == ["FAILED", "PENDING"] and rows[0]["id"] != rows[1]["id"]
    assert {(r["event_id"], r["topic"], r["partition_key"]) for r in rows} == {
        (ev.metadata.event_id, "solace.safety", str(ev.user_id))}
    producer.down = False
    assert await pub.flush_outbox() == 1
    assert [m[2]["metadata"]["event_id"] for m in producer.get_messages()] == [str(ev.metadata.event_id)]


class _KeyDown(MockKafkaProducerAdapter):
    async def send(self, topic: str, key: str, value: dict[str, Any]) -> None:
        if key == "bad":
            raise RuntimeError("partition unavailable")
        await super().send(topic, key, value)


async def test_ws06_7_a_new_crisis_row_does_not_wait_for_the_failing_retries_of_its_topic(pg_migrated):
    store = PostgresOutboxStore(pg_migrated.app_pool, source_service=f"svc-067-{uuid4().hex[:6]}")
    pub = EventPublisher(_KeyDown(), store)
    await pub.start()
    now = datetime.now(UTC)

    def _row(key: str, age: float, retries: int = 0) -> OutboxRecord:
        since = now - timedelta(seconds=age)
        return OutboxRecord(event_id=uuid4(), event_type="test.event", event_payload={"k": "v"}, aggregate_id=uuid4(),
                            topic="solace.safety", partition_key=key, created_at=since, retry_count=retries,
                            next_retry_at=since if retries else None)

    for age in range(30):
        await store.save(_row("bad", 100 + age, retries=1))
    await store.save(_row("bad", 5))
    crisis, retried = _row("ok", 1), _row("ok", 200, retries=1)
    await store.save(crisis)
    await pub.flush_outbox()
    await store.save(retried)
    for _ in range(3):  # a delivered row returns the topic to the batch, whose next failure costs one flush
        await store.save(_row("bad", 0))
        await pub.flush_outbox()
    rows = await pg_migrated.superuser_fetch(
        "SELECT id FROM event_outbox WHERE status = 'PUBLISHED' AND id = ANY($1::uuid[])", [crisis.id, retried.id])
    assert {r["id"] for r in rows} == {crisis.id, retried.id}
