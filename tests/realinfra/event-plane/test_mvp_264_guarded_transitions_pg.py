"""MVP-136 / MVP-264 (WS-06.6) on real PostgreSQL: outbox transitions are guarded by the claim token, and a cancelled
flush hands its rows back. Rows are claimed in the order they became due, and an event whose dead letter cannot be written
stays in the outbox.
"""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import pytest

from solace_events import publisher as publisher_module
from solace_events.dead_letter import DeadLetterStore
from solace_events.postgres_stores import PostgresOutboxStore
from solace_events.publisher import EventPublisher, MockKafkaProducerAdapter, OutboxRecord

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]


def _outbox_record() -> OutboxRecord:
    return OutboxRecord(event_id=uuid4(), event_type="test.event", event_payload={"k": "v"}, aggregate_id=uuid4(),
                        topic="solace.test", partition_key="k")


def _store(pg: Any) -> PostgresOutboxStore:
    return PostgresOutboxStore(pg.app_pool, source_service=f"svc-264-{uuid4().hex[:6]}")


async def _reclaimed(pg: Any, store: PostgresOutboxStore) -> tuple[OutboxRecord, OutboxRecord]:
    """One row claimed by poller a, then reclaimed as stale by poller b."""
    r = _outbox_record()
    await store.save(r)
    (a,) = await store.get_pending(limit=1, claim_token=uuid4())
    await pg.superuser_fetch("UPDATE event_outbox SET claimed_at = now() - interval '10 minutes' WHERE id = $1", r.id)
    (b,) = await store.get_pending(limit=1, claim_token=uuid4())
    assert a.id == b.id == r.id and a.claim_token != b.claim_token
    return a, b


async def _row(pg: Any, record_id: Any) -> Any:
    (row,) = await pg.superuser_fetch(
        "SELECT status, retry_count, claim_token, claimed_at, last_error FROM event_outbox WHERE id = $1", record_id)
    return row


async def test_mvp_264_late_poller_cannot_flip_a_row_reclaimed_by_another(pg_migrated):
    store = _store(pg_migrated)
    a, b = await _reclaimed(pg_migrated, store)
    assert await store.mark_published(b.id, claim_token=b.claim_token) is True
    assert await store.reset_to_pending(b.id, claim_token=a.claim_token) is False
    assert (await _row(pg_migrated, b.id))["status"] == "PUBLISHED"


async def test_mvp_264_late_poller_cannot_touch_the_row_while_the_new_owner_sends(pg_migrated):
    store = _store(pg_migrated)
    a, b = await _reclaimed(pg_migrated, store)
    assert await store.mark_published(b.id, claim_token=a.claim_token) is False
    assert await store.reset_to_pending(b.id, claim_token=a.claim_token) is False
    assert await store.mark_failed(b.id, "late failure", claim_token=a.claim_token) is False
    assert await store.increment_retry(b.id, claim_token=a.claim_token) is None
    row = await _row(pg_migrated, b.id)
    assert (row["status"], row["retry_count"], row["claim_token"]) == ("PUBLISHING", 0, b.claim_token)
    assert await store.increment_retry(b.id, claim_token=b.claim_token) == 1
    assert await store.reset_to_pending(b.id, claim_token=b.claim_token) is True
    row = await _row(pg_migrated, b.id)
    assert (row["status"], row["claim_token"], row["claimed_at"]) == ("PENDING", None, None)


async def test_mvp_264_a_call_without_a_token_still_needs_a_claimed_row(pg_migrated):
    store = _store(pg_migrated)
    r = _outbox_record()
    await store.save(r)
    assert await store.mark_failed(r.id, "x") is False and await store.increment_retry(r.id) is None
    await store.get_pending()
    assert await store.mark_failed(r.id, "x") is True
    assert await store.reset_to_pending(r.id) is False
    row = await _row(pg_migrated, r.id)
    assert (row["status"], row["last_error"]) == ("FAILED", "x")


async def test_mvp_136_cancelled_flush_releases_its_rows(pg_migrated, monkeypatch):
    # WS-06.F2: the rows behind a send that hangs go back after this time, also before the cancellation.
    monkeypatch.setattr(publisher_module, "HELD_UP_AFTER_SECONDS", 60.0)

    class _Blocking(MockKafkaProducerAdapter):
        async def send(self, topic: str, key: str, value: dict[str, Any]) -> None:
            sending.set()
            await asyncio.Event().wait()

    store, sending = _store(pg_migrated), asyncio.Event()
    pub = EventPublisher(_Blocking(), store)
    await pub.start()
    records = [_outbox_record() for _ in range(3)]
    for r in records:
        await store.save(r)
    flush = asyncio.create_task(pub.flush_outbox())
    await asyncio.wait_for(sending.wait(), timeout=10)
    assert {(await _row(pg_migrated, r.id))["status"] for r in records} == {"PUBLISHING"}
    flush.cancel()
    with pytest.raises(asyncio.CancelledError):
        await flush
    for r in records:
        row = await _row(pg_migrated, r.id)
        assert (row["status"], row["retry_count"], row["claim_token"]) == ("PENDING", 0, None)


@pytest.fixture(autouse=True)
def _rows_keep_the_age_the_setup_gave_them(monkeypatch: pytest.MonkeyPatch) -> None:
    """The store dates a row by the database's clock (WS-04.F5); the rows these tests seed have an age of their own."""
    save = PostgresOutboxStore.save

    async def seed(self: PostgresOutboxStore, record: OutboxRecord, **kwargs: Any) -> None:
        await save(self, record, **kwargs)
        async with self._pool.acquire() as conn:
            await conn.execute("UPDATE event_outbox SET created_at = $2 WHERE id = $1", record.id, record.created_at)

    monkeypatch.setattr(PostgresOutboxStore, "save", seed)


def _aged(age: float, *, due_ago: float | None = None, retries: int = 0, topic: str = "solace.test") -> OutboxRecord:
    """A row created ``age`` seconds ago; with ``due_ago``, one that failed and whose backoff ended then."""
    r, now = _outbox_record(), datetime.now(UTC)
    r.created_at, r.retry_count, r.topic = now - timedelta(seconds=age), retries, topic
    r.next_retry_at = None if due_ago is None else now - timedelta(seconds=due_ago)
    return r


class _BadTopicDown(MockKafkaProducerAdapter):
    async def send(self, topic: str, key: str, value: dict[str, Any]) -> None:
        if topic == "solace.bad":
            raise RuntimeError("topic unavailable")
        await super().send(topic, key, value)


@pytest.mark.parametrize("limit", [2, 4])
async def test_mvp_136_rows_are_claimed_in_the_order_they_became_due(pg_migrated, limit):
    """The order holds for which rows are claimed (LIMIT) and for the returned list (RETURNING has no order).

    The store sorts the list itself, so only ``limit=2`` proves the ORDER BY: by age it would pick the two old rows.
    """
    store = _store(pg_migrated)
    newest, past_budget, oldest, failed_once, middle = rows = [
        _aged(10), _aged(900, due_ago=40, retries=12), _aged(50), _aged(800, due_ago=20, retries=1), _aged(30)]
    for r in rows:
        await store.save(r)
    claimed = await store.get_pending(limit=limit)
    assert [r.id for r in claimed] == [oldest.id, past_budget.id, middle.id, failed_once.id][:limit]


async def test_mvp_136_a_claim_can_leave_topics_out_or_be_limited_to_some(pg_migrated):
    store = _store(pg_migrated)
    a, b, c = _aged(30, topic="t.a"), _aged(20, topic="t.b"), _aged(10, topic="t.c")
    for r in (a, b, c):
        await store.save(r)
    assert await store.get_pending(only_topics=[]) == []
    assert [r.id for r in await store.get_pending(limit=1, exclude_topics=["t.a"])] == [b.id]
    assert [r.id for r in await store.get_pending(only_topics=["t.b", "t.c"])] == [c.id]
    assert [r.id for r in await store.get_pending(exclude_topics=[], only_topics=None)] == [a.id]


async def test_mvp_136_a_failing_topic_does_not_hold_back_a_crisis_row_of_a_healthy_one(pg_migrated):
    store = _store(pg_migrated)
    pub = EventPublisher(_BadTopicDown(), store)
    await pub.start()
    for i in range(6):
        await store.save(_aged(300, due_ago=60 - i, retries=1, topic="solace.bad"))
    crisis = _aged(0, topic="solace.safety")
    await store.save(crisis)
    for _ in range(2):
        await store.save(_aged(0, topic="solace.bad"))
        await pub.flush_outbox()
    assert (await _row(pg_migrated, crisis.id))["status"] == "PUBLISHED"


async def test_mvp_136_a_retried_row_is_sent_while_new_failing_rows_keep_arriving(pg_migrated):
    store = _store(pg_migrated)
    pub = EventPublisher(_BadTopicDown(), store)
    await pub.start()
    retried = _aged(60, due_ago=30, retries=1)
    for r in (_aged(50, topic="solace.bad"), _aged(40, topic="solace.bad"), retried):
        await store.save(r)
    for _ in range(3):  # one flush for each failing row that was due before it, then its own
        await store.save(_aged(0, topic="solace.bad"))
        await pub.flush_outbox(1)
    assert (await _row(pg_migrated, retried.id))["status"] == "PUBLISHED"


async def test_mvp_136_an_unsent_row_keeps_its_place_when_the_flush_releases_it(pg_migrated):
    store = _store(pg_migrated)
    pub = EventPublisher(_BadTopicDown(), store)
    await pub.start()
    first, waiting = _aged(30, topic="solace.bad"), _aged(20, topic="solace.bad")
    unsent = _aged(900, due_ago=10, retries=3, topic="solace.bad")
    for r in (first, waiting, unsent):
        await store.save(r)
    await pub.flush_outbox()  # ``first`` fails and is due again only after its backoff
    claimed = await store.get_pending()
    assert [(r.id, r.retry_count) for r in claimed] == [(waiting.id, 0), (unsent.id, 3)]
    assert claimed[1].next_retry_at == unsent.next_retry_at


async def test_mvp_136_a_failed_dead_letter_write_keeps_the_event_in_the_outbox(pg_migrated):
    class _Down(MockKafkaProducerAdapter):
        async def send(self, topic: str, key: str, value: dict[str, Any]) -> None:
            raise RuntimeError("synthetic-send-text")

    class _FailingDLQ(DeadLetterStore):
        async def save(self, record: Any) -> None:
            raise ConnectionError("dlq down")

    store, r = _store(pg_migrated), _outbox_record()
    await store.save(r)
    pub = EventPublisher(_Down(), store, max_retries=1, dlq_store=_FailingDLQ(), retry_base_seconds=0.0)
    await pub.start()
    await pub.flush_outbox()
    row = await _row(pg_migrated, r.id)
    assert (row["status"], row["claim_token"]) == ("PENDING", None)
    assert [c.id for c in await store.get_pending()] == [r.id]
