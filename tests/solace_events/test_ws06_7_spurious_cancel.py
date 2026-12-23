"""WS-06.7 fix rounds 1 and 2: a Kafka or database client can raise ``CancelledError`` by itself, for example when an inner future
is cancelled on a reconnect. ``except Exception`` does not see it, so it would end the outbox poller's task without a log
line and no crisis event would leave the service any more. The reaper's half is in ``test_mvp_051_dlq_reaper.py``.
"""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

import pytest
import structlog

from solace_events.dead_letter import DeadLetterRecord, DeadLetterStore
from solace_events.errors import EventPublishError
from solace_events.publisher import (
    EventPublisher,
    InMemoryOutboxStore,
    MockKafkaProducerAdapter,
    OutboxPoller,
    OutboxRecord,
    OutboxStatus,
)
from solace_events.schemas import SessionStartedEvent


def _row(key: str = "ok") -> OutboxRecord:
    return OutboxRecord(event_id=uuid4(), event_type="test.event", event_payload={"k": "v"}, aggregate_id=uuid4(),
                        topic="solace.safety", partition_key=key)


class _CancelledFor(MockKafkaProducerAdapter):
    async def send(self, topic: str, key: str, value: dict[str, Any]) -> None:
        if key == "bad":
            raise asyncio.CancelledError
        await super().send(topic, key, value)


async def _sent(outbox: InMemoryOutboxStore, row: OutboxRecord) -> None:
    async with asyncio.timeout(3):
        while outbox._records[row.id].status != OutboxStatus.PUBLISHED:
            await asyncio.sleep(0.005)


async def test_ws06_7_a_cancelled_error_from_the_producer_is_a_failed_send():
    """It costs the row an attempt, so a row that always fails this way cannot hold up the others for good."""
    outbox, bad, crisis = InMemoryOutboxStore(), _row("bad"), _row()
    pub = EventPublisher(_CancelledFor(), outbox, dlq_store=DeadLetterStore())
    await pub.start()
    for r in (bad, crisis):
        await outbox.save(r)
    poller = OutboxPoller(pub, poll_interval_ms=5)
    await poller.start()
    try:
        await _sent(outbox, crisis)
        assert not poller._task.done()
    finally:
        await poller.stop()
    assert (bad.status, bad.retry_count) == (OutboxStatus.PENDING, 1)


async def test_ws06_7_a_cancelled_error_from_the_outbox_store_does_not_end_the_poller():
    class _CancelledOnce(InMemoryOutboxStore):
        raised = False

        async def get_pending(self, *args: Any, **kwargs: Any) -> list[OutboxRecord]:
            if not self.raised:
                self.raised = True
                raise asyncio.CancelledError
            return await super().get_pending(*args, **kwargs)

    outbox, crisis = _CancelledOnce(), _row()
    pub = EventPublisher(MockKafkaProducerAdapter(), outbox, dlq_store=DeadLetterStore())
    await pub.start()
    await outbox.save(crisis)
    poller = OutboxPoller(pub, poll_interval_ms=5)
    with structlog.testing.capture_logs() as logs:
        await poller.start()
        try:
            await _sent(outbox, crisis)
        finally:
            await poller.stop()
    assert [e["error_type"] for e in logs if e["event"] == "Outbox poll error"] == ["CancelledError"]


async def test_ws06_7_cancelling_a_poller_during_a_send_still_ends_it():
    class _Hangs(MockKafkaProducerAdapter):
        async def send(self, topic: str, key: str, value: dict[str, Any]) -> None:
            entered.set()
            await asyncio.Event().wait()

    entered, outbox, row = asyncio.Event(), InMemoryOutboxStore(), _row()
    pub = EventPublisher(_Hangs(), outbox, dlq_store=DeadLetterStore())
    await pub.start()
    await outbox.save(row)
    poller = OutboxPoller(pub, poll_interval_ms=5, stop_timeout_seconds=0.02)
    await poller.start()
    await asyncio.wait_for(entered.wait(), 2)
    await asyncio.wait_for(poller.stop(), 2)
    assert poller._task.cancelled()
    assert (row.status, row.retry_count) == (OutboxStatus.PENDING, 0)


async def test_ws06_7_a_cancelled_error_during_a_release_costs_only_its_own_row():
    """After a failed send the rest of the batch is handed back. The rows behind the error, new crisis events
    included, must be sent on the next poll and not after the stale window (2 minutes)."""
    class _CancelledRelease(InMemoryOutboxStore):
        async def reset_to_pending(self, record_id: UUID, *args: Any, **kwargs: Any) -> bool:
            if record_id == rows[0].id:
                raise asyncio.CancelledError
            return await super().reset_to_pending(record_id, *args, **kwargs)

    bad, rows, outbox = _row("bad"), [_row() for _ in range(10)], _CancelledRelease()
    bad.topic = "solace.assessments"
    pub = EventPublisher(_CancelledFor(), outbox, dlq_store=DeadLetterStore())
    await pub.start()
    for r in (bad, *rows):
        await outbox.save(r)
    poller = OutboxPoller(pub, poll_interval_ms=5)
    with structlog.testing.capture_logs() as logs:
        await poller.start()
        try:
            for r in rows[1:]:
                await _sent(outbox, r)
        finally:
            await poller.stop()
    assert rows[0].status == OutboxStatus.PUBLISHING
    assert [(e["unreleased"], e["error_type"]) for e in logs if e["event"] == "outbox_claim_release_failed"] == [
        (1, "CancelledError")]


async def test_ws06_7_a_claim_that_cancels_itself_after_the_flush_was_cancelled_is_logged():
    class _LateCancelled(InMemoryOutboxStore):
        async def get_pending(self, *args: Any, **kwargs: Any) -> list[OutboxRecord]:
            entered.set()
            await answer.wait()
            raise asyncio.CancelledError

    entered, answer = asyncio.Event(), asyncio.Event()
    pub = EventPublisher(MockKafkaProducerAdapter(), _LateCancelled(), dlq_store=DeadLetterStore())
    await pub.start()
    flush = asyncio.create_task(pub.flush_outbox())
    await asyncio.wait_for(entered.wait(), 2)
    with structlog.testing.capture_logs() as logs:
        flush.cancel()
        await asyncio.sleep(0)
        answer.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(flush, 2)
    assert [(e["unreleased"], e["error_type"]) for e in logs if e["event"] == "outbox_claim_release_failed"] == [
        (None, "CancelledError")]


async def test_ws06_7_a_cancelled_error_from_the_dlq_keeps_the_event_in_the_outbox_with_its_backoff():
    class _CancelledDLQ(DeadLetterStore):
        async def save(self, record: DeadLetterRecord) -> None:
            raise asyncio.CancelledError

    outbox, bad = InMemoryOutboxStore(), _row("bad")
    pub = EventPublisher(_CancelledFor(), outbox, max_retries=1, dlq_store=_CancelledDLQ())
    await pub.start()
    await outbox.save(bad)
    with structlog.testing.capture_logs() as logs:
        await pub.flush_outbox()
    assert (bad.status, bad.retry_count) == (OutboxStatus.PENDING, 1)
    assert bad.next_retry_at is not None and bad.next_retry_at > datetime.now(UTC)
    assert [e["error_type"] for e in logs if e["event"] == "outbox_dlq_route_failed"] == ["CancelledError"]


async def test_ws06_7_a_cancelled_error_from_the_outbox_write_is_a_publish_error():
    """``publish`` promises EventPublishError; a CancelledError would pass its caller's fallback for a crisis event."""
    class _CancelledSave(InMemoryOutboxStore):
        async def save(self, *args: Any, **kwargs: Any) -> None:
            raise asyncio.CancelledError

    pub = EventPublisher(MockKafkaProducerAdapter(), _CancelledSave(), dlq_store=DeadLetterStore())
    await pub.start()
    with pytest.raises(EventPublishError, match="CancelledError"):
        await pub.publish(SessionStartedEvent(user_id=uuid4(), session_id=uuid4(), session_number=1))


async def test_ws06_7_cancelling_the_caller_of_publish_still_cancels_it():
    class _HangingSave(InMemoryOutboxStore):
        async def save(self, *args: Any, **kwargs: Any) -> None:
            entered.set()
            await asyncio.Event().wait()

    entered = asyncio.Event()
    pub = EventPublisher(MockKafkaProducerAdapter(), _HangingSave(), dlq_store=DeadLetterStore())
    await pub.start()
    caller = asyncio.create_task(
        pub.publish(SessionStartedEvent(user_id=uuid4(), session_id=uuid4(), session_number=1)))
    await asyncio.wait_for(entered.wait(), 2)
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(caller, 2)
    assert caller.cancelled()


async def test_ws06_7_cancelling_a_flush_during_the_dlq_write_or_the_release_still_ends_it():
    class _HangingDLQ(DeadLetterStore):
        async def save(self, record: DeadLetterRecord) -> None:
            in_dlq.set()
            await asyncio.Event().wait()

    class _HangingRelease(InMemoryOutboxStore):
        async def reset_to_pending(self, *args: Any, **kwargs: Any) -> bool:
            in_release.set()
            await asyncio.Event().wait()
            return True

    in_dlq, in_release, outbox = asyncio.Event(), asyncio.Event(), _HangingRelease()
    pub = EventPublisher(_CancelledFor(), outbox, max_retries=1, dlq_store=_HangingDLQ())
    await pub.start()
    await outbox.save(_row("bad"))
    flush = asyncio.create_task(pub.flush_outbox())
    await asyncio.wait_for(in_dlq.wait(), 2)
    flush.cancel()
    await asyncio.wait_for(in_release.wait(), 2)
    assert not flush.done()  # the cancelled flush still hands its row back
    (release,) = pub._releases
    release.cancel()  # as asyncio.run does at shutdown
    await asyncio.wait({flush, release}, timeout=2)
    assert flush.cancelled() and release.cancelled()
