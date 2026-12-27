"""MVP-007 / MVP-135 (WS-06.4, bug round B-5): the consume loop isolates every message and every partition.

* A poison, failing or uncommittable message never drops, reorders or commits past another message.
* An uncommittable message (``RETRY``) and a failed commit seek the partition back: redelivery, never loss.
* Partitions are handled concurrently, so one user's retried page never delays another user's page (crisis-review F1).
* ``stop()`` finishes the current message and commits nothing after it; cancelling the loop task abandons it.
"""
from __future__ import annotations

import asyncio
import gc
import itertools
import json
import sys
import time
import types
from collections import namedtuple
from collections.abc import Callable
from decimal import Decimal
from typing import Any
from uuid import uuid4

import pytest
import structlog
from aiokafka.errors import CommitFailedError

from solace_events.config import ConsumerSettings, KafkaSettings
from solace_events.consumer import (
    AIOKafkaConsumerAdapter,
    EventConsumer,
    KafkaConsumerAdapter,
    MockKafkaConsumerAdapter,
)
from solace_events.dead_letter import DeadLetterStore
from solace_events.publisher import InMemoryIdempotencyStore
from solace_events.schemas import CrisisDetectedEvent, CrisisLevel

TOPIC, CRISIS = "solace.safety", "safety.crisis.detected"


def _crisis() -> CrisisDetectedEvent:
    return CrisisDetectedEvent(
        user_id=uuid4(), session_id=uuid4(), crisis_level=CrisisLevel.CRITICAL,
        trigger_indicators=["synthetic_indicator"], detection_layer=1, confidence=Decimal("0.9"),
        escalation_action="page_on_call",
    )


async def _append(target: list[Any], item: Any) -> None:
    target.append(item)


async def _wait_until(predicate: Callable[[], bool], timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition not met before the timeout")
        await asyncio.sleep(0.01)


async def _run_until(consumer: EventConsumer, adapter: Any, predicate: Callable[[], bool], timeout: float = 2.0) -> None:
    await consumer.start([TOPIC])
    task = asyncio.create_task(consumer.consume_loop())
    try:
        await _wait_until(predicate, timeout)
    finally:
        await consumer.stop()
        task.cancel()


def _loaded(events: list[Any], partition: int = 0, adapter: Any = None) -> Any:
    adapter = adapter if adapter is not None else MockKafkaConsumerAdapter()
    for offset, event in enumerate(events):
        adapter.add_message(TOPIC, partition, offset, event.to_dict() if hasattr(event, "to_dict") else event)
    return adapter


class _CommitFailsOnceAdapter(MockKafkaConsumerAdapter):
    """The commit of ``fail_at_offset`` raises once. ``reassigned`` models the rebalance behind it: the partition
    comes back unpaused at its last good commit, whatever the consumer had paused or read."""

    def __init__(self, fail_at_offset: int, error: BaseException, reassigned: bool = False) -> None:
        super().__init__()
        self._fail_at, self._error, self._reassigned, self.attempts = fail_at_offset, error, reassigned, []

    async def commit(self, offsets: dict[tuple[str, int], int]) -> None:
        self.attempts.append(dict(offsets))
        ((topic, partition), offset), = offsets.items()
        if offset == self._fail_at:
            self._fail_at = -1
            if self._reassigned:
                await self.seek(topic, partition, self._committed_offsets.get((topic, partition), 0))
                await self.resume(topic, partition)
            raise self._error
        await super().commit(offsets)


class _DLQFailsFirstSave:
    def __init__(self, failures: int = 1) -> None:
        self.saved: list[Any] = []
        self.failures = failures

    async def save(self, record: Any) -> None:
        if self.failures > 0:
            self.failures -= 1
            raise ConnectionError("db down")
        self.saved.append(record)


# --- one message never aborts, drops or overtakes another ----------------------------------------------------------


async def test_mvp_135_list_payload_does_not_abort_the_batch():
    events = [_crisis() for _ in range(3)]
    adapter = _loaded([events[0], [1, 2], events[1], events[2]])
    handled: list[Any] = []
    consumer = EventConsumer(adapter, dlq_store=DeadLetterStore(), consumer_group="g-135", retry_base_seconds=0.0)
    consumer.register_handler(CRISIS, lambda e: _append(handled, e.metadata.event_id))
    await _run_until(consumer, adapter, lambda: adapter.get_committed_offsets() == {(TOPIC, 0): 4})
    assert handled == [e.metadata.event_id for e in events]


async def test_mvp_007_b5_poison_then_crisis_on_the_crisis_topic_delivers_the_crisis():
    """B-5: the poison message is uncommittable at first (dead-letter store down); the crisis behind it still arrives,
    the poison is dead-lettered on redelivery, and nothing is committed before that."""
    poison, crisis = b"\x00\x01garbage", _crisis()
    adapter = _loaded([poison, crisis])
    dlq, committed_when_handled = _DLQFailsFirstSave(), []
    consumer = EventConsumer(adapter, dlq_store=dlq, consumer_group="g-b5", retry_base_seconds=0.0)

    async def handler(event: Any) -> None:
        committed_when_handled.append((event.metadata.event_id, len(dlq.saved), adapter.get_committed_offsets()))

    consumer.register_handler(CRISIS, handler)
    await _run_until(consumer, adapter, lambda: adapter.get_committed_offsets() == {(TOPIC, 0): 2})
    assert committed_when_handled == [(crisis.metadata.event_id, 1, {(TOPIC, 0): 1})]
    assert [record.raw_payload for record in dlq.saved] == [poison]


async def test_mvp_007_uncommittable_message_is_redelivered_not_skipped():
    first, second = _crisis(), _crisis()
    adapter = _loaded([first, second])
    dlq, seen = _DLQFailsFirstSave(), []

    async def handler(event: Any) -> None:
        seen.append(event.metadata.event_id)
        if event.metadata.event_id == first.metadata.event_id:
            raise RuntimeError("smtp relay unreachable")

    consumer = EventConsumer(adapter, dlq_store=dlq, consumer_group="g-007", retry_base_seconds=0.0)
    consumer.register_handler(CRISIS, handler)
    await _run_until(consumer, adapter, lambda: adapter.get_committed_offsets() == {(TOPIC, 0): 2})
    assert seen.count(first.metadata.event_id) == 10 and seen[-1] == second.metadata.event_id
    assert len(dlq.saved) == 1


async def test_mvp_007_redelivery_of_an_uncommittable_message_backs_off():
    """A dead-letter store that stays down must not turn a poison message into a hot loop. A commit ends the backoff:
    the next outage starts at the first step again, however long the last one was."""
    adapter = _loaded([b"\x00poison", _crisis(), b"\x01poison"])
    dlq = _DLQFailsFirstSave(failures=6)
    consumer = EventConsumer(adapter, dlq_store=dlq, consumer_group="g-007")
    waits: list[float] = []

    async def record(seconds: float) -> None:
        waits.append(seconds)

    async def store_goes_down_again(event: Any) -> None:
        dlq.failures = 1

    consumer._sleep = record
    consumer.register_handler(CRISIS, store_goes_down_again)
    await _run_until(consumer, adapter, lambda: adapter.get_committed_offsets() == {(TOPIC, 0): 3})
    assert waits == [1.0, 2.0, 4.0, 8.0, 16.0, 16.0, 1.0]


async def test_mvp_007_redelivery_backoff_survives_an_outage_of_any_length():
    """Thousands of seek-backs must not overflow the exponent: the worker would die with its partition paused."""
    adapter, waits = _loaded([b"\x00poison"]), []
    consumer = EventConsumer(adapter, dlq_store=_DLQFailsFirstSave(), consumer_group="g-007")
    consumer._sleep = lambda seconds: _append(waits, seconds)
    consumer._redeliveries[(TOPIC, 0)] = 5000
    await _run_until(consumer, adapter, lambda: adapter.get_committed_offsets() == {(TOPIC, 0): 1})
    assert waits == [16.0]


async def test_mvp_135_framework_exception_is_contained_and_dead_lettered(monkeypatch):
    """An error outside the handlers (a decoder bug) must not stop the loop or lose the message."""
    broken, ok = _crisis(), _crisis()
    adapter = _loaded([broken, ok])
    from solace_events import consumer as consumer_module
    real = consumer_module.deserialize_event

    def flawed(payload: dict[str, Any]) -> Any:
        if payload["metadata"]["event_id"] == str(broken.metadata.event_id):
            raise TypeError("decoder bug")
        return real(payload)

    monkeypatch.setattr(consumer_module, "deserialize_event", flawed)
    dlq, handled = DeadLetterStore(), []
    consumer = EventConsumer(adapter, dlq_store=dlq, consumer_group="g-135", retry_base_seconds=0.0)
    consumer.register_handler(CRISIS, lambda e: _append(handled, e.metadata.event_id))
    await _run_until(consumer, adapter, lambda: adapter.get_committed_offsets() == {(TOPIC, 0): 2})
    assert handled == [ok.metadata.event_id]
    (record,) = await dlq.get_by_topic("solace.safety.dlq")
    assert (record.event_id, record.error_type, record.is_retriable) == (broken.metadata.event_id, "TypeError", True)


async def test_mvp_135_a_handler_that_raises_cancelled_error_is_retried_and_the_loop_survives():
    """A cancelled inner call (an http client's own scope) surfaces as CancelledError without anyone cancelling us."""
    bad, ok = _crisis(), _crisis()
    adapter = _loaded([bad, ok])
    calls: list[Any] = []

    async def handler(event: Any) -> None:
        calls.append(event.metadata.event_id)
        if event.metadata.event_id == bad.metadata.event_id:
            raise asyncio.CancelledError

    dlq = DeadLetterStore()
    consumer = EventConsumer(adapter, dlq_store=dlq, consumer_group="g-135", retry_base_seconds=0.0)
    consumer.register_handler(CRISIS, handler)
    await _run_until(consumer, adapter, lambda: adapter.get_committed_offsets() == {(TOPIC, 0): 2})
    assert calls == [bad.metadata.event_id] * 5 + [ok.metadata.event_id]
    assert await dlq.count_unresolved() == 1


@pytest.mark.parametrize("error", [ConnectionError("broker gone"), asyncio.CancelledError()], ids=lambda e: type(e).__name__)
async def test_mvp_135_poll_errors_do_not_stop_the_loop(monkeypatch, error):
    """The loop goes on after a pause, so a broken adapter does not turn it into a hot loop either."""
    monkeypatch.setattr("solace_events.consumer._POLL_ERROR_PAUSE_SECONDS", 0.1)
    polled_at: list[float] = []

    class _PollFailsOnce(MockKafkaConsumerAdapter):
        async def poll(self, timeout_ms: int = 1000) -> list[Any]:
            polled_at.append(time.monotonic())
            if len(polled_at) == 1:
                raise error
            return await super().poll(timeout_ms)

    event, handled = _crisis(), []
    adapter = _loaded([event], adapter=_PollFailsOnce())
    consumer = EventConsumer(adapter, consumer_group="g-135", retry_base_seconds=0.0)
    consumer.register_handler(CRISIS, lambda e: _append(handled, e.metadata.event_id))
    await _run_until(consumer, adapter, lambda: adapter.get_committed_offsets() == {(TOPIC, 0): 1})
    assert handled == [event.metadata.event_id]
    assert polled_at[1] - polled_at[0] >= 0.09


# --- commit failure: redelivery, never loss ------------------------------------------------------------------------


@pytest.mark.parametrize("reassigned", [False, True], ids=["still-assigned", "reassigned"])
@pytest.mark.parametrize("error", [CommitFailedError("rebalanced"), RuntimeError("adapter error"),
                                   asyncio.CancelledError()], ids=lambda e: type(e).__name__)
async def test_mvp_135_commit_failure_redelivers_without_loss(error, reassigned):
    events = [_crisis() for _ in range(6)]
    adapter = _loaded(events, adapter=_CommitFailsOnceAdapter(2, error, reassigned))
    handled: list[Any] = []
    consumer = EventConsumer(adapter, idempotency_store=InMemoryIdempotencyStore(), consumer_group="g-135",
                             retry_base_seconds=0.0)
    consumer.register_handler(CRISIS, lambda e: _append(handled, e.metadata.event_id))
    await _run_until(consumer, adapter, lambda: adapter.get_committed_offsets() == {(TOPIC, 0): 6})
    assert handled == [e.metadata.event_id for e in events]
    # The failed offset is committed before any later one: the commit never leapfrogs an unconfirmed message. (After a
    # reassignment a batch polled before the seek-back can be read twice; the ledger skips it.)
    attempts = [a[(TOPIC, 0)] for a in adapter.attempts]
    assert attempts[:7] == [1, 2, 2, 3, 4, 5, 6] and (reassigned or len(attempts) == 7)
    assert all(later <= earlier + 1 for earlier, later in itertools.pairwise(attempts))


async def test_mvp_135_a_commit_that_never_answers_is_bounded(monkeypatch):
    """Kafka unreachable: aiokafka retries a commit forever. It must neither hold the partition nor ``stop()``."""
    monkeypatch.setattr("solace_events.consumer._COMMIT_TIMEOUT_SECONDS", 0.05)

    class _HangsOnce(MockKafkaConsumerAdapter):
        hung = False

        async def commit(self, offsets: dict[tuple[str, int], int]) -> None:
            if not self.hung:
                self.hung = True
                await asyncio.Event().wait()
            await super().commit(offsets)

    event, handled = _crisis(), []
    adapter = _loaded([event], adapter=_HangsOnce())
    consumer = EventConsumer(adapter, idempotency_store=InMemoryIdempotencyStore(), consumer_group="g-135",
                             retry_base_seconds=0.0)
    consumer.register_handler(CRISIS, lambda e: _append(handled, e.metadata.event_id))
    await _run_until(consumer, adapter, lambda: adapter.get_committed_offsets() == {(TOPIC, 0): 1})
    assert handled == [event.metadata.event_id]


@pytest.mark.parametrize("restart_at, redelivered_from, committed", [
    (0, 1, [1, 2, 3]),   # back at an offset this worker handled: its commit stands, the rest is read again
    (2, 2, [3]),         # another member committed past us meanwhile: our stale commit must not move it back
], ids=["behind", "ahead"])
async def test_mvp_135_partition_reassigned_while_a_message_is_in_flight(restart_at, redelivered_from, committed):
    events = [_crisis() for _ in range(3)]
    adapter = _loaded(events)
    order, commits, release, started = [], [], asyncio.Event(), asyncio.Event()
    real_commit = adapter.commit

    async def commit(offsets: dict[tuple[str, int], int]) -> None:
        commits.append(offsets[(TOPIC, 0)])
        await real_commit(offsets)

    adapter.commit = commit

    async def handler(event: Any) -> None:
        order.append(event.metadata.event_id)
        started.set()
        await release.wait()

    consumer = EventConsumer(adapter, consumer_group="g-135", retry_base_seconds=0.0)
    consumer.register_handler(CRISIS, handler)
    waits: list[float] = []
    consumer._sleep = lambda seconds: _append(waits, seconds)
    await consumer.start([TOPIC])
    task = asyncio.create_task(consumer.consume_loop())
    try:
        await asyncio.wait_for(started.wait(), 1.0)
        await _reassign(adapter, 0, at=restart_at)
        await _wait_until(lambda: (TOPIC, 0) in adapter._paused, 1.0)
        release.set()
        await _wait_until(lambda: adapter.get_committed_offsets() == {(TOPIC, 0): 3}, 2.0)
    finally:
        release.set()
        await consumer.stop()
        task.cancel()
    assert order == [events[0].metadata.event_id] + [e.metadata.event_id for e in events[redelivered_from:]]
    assert commits == committed
    assert waits == []                                    # a rebalance is no failure: no redelivery backoff


@pytest.mark.parametrize("batch, late, restarts, handled_offsets", [
    ([0], [1], [0], [0, 1]),               # the batch completed, but offset 1 was read and dropped meanwhile
    ([2, 3], [], [0], [2, 0, 1, 2, 3]),    # restarted below our batch: committing 3 would skip offsets 0 and 1
    ([0, 1, 2], [], [2, 0], [0, 1, 2]),    # restarted twice: the lowest restart counts, whichever came first
    ([0, 1, 2], [], [0, 2], [0, 1, 2]),
], ids=["completed-batch", "below-the-batch", "lowest-last", "lowest-first"])
async def test_mvp_135_no_message_is_skipped_whatever_offset_a_reassigned_partition_restarts_at(
    batch, late, restarts, handled_offsets
):
    events = [_crisis() for _ in range(4)]
    offsets = {event.metadata.event_id: offset for offset, event in enumerate(events)}
    adapter = _loaded(events[:batch[-1] + 1])
    await adapter.seek(TOPIC, 0, batch[0])
    order, release, started = [], asyncio.Event(), asyncio.Event()

    async def handler(event: Any) -> None:
        order.append(offsets[event.metadata.event_id])
        started.set()
        await release.wait()

    consumer = EventConsumer(adapter, consumer_group="g-135", retry_base_seconds=0.0)
    consumer.register_handler(CRISIS, handler)
    await consumer.start([TOPIC])
    task = asyncio.create_task(consumer.consume_loop())
    try:
        await asyncio.wait_for(started.wait(), 1.0)
        for offset in late:
            adapter.add_message(TOPIC, 0, offset, events[offset].to_dict())
        for restart in restarts:
            await _reassign(adapter, 0, at=restart)
            await _wait_until(lambda: (TOPIC, 0) in adapter._paused, 1.0)
        release.set()
        await _wait_until(lambda: adapter.get_committed_offsets() == {(TOPIC, 0): handled_offsets[-1] + 1}, 2.0)
    finally:
        release.set()
        await consumer.stop()
        task.cancel()
    assert order == handled_offsets


async def test_mvp_135_a_partition_reassigned_during_the_seek_back_is_sought_again():
    """The messages read after the first seek were dropped, so resuming at that position would lose them."""
    class _ReassignedDuringSeek(MockKafkaConsumerAdapter):
        armed = True

        async def seek(self, topic: str, partition: int, offset: int) -> None:
            await super().seek(topic, partition, offset)
            if self.armed:
                self.armed = False
                await _reassign(self, partition, at=0)
                await _wait_until(lambda: (topic, partition) in self._paused, 1.0)

    poison, crisis, handled = b"\x00garbage", _crisis(), []
    adapter = _loaded([poison, crisis], adapter=_ReassignedDuringSeek())
    consumer = EventConsumer(adapter, dlq_store=_DLQFailsFirstSave(), consumer_group="g-135", retry_base_seconds=0.0)
    consumer.register_handler(CRISIS, lambda e: _append(handled, e.metadata.event_id))
    await _run_until(consumer, adapter, lambda: adapter.get_committed_offsets() == {(TOPIC, 0): 2})
    assert handled == [crisis.metadata.event_id]


async def test_mvp_135_a_batch_waiting_for_a_slot_is_dropped_when_its_partition_was_reassigned():
    """Another member handled offsets 0 and 1 while our batch waited: handling them here would page a second time."""
    adapter, blocker, events = MockKafkaConsumerAdapter(), _crisis(), [_crisis() for _ in range(3)]
    _loaded([blocker], partition=1, adapter=adapter)
    _loaded(events, adapter=adapter)
    order, release, started = [], asyncio.Event(), asyncio.Event()

    async def handler(event: Any) -> None:
        order.append(event.metadata.event_id)
        started.set()
        await release.wait()

    consumer = EventConsumer(adapter, consumer_group="g-135", retry_base_seconds=0.0, max_inflight_partitions=1)
    consumer.register_handler(CRISIS, handler)
    await consumer.start([TOPIC])
    task = asyncio.create_task(consumer.consume_loop())
    try:
        await asyncio.wait_for(started.wait(), 1.0)
        await _wait_until(lambda: (TOPIC, 0) in adapter._paused, 1.0)
        await _reassign(adapter, 0, at=2)
        await _wait_until(lambda: (TOPIC, 0) in adapter._paused, 1.0)
        release.set()
        await _wait_until(lambda: adapter.get_committed_offsets() == {(TOPIC, 0): 3, (TOPIC, 1): 1}, 2.0)
    finally:
        release.set()
        await consumer.stop()
        task.cancel()
    assert order == [blocker.metadata.event_id, events[2].metadata.event_id]


# --- a revoked partition: seek, pause and resume raise, as aiokafka's do -------------------------------------------


class _RaisesOnceAdapter(MockKafkaConsumerAdapter):
    """``operation`` (seek, pause or resume) raises once for partition 0, as for a partition that was just revoked."""

    def __init__(self, operation: str) -> None:
        super().__init__()
        self.raised, self.polls = asyncio.Event(), 0
        real = getattr(self, operation)

        async def raises_once(topic: str, partition: int, *args: Any) -> None:
            if partition == 0 and not self.raised.is_set():
                self.raised.set()
                raise RuntimeError("No current assignment for partition")
            await real(topic, partition, *args)

        setattr(self, operation, raises_once)

    async def poll(self, timeout_ms: int = 1000) -> list[Any]:
        self.polls += 1
        return await super().poll(min(timeout_ms, 10))


async def _reassign(adapter: MockKafkaConsumerAdapter, partition: int, at: int) -> None:
    """A rebalance gives the partition back: a fresh, unpaused assignment that starts at ``at``."""
    await adapter.seek(TOPIC, partition, at)
    await adapter.resume(TOPIC, partition)


def _collect_unhandled_errors() -> list[str]:
    """What asyncio reports about the running loop's tasks that died of an exception nobody looked at."""
    unhandled: list[str] = []
    asyncio.get_running_loop().set_exception_handler(lambda _, context: unhandled.append(context["message"]))
    return unhandled


async def test_mvp_135_a_failed_seek_back_leaves_the_partition_paused_and_uncommitted():
    """The position is past the uncommitted message. Resuming there would commit the next message over it."""
    poison, behind, later, elsewhere = b"\x00garbage", _crisis(), _crisis(), _crisis()
    unhandled = _collect_unhandled_errors()
    adapter = _loaded([poison, behind], adapter=_RaisesOnceAdapter("seek"))
    dlq, handled = _DLQFailsFirstSave(), []
    consumer = EventConsumer(adapter, dlq_store=dlq, consumer_group="g-135", retry_base_seconds=0.0)
    consumer.register_handler(CRISIS, lambda e: _append(handled, e.metadata.event_id))
    await consumer.start([TOPIC])
    task = asyncio.create_task(consumer.consume_loop())
    try:
        await asyncio.wait_for(adapter.raised.wait(), 1.0)
        await _wait_until(lambda: not consumer._workers, 1.0)
        adapter.add_message(TOPIC, 0, 2, later.to_dict())
        adapter.add_message(TOPIC, 1, 0, elsewhere.to_dict())
        polls = adapter.polls
        await _wait_until(lambda: adapter.polls > polls + 3, 1.0)
        # Partition 1 goes on; partition 0 is untouched until it is assigned again.
        assert (handled, adapter.get_committed_offsets()) == ([elsewhere.metadata.event_id], {(TOPIC, 1): 1})
        assert (TOPIC, 0) in adapter._paused
        await _reassign(adapter, 0, at=0)
        await _wait_until(lambda: adapter.get_committed_offsets().get((TOPIC, 0)) == 3, 1.0)
    finally:
        await consumer.stop()
        task.cancel()
    assert handled == [e.metadata.event_id for e in (elsewhere, behind, later)]
    assert [record.raw_payload for record in dlq.saved] == [poison]
    gc.collect()
    assert unhandled == []


@pytest.mark.parametrize("operation", ["pause", "resume"])
async def test_mvp_135_a_failed_pause_or_resume_does_not_stop_the_loop(operation):
    events, elsewhere, handled, unhandled = [_crisis(), _crisis()], _crisis(), [], _collect_unhandled_errors()
    adapter = _loaded(events[:1], adapter=_RaisesOnceAdapter(operation))
    consumer = EventConsumer(adapter, consumer_group="g-135", retry_base_seconds=0.0)
    consumer.register_handler(CRISIS, lambda e: _append(handled, e.metadata.event_id))
    await consumer.start([TOPIC])
    with structlog.testing.capture_logs() as logs:
        task = asyncio.create_task(consumer.consume_loop())
        try:
            await asyncio.wait_for(adapter.raised.wait(), 1.0)
            await _wait_until(lambda: adapter.get_committed_offsets() == {(TOPIC, 0): 1}, 1.0)
            adapter.add_message(TOPIC, 1, 0, elsewhere.to_dict())
            await _wait_until(lambda: adapter.get_committed_offsets().get((TOPIC, 1)) == 1, 1.0)
            await _reassign(adapter, 0, at=1)
            adapter.add_message(TOPIC, 0, 1, events[1].to_dict())
            await _wait_until(lambda: adapter.get_committed_offsets().get((TOPIC, 0)) == 2, 1.0)
            assert not task.done()
        finally:
            await consumer.stop()
            task.cancel()
    assert handled == [e.metadata.event_id for e in (events[0], elsewhere, events[1])]
    assert [(e["log_level"], e["error_type"]) for e in logs if e["event"] == f"partition_{operation}_failed"] == [
        ("warning", "RuntimeError")]
    gc.collect()
    assert unhandled == []


# --- the periodic flush --------------------------------------------------------------------------------------------


async def test_mvp_135_the_periodic_flush_commits_a_handled_message_whose_commit_was_cut_off():
    """The commit was cancelled and the partition cannot be sought back: only the flush can still confirm the page."""
    event, handled = _crisis(), []
    adapter = _RaisesOnceAdapter("seek")
    real_commit, commits = adapter.commit, []

    async def commit(offsets: dict[tuple[str, int], int]) -> None:
        commits.append(dict(offsets))
        if len(commits) == 1:
            raise asyncio.CancelledError
        await real_commit(offsets)

    adapter.commit = commit
    _loaded([event], adapter=adapter)
    consumer = EventConsumer(adapter, commit_interval_ms=0, consumer_group="g-135", retry_base_seconds=0.0)
    consumer.register_handler(CRISIS, lambda e: _append(handled, e.metadata.event_id))
    await consumer.start([TOPIC])
    task = asyncio.create_task(consumer.consume_loop())
    try:
        await _wait_until(lambda: adapter.get_committed_offsets() == {(TOPIC, 0): 1}, 1.0)
        polls = adapter.polls
        await _wait_until(lambda: adapter.polls > polls + 3, 1.0)
        assert not task.done()
    finally:
        await consumer.stop()
        task.cancel()
    assert handled == [event.metadata.event_id]
    assert commits == [{(TOPIC, 0): 1}] * 2             # flushed once, never repeated


@pytest.mark.parametrize("errors, attempts", [
    ([asyncio.CancelledError(), RuntimeError("adapter error")], 2),     # the flush itself fails
    ([CommitFailedError("rebalanced")], 1),   # Kafka refused it: a new owner may be further, so no flush repeats it
], ids=["flush-fails", "commit-refused"])
async def test_mvp_135_a_failed_commit_is_not_flushed_again_and_the_loop_goes_on(errors, attempts):
    adapter, elsewhere = _loaded([_crisis()], adapter=_RaisesOnceAdapter("seek")), _crisis()
    real_commit, commits = adapter.commit, []

    async def commit(offsets: dict[tuple[str, int], int]) -> None:
        commits.append(dict(offsets))
        if errors:
            raise errors.pop(0)
        await real_commit(offsets)

    adapter.commit = commit
    consumer = EventConsumer(adapter, commit_interval_ms=0, consumer_group="g-135", retry_base_seconds=0.0)
    await consumer.start([TOPIC])
    task = asyncio.create_task(consumer.consume_loop())
    try:
        await _wait_until(lambda: len(commits) == attempts, 1.0)
        await asyncio.wait_for(adapter.raised.wait(), 1.0)
        polls = adapter.polls
        await _wait_until(lambda: adapter.polls > polls + 3 or task.done(), 1.0)
        adapter.add_message(TOPIC, 1, 0, elsewhere.to_dict())
        await _wait_until(lambda: adapter.get_committed_offsets() == {(TOPIC, 1): 1}, 1.0)
        assert not task.done()
    finally:
        await consumer.stop()
        task.cancel()
    assert commits == [{(TOPIC, 0): 1}] * attempts + [{(TOPIC, 1): 1}]


async def test_mvp_135_the_periodic_flush_leaves_a_partition_with_a_running_commit_alone():
    """A second commit of the same offset could land after the worker's next one and move the group back."""
    adapter = _loaded([_crisis(), _crisis()], adapter=_RaisesOnceAdapter("seek"))
    real_commit, commits, release = adapter.commit, [], asyncio.Event()

    async def commit(offsets: dict[tuple[str, int], int]) -> None:
        commits.append(offsets[(TOPIC, 0)])
        await release.wait()
        await real_commit(offsets)

    adapter.commit = commit
    consumer = EventConsumer(adapter, commit_interval_ms=0, consumer_group="g-135", retry_base_seconds=0.0)
    await consumer.start([TOPIC])
    task = asyncio.create_task(consumer.consume_loop())
    try:
        await _wait_until(lambda: commits != [], 1.0)
        polls = adapter.polls
        # A flush in the poll loop would wait for the held commit, so the polls going on shows there was none.
        await _wait_until(lambda: adapter.polls > polls + 3, 1.0)
        release.set()
        await _wait_until(lambda: adapter.get_committed_offsets() == {(TOPIC, 0): 2}, 1.0)
    finally:
        release.set()
        await consumer.stop()
        task.cancel()
    assert commits == [1, 2]


# --- partitions are handled concurrently (crisis-review F1) --------------------------------------------------------


async def test_crisis_review_f1_a_retrying_partition_does_not_delay_another_partition():
    adapter = MockKafkaConsumerAdapter()
    stuck, other = _crisis(), _crisis()
    adapter.add_message(TOPIC, 0, 0, stuck.to_dict())
    adapter.add_message(TOPIC, 1, 0, other.to_dict())
    release, handled = asyncio.Event(), []

    async def handler(event: Any) -> None:
        if event.metadata.event_id == stuck.metadata.event_id:
            await release.wait()                        # one user's page still being retried
        handled.append(event.metadata.event_id)

    consumer = EventConsumer(adapter, consumer_group="g-f1", retry_base_seconds=0.0)
    consumer.register_handler(CRISIS, handler)
    await consumer.start([TOPIC])
    task = asyncio.create_task(consumer.consume_loop())
    try:
        await _wait_until(lambda: adapter.get_committed_offsets().get((TOPIC, 1)) == 1, timeout=1.0)
        assert handled == [other.metadata.event_id] and (TOPIC, 0) not in adapter.get_committed_offsets()
        late = _crisis()                                # and the loop still polls while partition 0 is held
        adapter.add_message(TOPIC, 1, 1, late.to_dict())
        await _wait_until(lambda: adapter.get_committed_offsets().get((TOPIC, 1)) == 2, timeout=1.0)
        release.set()
        await _wait_until(lambda: adapter.get_committed_offsets().get((TOPIC, 0)) == 1, timeout=1.0)
    finally:
        release.set()
        await consumer.stop()
        task.cancel()


async def test_crisis_review_f1_messages_of_one_partition_keep_their_order():
    events = [_crisis() for _ in range(3)]
    adapter = _loaded(events)
    adapter.add_message(TOPIC, 1, 0, _crisis().to_dict())
    order: list[Any] = []

    async def handler(event: Any) -> None:
        await asyncio.sleep(0.02)
        order.append(event.metadata.event_id)

    consumer = EventConsumer(adapter, consumer_group="g-f1o", retry_base_seconds=0.0)
    consumer.register_handler(CRISIS, handler)
    await _run_until(consumer, adapter, lambda: adapter.get_committed_offsets() == {(TOPIC, 0): 3, (TOPIC, 1): 1})
    assert [x for x in order if x in {e.metadata.event_id for e in events}] == [e.metadata.event_id for e in events]


async def test_crisis_review_f1_at_most_max_inflight_partitions_run_and_polling_goes_on():
    """The bound holds, a waiting partition gets the next free slot, and polling never stops (a poll gap over
    ``max_poll_interval_ms`` would make Kafka take every partition away)."""
    polls = []

    class _CountsPolls(MockKafkaConsumerAdapter):
        async def poll(self, timeout_ms: int = 1000) -> list[Any]:
            polls.append(timeout_ms)
            return await super().poll(min(timeout_ms, 10))

    adapter = _CountsPolls()
    for partition in range(5):
        for offset in range(2):
            adapter.add_message(TOPIC, partition, offset, _crisis().to_dict())
    running, peak, release = 0, 0, asyncio.Event()

    async def handler(event: Any) -> None:
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await release.wait()
        await asyncio.sleep(0)
        running -= 1

    consumer = EventConsumer(adapter, consumer_group="g-f1m", retry_base_seconds=0.0, max_inflight_partitions=2)
    consumer.register_handler(CRISIS, handler)
    await consumer.start([TOPIC])
    task = asyncio.create_task(consumer.consume_loop())
    try:
        await _wait_until(lambda: running == 2, 1.0)
        before = len(polls)
        await _wait_until(lambda: len(polls) > before + 3, 1.0)
        release.set()
        await _wait_until(lambda: adapter.get_committed_offsets() == {(TOPIC, p): 2 for p in range(5)}, 2.0)
    finally:
        release.set()
        await consumer.stop()
        task.cancel()
    assert peak == 2
    # Short polls while a partition is held: aiokafka does not wake a long one for what it had already buffered.
    assert (polls[0], polls[before]) == (1000, 100)


def test_crisis_review_f1_max_inflight_partitions_must_be_positive():
    with pytest.raises(ValueError, match="max_inflight_partitions"):
        EventConsumer(MockKafkaConsumerAdapter(), max_inflight_partitions=0)
    assert EventConsumer(MockKafkaConsumerAdapter())._max_inflight_partitions == 16


# --- stop and crash ------------------------------------------------------------------------------------------------


async def _started_with_a_held_message(adapter: Any) -> tuple[Any, ...]:
    started, release, handled = asyncio.Event(), asyncio.Event(), []

    async def handler(event: Any) -> None:
        started.set()
        await release.wait()
        handled.append(event.metadata.event_id)

    consumer = EventConsumer(adapter, consumer_group="g-stop", retry_base_seconds=0.0)
    consumer.register_handler(CRISIS, handler)
    await consumer.start([TOPIC])
    task = asyncio.create_task(consumer.consume_loop())
    await asyncio.wait_for(started.wait(), 1.0)
    return consumer, task, release, handled


async def test_mvp_135_stop_finishes_the_current_message_and_commits_nothing_after_it():
    events = [_crisis() for _ in range(3)]
    adapter = _loaded(events)
    consumer, task, release, handled = await _started_with_a_held_message(adapter)
    stopping = asyncio.create_task(consumer.stop())
    await asyncio.sleep(0.05)
    assert not stopping.done()
    release.set()
    await asyncio.wait_for(stopping, 1.0)
    assert handled == [events[0].metadata.event_id]
    assert adapter.get_committed_offsets() == {(TOPIC, 0): 1}
    assert task.done() and adapter._started is False


async def test_mvp_135_an_idle_consumer_stops_without_waiting_out_its_poll_and_can_be_started_again():
    adapter, attempts = MockKafkaConsumerAdapter(), []
    consumer = EventConsumer(adapter, consumer_group="g-stop", retry_base_seconds=0.0)
    polling = asyncio.Event()
    real_poll = adapter.poll

    async def poll(timeout_ms: int = 1000) -> list[Any]:
        polling.set()
        return await real_poll(timeout_ms)

    async def fails_once(event: Any) -> None:
        attempts.append(event.metadata.event_id)
        if len(attempts) == 1:
            raise RuntimeError("smtp relay unreachable")

    adapter.poll = poll
    consumer.register_handler(CRISIS, fails_once)
    await consumer.start([TOPIC])
    task = asyncio.create_task(consumer.consume_loop())
    await asyncio.wait_for(polling.wait(), 1.0)
    began = time.monotonic()
    await consumer.stop()
    assert time.monotonic() - began < 0.5 and task.done()
    event = _crisis()                                   # restarted, it retries in place again
    _loaded([event], adapter=adapter)
    await _run_until(consumer, adapter, lambda: adapter.get_committed_offsets() == {(TOPIC, 0): 1})
    assert attempts == [event.metadata.event_id] * 2 and consumer.metrics.messages_processed == 1


async def test_mvp_135_stop_does_not_wait_out_a_redelivery_backoff():
    adapter = _loaded([b"\x00poison"])
    consumer = EventConsumer(adapter, dlq_store=_DLQFailsFirstSave(failures=99), consumer_group="g-stop",
                             retry_base_seconds=16.0)
    backing_off = asyncio.Event()

    async def long_sleep(seconds: float) -> None:
        backing_off.set()
        await asyncio.sleep(seconds)

    consumer._sleep = long_sleep
    await consumer.start([TOPIC])
    task = asyncio.create_task(consumer.consume_loop())
    await asyncio.wait_for(backing_off.wait(), 1.0)
    await asyncio.wait_for(consumer.stop(), 1.0)
    assert (adapter.get_committed_offsets(), task.done()) == ({}, True)


async def test_mvp_007_cancelling_the_loop_abandons_the_message_uncommitted():
    """A crash, or a shutdown that ran out of time: the handler stops and the message is redelivered later."""
    adapter = _loaded([_crisis(), _crisis()])
    consumer, task, release, handled = await _started_with_a_held_message(adapter)
    task.cancel()
    await asyncio.wait_for(consumer.stop(), 1.0)
    release.set()
    await asyncio.sleep(0.05)
    assert (handled, adapter.get_committed_offsets(), task.done()) == ([], {}, True)


async def test_mvp_007_a_stop_that_is_cut_off_abandons_the_message_and_closes_the_adapter():
    """The service runtime cancels a closer after 5 s: no handler may run on after its pools close."""
    adapter = _loaded([_crisis()])
    consumer, task, release, handled = await _started_with_a_held_message(adapter)
    began = time.monotonic()
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(consumer.stop(), 0.05)
    assert time.monotonic() - began < 1.0               # not the 30 s the handler may still take
    release.set()
    await asyncio.sleep(0.05)
    assert (handled, adapter.get_committed_offsets(), task.done(), adapter._started) == ([], {}, True, False)


async def test_mvp_007_a_message_whose_commit_was_cut_off_is_flushed_by_stop():
    """The handlers are done, so the final flush commits it: no second page for the same event."""
    in_commit = asyncio.Event()

    class _HeldCommit(MockKafkaConsumerAdapter):
        async def commit(self, offsets: dict[tuple[str, int], int]) -> None:
            if not in_commit.is_set():
                in_commit.set()
                await asyncio.Event().wait()
            await super().commit(offsets)

    event, handled = _crisis(), []
    adapter = _loaded([event], adapter=_HeldCommit())
    consumer = EventConsumer(adapter, consumer_group="g-stop", retry_base_seconds=0.0)
    consumer.register_handler(CRISIS, lambda e: _append(handled, e.metadata.event_id))
    await consumer.start([TOPIC])
    task = asyncio.create_task(consumer.consume_loop())
    await asyncio.wait_for(in_commit.wait(), 1.0)
    task.cancel()
    await asyncio.wait_for(consumer.stop(), 1.0)
    assert (handled, adapter.get_committed_offsets()) == ([event.metadata.event_id], {(TOPIC, 0): 1})


async def test_mvp_135_stop_interrupts_the_retry_backoff_without_a_new_attempt_or_a_dead_letter():
    """A shutdown is not a handler verdict: the message stays uncommitted and is redelivered."""
    adapter, dlq, attempts = _loaded([_crisis()]), DeadLetterStore(), []

    async def failing(event: Any) -> None:
        attempts.append(1)
        raise RuntimeError("smtp relay unreachable")

    consumer = EventConsumer(adapter, dlq_store=dlq, consumer_group="g-stop", retry_base_seconds=16.0)
    consumer.register_handler(CRISIS, failing)
    await consumer.start([TOPIC])
    task = asyncio.create_task(consumer.consume_loop())
    await _wait_until(lambda: consumer.metrics.messages_retried == 1, 1.0)
    await asyncio.wait_for(consumer.stop(), 1.0)
    assert (len(attempts), await dlq.count_unresolved(), adapter.get_committed_offsets(), task.done()) == (1, 0, {}, True)


async def test_mvp_135_stop_waits_a_bounded_time_for_the_running_attempt(monkeypatch):
    """The runtime gives a closer 5 s. The drain ends before that, so the adapter still leaves its group cleanly."""
    from solace_events import consumer as consumer_module
    from solace_infrastructure.runtime.bootstrap import SHUTDOWN_STEP_TIMEOUT_SECONDS
    assert consumer_module._STOP_DRAIN_SECONDS < SHUTDOWN_STEP_TIMEOUT_SECONDS
    monkeypatch.setattr(consumer_module, "_STOP_DRAIN_SECONDS", 0.05)
    adapter = _loaded([_crisis()])
    consumer, task, release, handled = await _started_with_a_held_message(adapter)
    await asyncio.wait_for(consumer.stop(), 1.0)
    release.set()
    await asyncio.sleep(0.05)
    assert (handled, adapter.get_committed_offsets(), task.done(), adapter._started) == ([], {}, True, False)


# --- what the service event plane reads (WS-06.8, WS-13.8) ---------------------------------------------------------


async def test_mvp_135_last_poll_at_moves_with_successful_polls_only():
    class _Broken(MockKafkaConsumerAdapter):
        broken = False

        async def poll(self, timeout_ms: int = 1000) -> list[Any]:
            if self.broken:
                raise ConnectionError("broker gone")
            return await super().poll(10)

    adapter = _Broken()
    consumer = EventConsumer(adapter, consumer_group="g-poll")
    assert consumer.metrics.last_poll_at is None
    await consumer.start([TOPIC])
    task = asyncio.create_task(consumer.consume_loop())
    try:
        await _wait_until(lambda: consumer.metrics.last_poll_at is not None, 1.0)
        first = consumer.metrics.last_poll_at
        await _wait_until(lambda: consumer.metrics.last_poll_at > first, 1.0)
        adapter.broken = True
        await asyncio.sleep(0.05)
        stale = consumer.metrics.last_poll_at
        await asyncio.sleep(0.1)
        assert consumer.metrics.last_poll_at == stale and not task.done()
    finally:
        await consumer.stop()


@pytest.mark.parametrize("topic, value, level", [
    (TOPIC, b"\x00garbage", "critical"),                    # possibly a crisis nobody will be paged for
    ("solace.sessions", b"\x00garbage", "error"),
])
async def test_mvp_135_unreadable_dead_letter_on_the_crisis_topic_is_critical(topic, value, level):
    consumer = EventConsumer(MockKafkaConsumerAdapter(), consumer_group="g-135", retry_base_seconds=0.0)
    with structlog.testing.capture_logs() as logs:
        await consumer._process_message(topic, 0, 1, value)
    assert [e["log_level"] for e in logs if e["event"] == "event_dead_lettered"] == [level]


async def test_mvp_135_add_topics_subscribes_the_union():
    adapter = MockKafkaConsumerAdapter()
    consumer = EventConsumer(adapter, consumer_group="g-135")
    with pytest.raises(RuntimeError, match="started"):
        await consumer.add_topics(["solace.users"])
    await consumer.start([TOPIC])
    await consumer.add_topics(["solace.users", TOPIC])
    assert adapter._subscribed_topics == [TOPIC, "solace.users"]
    await consumer.add_topics(["solace.sessions"])
    assert adapter._subscribed_topics == [TOPIC, "solace.users", "solace.sessions"]
    await consumer.stop()


@pytest.mark.parametrize("fails_in", ["start", "subscribe"])
async def test_mvp_135_a_failed_start_closes_its_client(monkeypatch, fails_in):
    """A connect-retry loop must not leak one client (and its background tasks) per attempt."""
    calls: list[str] = []

    class _Client:
        _client = types.SimpleNamespace(cluster=types.SimpleNamespace(brokers=lambda: {1}))

        def __init__(self, **_: Any) -> None: ...

        async def start(self) -> None:
            if fails_in == "start":
                raise ConnectionError("broker gone")

        def subscribe(self, topics: list[str]) -> None:
            raise ValueError("bad topic")

        async def stop(self) -> None:
            calls.append("stop")

    module = types.ModuleType("aiokafka")
    module.AIOKafkaConsumer = _Client  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "aiokafka", module)
    consumer = EventConsumer(AIOKafkaConsumerAdapter(KafkaSettings(_env_file=None), ConsumerSettings(group_id="g")))
    with pytest.raises((ConnectionError, ValueError)):
        await consumer.start([TOPIC])
    assert calls == ["stop"] and consumer._consumer._consumer is None


# --- adapters ------------------------------------------------------------------------------------------------------


async def test_mvp_135_mock_adapter_pause_resume_and_seek():
    adapter = MockKafkaConsumerAdapter()
    for partition in (0, 1):
        for offset in (5, 6):
            adapter.add_message(TOPIC, partition, offset, {"n": offset})
    await adapter.start()
    await adapter.pause(TOPIC, 0)
    assert [m[1:3] for m in await adapter.poll(10)] == [(1, 5), (1, 6)]
    assert await adapter.poll(10) == []
    await adapter.resume(TOPIC, 0)
    assert [m[1:3] for m in await adapter.poll(10)] == [(0, 5), (0, 6)]
    await adapter.seek(TOPIC, 0, 6)
    assert [m[1:3] for m in await adapter.poll(10)] == [(0, 6)]


async def test_mvp_135_adapters_without_seek_or_pause_say_so_and_nothing_is_consumed():
    class _Bare(KafkaConsumerAdapter):
        async def start(self) -> None: ...
        async def stop(self) -> None: ...
        async def subscribe(self, topics: list[str]) -> None: ...
        async def poll(self, timeout_ms: int = 1000) -> list[Any]:
            return [(TOPIC, 0, 0, _crisis().to_dict())]
        async def commit(self, offsets: dict[tuple[str, int], int]) -> None:
            raise AssertionError("must not commit")

    bare, handled = _Bare(), []
    for call in (bare.seek(TOPIC, 0, 1), bare.pause(TOPIC, 0), bare.resume(TOPIC, 0)):
        with pytest.raises(NotImplementedError):
            await call
    consumer = EventConsumer(bare, consumer_group="g-bare", retry_base_seconds=0.0)
    consumer.register_handler(CRISIS, lambda e: _append(handled, e))
    await consumer.start([TOPIC])
    with pytest.raises(NotImplementedError):        # fail closed: without seek-back a message could be lost
        await asyncio.wait_for(consumer.consume_loop(), 1.0)
    assert handled == []


async def test_mvp_135_aiokafka_adapter_maps_seek_pause_resume_and_bounds_the_poll(monkeypatch):
    calls: list[Any] = []

    class _Client:
        _client = types.SimpleNamespace(cluster=types.SimpleNamespace(brokers=lambda: {1}))

        def __init__(self, **params: Any) -> None:
            calls.append(("value_deserializer", "value_deserializer" in params))

        async def start(self) -> None: ...

        async def getmany(self, **kwargs: Any) -> dict[Any, Any]:
            calls.append(("getmany", kwargs))
            return {tp(TOPIC, 3): [types.SimpleNamespace(offset=9, value=json.dumps({"a": 1}).encode())]}

        def seek(self, partition: Any, offset: int) -> None: calls.append(("seek", partition, offset))
        def pause(self, *partitions: Any) -> None: calls.append(("pause", *partitions))
        def resume(self, *partitions: Any) -> None: calls.append(("resume", *partitions))

    tp = namedtuple("TopicPartition", "topic partition")
    module = types.ModuleType("aiokafka")
    module.AIOKafkaConsumer, module.TopicPartition = _Client, tp  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "aiokafka", module)
    adapter = AIOKafkaConsumerAdapter(KafkaSettings(_env_file=None), ConsumerSettings(group_id="g", max_poll_records=7))
    await adapter.start()
    assert await adapter.poll(50) == [(TOPIC, 3, 9, b'{"a": 1}')]
    await adapter.pause(TOPIC, 3)
    await adapter.seek(TOPIC, 3, 9)
    await adapter.resume(TOPIC, 3)
    assert calls == [("value_deserializer", False), ("getmany", {"timeout_ms": 50, "max_records": 7}),
                     ("pause", tp(TOPIC, 3)), ("seek", tp(TOPIC, 3), 9), ("resume", tp(TOPIC, 3))]
