"""MVP-051 (WS-06.7): the DLQ is no longer write-only. The reaper re-drives dead-lettered events through the handlers
of their consumer group, and puts the outbox's own dead letters back into the outbox.
"""
from __future__ import annotations

import asyncio
import json
import time
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid4

import pytest
import structlog
from pydantic import TypeAdapter, ValidationError

from solace_events import reaper as reaper_module
from solace_events.dead_letter import DeadLetterRecord, DeadLetterStore
from solace_events.errors import NonRetryableEventError
from solace_events.publisher import (
    EventPublisher,
    InMemoryIdempotencyStore,
    InMemoryOutboxStore,
    MockKafkaProducerAdapter,
    OutboxStatus,
)
from solace_events.reaper import DLQReaper, ReaperStats, outbox_requeuer
from solace_events.schemas import CrisisDetectedEvent, CrisisLevel
from solace_infrastructure.runtime.bootstrap import SHUTDOWN_STEP_TIMEOUT_SECONDS

GROUP = "solace-group-notifications"
CRISIS = "safety.crisis.detected"


def _crisis() -> CrisisDetectedEvent:
    return CrisisDetectedEvent(user_id=uuid4(), session_id=uuid4(), crisis_level=CrisisLevel.CRITICAL,
                               trigger_indicators=["synthetic_indicator"], detection_layer=1,
                               confidence=Decimal("0.9"), escalation_action="page_on_call")


def _dlq(event: Any, *, group: str = GROUP, **fields: Any) -> DeadLetterRecord:
    values: dict[str, Any] = {
        "original_topic": "solace.safety", "dlq_topic": "solace.safety.dlq", "original_event": event.to_dict(),
        "event_type": event.event_type, "event_id": event.metadata.event_id, "user_id": event.user_id,
        "consumer_group": group, "error_message": "RuntimeError", "error_type": "RuntimeError", **fields}
    return DeadLetterRecord(**values)


class _Handler:
    """Records the event ids it gets; fails with ``error`` when one is set."""

    def __init__(self, error: BaseException | None = None) -> None:
        self.seen: list[UUID] = []
        self.error = error

    async def __call__(self, event: Any) -> None:
        self.seen.append(event.metadata.event_id)
        if self.error is not None:
            raise self.error


def _reaper(store: DeadLetterStore, handler: Any, **kwargs: Any) -> DLQReaper:
    return DLQReaper(store, handlers={GROUP: {CRISIS: handler}}, **kwargs)


async def _noop(record: DeadLetterRecord) -> None:
    return None


async def test_mvp_051_reaper_redrives_a_dead_lettered_crisis_event():
    store = DeadLetterStore()
    ev = _crisis()
    handled = []
    rec = _dlq(ev)
    await store.save(rec)

    async def handler(event):
        handled.append(event.metadata.event_id)

    stats = await _reaper(store, handler).run_once()
    assert (stats.redriven, stats.resolved, handled) == (1, 1, [ev.metadata.event_id])
    assert await store.count_unresolved() == 0
    stored = store._records[rec.id]
    assert stored.resolution_notes == "redriven"
    assert stored.resolved_at is not None and datetime.now(UTC) - stored.resolved_at < timedelta(seconds=5)


async def test_mvp_051_outbox_dead_letters_are_requeued():
    store, requeued = DeadLetterStore(), []
    rec = _dlq(_crisis(), group="outbox:safety-service")
    await store.save(rec)

    async def requeue(record):
        requeued.append(record.event_id)

    with structlog.testing.capture_logs() as logs:
        stats = await DLQReaper(
            store, handlers={}, outbox_requeue=requeue, outbox_group="outbox:safety-service").run_once()
    assert stats.requeued == 1 and len(requeued) == 1 and await store.count_unresolved() == 0
    assert store._records[rec.id].resolution_notes == "requeued"
    assert [e["log_level"] for e in logs if e["event"] == "dlq_outbox_event_requeued"] == ["error"]


async def test_mvp_051_only_the_groups_of_this_reaper_are_selected():
    """Another service's outbox row requeued here would be sent as this service's event."""
    store, handler, requeued = DeadLetterStore(), _Handler(), []
    foreign = [_dlq(_crisis(), group=g) for g in ("outbox:user-service", "solace-group-analytics")]
    for r in foreign:
        await store.save(r)

    async def requeue(record):
        requeued.append(record.event_id)

    reaper = DLQReaper(store, handlers={GROUP: {CRISIS: handler}, "outbox:user-service": {CRISIS: handler}},
                       outbox_requeue=requeue, outbox_group="outbox:safety-service")
    assert await reaper.run_once() == ReaperStats()
    assert handler.seen == requeued == []
    assert all(store._records[r.id].next_retry_at is None for r in foreign)


@pytest.mark.parametrize("kwargs", [
    {"outbox_requeue": _noop},
    {"outbox_group": "outbox:safety-service"},
    {"outbox_requeue": _noop, "outbox_group": "safety-service"},
    {"outbox_requeue": _noop, "outbox_group": "outbox:"},
    {"lease_seconds": 30.0},
    {"batch_size": 0},
    {"max_redrives": 0},
])
def test_mvp_051_an_unsafe_configuration_is_refused(kwargs):
    with pytest.raises(ValueError):
        DLQReaper(DeadLetterStore(), handlers={}, **kwargs)


async def test_mvp_051_groups_added_after_construction_are_selected():
    store, handler, handlers = DeadLetterStore(), _Handler(), {GROUP: {}}
    await store.save(_dlq(_crisis()))
    reaper = DLQReaper(store, handlers=handlers)
    assert await reaper.run_once() == ReaperStats()  # a group without any handler yet must not park its rows
    handlers[GROUP] = {CRISIS: handler}
    assert (await reaper.run_once()).redriven == 1


async def test_mvp_051_an_event_the_consumer_already_handled_is_not_handled_again():
    store, ledger, handler, ev = DeadLetterStore(), InMemoryIdempotencyStore(), _Handler(), _crisis()
    rec = _dlq(ev)
    await store.save(rec)
    await ledger.mark_processed(ev.metadata.event_id, GROUP)
    stats = await _reaper(store, handler, idempotency_store=ledger).run_once()
    assert (stats.redriven, stats.resolved, handler.seen) == (0, 1, [])
    assert store._records[rec.id].resolution_notes == "already processed"


async def test_mvp_051_a_redriven_event_is_marked_processed():
    """The outbox can dead-letter one event twice; the second row must not page again."""
    store, ledger, handler, ev = DeadLetterStore(), InMemoryIdempotencyStore(), _Handler(), _crisis()
    for _ in range(2):
        await store.save(_dlq(ev))
    stats = await _reaper(store, handler, idempotency_store=ledger).run_once()
    assert (stats.redriven, stats.resolved, handler.seen) == (1, 2, [ev.metadata.event_id])
    assert await ledger.was_processed(ev.metadata.event_id, GROUP)


async def test_mvp_051_a_failed_redrive_is_not_marked_processed():
    store, ledger, ev = DeadLetterStore(), InMemoryIdempotencyStore(), _crisis()
    await store.save(_dlq(ev))
    await _reaper(store, _Handler(RuntimeError("x")), idempotency_store=ledger).run_once()
    assert not await ledger.was_processed(ev.metadata.event_id, GROUP)


async def test_mvp_051_a_ledger_outage_does_not_stop_the_redrive():
    class _Down:
        async def was_processed(self, *args: Any) -> bool:
            raise ConnectionError("synthetic-ledger-text")

        async def mark_processed(self, *args: Any) -> bool:
            raise ConnectionError("synthetic-ledger-text")

    store, handler = DeadLetterStore(), _Handler()
    await store.save(_dlq(_crisis()))
    with structlog.testing.capture_logs() as logs:
        stats = await _reaper(store, handler, idempotency_store=_Down()).run_once()
    assert (stats.redriven, stats.resolved, len(handler.seen)) == (1, 1, 1)
    assert "synthetic-ledger-text" not in repr(logs)


async def test_mvp_051_an_event_kept_as_raw_bytes_is_redriven():
    """JSONB cannot hold a NUL, so the consumer keeps such an event in raw_payload; it is still a crisis."""
    store, handler, ev = DeadLetterStore(), _Handler(), _crisis()
    await store.save(_dlq(ev, original_event=None, raw_payload=json.dumps(ev.to_dict(), default=str).encode()))
    stats = await _reaper(store, handler).run_once()
    assert (stats.redriven, handler.seen) == (1, [ev.metadata.event_id])


async def test_mvp_051_bookkeeping_errors_do_not_stop_the_batch():
    class _FailsForSome(DeadLetterStore):
        bad: frozenset[UUID] = frozenset()

        async def mark_resolved(self, record_id: UUID, notes: str | None = None) -> None:
            if record_id in self.bad:
                raise ConnectionError("synthetic-db-text")
            await super().mark_resolved(record_id, notes)

        async def record_redrive_failure(self, record_id: UUID, *args: Any, **kwargs: Any) -> None:
            if record_id in self.bad:
                raise ConnectionError("synthetic-db-text")
            await super().record_redrive_failure(record_id, *args, **kwargs)

    store, seen = _FailsForSome(), []
    first, second, third = (_dlq(_crisis()) for _ in range(3))
    for r in (first, second, third):
        await store.save(r)
    store.bad = frozenset({first.id, second.id})

    async def handler(event):
        seen.append(event.metadata.event_id)
        if event.metadata.event_id == second.event_id:
            raise RuntimeError("synthetic")

    with structlog.testing.capture_logs() as logs:
        stats = await _reaper(store, handler).run_once()
    assert seen == [first.event_id, second.event_id, third.event_id]
    assert (stats.redriven, stats.resolved, stats.failed) == (2, 1, 2)
    assert store._records[third.id].resolved
    assert "synthetic-db-text" not in repr(logs)


async def test_mvp_051_the_loop_survives_a_failing_store_and_drains_a_backlog():
    class _FailsOnce(DeadLetterStore):
        failed = False

        async def claim_redrivable(self, *args: Any, **kwargs: Any) -> list[DeadLetterRecord]:
            if not self.failed:
                self.failed = True
                raise ConnectionError("synthetic-db-text")
            return await super().claim_redrivable(*args, **kwargs)

    store, handler = _FailsOnce(), _Handler()
    for _ in range(25):
        await store.save(_dlq(_crisis()))
    reaper = _reaper(store, handler, interval_seconds=0.6, batch_size=5)
    started = time.monotonic()
    with structlog.testing.capture_logs() as logs:
        await reaper.start()
        loop = reaper._task
        await reaper.start()
        assert reaper._task is loop  # a second start must not run a second loop
        while len(handler.seen) < 25 and time.monotonic() - started < 5:
            await asyncio.sleep(0.02)
        await reaper.stop()
    elapsed = time.monotonic() - started
    assert len(handler.seen) == 25
    assert elapsed < 2.0  # one interval for the failed run, then full batches follow each other
    (line,) = (e for e in logs if e["event"] == "dlq_reaper_run_failed")
    assert line["error_type"] == "ConnectionError" and "synthetic-db-text" not in repr(logs)


async def test_mvp_051_stop_hands_the_unfinished_rows_back(monkeypatch):
    """A restart must not leave a crisis event waiting out the lease (5 minutes)."""
    monkeypatch.setattr(reaper_module, "STOP_TIMEOUT_SECONDS", 0.1)
    store, entered = DeadLetterStore(), asyncio.Event()
    for _ in range(3):
        await store.save(_dlq(_crisis()))

    async def hangs(event):
        entered.set()
        await asyncio.Event().wait()

    reaper = _reaper(store, hangs)
    await reaper.start()
    await asyncio.wait_for(entered.wait(), 2)
    started = time.monotonic()
    await reaper.stop()
    assert time.monotonic() - started < 1.0
    handler = _Handler()
    assert all(r.redrive_count == 0 for r in store._records.values())
    assert (await _reaper(store, handler).run_once()).redriven == 3


async def test_mvp_051_stop_fits_in_one_shutdown_step_at_its_real_limits():
    """Pins the defaults of STOP_TIMEOUT_SECONDS and RELEASE_TIMEOUT_SECONDS: past its step the runtime cuts stop() off."""
    entered = asyncio.Event()

    class _ReleaseHangs(DeadLetterStore):
        async def release_redrivable(self, records: Any) -> None:
            await asyncio.Event().wait()

    async def hangs(event):
        entered.set()
        await asyncio.Event().wait()

    store = _ReleaseHangs()
    await store.save(_dlq(_crisis()))
    reaper = _reaper(store, hangs)
    await reaper.start()
    await asyncio.wait_for(entered.wait(), 2)
    stop = asyncio.create_task(reaper.stop())
    try:
        await asyncio.wait({stop}, timeout=SHUTDOWN_STEP_TIMEOUT_SECONDS - 1)
        assert stop.done() and reaper._task.done()
    finally:
        stop.cancel()
        reaper._task.cancel()


async def test_mvp_051_stop_lets_the_running_handler_finish():
    store, entered, done = DeadLetterStore(), asyncio.Event(), []
    for _ in range(2):
        await store.save(_dlq(_crisis()))

    async def slow(event):
        entered.set()
        await asyncio.sleep(0.1)
        done.append(event.metadata.event_id)

    reaper = _reaper(store, slow)
    await reaper.start()
    await asyncio.wait_for(entered.wait(), 2)
    await reaper.stop()
    assert len(done) == 1 and await store.count_unresolved() == 1  # and no further row is started


async def test_mvp_051_no_row_is_started_when_its_lease_could_run_out(monkeypatch):
    """Past the lease another replica claims the row, and both would page."""
    monkeypatch.setattr(reaper_module, "HANDLER_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(reaper_module, "STORE_CALL_TIMEOUT_SECONDS", 0.01)
    store, seen = DeadLetterStore(), []
    for _ in range(6):
        await store.save(_dlq(_crisis()))

    async def slow(event):
        seen.append(event.metadata.event_id)
        await asyncio.sleep(0.15)

    stats = await _reaper(store, slow, lease_seconds=0.5).run_once()
    assert 1 <= stats.redriven <= 2 and len(seen) == stats.redriven
    handler = _Handler()  # the rows it did not reach are free at once
    assert (await _reaper(store, handler).run_once()).redriven == 6 - stats.redriven
    assert not set(seen) & set(handler.seen)


async def test_mvp_051_a_reaper_that_overran_its_lease_leaves_the_rows_of_the_next_one_alone(monkeypatch):
    """The first reaper's handler ignores its cancellation until the lease is over. When it then settles that row and
    hands back the crisis row, another reaper holds both: a third one must not get them, or it pages twice.
    """
    monkeypatch.setattr(reaper_module, "HANDLER_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(reaper_module, "STORE_CALL_TIMEOUT_SECONDS", 0.01)
    store, entered, let_go = DeadLetterStore(), asyncio.Event(), asyncio.Event()
    for _ in range(2):
        await store.save(_dlq(_crisis()))

    async def overruns(event):
        entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await let_go.wait()
            raise RuntimeError("synthetic") from None

    first = asyncio.create_task(_reaper(store, overruns, lease_seconds=0.15, backoff_base_seconds=0.0).run_once())
    await asyncio.wait_for(entered.wait(), 2)
    async with asyncio.timeout(5):
        while len(await store.claim_redrivable([GROUP], 2, 60.0)) != 2:  # the second reaper, once the lease is over
            await asyncio.sleep(0.02)
    let_go.set()
    assert (await first).failed == 1
    assert await store.claim_redrivable([GROUP], 2, 60.0) == []


@pytest.mark.parametrize("batch_size", [10, 50])
async def test_mvp_051_a_crisis_row_the_batch_did_not_reach_is_first_in_the_next_one(monkeypatch, batch_size):
    """Nine hanging rows use up the lease, so the tenth is handed back. It must not wait for the rest of the backlog,
    nor for the interval: rows are still due after a full claim, and after one that handed rows back.
    """
    monkeypatch.setattr(reaper_module, "HANDLER_TIMEOUT_SECONDS", 0.06)
    monkeypatch.setattr(reaper_module, "STORE_CALL_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr(reaper_module, "FULL_BATCH_PAUSE_SECONDS", 0.01)
    store, now, order, reached = DeadLetterStore(), datetime.now(UTC), [], asyncio.Event()
    rows = [_dlq(_crisis(), next_retry_at=now - timedelta(seconds=100 - i)) for i in range(30)]
    for r in rows:
        await store.save(r)
    crisis = rows[9].event_id

    async def handler(event):
        order.append(event.metadata.event_id)
        if event.metadata.event_id == crisis:
            reached.set()
        else:
            await asyncio.Event().wait()

    reaper = _reaper(store, handler, interval_seconds=60.0, lease_seconds=0.6, batch_size=batch_size)
    await reaper.start()
    try:
        await asyncio.wait_for(reached.wait(), 5)
    finally:
        await reaper.stop()
    before = order[:order.index(crisis)]
    assert 1 <= len(before) <= 9 and set(before) <= {r.event_id for r in rows[:9]}


async def test_mvp_051_a_run_that_could_start_no_row_waits_for_the_interval(monkeypatch):
    """A database so slow that the claim uses up the lease must not be asked again ten times a second."""
    monkeypatch.setattr(reaper_module, "HANDLER_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(reaper_module, "STORE_CALL_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr(reaper_module, "FULL_BATCH_PAUSE_SECONDS", 0.01)

    class _Slow(DeadLetterStore):
        claims = 0

        async def claim_redrivable(self, *args: Any, **kwargs: Any) -> list[DeadLetterRecord]:
            self.claims += 1
            await asyncio.sleep(0.05)
            return await super().claim_redrivable(*args, **kwargs)

    store, handler = _Slow(), _Handler()
    await store.save(_dlq(_crisis()))
    reaper = _reaper(store, handler, interval_seconds=60.0, lease_seconds=0.1, batch_size=1)
    await reaper.start()
    await asyncio.sleep(0.3)
    await reaper.stop()
    assert (store.claims, handler.seen) == (1, [])


async def test_mvp_051_a_row_stop_interrupts_keeps_its_place(monkeypatch):
    monkeypatch.setattr(reaper_module, "STOP_TIMEOUT_SECONDS", 0.05)
    store, entered = DeadLetterStore(), asyncio.Event()
    crisis = _dlq(_crisis())
    await store.save(crisis)

    async def hangs(event):
        entered.set()
        await asyncio.Event().wait()

    reaper = _reaper(store, hangs)
    await reaper.start()
    await asyncio.wait_for(entered.wait(), 2)
    for _ in range(3):
        await store.save(_dlq(_crisis()))
    await reaper.stop()
    handler = _Handler()
    await _reaper(store, handler).run_once()
    assert handler.seen[0] == crisis.event_id and len(handler.seen) == 4


@pytest.mark.parametrize("method", [
    "claim_redrivable", "was_processed", "mark_processed", "mark_resolved", "record_redrive_failure",
    "release_redrivable"])
async def test_mvp_051_a_cancelled_error_from_a_store_or_the_ledger_does_not_end_the_loop(monkeypatch, method):
    """A database or Redis client can raise CancelledError by itself (an inner future cancelled on a reconnect).
    The loop task would end without a log line, and no dead-lettered crisis event would be re-driven any more.
    """
    store, ledger, handled, raised = DeadLetterStore(), InMemoryIdempotencyStore(), asyncio.Event(), []
    owner = ledger if method in ("was_processed", "mark_processed") else store
    real = getattr(owner, method)

    async def once(*args: Any, **kwargs: Any) -> Any:
        if not raised:
            raised.append(method)
            raise asyncio.CancelledError
        return await real(*args, **kwargs)

    monkeypatch.setattr(owner, method, once)
    crisis = _crisis()
    await store.save(_dlq(_crisis()))

    async def handler(event):
        if event.metadata.event_id == crisis.metadata.event_id:
            handled.set()
        elif method == "record_redrive_failure":
            raise RuntimeError("synthetic")
        elif method == "release_redrivable":  # use up the lease, so that the next row is handed back
            time.sleep(0.03)

    if method == "release_redrivable":
        monkeypatch.setattr(reaper_module, "HANDLER_TIMEOUT_SECONDS", 0.07)
        monkeypatch.setattr(reaper_module, "STORE_CALL_TIMEOUT_SECONDS", 0.01)
    reaper = _reaper(store, handler, idempotency_store=ledger, interval_seconds=0.02,
                     lease_seconds=0.12 if method == "release_redrivable" else 300.0)
    if method == "release_redrivable":
        await store.save(_dlq(_crisis()))
    with structlog.testing.capture_logs() as logs:
        await reaper.start()
        try:
            async with asyncio.timeout(2):
                while not raised:
                    await asyncio.sleep(0.005)
            await store.save(_dlq(crisis))
            await asyncio.wait_for(handled.wait(), 2)
        finally:
            await reaper.stop()
    assert [e for e in logs if e["log_level"] in ("warning", "error")]  # and it is not silent


async def test_mvp_051_the_error_text_stays_out_of_the_log():
    store = DeadLetterStore()
    rec = _dlq(_crisis())
    await store.save(rec)
    with structlog.testing.capture_logs() as logs:
        await _reaper(store, _Handler(ValueError("synthetic-payload-fragment"))).run_once()
    assert "synthetic-payload-fragment" not in repr(logs)
    assert [e["error_type"] for e in logs if e["event"] == "dlq_redrive_failed"] == ["ValueError"]


class _BrokerDown(MockKafkaProducerAdapter):
    down = True

    async def send(self, topic: str, key: str, value: dict[str, Any]) -> None:
        if self.down:
            raise RuntimeError("broker unavailable")
        await super().send(topic, key, value)


async def test_mvp_051_a_crisis_event_that_outlived_the_outbox_budget_is_sent_after_the_outage():
    outbox, dlq, producer = InMemoryOutboxStore("safety-service"), DeadLetterStore(), _BrokerDown()
    pub = EventPublisher(producer, outbox, max_retries=1, dlq_store=dlq, retry_base_seconds=0.0)
    await pub.start()
    ev = _crisis()
    await pub.publish(ev)
    await pub.flush_outbox()
    (letter,) = dlq._records.values()
    assert letter.consumer_group == "outbox:safety-service"

    producer.down = False
    reaper = DLQReaper(dlq, handlers={}, outbox_requeue=outbox_requeuer(outbox), outbox_group="outbox:safety-service")
    assert (await reaper.run_once()).requeued == 1
    old, new = outbox._records.values()
    assert old.status == OutboxStatus.FAILED and new.id != old.id
    assert (new.event_id, new.event_type, new.event_payload, new.aggregate_id, new.topic, new.partition_key) == (
        old.event_id, old.event_type, old.event_payload, old.aggregate_id, old.topic, old.partition_key)
    assert new.source_service == "safety-service"
    assert await outbox.get_pending(never_sent=True) == []  # it must not go ahead of a failing topic's new events
    assert await pub.flush_outbox() == 1
    ((topic, key, value),) = producer.get_messages()
    assert (topic, key, value) == ("solace.safety", str(ev.user_id), ev.to_dict())


async def test_mvp_051_the_requeue_is_written_before_the_dead_letter_is_resolved():
    store, seen = DeadLetterStore(), []
    rec = _dlq(_crisis(), group="outbox:svc")
    await store.save(rec)

    async def requeue(record):
        seen.append(store._records[rec.id].resolved)

    await DLQReaper(store, handlers={}, outbox_requeue=requeue, outbox_group="outbox:svc").run_once()
    assert seen == [False] and store._records[rec.id].resolved


async def test_mvp_051_a_rejecting_handler_parks_the_row_at_once():
    store, handler = DeadLetterStore(), _Handler(NonRetryableEventError("synthetic"))
    rec = _dlq(_crisis())
    await store.save(rec)
    stats = await _reaper(store, handler).run_once()
    stored = store._records[rec.id]
    assert (stats.parked, stats.failed, stored.is_retriable, stored.resolved) == (1, 0, False, False)
    assert stored.resolution_notes == "rejected by the handler"


def _validation_error(marker: str) -> ValidationError:
    with pytest.raises(ValidationError) as caught:
        TypeAdapter(int).validate_python(marker)
    assert marker in str(caught.value)
    return caught.value


@pytest.mark.parametrize(("wrapped", "max_redrives", "parked", "message"), [
    (False, 10, 0, "ValidationError: 1 error(s) at <root>"),
    (False, 1, 1, "ValidationError: 1 error(s) at <root>"),
    (True, 10, 1, "NonRetryableEventError: rejected"),
])
async def test_mvp_051_a_rejected_input_value_is_not_stored(wrapped, max_redrives, parked, message):
    """A pydantic error renders the value it rejected, and that can be what the user wrote (PHI)."""
    async def handler(event):
        error = _validation_error("synthetic-user-text")
        if wrapped:
            raise NonRetryableEventError("rejected") from error
        raise error

    store, rec = DeadLetterStore(), _dlq(_crisis())
    await store.save(rec)
    stats = await _reaper(store, handler, max_redrives=max_redrives).run_once()
    stored = store._records[rec.id]
    assert (stats.parked, stored.redrive_count, stored.error_message) == (parked, 1, message)
    assert "synthetic-user-text" not in stored.model_dump_json()


async def test_mvp_051_a_hanging_requeue_is_a_failure_and_the_next_row_goes_on(monkeypatch):
    """Unbounded, a hung outbox insert would outlast the leases, and another replica would claim the same rows."""
    monkeypatch.setattr(reaper_module, "HANDLER_TIMEOUT_SECONDS", 0.05)
    store, requeued = DeadLetterStore(), []
    hangs, crisis = (_dlq(_crisis(), group="outbox:svc") for _ in range(2))
    for r in (hangs, crisis):
        await store.save(r)

    async def requeue(record):
        if record.id == hangs.id:
            await asyncio.Event().wait()
        requeued.append(record.event_id)

    reaper = DLQReaper(store, handlers={}, outbox_requeue=requeue, outbox_group="outbox:svc")
    stats = await asyncio.wait_for(reaper.run_once(), 2)
    assert (stats.failed, stats.requeued, requeued) == (1, 1, [crisis.event_id])
    stored = store._records[hangs.id]
    assert (stored.error_message, stored.is_retriable, stored.resolved) == ("TimeoutError", True, False)


@pytest.mark.parametrize("missing", ["original_event", "event_type", "event_id", "user_id"])
async def test_mvp_051_an_incomplete_dead_letter_is_not_requeued_and_stays_open(missing):
    store, outbox = DeadLetterStore(), InMemoryOutboxStore("svc")
    rec = _dlq(_crisis(), group="outbox:svc", **{missing: None})
    await store.save(rec)
    reaper = DLQReaper(store, handlers={}, outbox_requeue=outbox_requeuer(outbox), outbox_group="outbox:svc")
    stats = await reaper.run_once()
    stored = store._records[rec.id]
    assert (stats.failed, stats.requeued, outbox._records) == (1, 0, {})
    assert (stored.error_message, stored.is_retriable, stored.resolved) == ("NonRetryableEventError", True, False)
