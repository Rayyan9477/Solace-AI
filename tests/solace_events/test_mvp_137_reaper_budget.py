"""MVP-137 (WS-06.7): rows nobody can handle do not block the crisis row behind them, and the redrive budget is its own:
the attempts made before dead-lettering do not count against it.
"""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any
from uuid import uuid4

import pytest
import structlog

from solace_events import reaper as reaper_module
from solace_events.dead_letter import DeadLetterRecord, DeadLetterStore
from solace_events.reaper import DLQReaper
from solace_events.schemas import CrisisDetectedEvent, CrisisLevel, SessionStartedEvent

GROUP = "solace-group-notifications"
CRISIS = "safety.crisis.detected"


def _crisis() -> CrisisDetectedEvent:
    return CrisisDetectedEvent(user_id=uuid4(), session_id=uuid4(), crisis_level=CrisisLevel.CRITICAL,
                               trigger_indicators=["synthetic_indicator"], detection_layer=1,
                               confidence=Decimal("0.9"), escalation_action="page_on_call")


def _session_event() -> SessionStartedEvent:
    return SessionStartedEvent(user_id=uuid4(), session_id=uuid4(), session_number=1)


def _dlq(event: Any, *, group: str = GROUP, **fields: Any) -> DeadLetterRecord:
    values: dict[str, Any] = {
        "original_topic": "solace.safety", "dlq_topic": "solace.safety.dlq", "original_event": event.to_dict(),
        "event_type": event.event_type, "event_id": event.metadata.event_id, "user_id": event.user_id,
        "consumer_group": group, "error_message": "first failure", "error_type": "RuntimeError", **fields}
    return DeadLetterRecord(**values)


async def _append(handled: list[Any], event: Any) -> None:
    handled.append(event.metadata.event_id)


async def _always_fail(event: Any) -> None:
    raise RuntimeError("synthetic failure")


def _reaper(store: DeadLetterStore, handler: Any, **kwargs: Any) -> DLQReaper:
    return DLQReaper(store, handlers={GROUP: {CRISIS: handler}}, **kwargs)


async def test_mvp_137_handlerless_rows_do_not_block_the_crisis_row():
    store, old = DeadLetterStore(), datetime.now(UTC) - timedelta(hours=1)
    for _ in range(10):
        await store.save(_dlq(_session_event(), dlq_entry_at=old))
    crisis = _crisis()
    handled = []
    await store.save(_dlq(crisis))
    reaper = _reaper(store, lambda e: _append(handled, e), batch_size=10)
    await reaper.run_once()
    await reaper.run_once()
    assert len(handled) == 1
    parked = [r for r in store._records.values() if r.resolution_notes == "no handler for event type"]
    assert len(parked) == 10
    assert all(not r.is_retriable and not r.resolved and r.error_message == "first failure" for r in parked)


async def test_mvp_137_outbox_retry_count_does_not_consume_the_redrive_budget():
    store, crisis = DeadLetterStore(), _crisis()
    rec = _dlq(crisis)
    rec.retry_count = 10
    await store.save(rec)
    reaper = _reaper(store, _always_fail, backoff_base_seconds=0.0)
    for _ in range(3):
        await reaper.run_once()
    stored = store._records[rec.id]
    assert (stored.is_retriable, stored.redrive_count, stored.retry_count) == (True, 3, 10)


async def test_mvp_137_redrive_budget_parks_after_ten_failures():
    store, crisis = DeadLetterStore(), _crisis()
    rec = _dlq(crisis)
    rec.retry_count = 10
    await store.save(rec)
    reaper = _reaper(store, _always_fail, backoff_base_seconds=0.0)
    stats = []
    with structlog.testing.capture_logs() as logs:
        for _ in range(11):
            stats.append(await reaper.run_once())
    stored = store._records[rec.id]
    assert (stored.is_retriable, stored.redrive_count, stored.resolved) == (False, 10, False)
    assert stored.resolution_notes == "redrive budget spent" and stored.next_retry_at is None
    assert [(s.failed, s.parked) for s in stats] == [(1, 0)] * 9 + [(0, 1), (0, 0)]
    assert await store.count_unresolved_by_group([GROUP]) == {GROUP: 1}  # stays alertable
    assert [e["log_level"] for e in logs if e["event"] == "dlq_row_parked"] == ["error"]


async def test_mvp_137_backoff_doubles_up_to_its_cap():
    store = DeadLetterStore()
    rec = _dlq(_crisis())
    await store.save(rec)
    reaper, waits = _reaper(store, _always_fail), []
    for _ in range(9):
        before = datetime.now(UTC)
        await reaper.run_once()
        stored = store._records[rec.id]
        waits.append(round((stored.next_retry_at - before).total_seconds()))
        assert await reaper.run_once() == reaper_module.ReaperStats()  # not due yet
        stored.next_retry_at = before
    assert waits == [60, 120, 240, 480, 960, 1920, 3600, 3600, 3600]


async def test_mvp_137_a_hanging_handler_counts_as_a_failure_and_the_next_row_goes_on(monkeypatch):
    monkeypatch.setattr(reaper_module, "HANDLER_TIMEOUT_SECONDS", 0.05)
    store, handled = DeadLetterStore(), []
    hangs, crisis = _dlq(_crisis()), _dlq(_crisis())
    for r in (hangs, crisis):
        await store.save(r)

    async def handler(event):
        if event.metadata.event_id == hangs.event_id:
            await asyncio.Event().wait()
        handled.append(event.metadata.event_id)

    stats = await _reaper(store, handler).run_once()
    assert (stats.failed, stats.redriven, handled) == (1, 1, [crisis.event_id])
    assert store._records[hangs.id].redrive_count == 1


async def test_mvp_137_a_handler_that_raises_cancelled_error_does_not_end_the_reaper():
    async def handler(event):
        raise asyncio.CancelledError

    store = DeadLetterStore()
    await store.save(_dlq(_crisis()))
    assert (await _reaper(store, handler).run_once()).failed == 1


@pytest.mark.parametrize(("event_type", "payload", "notes"), [
    (CRISIS, {"event_type": CRISIS, "user_id": "synthetic-not-a-uuid"}, "event cannot be read"),
    (CRISIS, None, "event cannot be read"),
    ("custom.unknown", {"event_type": "custom.unknown"}, "unknown event type"),
])
async def test_mvp_137_an_event_no_redrive_can_fix_is_parked_at_once(event_type, payload, notes):
    store, handled = DeadLetterStore(), []
    rec = _dlq(_crisis(), event_type=event_type, original_event=payload)
    await store.save(rec)
    reaper = DLQReaper(store, handlers={GROUP: {event_type: lambda e: _append(handled, e)}})
    with structlog.testing.capture_logs() as logs:
        stats = await reaper.run_once()
    stored = store._records[rec.id]
    assert (stats.parked, handled, stored.is_retriable, stored.resolved) == (1, [], False, False)
    assert stored.resolution_notes == notes
    assert "synthetic-not-a-uuid" not in repr((logs, stored.error_message))


async def test_mvp_137_the_redrive_budget_never_parks_an_outbox_row():
    """A crisis event must survive a database or broker outage longer than ten reaper cycles."""
    async def requeue(record):
        raise ConnectionError("synthetic-db-text")

    store = DeadLetterStore()
    rec = _dlq(_crisis(), group="outbox:safety-service")
    await store.save(rec)
    reaper = DLQReaper(store, handlers={}, outbox_requeue=requeue, outbox_group="outbox:safety-service",
                       backoff_base_seconds=0.0)
    for _ in range(15):
        assert (await reaper.run_once()).failed == 1
    stored = store._records[rec.id]
    assert (stored.is_retriable, stored.resolved, stored.redrive_count) == (True, False, 15)
    assert stored.error_message == "ConnectionError"


async def test_mvp_137_rows_are_claimed_never_tried_first_then_by_due_time():
    store, now = DeadLetterStore(), datetime.now(UTC)
    newer, older = (_dlq(_crisis(), dlq_entry_at=now - timedelta(minutes=m)) for m in (1, 2))
    due_late, due_early = (_dlq(_crisis(), next_retry_at=now - timedelta(minutes=m)) for m in (3, 4))
    not_due = _dlq(_crisis(), next_retry_at=now + timedelta(minutes=1))
    resolved, parked = _dlq(_crisis(), resolved=True), _dlq(_crisis(), is_retriable=False)
    for r in (due_late, newer, not_due, resolved, parked, due_early, older):
        await store.save(r)
    assert await store.claim_redrivable([], 10, 60.0) == []
    first = await store.claim_redrivable([GROUP], 3, 60.0)
    assert [r.id for r in first] == [older.id, newer.id, due_early.id]
    assert [r.id for r in await store.claim_redrivable([GROUP], 3, 60.0)] == [due_late.id]  # the others are leased
    await store.release_redrivable(first[:1])
    assert [r.id for r in await store.claim_redrivable([GROUP], 3, 60.0)] == [older.id]
    assert await store.count_unresolved_by_group([GROUP, "other"]) == {GROUP: 6, "other": 0}


async def test_mvp_137_a_released_row_keeps_its_place():
    """It was among the oldest when it was claimed, so it must not go behind the backlog it was ahead of."""
    store, now = DeadLetterStore(), datetime.now(UTC)
    never_tried = _dlq(_crisis(), dlq_entry_at=now - timedelta(minutes=9))
    retried = _dlq(_crisis(), next_retry_at=now - timedelta(minutes=8), redrive_count=1)
    for r in (never_tried, retried):
        await store.save(r)
    claimed = await store.claim_redrivable([GROUP], 2, 60.0)
    newer, due_later = _dlq(_crisis()), _dlq(_crisis(), next_retry_at=now - timedelta(minutes=1), redrive_count=1)
    for r in (newer, due_later):
        await store.save(r)
    await store.release_redrivable(claimed)
    assert [r.id for r in await store.claim_redrivable([GROUP], 10, 60.0)] == [
        never_tried.id, newer.id, retried.id, due_later.id]


async def test_mvp_137_a_lost_lease_leaves_the_lease_of_the_new_owner():
    """Ending it would let a third reaper start the row while the new owner is still handling it."""
    store, now = DeadLetterStore(), datetime.now(UTC)
    never_tried, retried = _dlq(_crisis()), _dlq(_crisis(), next_retry_at=now - timedelta(minutes=8))
    for r in (never_tried, retried):
        await store.save(r)
    lost = await store.claim_redrivable([GROUP], 2, 0.02)
    await asyncio.sleep(0.05)
    assert len(await store.claim_redrivable([GROUP], 2, 60.0)) == 2
    await store.release_redrivable(lost)
    assert await store.claim_redrivable([GROUP], 2, 60.0) == []
    await store.record_redrive_failure(retried.id, "late", datetime.now(UTC), False, lease_ends_at=lost[1].lease_ends_at)
    assert await store.claim_redrivable([GROUP], 2, 60.0) == []
    assert (await store.get(retried.id)).redrive_count == 1  # the attempt still counts against the budget


async def test_mvp_137_a_lapsed_lease_nobody_took_can_still_be_released():
    store, rec = DeadLetterStore(), _dlq(_crisis())
    await store.save(rec)
    claimed = await store.claim_redrivable([GROUP], 1, 0.0)
    await store.release_redrivable(claimed)
    assert store._records[rec.id].next_retry_at is None


async def test_mvp_137_a_late_failure_does_not_reopen_a_settled_row():
    """A reaper that lost its lease must not undo what the new owner did."""
    store = DeadLetterStore()
    done, parked = _dlq(_crisis()), _dlq(_crisis())
    for r in (done, parked):
        await store.save(r)
    late = await store.claim_redrivable([GROUP], 2, 60.0)
    await store.mark_resolved(done.id, "redriven")
    await store.record_redrive_failure(parked.id, "x", None, True, resolution_notes="redrive budget spent")
    for r in late:
        await store.record_redrive_failure(r.id, "late", datetime.now(UTC), False)
        await store.release_redrivable([r])
    assert store._records[done.id].redrive_count == 0 and store._records[done.id].resolved
    assert store._records[parked.id].is_retriable is False
    assert await store.claim_redrivable([GROUP], 10, 60.0) == []
