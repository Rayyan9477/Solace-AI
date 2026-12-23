"""Solace-AI DLQ reaper: re-drives dead-lettered events (MVP-051, MVP-137).

A service runs one reaper per process. It selects only the consumer groups it has handlers for, plus its own
``outbox:<service>`` group, so rows that nobody here can handle never stand in the way of a crisis event. Its
redrive budget is ``redrive_count``; the attempts made before dead-lettering (``retry_count``) do not count.

Delivery stays at-least-once: a crash, or a failed write after a success, repeats an event and never loses one.
"""
from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, TypeVar

import structlog

from .consumer import EventHandler, _cancel_requested
from .dead_letter import DeadLetterRecord, DLQStore
from .errors import NonRetryableEventError, safe_error_message
from .publisher import IdempotencyStore, OutboxRecord, OutboxStore, compute_backoff_seconds
from .schemas import BaseEvent, deserialize_event

logger = structlog.get_logger(__name__)

T = TypeVar("T")

OUTBOX_GROUP_PREFIX = "outbox:"

# Bound on one handler call or requeue, and on each store or ledger call around it.
HANDLER_TIMEOUT_SECONDS = 30.0
STORE_CALL_TIMEOUT_SECONDS = 5.0
# stop() gives the running row this long, then cancels it; handing the leases back has its own bound. Together
# they stay under the 5 s the runtime allows a shutdown step.
STOP_TIMEOUT_SECONDS = 2.0
RELEASE_TIMEOUT_SECONDS = 1.0
# Pause before the next batch while more rows are due: a backlog is drained without waiting out the interval.
FULL_BATCH_PAUSE_SECONDS = 0.1


@dataclass
class ReaperStats:
    """What one ``run_once`` did. ``resolved + failed + parked`` is the number of rows it went through.

    ``redriven``: a handler took the event. ``requeued``: the event is back in the outbox. ``resolved``: rows
    closed (redriven, requeued or already processed). ``failed``: rows still open that are tried again later.
    ``parked``: rows that are not tried again and stay unresolved.
    """

    redriven: int = 0
    resolved: int = 0
    failed: int = 0
    parked: int = 0
    requeued: int = 0


def outbox_requeuer(outbox_store: OutboxStore) -> Callable[[DeadLetterRecord], Awaitable[None]]:
    """The ``outbox_requeue`` of a ``DLQReaper``: writes a dead-lettered event back into ``outbox_store``.

    The new row has its own id, because the FAILED one still holds the old id and the insert ignores a known id.
    It starts at ``retry_count=1``: it has failed before, so it must not go ahead of the new events of a topic
    that is still failing (``OutboxStore.get_pending(never_sent=...)``).
    """

    async def requeue(record: DeadLetterRecord) -> None:
        if (record.original_event is None or record.event_type is None or record.event_id is None
                or record.user_id is None):
            raise NonRetryableEventError("the dead letter does not hold a complete event")
        await outbox_store.save(OutboxRecord(
            event_id=record.event_id,
            event_type=record.event_type,
            event_payload=record.original_event,
            aggregate_id=record.user_id,
            topic=record.original_topic,
            partition_key=str(record.user_id),
            retry_count=1,
        ))

    return requeue


class DLQReaper:
    """Re-drives dead letters through their group's handlers and requeues the outbox's own.

    ``handlers`` maps a consumer group to its event-type handlers. It is read on every run, so groups can be added
    later; a group without any handler is not selected. Add a group with all of its handlers at once, because a row
    whose type has no handler in its group is parked.

    ``outbox_requeue`` and ``outbox_group`` (``outbox:<this service>``) go together: another service's outbox rows
    are never selected, because requeued here they would be sent as this service's events. Outbox rows are never
    parked: a crisis event must survive an outage of any length.

    ``run_once`` leases up to ``batch_size`` rows for ``lease_seconds`` and goes through them one by one. It starts
    no row that could outlive the lease, and hands back the rows it did not finish, which keep their place.
    """

    def __init__(
        self,
        store: DLQStore,
        *,
        handlers: Mapping[str, Mapping[str, EventHandler]],
        outbox_requeue: Callable[[DeadLetterRecord], Awaitable[None]] | None = None,
        outbox_group: str | None = None,
        idempotency_store: IdempotencyStore | None = None,
        interval_seconds: float = 60.0,
        max_redrives: int = 10,
        batch_size: int = 10,
        lease_seconds: float = 300.0,
        backoff_base_seconds: float = 60.0,
        backoff_max_seconds: float = 3600.0,
    ) -> None:
        if (outbox_requeue is None) != (outbox_group is None):
            raise ValueError("outbox_requeue and outbox_group must be given together")
        if outbox_group is not None and not outbox_group.removeprefix(OUTBOX_GROUP_PREFIX).strip():
            raise ValueError("outbox_group names no service")
        if outbox_group is not None and not outbox_group.startswith(OUTBOX_GROUP_PREFIX):
            raise ValueError(f"outbox_group must be '{OUTBOX_GROUP_PREFIX}<service>'")
        if batch_size < 1 or max_redrives < 1:
            raise ValueError("batch_size and max_redrives must be at least 1")
        if lease_seconds <= self._row_seconds():
            raise ValueError(f"lease_seconds must be over {self._row_seconds()}, the longest one row can take")
        self._store = store
        self._handlers = handlers
        self._outbox_requeue = outbox_requeue
        self._outbox_group = outbox_group
        self._idempotency_store = idempotency_store
        self._interval_seconds = interval_seconds
        self._max_redrives = max_redrives
        self._batch_size = batch_size
        self._lease_seconds = lease_seconds
        self._backoff_base_seconds = backoff_base_seconds
        self._backoff_max_seconds = backoff_max_seconds
        # Whether the last run left rows that are probably due: its claim was full, or it handed rows back.
        self._more_due = False
        self._stopping = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        # The release in progress: the event loop itself keeps only weak references.
        self._release_task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        """Start the loop: a run now, then one every ``interval_seconds`` (sooner while a backlog drains)."""
        if self._task is not None and not self._task.done():
            return
        self._stopping.clear()
        self._task = asyncio.create_task(self._loop())
        logger.info("dlq_reaper_started", interval_seconds=self._interval_seconds)

    async def stop(self) -> None:
        """Stop after the row in progress, or cancel it after ``STOP_TIMEOUT_SECONDS``."""
        self._stopping.set()
        if self._task is None:
            return
        try:
            await asyncio.wait({self._task}, timeout=STOP_TIMEOUT_SECONDS)
        finally:
            if not self._task.done():
                logger.warning("dlq_reaper_cancelled_on_stop")
                self._task.cancel()
                await asyncio.wait({self._task}, timeout=RELEASE_TIMEOUT_SECONDS + 0.5)
        logger.info("dlq_reaper_stopped")

    async def _loop(self) -> None:
        while not self._stopping.is_set():
            delay = self._interval_seconds
            try:
                await self.run_once()
                if self._more_due:
                    delay = min(delay, FULL_BATCH_PAUSE_SECONDS)
            except Exception as e:
                # Type only, here and below: a driver or handler message can quote the event (PHI).
                logger.error("dlq_reaper_run_failed", error_type=type(e).__name__)
            try:
                await asyncio.wait_for(self._stopping.wait(), timeout=delay)
            except TimeoutError:
                pass

    async def run_once(self) -> ReaperStats:
        """Claim one batch and go through it. Raises only when the claim itself fails."""
        stats = ReaperStats()
        self._more_due = False
        groups = [group for group, by_type in self._handlers.items()
                  if by_type and not group.startswith(OUTBOX_GROUP_PREFIX)]
        if self._outbox_group is not None:
            groups.append(self._outbox_group)
        if not groups:
            return stats
        lease_ends = time.monotonic() + self._lease_seconds
        # Only the store's own limit: a claim that is given up on can still lease its rows until the lease ends.
        waiting = await self._call(
            None, self._store.claim_redrivable, groups, self._batch_size, self._lease_seconds)
        claimed = len(waiting)
        try:
            while (waiting and not self._stopping.is_set()
                   and time.monotonic() + self._row_seconds() < lease_ends):
                await self._redrive(waiting[0], stats)
                waiting.pop(0)
        finally:
            # A run that settled nothing waits for the interval, so that it cannot spin.
            self._more_due = len(waiting) < claimed and (claimed >= self._batch_size or bool(waiting))
            if waiting:
                self._release_task = asyncio.create_task(self._release(waiting))
                await asyncio.shield(self._release_task)
        return stats

    @staticmethod
    def _row_seconds() -> float:
        """The longest one row can take: the handler, the ledger check before it, and two writes after it."""
        return HANDLER_TIMEOUT_SECONDS + 3 * STORE_CALL_TIMEOUT_SECONDS

    async def _release(self, records: list[DeadLetterRecord]) -> None:
        """Hand back unfinished rows still leased to this reaper; never raises.

        Rows it cannot release are due when their lease ends.
        """
        try:
            await self._call(RELEASE_TIMEOUT_SECONDS, self._store.release_redrivable, records)
        except Exception as e:
            logger.warning("dlq_lease_release_failed", rows=len(records), error_type=type(e).__name__)

    async def _redrive(self, record: DeadLetterRecord, stats: ReaperStats) -> None:
        """Settle one row. A bookkeeping error leaves it leased, to be tried again, and never stops the batch."""
        try:
            if record.consumer_group == self._outbox_group:
                await self._requeue(record, stats)
            else:
                await self._handle(record, stats)
        except Exception as e:
            stats.failed += 1
            logger.error("dlq_redrive_bookkeeping_failed", error_type=type(e).__name__, **_log_fields(record))

    async def _requeue(self, record: DeadLetterRecord, stats: ReaperStats) -> None:
        assert self._outbox_requeue is not None  # __init__: given together with the group
        try:
            # Enqueue first, resolve second: a crash in between repeats the event instead of losing it.
            await self._call(HANDLER_TIMEOUT_SECONDS, self._outbox_requeue, record)
        except Exception as e:
            await self._failed(record, e, type(e).__name__, stats)
            return
        stats.requeued += 1
        logger.error("dlq_outbox_event_requeued", **_log_fields(record))  # its outbox gave up on it: alert
        await self._resolve(record, "requeued", stats)

    async def _handle(self, record: DeadLetterRecord, stats: ReaperStats) -> None:
        group = record.consumer_group
        handler = self._handlers.get(group, {}).get(record.event_type or "")
        if handler is None:
            await self._park(record, "no handler for event type", stats)
            return
        if record.redrive_count >= self._max_redrives:
            await self._park(record, "redrive budget spent", stats)
            return
        try:
            event = _event_of(record)
        except Exception as e:
            await self._park(record, "event cannot be read", stats, error=e)
            return
        if event is None:
            await self._park(record, "unknown event type", stats)
            return
        if await self._was_processed(event, record):
            await self._resolve(record, "already processed", stats)
            return
        try:
            await self._call(HANDLER_TIMEOUT_SECONDS, handler, event)
        except NonRetryableEventError as e:
            await self._park(record, "rejected by the handler", stats, error=e)
            return
        except Exception as e:
            await self._failed(record, e, safe_error_message(e), stats)
            return
        stats.redriven += 1
        logger.info("dlq_event_redriven", **_log_fields(record))
        await self._mark_processed(event, record)
        await self._resolve(record, "redriven", stats)

    @staticmethod
    async def _call(
        seconds: float | None, function: Callable[..., Awaitable[T]], *args: Any, **kwargs: Any
    ) -> T:
        """Every call of a store, the ledger or a handler goes through here, bounded by ``seconds``.

        A ``CancelledError`` one of them raises by itself (an inner future cancelled on a reconnect) becomes an
        ordinary error: it would pass every ``except Exception`` and end the loop without a log line.
        """
        async with asyncio.timeout(seconds):
            try:
                return await function(*args, **kwargs)
            except asyncio.CancelledError:
                if _cancel_requested():  # the call timed out or the reaper is stopping
                    raise
                raise RuntimeError("the call raised CancelledError without being cancelled") from None

    async def _resolve(self, record: DeadLetterRecord, notes: str, stats: ReaperStats) -> None:
        await self._call(STORE_CALL_TIMEOUT_SECONDS, self._store.mark_resolved, record.id, notes)
        stats.resolved += 1

    async def _failed(
        self, record: DeadLetterRecord, error: Exception, message: str, stats: ReaperStats
    ) -> None:
        """Schedule the next redrive, or park the row once its budget is spent (never an outbox row)."""
        redrives = record.redrive_count + 1
        if redrives >= self._max_redrives and record.consumer_group != self._outbox_group:
            await self._park(record, "redrive budget spent", stats, error=error)
            return
        delay = compute_backoff_seconds(redrives, self._backoff_base_seconds, self._backoff_max_seconds)
        await self._call(STORE_CALL_TIMEOUT_SECONDS, self._store.record_redrive_failure,
                         record.id, message, datetime.now(UTC) + timedelta(seconds=delay), False,
                         lease_ends_at=record.lease_ends_at)
        stats.failed += 1
        logger.error("dlq_redrive_failed", redrives=redrives, retry_in_seconds=delay,
                     error_type=type(error).__name__, **_log_fields(record))

    async def _park(
        self, record: DeadLetterRecord, reason: str, stats: ReaperStats, error: Exception | None = None
    ) -> None:
        """End the redrives of a row. It stays unresolved, so it is still counted and alerted on."""
        message = record.error_message if error is None else safe_error_message(error)
        await self._call(STORE_CALL_TIMEOUT_SECONDS, self._store.record_redrive_failure,
                         record.id, message, None, True, resolution_notes=reason)
        stats.parked += 1
        logger.error("dlq_row_parked", reason=reason,
                     error_type=None if error is None else type(error).__name__, **_log_fields(record))

    async def _was_processed(self, event: BaseEvent, record: DeadLetterRecord) -> bool:
        """Whether the consumer handled a redelivery meanwhile. A ledger outage counts as no (IF-05)."""
        if self._idempotency_store is None:
            return False
        try:
            return await self._call(STORE_CALL_TIMEOUT_SECONDS, self._idempotency_store.was_processed,
                                    event.metadata.event_id, record.consumer_group)
        except Exception as e:
            logger.warning("dlq_idempotency_check_unavailable_redriving_anyway",
                           error_type=type(e).__name__, **_log_fields(record))
            return False

    async def _mark_processed(self, event: BaseEvent, record: DeadLetterRecord) -> None:
        """The ledger write after a success. A failure is only logged: the handler did its work."""
        if self._idempotency_store is None:
            return
        try:
            await self._call(STORE_CALL_TIMEOUT_SECONDS, self._idempotency_store.mark_processed,
                             event.metadata.event_id, record.consumer_group)
        except Exception as e:
            logger.error("dlq_idempotency_mark_failed_event_may_be_repeated",
                         error_type=type(e).__name__, **_log_fields(record))


def _event_of(record: DeadLetterRecord) -> BaseEvent | None:
    """The event of a row, from its JSON or, where JSONB could not hold it, its raw bytes. None: unknown type."""
    data = record.original_event
    if data is None:
        data = json.loads((record.raw_payload or b"").decode("utf-8"))
    return deserialize_event(data)


def _log_fields(record: DeadLetterRecord) -> dict[str, Any]:
    return {
        "record_id": str(record.id),
        "event_id": str(record.event_id),
        "event_type": record.event_type,
        "consumer_group": record.consumer_group,
    }
