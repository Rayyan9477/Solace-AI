"""Solace-AI Publish Retry: tries the crisis events that the outbox did not take again, until it does.

Every service that pages with ``ServiceEventPlane.publish`` uses this (crisis-review F2, WS-06.F3): it bounds its first
try with ``publish_within``, or by a limit of its own, and gives the event of a failed one to its ``EventPublishRetrier``.
"""
from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from time import monotonic
from typing import Any
from uuid import UUID

import structlog

from solace_clinical import level_rank
from solace_common.enums import CrisisLevel

from .schemas import BaseEvent
from .service_plane import record_publish_failure

logger = structlog.get_logger(__name__)

Publish = Callable[[Any], Awaitable[Any]]


def event_ids(event: BaseEvent) -> dict[str, str]:
    """The log fields with which an operator finds the turn and the user."""
    return {
        "event_id": str(event.metadata.event_id),
        "correlation_id": str(event.metadata.correlation_id),
        "user_id": str(event.user_id),
        "session_id": str(event.session_id),
    }


# The running publishes, also those that were given up and still clean up: a task needs a strong reference.
_publishes: set[asyncio.Task[Any]] = set()


def _publish_ended(task: asyncio.Task[Any]) -> None:
    _publishes.discard(task)
    if not task.cancelled():
        task.exception()  # retrieved, so that asyncio does not log the error of a given-up publish with its text


async def publish_within(
    publish: Publish, event: BaseEvent, timeout_seconds: float, *, service_name: str
) -> str | None:
    """Publish ``event``; return None, or the type name of the error.

    At the timeout, or when the caller is cancelled, the publish is cancelled, counted as a failure of ``service_name``
    and left behind. Its clean-up is not awaited: on a silent database connection that takes seconds.
    """
    async def attempt() -> Any:
        return await publish(event)

    task = asyncio.create_task(attempt())
    _publishes.add(task)
    task.add_done_callback(_publish_ended)
    try:
        await asyncio.wait({task}, timeout=timeout_seconds)
    finally:
        if task.cancelled() or not task.done():
            task.cancel()
            record_publish_failure(service_name)  # the plane counts only the errors that it raises
    if not task.done():
        return TimeoutError.__name__
    if task.cancelled():
        return asyncio.CancelledError.__name__
    error = task.exception()
    return None if error is None else type(error).__name__


_Key = tuple[str, UUID, UUID]


def _key(event: BaseEvent) -> _Key:
    """The type, user and turn of ``event``. The turn alone is not enough: the caller of a service can name it."""
    return event.event_type, event.user_id, event.metadata.correlation_id


_PAGE_RANK = level_rank(CrisisLevel.HIGH)


def _rank(event: BaseEvent) -> float:
    """The rank of the level. One that is missing or not known ranks as a page, just below a real HIGH (WS-13.F8)."""
    try:
        return level_rank(event.crisis_level)  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        return _PAGE_RANK - 0.5


def _is_page(event: BaseEvent) -> bool:
    """Whether a clinician is paged for ``event``. Anything else is a notice for a summary, which can wait."""
    return _rank(event) >= _PAGE_RANK - 0.5


class _Slots:
    """Limits the running attempts. A free slot goes to the page that waits longest; no notice takes the last one."""

    def __init__(self, count: int) -> None:
        self._free = count
        self._pages: deque[asyncio.Future[None]] = deque()
        self._notices: deque[asyncio.Future[None]] = deque()

    @asynccontextmanager
    async def hold(self, *, page: bool) -> AsyncIterator[None]:
        turn: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        (self._pages if page else self._notices).append(turn)
        self._hand_out()
        try:
            await turn
        except asyncio.CancelledError:
            if not turn.cancelled():  # it had got the slot in the same moment
                self._release()
            raise
        try:
            yield
        finally:
            self._release()

    def _release(self) -> None:
        self._free += 1
        self._hand_out()

    def _hand_out(self) -> None:
        for waiting, kept_free in ((self._pages, 0), (self._notices, 1)):
            while waiting and self._free > kept_free:
                turn = waiting.popleft()
                if not turn.done():  # else its attempt was cancelled while it waited
                    self._free -= 1
                    turn.set_result(None)


@dataclass
class _PendingPublish:
    """An event that waits for its next attempt, on the monotonic clock."""

    event: BaseEvent
    next_attempt_at: float
    backoff: float
    attempt: asyncio.Task[bool] | None = None  # the last one of run_once
    is_erased: bool = False  # by drop_notices: an attempt that still runs writes no line about the user any more


def _pages_first(entries: Iterable[_PendingPublish]) -> list[_PendingPublish]:
    return sorted(entries, key=lambda entry: not _is_page(entry.event))


class EventPublishRetrier:
    """Publishes the events whose first publish failed again, until the outbox takes them (crisis-review F2).

    One entry per type, user and turn, in memory only: call ``flush`` before the event plane stops. Every attempt sends
    the same event object, so a late duplicate has the ``event_id`` that the consumer already knows.
    ``record_publish_failure`` counts an attempt that is given up; the plane counts one that fails.

    ``log_prefix`` begins the names of its log events: ``<prefix>_event_emitted`` and ``<prefix>_publish_retry_failed``,
    ``_full``, ``_abandoned`` and ``_error``.

    A page, an event of HIGH or CRITICAL or without a known level, never waits for a notice, one of a lower level: it is
    tried first, a slot stays free for it, and a full queue drops its oldest notice for it (``_notice_dropped``).

    An erasure does not take a waiting page with it: it must reach a clinician. A notice goes with ``drop_notices``.
    """

    # Limits the running attempts, not the connections: an attempt that is given up leaves its slot at once, but its
    # clean-up can keep the connection for the seconds that the store gives a release.
    _MAX_CONCURRENT_ATTEMPTS = 4

    def __init__(
        self,
        publish: Publish,
        *,
        service_name: str,
        log_prefix: str,
        max_pending: int = 10_000,
        base_backoff_seconds: float = 1.0,
        max_backoff_seconds: float = 60.0,
        attempt_timeout_seconds: float = 10.0,
    ) -> None:
        self._publish = publish
        self._service_name = service_name
        self._log_prefix = log_prefix
        self._max_pending = max_pending
        self._base_backoff = base_backoff_seconds
        self._max_backoff = max_backoff_seconds
        self._attempt_timeout = attempt_timeout_seconds
        self._pending: dict[_Key, _PendingPublish] = {}
        self._slots = _Slots(self._MAX_CONCURRENT_ATTEMPTS)

    def submit(self, event: BaseEvent) -> bool:
        """Queue ``event``, due at once. False when the queue is full and the event was not taken.

        A turn has one entry, which keeps the higher level: a raise replaces it, anything else adds nothing.
        """
        key = _key(event)
        known = self._pending.get(key)
        if known is not None and _rank(event) <= _rank(known.event):
            return True
        if known is None and len(self._pending) >= self._max_pending and not (_is_page(event) and self._drop_notice()):
            logger.critical(f"{self._log_prefix}_publish_retry_full", pending=len(self._pending), **event_ids(event))
            return False
        self._pending[key] = _PendingPublish(event, monotonic(), min(self._base_backoff, self._max_backoff))
        return True

    def _drop_notice(self) -> bool:
        """Make room for a page: drop the oldest notice, if there is one."""
        key = next((key for key, entry in self._pending.items() if not _is_page(entry.event)), None)
        if key is None:
            return False
        dropped = self._pending.pop(key).event
        record_publish_failure(self._service_name)
        logger.error(f"{self._log_prefix}_publish_retry_notice_dropped", pending=len(self._pending), **event_ids(dropped))
        return True

    def drop_notices(self, user_id: UUID) -> int:
        """Forget the waiting notices about ``user_id``, who is being erased; return how many. A page stays.

        An attempt that runs goes on, unless the caller ends it, but its end is not logged: nothing was lost.
        """
        keys = [key for key, entry in self._pending.items() if entry.event.user_id == user_id and not _is_page(entry.event)]
        for key in keys:
            self._pending.pop(key).is_erased = True
        return len(keys)

    def pending(self) -> int:
        """How many events still wait to be captured."""
        return len(self._pending)

    async def run_once(self) -> int:
        """Attempt every due entry once, the pages first; return how many were published.

        An entry that is being attempted already is left out.
        """
        now = monotonic()
        due = [entry for entry in self._pending.values()
               if entry.next_attempt_at <= now and (entry.attempt is None or entry.attempt.done())]
        attempts = []
        for entry in _pages_first(due):
            entry.attempt = asyncio.create_task(self._attempt_in_slot(entry))
            attempts.append(entry.attempt)
        return sum(await asyncio.gather(*attempts))

    async def run(self, *, interval_seconds: float = 1.0) -> None:
        """Start a ``run_once`` at every interval until cancelled. None waits for the slow attempts of another."""
        passes: set[asyncio.Task[None]] = set()
        try:
            while True:
                started = asyncio.create_task(self._run_pass())
                passes.add(started)
                started.add_done_callback(passes.discard)
                await asyncio.sleep(interval_seconds)
        finally:
            unfinished = list(passes)
            for task in unfinished:
                task.cancel()
            await asyncio.gather(*unfinished, return_exceptions=True)

    async def _run_pass(self) -> None:
        try:
            await self.run_once()
        except Exception as e:
            logger.critical(f"{self._log_prefix}_publish_retry_error", error_type=type(e).__name__)

    async def flush(self, *, timeout_seconds: float = 4.0) -> int:
        """A last attempt at every entry, due or not, for shutdown; return how many are still pending.

        The attempts run all at once, the pages begin, and none takes longer than ``timeout_seconds``. What is pending
        after that is lost with the process, so each entry is logged with its turn and user, also when this call is
        cancelled. The default timeout is within the 5 seconds that the runtime gives a shutdown closer.
        """
        limit = min(timeout_seconds, self._attempt_timeout)
        try:
            await asyncio.gather(*(self._attempt(entry, limit) for entry in _pages_first(self._pending.values())))
        finally:
            for entry in self._pending.values():
                logger.critical(f"{self._log_prefix}_publish_retry_abandoned", **event_ids(entry.event))
        return self.pending()

    async def _attempt_in_slot(self, entry: _PendingPublish) -> bool:
        async with self._slots.hold(page=_is_page(entry.event)):
            if self._pending.get(_key(entry.event)) is not entry:
                return False  # replaced by a higher level, or published by flush, while it waited
            return await self._attempt(entry, self._attempt_timeout)

    async def _attempt(self, entry: _PendingPublish, timeout_seconds: float) -> bool:
        ids = event_ids(entry.event)
        error_type = await publish_within(
            self._publish, entry.event, timeout_seconds, service_name=self._service_name)
        if entry.is_erased:
            return error_type is None
        if error_type is not None:
            entry.next_attempt_at = monotonic() + entry.backoff
            entry.backoff = min(entry.backoff * 2, self._max_backoff)
            logger.error(f"{self._log_prefix}_publish_retry_failed", error_type=error_type, **ids)
            return False
        key = _key(entry.event)
        if self._pending.get(key) is entry:  # a higher level may have replaced it during the attempt
            del self._pending[key]
        logger.info(f"{self._log_prefix}_event_emitted", retried=True, **ids)
        return True
