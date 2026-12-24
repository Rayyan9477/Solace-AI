"""How long event rows are kept (MVP-054, D-24), and the task that purges the old ones.

Rows that still have work to do are never purged: unsent outbox rows and unresolved dead letters stay, however old.
"""
from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from datetime import timedelta
from typing import TYPE_CHECKING, TypeVar

import structlog

from .consumer import _cancel_requested

if TYPE_CHECKING:
    from .service_plane import ServiceEventPlane

logger = structlog.get_logger(__name__)

T = TypeVar("T")

OUTBOX_PUBLISHED_RETENTION = timedelta(days=7)
DLQ_RESOLVED_RETENTION = timedelta(days=30)
# The topics of safety and user events keep a message for 7 days, so no crisis event can come back after its ledger row.
PROCESSED_EVENTS_RETENTION = timedelta(days=30)

# The erasure of a user keeps these: they are what tells the other services to erase, and that they did.
PROTOCOL_EVENT_TYPES = frozenset({"user.deleted", "user.erasure.completed"})
# The erasure of a user keeps these until they are sent, or their dead letter is resolved: a clinician must still be paged.
CRISIS_PAGE_EVENT_TYPES = frozenset({"safety.crisis.detected", "safety.escalation.triggered"})

# The first purge comes this long after the start, up to twice as long: all services boot together.
FIRST_PURGE_SECONDS = 60.0


class RetentionPurger:
    """Purges the old event rows of one plane: its service's outbox, and the dead letters and ledger of its groups."""

    def __init__(self, plane: ServiceEventPlane, *, interval_seconds: float = 3600.0) -> None:
        self._plane = plane
        self._interval_seconds = interval_seconds
        self._task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        """Start the loop: a first run after about a minute, then one every ``interval_seconds``."""
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        """Stop at once: each batch is one statement, and the next run goes on where this one ended."""
        if self._task is not None:
            self._task.cancel()
            await asyncio.wait({self._task})

    async def run_once(self) -> dict[str, int]:
        """Purge every table once; returns the deleted rows per table.

        A table that could not be purged is logged and left out, and the others are still purged.
        """
        plane = self._plane
        outbox, dlq = plane._outbox_store, plane._dlq_store

        async def purge_outbox() -> int:
            published = await outbox.purge_published(OUTBOX_PUBLISHED_RETENTION)
            # Before the dead letters: those are what tells that a FAILED row is finished.
            return published + await outbox.purge_failed(DLQ_RESOLVED_RETENTION)

        purged: dict[str, int] = {}
        purges: tuple[tuple[str, Callable[[], Awaitable[int]]], ...] = (
            ("outbox", purge_outbox),
            ("dlq", lambda: dlq.purge_resolved(plane._dead_letter_groups(), DLQ_RESOLVED_RETENTION)),
            ("processed_events",
             lambda: plane._idempotency_store.purge(list(plane._groups), PROCESSED_EVENTS_RETENTION)),
        )
        for table, purge in purges:
            deleted = await self._attempt(table, purge)
            if deleted is not None:
                purged[table] = deleted
        if any(purged.values()):
            logger.info("event_retention_purged", service=plane.service_name, **purged)
        lost = await self._attempt("outbox", outbox.count_failed_without_dead_letter)
        if lost:  # nobody sends these again, and nothing says that they may go
            logger.warning("outbox_failed_rows_without_dead_letter", service=plane.service_name, rows=lost)
        return purged

    async def _attempt(self, table: str, call: Callable[[], Awaitable[T]]) -> T | None:
        """The result of ``call``, or None after an error, which is logged. Raises only when the purge is stopped."""
        try:
            return await call()
        except (Exception, asyncio.CancelledError) as e:
            if _cancel_requested():  # stop(), and not a client that raised it by itself
                raise asyncio.CancelledError from e
            # Type only: a driver message can quote an event payload (PHI).
            logger.error("event_retention_purge_failed", service=self._plane.service_name, table=table,
                         error_type=type(e).__name__)
            return None

    async def _loop(self) -> None:
        await asyncio.sleep(min(FIRST_PURGE_SECONDS * random.uniform(1, 2), self._interval_seconds))
        while True:
            await self._attempt("all", self.run_once)
            await asyncio.sleep(self._interval_seconds)
