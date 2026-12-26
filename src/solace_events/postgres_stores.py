"""
Solace-AI Persistent Event Stores - PostgreSQL-backed outbox, idempotency and DLQ stores.

Replaces in-memory stores with durable PostgreSQL persistence for production use.
Events survive service restarts, enabling reliable transactional outbox and DLQ patterns.

The tables come only from Alembic slot ``010_event_plane`` (D-01, MVP-266). Services connect
as ``solace_app``, which holds DML and no DDL (D-02), so no store creates or alters a table at
runtime: ``ensure_table()`` verifies the slot's columns with :func:`verify_event_tables` and
raises :class:`~solace_events.errors.EventStoreSchemaError` when they are absent.

JSONB parameters are bound as Python objects (MVP-267): the pools of
:mod:`solace_infrastructure` install a JSON/JSONB codec on every connection (IF-03), so a store
never calls ``json.dumps`` itself, which would store a JSONB string instead of an object. A pool,
or a ``conn`` given to :meth:`PostgresOutboxStore.save`, without that codec fails the write.

Every call ends in a bounded time, also when its connection went silent (WS-06.F1): see ``_connection``.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator, Collection, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

import structlog

from .consumer import _cancel_requested
from .dead_letter import DeadLetterGoneError, DeadLetterRecord
from .errors import EventPublishError, EventStoreSchemaError, OutboxOwnershipError
from .publisher import DEFAULT_CLAIM_STALE_SECONDS, OutboxRecord, OutboxStatus, claim_order

if TYPE_CHECKING:
    import asyncpg

logger = structlog.get_logger(__name__)

EVENT_TABLES: tuple[str, ...] = ("event_outbox", "processed_events", "event_dead_letter")

# The columns slot 010_event_plane creates, per table. A store refuses to start without them.
REQUIRED_COLUMNS: dict[str, frozenset[str]] = {
    "event_outbox": frozenset({
        "id", "source_service", "event_id", "event_type", "event_payload", "aggregate_id", "topic",
        "partition_key", "created_at", "published_at", "status", "retry_count", "last_error",
        "claimed_at", "claim_token", "next_retry_at",
    }),
    # P2-8: consumer-side idempotency ledger keyed on (event_id, consumer_group).
    "processed_events": frozenset({"event_id", "consumer_group", "processed_at"}),
    "event_dead_letter": frozenset({
        "id", "consumer_group", "original_topic", "dlq_topic", "kafka_partition", "kafka_offset",
        "original_event", "raw_payload", "event_type", "event_id", "user_id", "error_message",
        "error_type", "stack_trace", "retry_count", "redrive_count", "first_failure_at",
        "last_failure_at", "dlq_entry_at", "next_retry_at", "is_retriable", "resolved",
        "resolved_at", "resolution_notes",
    }),
}

# One catalog read, no DDL. information_schema.columns lists only the columns the connected
# role holds a privilege on, so a table solace_app cannot use is reported as missing too.
_COLUMNS_SQL = (
    "SELECT table_name, column_name FROM information_schema.columns "
    "WHERE table_schema = current_schema() AND table_name = ANY($1::text[])"
)

# OutboxRecord.source_service is stored in event_outbox.source_service VARCHAR(64) NOT NULL.
_SOURCE_SERVICE_MAX_LENGTH = 64

# WS-06.F1: the limits of one store call. Without them a connection that went silent (a frozen host, a dropped
# route) holds its caller until TCP gives up, about 15 minutes. The statements that move an event touch a few rows by
# an index: milliseconds, or seconds on a badly loaded database. The first one on a connection takes three answers, so
# 12 s allow 4 s for each; a limit that only a warm connection meets would fail every new one. That is still well under
# the 60 s ``command_timeout`` of the pools. 10 s are enough to wait for a busy pool. After a statement that was not
# answered, 3 s for the release tell a slow connection, which stays in the pool, from a silent one, which is closed.
# A call therefore ends within 26 s. That fits into the 30 s the reaper gives a requeue, and into the half of the
# stale window that a flush keeps free for its last row.
STORE_ACQUIRE_TIMEOUT_SECONDS = 10.0
STORE_QUERY_TIMEOUT_SECONDS = 12.0
STORE_RELEASE_TIMEOUT_SECONDS = 3.0
# WS-13.F7: the server ends a transaction that waits this long for its next statement. It learns only after hours that a
# route was dropped, and until then a transaction of ``bounded_transaction`` would keep its locks from the next attempt.
_IDLE_TRANSACTION_TIMEOUT_SECONDS = 3
# asyncpg applies its own limits first; the call goes on without it this long after them.
_ASYNCPG_GRACE_SECONDS = 0.5
# MVP-353: a read for the metrics waits less for a connection: the next sample is due soon.
_METRICS_ACQUIRE_TIMEOUT_SECONDS = 3.0

# The limits of the work that goes on without its caller. A database under load may answer everything late, and these
# keep it from losing the connections it has.
# A connection that answered its statement is not silent. Its reset, one more query at each release, gets this long.
_RESET_TIMEOUT_SECONDS = 10.0
# Opening a connection takes about nine answers, so it can outlast the call that began it.
_OPEN_TIMEOUT_SECONDS = 60.0
# The pool hands out the place released last, also when it is empty and there are open connections below it. A call
# that waits this long for a new connection takes one of those. Not sooner: they may be the silent ones.
_SPARE_AFTER_SECONDS = 3.0
_SPARE_CHECK_SECONDS = 0.05
# An opening that outlasted its call may be hung since an outage, and it cannot be told from a slow one. It is cancelled
# when a call waits for its place, but only after this long. Sooner, calls that wait one after the other would keep a
# slow database from ever opening a connection.
_OPENING_KEPT_SECONDS = 13.0
# A call that waited for such an opening from its start cancels it with this much of its own limit left, although it is
# younger: enough to open a connection to a database that answers again. It is also enough for the next call: if this
# new opening hangs too, it is 13 s old while that call has still 2 s left.
_LAST_OPENING_SECONDS = 5.0
# If the database answers slowly, the new opening goes on without that call, and must not be cancelled young as well.
# So for this long after a young one, the pool cancels an opening only for its age. That covers the 13 s of the new one,
# and it is over before the last chance of the second call after that, which may find a hung young one again.
_YOUNG_ONES_KEPT_SECONDS = 16.0

# MVP-054: a purge or an erasure deletes so many rows per statement, so that a backlog does not run into the limit of one.
PURGE_BATCH_ROWS = 1000

# Acquires and releases that nobody waits for any more: the event loop itself keeps only weak references.
_background: set[asyncio.Future[Any]] = set()


@dataclass
class _Opening:
    """An acquire that goes on without its caller, because it is opening a connection."""

    pool: Any
    began: float
    left: float
    cancelled: bool = False


_openings: dict[asyncio.Future[Any], _Opening] = {}
# The pools where a young opening was cancelled lately, see ``_reclaim_a_place``.
_young_ones_kept: set[Any] = set()


def _in_background(task: asyncio.Future[Any]) -> None:
    _background.add(task)
    task.add_done_callback(_background.discard)


@contextlib.asynccontextmanager
async def _connection(pool: Any, *, acquire_seconds: float | None = None) -> AsyncIterator[Any]:
    """A connection of ``pool`` for one statement, with a limit on each step; raises ``TimeoutError``.

    * A connection that does not answer is closed, so the pool opens another one in its place.
    * Once the statement was answered, trouble with the release is only logged: the work is done, and an error
      would repeat it. A release that is only slow goes on without the caller.
    * A cancelled call ends at once, always as cancelled, and the release goes on without it.

    A statement that timed out may still have been executed: the callers repeat it or wait for its claim to go stale.
    """
    conn = await _acquire(pool, STORE_ACQUIRE_TIMEOUT_SECONDS if acquire_seconds is None else acquire_seconds)
    release_seconds = _RESET_TIMEOUT_SECONDS
    try:
        async with asyncio.timeout(STORE_QUERY_TIMEOUT_SECONDS):
            yield conn
    except (TimeoutError, asyncio.CancelledError):  # not answered
        release_seconds = STORE_RELEASE_TIMEOUT_SECONDS
        raise
    finally:
        release = asyncio.ensure_future(_release(pool, conn, release_seconds))
        _in_background(release)
        if not _cancel_requested():
            # ``wait`` never cancels the release, whatever happens to the caller.
            await asyncio.wait({release}, timeout=STORE_RELEASE_TIMEOUT_SECONDS + _ASYNCPG_GRACE_SECONDS)


# For the repositories of the services, so that no call of theirs hangs on a silent connection either (WS-13.F7).
bounded_connection = _connection


@contextlib.asynccontextmanager
async def bounded_transaction(pool: Any) -> AsyncIterator[Any]:
    """A connection of ``pool`` in a transaction: committed when the block ends, rolled back when it raises.

    The limits are those of ``bounded_connection``. The one for a statement holds for the whole block with its commit,
    so do nothing in it but database work; when it passed during the commit, the transaction may be stored. The rollback
    has a limit of its own. A call that hangs on a silent connection therefore ends within about 19 s.
    """
    async with _connection(pool) as conn:
        transaction = conn.transaction()
        await transaction.start()
        try:
            await conn.execute(
                f"SET LOCAL idle_in_transaction_session_timeout = '{_IDLE_TRANSACTION_TIMEOUT_SECONDS}s'")
            yield conn
        except BaseException:
            with contextlib.suppress(Exception):  # the error of the caller counts, and the release closes a bad one
                async with asyncio.timeout(STORE_RELEASE_TIMEOUT_SECONDS):
                    await transaction.rollback()
            raise
        await transaction.commit()


async def _acquire(pool: Any, seconds: float) -> Any:
    """Acquire within ``seconds``, without giving up a connection that is being opened, see ``_leave``."""
    loop = asyncio.get_running_loop()
    began = loop.time()
    ends = began + seconds
    attempts = {_start_acquire(pool): began}  # with the time since when it may be opening a connection
    pause = _SPARE_AFTER_SECONDS
    try:
        while True:
            done, _ = await asyncio.wait(
                attempts, timeout=min(pause, max(ends - loop.time(), 0)), return_when=asyncio.FIRST_COMPLETED)
            if done:
                first = next((a for a in done if not a.cancelled() and a.exception() is None), None) or done.pop()
                del attempts[first]
                return first.result()
            now = loop.time()
            if now >= ends:
                raise TimeoutError
            pause = _SPARE_CHECK_SECONDS
            queued = [attempt for attempt in attempts if _is_queued(pool, attempt)]
            attempts.update(dict.fromkeys(queued, now))
            if pool.get_idle_size():
                attempts[_start_acquire(pool)] = now
            elif len(queued) == len(attempts):
                _reclaim_a_place(pool, began, now, last_chance=ends - now <= _LAST_OPENING_SECONDS)
    finally:
        for attempt, since in attempts.items():
            _leave(pool, attempt, since)


def _start_acquire(pool: Any) -> asyncio.Future[Any]:
    """Acquire in a task of its own, because the caller can give up before asyncpg does.

    asyncpg closes a new connection that fails while it is set up, and waits for that without a limit. A second
    cancellation ends that wait.
    """

    async def acquire() -> Any:
        return await pool.acquire(timeout=_OPEN_TIMEOUT_SECONDS)

    attempt = asyncio.ensure_future(acquire())
    _in_background(attempt)
    _cancel_after(attempt, _OPEN_TIMEOUT_SECONDS + _ASYNCPG_GRACE_SECONDS)
    return attempt


def _cancel_after(task: asyncio.Future[Any], seconds: float) -> None:
    timer = asyncio.get_running_loop().call_later(seconds, task.cancel)
    task.add_done_callback(lambda _: timer.cancel())


def _give_up(attempt: asyncio.Future[Any]) -> None:
    attempt.cancel()
    _cancel_after(attempt, _ASYNCPG_GRACE_SECONDS)


def _is_queued(pool: Any, attempt: asyncio.Future[Any]) -> bool:
    """Whether ``attempt`` waits for a place in the pool; otherwise it has one, and is opening a connection there.

    asyncpg has no public way to ask, and the numbers it gives do not tell: a place where somebody else is opening a
    connection counts as empty. If its queue is not where it was, every attempt counts as queued: then no opening
    outlasts its call, and none can block another call.
    """
    try:
        return attempt._fut_waiter in pool._queue._getters  # type: ignore[attr-defined]
    except AttributeError:
        return True


def _has_spare_place(pool: Any) -> bool:
    """Whether a new call would find an empty place, counting those that are about to be given back."""
    returning = sum(opening.pool is pool and opening.cancelled for opening in _openings.values())
    empty = pool._queue.qsize() - pool.get_idle_size()
    return bool(empty + returning > len(pool._queue._getters))


def _leave(pool: Any, attempt: asyncio.Future[Any], began: float) -> None:
    """Nobody waits for ``attempt`` any more. A connection it still gets goes to the pool, for the next call.

    It goes on only when it is opening one: cancelled, it would leave its place empty, and the next call would begin
    again and give up at the same point, for as long as the database is slow. Two kinds are cancelled:

    * One that is still queued: it would be served ahead of the calls that somebody waits for.
    * One that holds the last empty place, unless no other opening goes on. The openings may all hang on a host that
      went silent, and other users of the pool do not know how to reclaim a place, see ``_reclaim_a_place``.
    """
    loop = asyncio.get_running_loop()

    def give_back(late: asyncio.Future[Any]) -> None:
        _openings.pop(late, None)
        if not late.cancelled() and late.exception() is None:
            _in_background(asyncio.ensure_future(_release(pool, late.result(), _RESET_TIMEOUT_SECONDS)))

    attempt.add_done_callback(give_back)
    if attempt.done():
        return
    if _is_queued(pool, attempt):
        _give_up(attempt)
        return
    others = any(opening.pool is pool and not opening.cancelled for opening in _openings.values())
    _openings[attempt] = opening = _Opening(pool, began, loop.time())
    if others and not _has_spare_place(pool):
        opening.cancelled = True
        _give_up(attempt)


def _reclaim_a_place(pool: Any, call_began: float, now: float, *, last_chance: bool) -> None:
    """Cancel an opening nobody waits for: a call has no place in the pool, and there is no idle connection.

    The one that was left first goes first, and one at a time: its place can go to somebody who queued earlier, and
    then the call comes back for the next one.

    On its last chance a call also takes the place of a younger opening, but the pool then keeps its young ones until
    the opening that follows is not young any more. Otherwise each call could cancel what the call before it began,
    and a slow database would never open a connection.
    """
    openings = [(attempt, opening) for attempt, opening in _openings.items() if opening.pool is pool]
    if any(opening.cancelled for _, opening in openings):
        return
    for attempt, opening in openings:
        young = now - opening.began < _OPENING_KEPT_SECONDS
        if not young or (last_chance and opening.left <= call_began and pool not in _young_ones_kept):
            if young:
                _young_ones_kept.add(pool)
                asyncio.get_running_loop().call_later(_YOUNG_ONES_KEPT_SECONDS, _young_ones_kept.discard, pool)
            opening.cancelled = True
            _give_up(attempt)
            return


async def _release(pool: Any, conn: Any, seconds: float) -> None:
    """Return ``conn`` to its pool, or close it when it does not answer in time. Raises only when cancelled.

    asyncpg closes it by itself, except where it is closing it already (after ``max_queries``) and waits for a
    cancelled query without a limit.
    """
    try:
        async with asyncio.timeout(seconds + _ASYNCPG_GRACE_SECONDS):
            await pool.release(conn, timeout=seconds)
    except (Exception, asyncio.CancelledError) as e:
        if isinstance(e, asyncio.CancelledError) and _cancel_requested():
            raise
        logger.warning("event_store_connection_dropped", error_type=type(e).__name__)
        with contextlib.suppress(Exception):  # asyncpg has closed it already
            conn.terminate()


async def verify_event_tables(conn: Any, tables: Iterable[str] = EVENT_TABLES) -> None:
    """Check that ``tables`` exist in the current schema with every column slot 010 creates.

    Runs a single ``information_schema.columns`` query and never DDL. Raises
    ``EventStoreSchemaError`` mapping each incomplete table to its missing columns (an absent
    table lists all of them), and ``ValueError`` for a table that is not an event table.
    """
    wanted = list(dict.fromkeys(tables))
    unknown = [table for table in wanted if table not in REQUIRED_COLUMNS]
    if unknown:
        raise ValueError(f"verify_event_tables: not an event table: {', '.join(unknown)}")
    rows = await conn.fetch(_COLUMNS_SQL, wanted)
    found: dict[str, set[str]] = {}
    for row in rows:
        found.setdefault(row["table_name"], set()).add(row["column_name"])
    missing = {
        table: sorted(REQUIRED_COLUMNS[table] - found.get(table, set())) for table in wanted
    }
    missing = {table: columns for table, columns in missing.items() if columns}
    if missing:
        logger.error("event_store_schema_missing", tables=sorted(missing))
        raise EventStoreSchemaError(missing)


def _affected_rows(command_tag: Any) -> int:
    """Rows affected from an asyncpg command tag like ``"UPDATE 1"`` / ``"INSERT 0 1"``."""
    try:
        return int(str(command_tag).split()[-1])
    except (ValueError, IndexError, AttributeError):
        return 0


async def _delete_in_batches(pool: Any, sql: str, *args: Any) -> int:
    """Run a DELETE, whose ``$1`` is the most rows it takes, until it finds fewer; returns the rows deleted."""
    deleted = 0
    while True:
        async with _connection(pool) as conn:
            batch = _affected_rows(await conn.execute(sql, PURGE_BATCH_ROWS, *args))
        deleted += batch
        if batch < PURGE_BATCH_ROWS:
            return deleted


def _checked_source_service(source_service: Any) -> str:
    if not isinstance(source_service, str):
        raise TypeError("source_service must be the owning service's name (a str)")
    if (not source_service or source_service != source_service.strip()
            or len(source_service) > _SOURCE_SERVICE_MAX_LENGTH):
        raise ValueError(
            "source_service must be a non-blank service name without surrounding whitespace, "
            f"at most {_SOURCE_SERVICE_MAX_LENGTH} characters"
        )
    return source_service


class PostgresOutboxStore:
    """PostgreSQL-backed outbox store for transactional event publishing.

    Implements the OutboxStore protocol from publisher.py. Requires an asyncpg
    connection pool and the name of the service that owns it (MVP-133): ``save``
    writes that name into ``event_outbox.source_service`` and ``get_pending`` claims
    only that service's rows, so one service's poller never publishes another's.
    """

    def __init__(self, pool: Any, *, source_service: str) -> None:
        """Initialize with an asyncpg connection pool.

        Args:
            pool: asyncpg.Pool instance
            source_service: the owning service's name (``event_outbox.source_service``)
        """
        self._pool = pool
        self._source_service = _checked_source_service(source_service)

    async def ensure_table(self) -> None:
        """Verify slot 010's ``event_outbox`` (no DDL); raise EventStoreSchemaError if incomplete."""
        async with _connection(self._pool) as conn:
            await verify_event_tables(conn, ("event_outbox",))
        logger.info("outbox_table_verified", source_service=self._source_service)

    async def save(
        self, record: OutboxRecord, *, conn: asyncpg.Connection | None = None, dead_letter_id: UUID | None = None
    ) -> None:
        """Save outbox record to PostgreSQL, always as this store's service (MVP-133).

        With ``conn`` the row is written on that connection and no other is acquired, so it
        joins the caller's transaction (MVP-132); otherwise on a connection of the pool. A
        ``conn`` without an open transaction would commit the row at once, so it raises
        ``EventPublishError`` and nothing is written.

        ``source_service`` is what scopes every later claim, so the write side enforces the
        same ownership: a record without one is stamped with this store's service, and a
        record owned by another service, or by a blank or whitespace-padded owner, raises
        ``OutboxOwnershipError`` and nothing is written. This is the store's only insert path.

        ``created_at`` is the database's clock at the insert, not ``record.created_at``: the due order and the backlog
        age are read by that clock (WS-04.F5). ``clock_timestamp()``, because ``now()`` is the start of the transaction,
        the same for every event that one transaction writes, and their order would be left to chance. The time of the
        event is in the payload and stays.

        ``dead_letter_id`` is checked in the same statement, which locks the dead letter: an erasure that runs at the
        same time either deletes it first, and nothing is written, or waits, and then finds this row in the outbox.
        """
        if record.source_service is not None and record.source_service != self._source_service:
            logger.error(
                "outbox_record_foreign_owner_refused",
                store_service=self._source_service,
                record_service=record.source_service,
            )
            raise OutboxOwnershipError(
                store_service=self._source_service, record_service=record.source_service
            )
        record.source_service = self._source_service
        sql = """INSERT INTO event_outbox
                 (id, source_service, event_id, event_type, event_payload, aggregate_id,
                  topic, partition_key, created_at, published_at, status,
                  retry_count, last_error, next_retry_at)
                 """
        args: tuple[Any, ...] = (
            record.id, self._source_service, record.event_id, record.event_type,
            record.event_payload, record.aggregate_id, record.topic, record.partition_key,
            record.published_at, record.status.value,
            record.retry_count, record.last_error, record.next_retry_at,
        )
        if dead_letter_id is None:
            sql += """VALUES ($1, $2, $3, $4, $5::jsonb, $6, $7, $8, clock_timestamp(), $9, $10, $11, $12, $13)
                 ON CONFLICT (id) DO NOTHING"""
        else:
            sql += """SELECT $1::uuid, $2::text, $3::uuid, $4::text, $5::jsonb, $6::uuid, $7::text, $8::text,
                        clock_timestamp(), $9::timestamptz, $10::text, $11::int, $12::text, $13::timestamptz
                 FROM event_dead_letter
                 WHERE id = $14 AND NOT resolved AND consumer_group = 'outbox:' || $2::text
                 FOR UPDATE"""
            args = (*args, dead_letter_id)
        if conn is not None:
            if not conn.is_in_transaction():
                raise EventPublishError(
                    "transactional publish requires an open transaction on conn"
                )
            # A timeout breaks the transaction like any other error; ending it, and the connection, is the caller's.
            async with asyncio.timeout(STORE_QUERY_TIMEOUT_SECONDS):
                result = await conn.execute(sql, *args)
        else:
            async with _connection(self._pool) as pool_conn:
                result = await pool_conn.execute(sql, *args)
        if dead_letter_id is not None and not _affected_rows(result):
            raise DeadLetterGoneError("the dead letter is resolved or deleted")
        logger.debug("outbox_record_saved", record_id=str(record.id))

    async def get_pending(
        self,
        limit: int = 100,
        stale_after_seconds: float = DEFAULT_CLAIM_STALE_SECONDS,
        *,
        claim_token: UUID | None = None,
        exclude_topics: Collection[str] = (),
        only_topics: Collection[str] | None = None,
        never_sent: bool | None = None,
    ) -> list[OutboxRecord]:
        """Atomically CLAIM pending (and reclaim stale) records for publishing.

        REV-39: a bare ``SELECT ... FOR UPDATE SKIP LOCKED`` released its row locks
        the instant the connection returned to the pool (autocommit), so two
        pollers could claim the same rows and double-publish. Here the claim is a
        single atomic ``UPDATE ... WHERE id IN (SELECT ... FOR UPDATE SKIP LOCKED)
        RETURNING`` that flips PENDING -> PUBLISHING and stamps ``claimed_at`` in
        one committed statement — two pollers do not claim the same row in the
        same instant.

        A PENDING row whose ``next_retry_at`` is in the future (backoff after a
        failed send, P1-6) is skipped until its window elapses. Records stuck in
        PUBLISHING longer than ``stale_after_seconds`` (a poller that crashed after
        claiming but before publishing) are reclaimed here so a crash never
        permanently strands an event.

        NOTE: delivery is AT-LEAST-ONCE, NOT exactly-once. The stale-reclaim can
        re-publish a record whose owner sent it but died before ``mark_published``
        (P2-8), so downstream consumers MUST dedupe on ``event.metadata.event_id``
        (see ``PostgresIdempotencyStore``). ``mark_published`` is claim-conditional
        so a poller whose claim was stolen does not finalize a row it no longer owns.

        MVP-133: the claim is scoped to this store's ``source_service`` ($3), which
        applies to both branches (a due PENDING row and a stale PUBLISHING reclaim), so
        a service never claims, backs off or reclaims another service's rows. The
        ``status IN`` term and the ORDER BY match the partial index ``ix_event_outbox_claimable``,
        so a poll does not sort the backlog.

        MVP-264: the claimed rows carry ``claim_token`` (a fresh one when omitted). Every
        transition below acts only on a row still PUBLISHING, and, when it is given a token,
        only on one claimed with it.

        MVP-136: rows go in the order they became due (``claim_order``, which the ORDER BY must
        match), in the choice of rows and in the returned list (``RETURNING`` has no order of its
        own). A flush stops at its first failed send, so any other order lets rows that keep
        failing hold up a healthy one without limit. ``exclude_topics`` leaves the rows of
        those topics out, and ``only_topics`` (when not None) claims from those topics alone:
        the flush keeps a failing topic apart from the others with them. ``never_sent`` limits
        the claim to rows without a failed send (True) or to retries (False), so that the retries
        of a failing topic do not hold up its new events (WS-06.7).
        """
        async with _connection(self._pool) as conn:
            rows = await conn.fetch(
                """UPDATE event_outbox
                   SET status = 'PUBLISHING', claimed_at = NOW(), claim_token = $4
                   WHERE id IN (
                       SELECT id FROM event_outbox
                       WHERE source_service = $3
                         AND status IN ('PENDING', 'PUBLISHING')
                         AND topic <> ALL($5::text[])
                         AND ($6::text[] IS NULL OR topic = ANY($6::text[]))
                         AND ($7::boolean IS NULL OR (retry_count = 0) = $7)
                         AND ((status = 'PENDING'
                               AND (next_retry_at IS NULL OR next_retry_at <= NOW()))
                              OR (status = 'PUBLISHING'
                                  AND claimed_at < NOW() - make_interval(secs => $2)))
                       ORDER BY COALESCE(next_retry_at, created_at) ASC
                       LIMIT $1
                       FOR UPDATE SKIP LOCKED
                   )
                   RETURNING *""",
                limit, float(stale_after_seconds), self._source_service,
                claim_token or uuid4(), list(exclude_topics),
                None if only_topics is None else list(only_topics), never_sent,
            )
            return sorted((self._row_to_record(row) for row in rows), key=claim_order)

    @property
    def source_service(self) -> str:
        """The service whose rows this store writes and claims."""
        return self._source_service

    async def pending_stats(self) -> tuple[int, float]:
        """How many of this service's rows are unsent, and the age of the oldest in seconds (see ``OutboxStore``)."""
        async with _connection(self._pool, acquire_seconds=_METRICS_ACQUIRE_TIMEOUT_SECONDS) as conn:
            row = await conn.fetchrow(
                """SELECT COUNT(*) AS pending,
                          GREATEST(EXTRACT(EPOCH FROM now() - MIN(created_at)), 0)::float8 AS oldest_seconds
                   FROM event_outbox
                   WHERE source_service = $1 AND status IN ('PENDING', 'PUBLISHING')""",
                self._source_service,
            )
        return row["pending"], row["oldest_seconds"]

    async def mark_published(
        self, record_id: UUID, *, claim_token: UUID | None = None
    ) -> bool:
        """Finalize a record only while THIS poller still owns it (P2-8).

        Conditional on the row still being PUBLISHING under ``claim_token``, so a poller
        whose claim was stolen by the stale-reclaim sweep does not mark a row another poller
        now owns. Returns True if it marked the row PUBLISHED, False otherwise.
        """
        async with _connection(self._pool) as conn:
            result = await conn.execute(
                """UPDATE event_outbox
                   SET status = 'PUBLISHED', published_at = now(),
                       claimed_at = NULL, claim_token = NULL
                   WHERE id = $1 AND status = 'PUBLISHING'
                     AND ($2::uuid IS NULL OR claim_token = $2)""",
                record_id, claim_token,
            )
            marked = _affected_rows(result) > 0
            if not marked:
                logger.warning(
                    "outbox_mark_published_no_owned_row", record_id=str(record_id)
                )
            return marked

    async def reset_to_pending(
        self,
        record_id: UUID,
        next_retry_at: datetime | None = None,
        *,
        delay_seconds: float | None = None,
        claim_token: UUID | None = None,
    ) -> bool:
        """Release a claimed record back to PENDING, optionally after a backoff (see ``OutboxStore``).

        Returns False, and changes nothing, if the claim is no longer owned (MVP-264).
        """
        if next_retry_at is not None and delay_seconds is not None:
            raise ValueError("next_retry_at or delay_seconds, not both")
        async with _connection(self._pool) as conn:
            result = await conn.execute(
                """UPDATE event_outbox
                   SET status = 'PENDING', claimed_at = NULL, claim_token = NULL,
                       next_retry_at = COALESCE($2::timestamptz, now() + make_interval(secs => $4::float8))
                   WHERE id = $1 AND status = 'PUBLISHING'
                     AND ($3::uuid IS NULL OR claim_token = $3)""",
                record_id, next_retry_at, claim_token, delay_seconds,
            )
            return _affected_rows(result) > 0

    async def mark_failed(
        self, record_id: UUID, error: str, *, claim_token: UUID | None = None
    ) -> bool:
        """Mark a claimed record as failed. False if the claim is no longer owned."""
        async with _connection(self._pool) as conn:
            result = await conn.execute(
                """UPDATE event_outbox
                   SET status = 'FAILED', last_error = $2,
                       claimed_at = NULL, claim_token = NULL
                   WHERE id = $1 AND status = 'PUBLISHING'
                     AND ($3::uuid IS NULL OR claim_token = $3)""",
                record_id, error, claim_token,
            )
            return _affected_rows(result) > 0

    async def increment_retry(
        self, record_id: UUID, *, claim_token: UUID | None = None
    ) -> int | None:
        """Increment a claimed record's retry count and return the new count.

        None if the claim is no longer owned.
        """
        async with _connection(self._pool) as conn:
            row = await conn.fetchrow(
                """UPDATE event_outbox
                   SET retry_count = retry_count + 1
                   WHERE id = $1 AND status = 'PUBLISHING'
                     AND ($2::uuid IS NULL OR claim_token = $2)
                   RETURNING retry_count""",
                record_id, claim_token,
            )
            return row["retry_count"] if row else None

    async def delete_for_user(
        self,
        user_id: UUID,
        *,
        keep_event_types: Collection[str],
        keep_unsent_event_types: Collection[str],
    ) -> int:
        """Delete this service's rows about a user, and return how many (see ``OutboxStore``)."""
        return await _delete_in_batches(
            self._pool,
            """DELETE FROM event_outbox WHERE id IN (
                   SELECT id FROM event_outbox AS stored
                   WHERE source_service = $2 AND aggregate_id = $3 AND event_type <> ALL($4::text[])
                     AND (event_type <> ALL($5::text[]) OR status = 'PUBLISHED'
                          OR (status = 'FAILED' AND EXISTS (
                              SELECT 1 FROM event_dead_letter AS letter
                              WHERE letter.user_id = stored.aggregate_id AND letter.event_id = stored.event_id
                                AND letter.consumer_group = 'outbox:' || stored.source_service
                                AND letter.resolved)))
                   LIMIT $1)""",
            self._source_service, user_id, list(keep_event_types), list(keep_unsent_event_types),
        )

    async def count_unsent_for_user(self, user_id: UUID, event_types: Collection[str]) -> int:
        """How many rows of ``event_types`` about a user are not PUBLISHED (see ``OutboxStore``)."""
        async with _connection(self._pool) as conn:
            row = await conn.fetchrow(
                """SELECT COUNT(*) AS cnt FROM event_outbox
                   WHERE source_service = $1 AND aggregate_id = $2 AND event_type = ANY($3::text[])
                     AND status <> 'PUBLISHED'""",
                self._source_service, user_id, list(event_types),
            )
        return int(row["cnt"])

    async def purge_published(self, older_than: timedelta) -> int:
        """Delete this service's rows that were published longer ago (see ``OutboxStore``).

        ``SKIP LOCKED``, here and in the other purges: the replicas of a service purge at the same time.
        """
        return await _delete_in_batches(
            self._pool,
            """DELETE FROM event_outbox WHERE id IN (
                   SELECT id FROM event_outbox
                   WHERE source_service = $2 AND status = 'PUBLISHED' AND published_at < now() - $3::interval
                   LIMIT $1 FOR UPDATE SKIP LOCKED)""",
            self._source_service, older_than,
        )

    async def purge_failed(self, older_than: timedelta) -> int:
        """Delete this service's FAILED rows whose dead letter was resolved longer ago (see ``OutboxStore``)."""
        return await _delete_in_batches(
            self._pool,
            """DELETE FROM event_outbox WHERE id IN (
                   SELECT failed.id FROM event_outbox AS failed
                   WHERE failed.source_service = $2 AND failed.status = 'FAILED' AND EXISTS (
                       SELECT 1 FROM event_dead_letter AS letter
                       WHERE letter.user_id = failed.aggregate_id AND letter.event_id = failed.event_id
                         AND letter.consumer_group = 'outbox:' || failed.source_service
                         AND letter.resolved AND letter.resolved_at < now() - $3::interval)
                   LIMIT $1 FOR UPDATE OF failed SKIP LOCKED)""",
            self._source_service, older_than,
        )

    async def count_failed_without_dead_letter(self) -> int:
        """How many FAILED rows of this service have no dead letter (see ``OutboxStore``)."""
        async with _connection(self._pool) as conn:
            row = await conn.fetchrow(
                """SELECT COUNT(*) AS cnt FROM event_outbox AS failed
                   WHERE failed.source_service = $1 AND failed.status = 'FAILED' AND NOT EXISTS (
                       SELECT 1 FROM event_dead_letter AS letter
                       WHERE letter.user_id = failed.aggregate_id AND letter.event_id = failed.event_id
                         AND letter.consumer_group = 'outbox:' || failed.source_service)""",
                self._source_service,
            )
        return int(row["cnt"])

    @staticmethod
    def _row_to_record(row: Any) -> OutboxRecord:
        """Convert database row to OutboxRecord."""
        payload = row["event_payload"]
        if isinstance(payload, str):
            payload = json.loads(payload)
        return OutboxRecord(
            id=row["id"], source_service=row.get("source_service"),
            event_id=row["event_id"], event_type=row["event_type"],
            event_payload=payload, aggregate_id=row["aggregate_id"],
            topic=row["topic"], partition_key=row["partition_key"],
            created_at=row["created_at"], published_at=row["published_at"],
            status=OutboxStatus(row["status"]), retry_count=row["retry_count"],
            last_error=row["last_error"],
            # asyncpg.Record.get() returns None if the column is absent (a row
            # from before the claimed_at migration); `in` on a Record checks
            # values, not column names, so .get is the correct guard here.
            claimed_at=row.get("claimed_at"),
            claim_token=row.get("claim_token"),
            next_retry_at=row.get("next_retry_at"),
        )


class PostgresIdempotencyStore:
    """PostgreSQL-backed processed-event ledger for consumer idempotency (P2-8).

    Implements the ``IdempotencyStore`` protocol from publisher.py. Because the
    outbox is at-least-once, a consumer wraps its side effects behind
    ``mark_processed`` so a re-published (duplicate) event cannot double-fire a
    handler (e.g. a duplicate crisis escalation). The check-and-set is a single
    atomic ``INSERT ... ON CONFLICT DO NOTHING RETURNING`` — exactly one caller
    per (event_id, consumer_group) gets True.
    """

    def __init__(self, pool: Any) -> None:
        """Initialize with an asyncpg connection pool."""
        self._pool = pool

    async def ensure_table(self) -> None:
        """Verify slot 010's ``processed_events`` (no DDL); raise EventStoreSchemaError if incomplete."""
        async with _connection(self._pool) as conn:
            await verify_event_tables(conn, ("processed_events",))
        logger.info("processed_events_table_verified")

    async def mark_processed(self, event_id: UUID, consumer_group: str) -> bool:
        """Atomically record (event_id, consumer_group). True if first-seen.

        Returns True exactly once (this delivery should be processed); a duplicate
        delivery of the same event to the same consumer group returns False and
        should be skipped.
        """
        async with _connection(self._pool) as conn:
            row = await conn.fetchrow(
                """INSERT INTO processed_events (event_id, consumer_group)
                   VALUES ($1, $2)
                   ON CONFLICT (event_id, consumer_group) DO NOTHING
                   RETURNING event_id""",
                event_id, consumer_group,
            )
            return row is not None

    async def was_processed(self, event_id: UUID, consumer_group: str) -> bool:
        """Whether this (event_id, consumer_group) was already processed."""
        async with _connection(self._pool) as conn:
            row = await conn.fetchrow(
                """SELECT 1 FROM processed_events
                   WHERE event_id = $1 AND consumer_group = $2""",
                event_id, consumer_group,
            )
            return row is not None

    async def purge(self, groups: Collection[str], older_than: timedelta) -> int:
        """Forget what ``groups`` processed longer ago (see ``IdempotencyStore``)."""
        return await _delete_in_batches(
            self._pool,
            """DELETE FROM processed_events WHERE (event_id, consumer_group) IN (
                   SELECT event_id, consumer_group FROM processed_events
                   WHERE consumer_group = ANY($2::text[]) AND processed_at < now() - $3::interval
                   LIMIT $1 FOR UPDATE SKIP LOCKED)""",
            list(groups), older_than,
        )


class PostgresDLQStore:
    """PostgreSQL-backed dead letter queue store.

    Implements the same interface as DeadLetterStore from dead_letter.py.
    Requires an asyncpg connection pool.
    """

    def __init__(self, pool: Any) -> None:
        """Initialize with an asyncpg connection pool.

        Args:
            pool: asyncpg.Pool instance
        """
        self._pool = pool

    async def ensure_table(self) -> None:
        """Verify slot 010's ``event_dead_letter`` (no DDL); raise EventStoreSchemaError if incomplete."""
        async with _connection(self._pool) as conn:
            await verify_event_tables(conn, ("event_dead_letter",))
        logger.info("dlq_table_verified")

    async def save(self, record: DeadLetterRecord) -> None:
        """Save DLQ record to PostgreSQL.

        A malformed message has no ``original_event`` (SQL NULL) and is kept by ``raw_payload`` (BYTEA) and its
        Kafka coordinates; the event columns are NULL when the message never validated.
        """
        delay = record.retry_in_seconds
        next_retry_at = "$16" if delay is None else "now() + make_interval(secs => $16::float8)"
        async with _connection(self._pool) as conn:
            await conn.execute(
                f"""INSERT INTO event_dead_letter
                   (id, original_topic, dlq_topic, original_event, event_type,
                    event_id, user_id, consumer_group, error_message, error_type,
                    stack_trace, retry_count, first_failure_at, last_failure_at,
                    dlq_entry_at, next_retry_at, is_retriable, resolved, resolution_notes,
                    raw_payload, kafka_partition, kafka_offset, redrive_count, resolved_at)
                   VALUES ($1, $2, $3, $4::jsonb, $5, $6, $7, $8, $9, $10,
                           $11, $12, $13, $14, $15, {next_retry_at}, $17, $18, $19,
                           $20, $21, $22, $23, $24)
                   ON CONFLICT (id) DO UPDATE SET
                       retry_count = EXCLUDED.retry_count,
                       redrive_count = EXCLUDED.redrive_count,
                       last_failure_at = EXCLUDED.last_failure_at,
                       next_retry_at = EXCLUDED.next_retry_at,
                       is_retriable = EXCLUDED.is_retriable,
                       error_message = EXCLUDED.error_message,
                       resolved = EXCLUDED.resolved,
                       resolved_at = EXCLUDED.resolved_at,
                       resolution_notes = EXCLUDED.resolution_notes""",  # noqa: S608 - two constants
                record.id, record.original_topic, record.dlq_topic,
                record.original_event,
                record.event_type, record.event_id, record.user_id,
                record.consumer_group, record.error_message, record.error_type,
                record.stack_trace, record.retry_count,
                record.first_failure_at, record.last_failure_at, record.dlq_entry_at,
                record.next_retry_at if delay is None else delay, record.is_retriable, record.resolved,
                record.resolution_notes,
                record.raw_payload, record.kafka_partition, record.kafka_offset,
                record.redrive_count, record.resolved_at,
            )
            logger.info(
                "dlq_record_saved", record_id=str(record.id),
                event_type=record.event_type, topic=record.dlq_topic,
            )

    async def get(self, record_id: UUID) -> DeadLetterRecord | None:
        """Get DLQ record by ID."""
        async with _connection(self._pool) as conn:
            row = await conn.fetchrow(
                "SELECT * FROM event_dead_letter WHERE id = $1", record_id,
            )
            return self._row_to_record(row) if row else None

    async def get_retriable(self, topic: str | None = None, limit: int = 100) -> list[DeadLetterRecord]:
        """Get retriable records ready for retry."""
        now = datetime.now(timezone.utc)
        async with _connection(self._pool) as conn:
            if topic:
                rows = await conn.fetch(
                    """SELECT * FROM event_dead_letter
                       WHERE is_retriable AND NOT resolved
                       AND original_topic = $1
                       AND (next_retry_at IS NULL OR next_retry_at <= $2)
                       ORDER BY COALESCE(next_retry_at, dlq_entry_at) ASC
                       LIMIT $3""",
                    topic, now, limit,
                )
            else:
                rows = await conn.fetch(
                    """SELECT * FROM event_dead_letter
                       WHERE is_retriable AND NOT resolved
                       AND (next_retry_at IS NULL OR next_retry_at <= $1)
                       ORDER BY COALESCE(next_retry_at, dlq_entry_at) ASC
                       LIMIT $2""",
                    now, limit,
                )
            return [self._row_to_record(row) for row in rows]

    async def get_by_topic(self, dlq_topic: str, limit: int = 100) -> list[DeadLetterRecord]:
        """Get records for a specific DLQ topic."""
        async with _connection(self._pool) as conn:
            rows = await conn.fetch(
                """SELECT * FROM event_dead_letter
                   WHERE dlq_topic = $1
                   ORDER BY dlq_entry_at DESC
                   LIMIT $2""",
                dlq_topic, limit,
            )
            return [self._row_to_record(row) for row in rows]

    async def mark_resolved(self, record_id: UUID, notes: str | None = None) -> None:
        """Mark record as resolved."""
        async with _connection(self._pool) as conn:
            await conn.execute(
                """UPDATE event_dead_letter
                   SET resolved = TRUE, resolved_at = now(), resolution_notes = $2
                   WHERE id = $1""",
                record_id, notes,
            )
            logger.info("dlq_record_resolved", record_id=str(record_id))

    async def delete(self, record_id: UUID) -> None:
        """Delete DLQ record."""
        async with _connection(self._pool) as conn:
            await conn.execute(
                "DELETE FROM event_dead_letter WHERE id = $1", record_id,
            )

    async def count_by_topic(self) -> dict[str, int]:
        """Count records by DLQ topic."""
        async with _connection(self._pool) as conn:
            rows = await conn.fetch(
                """SELECT dlq_topic, COUNT(*) as cnt
                   FROM event_dead_letter
                   GROUP BY dlq_topic""",
            )
            return {row["dlq_topic"]: row["cnt"] for row in rows}

    async def count_unresolved(self) -> int:
        """Count unresolved records."""
        async with _connection(self._pool) as conn:
            row = await conn.fetchrow(
                "SELECT COUNT(*) as cnt FROM event_dead_letter WHERE NOT resolved",
            )
            return row["cnt"] if row else 0

    async def claim_redrivable(
        self, groups: Sequence[str], limit: int, lease_seconds: float
    ) -> list[DeadLetterRecord]:
        """Lease due records for a redrive in one atomic statement (see ``DLQStore``).

        ``FOR UPDATE SKIP LOCKED`` keeps two reapers off the same row while the statement runs, and
        the lease in ``next_retry_at`` does so afterwards.
        """
        if not groups:
            return []
        async with _connection(self._pool) as conn:
            rows = await conn.fetch(
                """WITH due AS (
                       SELECT id, next_retry_at AS due_at FROM event_dead_letter
                       WHERE NOT resolved AND is_retriable AND consumer_group = ANY($1::text[])
                         AND (next_retry_at IS NULL OR next_retry_at <= now())
                       ORDER BY next_retry_at NULLS FIRST, dlq_entry_at
                       LIMIT $2
                       FOR UPDATE SKIP LOCKED
                   )
                   UPDATE event_dead_letter AS letter
                   SET next_retry_at = now() + make_interval(secs => $3)
                   FROM due WHERE letter.id = due.id
                   RETURNING letter.*, due.due_at""",
                list(groups), limit, float(lease_seconds),
            )
        # RETURNING has no order of its own.
        rows = sorted(rows, key=lambda row: (
            row["due_at"] is not None, row["due_at"] or row["dlq_entry_at"], row["dlq_entry_at"]))
        return [
            self._row_to_record(row).model_copy(
                update={"next_retry_at": row["due_at"], "lease_ends_at": row["next_retry_at"]})
            for row in rows
        ]

    async def record_redrive_failure(
        self,
        record_id: UUID,
        error_message: str,
        delay_seconds: float | None,
        park: bool,
        *,
        resolution_notes: str | None = None,
        lease_ends_at: datetime | None = None,
    ) -> None:
        """Schedule the next redrive after a failed one, or park the record (see ``DLQStore``)."""
        async with _connection(self._pool) as conn:
            await conn.execute(
                """UPDATE event_dead_letter
                   SET redrive_count = redrive_count + 1, error_message = $2,
                       last_failure_at = now(), is_retriable = NOT $4::boolean,
                       next_retry_at = CASE
                           WHEN $6::timestamptz IS NULL OR next_retry_at = $6
                               THEN now() + make_interval(secs => $3::float8)
                           ELSE next_retry_at END,
                       resolution_notes = COALESCE($5, resolution_notes)
                   WHERE id = $1 AND NOT resolved AND is_retriable""",
                record_id, error_message, None if park else delay_seconds, park, resolution_notes,
                lease_ends_at,
            )

    async def release_redrivable(self, records: Sequence[DeadLetterRecord]) -> None:
        """End the lease of records that were not redriven (see ``DLQStore``)."""
        async with _connection(self._pool) as conn:
            await conn.execute(
                """UPDATE event_dead_letter AS letter SET next_retry_at = claimed.due_at
                   FROM unnest($1::uuid[], $2::timestamptz[], $3::timestamptz[])
                       AS claimed(id, due_at, lease_ends_at)
                   WHERE letter.id = claimed.id AND letter.next_retry_at = claimed.lease_ends_at
                     AND NOT letter.resolved AND letter.is_retriable""",
                [record.id for record in records], [record.next_retry_at for record in records],
                [record.lease_ends_at for record in records],
            )

    async def count_unresolved_by_group(self, groups: Sequence[str]) -> dict[str, int]:
        """Count unresolved records per consumer group."""
        async with _connection(self._pool, acquire_seconds=_METRICS_ACQUIRE_TIMEOUT_SECONDS) as conn:
            rows = await conn.fetch(
                """SELECT consumer_group, COUNT(*) AS cnt FROM event_dead_letter
                   WHERE NOT resolved AND consumer_group = ANY($1::text[])
                   GROUP BY consumer_group""",
                list(groups),
            )
        return dict.fromkeys(groups, 0) | {row["consumer_group"]: row["cnt"] for row in rows}

    async def delete_for_user(
        self,
        user_id: UUID,
        groups: Sequence[str],
        *,
        keep_event_types: Collection[str],
        keep_unresolved_event_types: Collection[str],
    ) -> int:
        """Delete the records of ``groups`` about a user, and return how many (see ``DLQStore``).

        A resolved record of ``keep_unresolved_event_types`` waits for its FAILED outbox row: without the
        record, ``PostgresOutboxStore.delete_for_user`` would keep that row for good. So call them in turn, twice.
        """
        return await _delete_in_batches(
            self._pool,
            """DELETE FROM event_dead_letter WHERE id IN (
                   SELECT id FROM event_dead_letter AS letter
                   WHERE user_id = $2 AND consumer_group = ANY($3::text[])
                     AND (event_type IS NULL OR event_type <> ALL($4::text[]))
                     AND (event_type IS NULL OR event_type <> ALL($5::text[]) OR (resolved AND NOT EXISTS (
                         SELECT 1 FROM event_outbox AS failed
                         WHERE failed.aggregate_id = letter.user_id AND failed.event_id = letter.event_id
                           AND letter.consumer_group = 'outbox:' || failed.source_service
                           AND failed.status = 'FAILED')))
                   LIMIT $1)""",
            user_id, list(groups), list(keep_event_types), list(keep_unresolved_event_types),
        )

    async def count_unresolved_for_user(
        self, user_id: UUID, groups: Sequence[str], event_types: Collection[str]
    ) -> int:
        """How many records of ``groups`` and ``event_types`` about a user are unresolved."""
        async with _connection(self._pool) as conn:
            row = await conn.fetchrow(
                """SELECT COUNT(*) AS cnt FROM event_dead_letter
                   WHERE user_id = $1 AND consumer_group = ANY($2::text[]) AND event_type = ANY($3::text[])
                     AND NOT resolved""",
                user_id, list(groups), list(event_types),
            )
        return int(row["cnt"])

    async def purge_resolved(self, groups: Sequence[str], older_than: timedelta) -> int:
        """Delete the records of ``groups`` that were resolved longer ago (see ``DLQStore``).

        One whose FAILED outbox row is still there waits for ``PostgresOutboxStore.purge_failed``, which
        finds the row by this record.
        """
        return await _delete_in_batches(
            self._pool,
            """DELETE FROM event_dead_letter WHERE id IN (
                   SELECT letter.id FROM event_dead_letter AS letter
                   WHERE letter.consumer_group = ANY($2::text[]) AND letter.resolved
                     AND letter.resolved_at < now() - $3::interval AND NOT EXISTS (
                         SELECT 1 FROM event_outbox AS failed
                         WHERE failed.aggregate_id = letter.user_id AND failed.event_id = letter.event_id
                           AND letter.consumer_group = 'outbox:' || failed.source_service
                           AND failed.status = 'FAILED')
                   LIMIT $1 FOR UPDATE OF letter SKIP LOCKED)""",
            list(groups), older_than,
        )

    @staticmethod
    def _row_to_record(row: Any) -> DeadLetterRecord:
        """Convert database row to DeadLetterRecord."""
        event = row["original_event"]
        if isinstance(event, str):
            event = json.loads(event)
        raw_payload = row["raw_payload"]
        return DeadLetterRecord(
            id=row["id"], original_topic=row["original_topic"],
            dlq_topic=row["dlq_topic"], original_event=event,
            raw_payload=None if raw_payload is None else bytes(raw_payload),
            kafka_partition=row["kafka_partition"], kafka_offset=row["kafka_offset"],
            event_type=row["event_type"], event_id=row["event_id"],
            user_id=row["user_id"], consumer_group=row["consumer_group"],
            error_message=row["error_message"], error_type=row["error_type"],
            stack_trace=row["stack_trace"], retry_count=row["retry_count"],
            redrive_count=row["redrive_count"],
            first_failure_at=row["first_failure_at"],
            last_failure_at=row["last_failure_at"],
            dlq_entry_at=row["dlq_entry_at"],
            next_retry_at=row["next_retry_at"],
            is_retriable=row["is_retriable"], resolved=row["resolved"],
            resolved_at=row["resolved_at"],
            resolution_notes=row["resolution_notes"],
        )


# A condition for a query of user-service (WS-14.F3), kept here because only this package reads the event tables: its FROM
# has a table with a ``user_id`` under the name ``request``.
# No ``user.deleted`` of the user is still to be sent, or was sent less than $1 ago. One that the broker refuses is FAILED
# after some minutes, and the reaper sends it again from its dead letter for as long as that is unresolved.
# The stores write published_at and next_retry_at by the clock of the database (WS-06.F3); a row from before that has them
# by the clock of its service. A time that is too far ahead comes from a clock that was wrong, and holds nothing up:
# 5 minutes of difference are allowed, and a dead letter also waits for up to an hour between two tries.
LAST_EVENT_SENT_SQL = """
    NOT EXISTS (
        SELECT 1 FROM public.event_outbox AS event
        WHERE event.aggregate_id = request.user_id AND event.event_type = 'user.deleted'
          AND event.source_service = 'user-service'
          AND (event.status = 'PUBLISHING'
               OR (event.status = 'PENDING' AND COALESCE(event.next_retry_at, now()) <= now() + interval '5 minutes')
               OR (event.published_at > now() - $1::interval
                   AND event.published_at <= now() + interval '5 minutes')))
    AND NOT EXISTS (
        SELECT 1 FROM public.event_dead_letter AS letter
        WHERE letter.user_id = request.user_id AND letter.event_type = 'user.deleted'
          AND letter.consumer_group = 'outbox:user-service' AND NOT letter.resolved
          AND COALESCE(letter.next_retry_at, now()) <= now() + interval '65 minutes')
"""
