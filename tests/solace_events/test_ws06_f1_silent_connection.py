"""WS-06.F1: a database connection that went silent (a frozen host, a dropped route) cannot hang the event stores.

``_Pool`` behaves as asyncpg's pool does: the connection released last is acquired first, the release waits for the
answer to a cancelled query, a release without a timeout waits forever, and one that times out closes the connection.
A place without a connection is opened by the call that takes it, and goes back on top when that call is cancelled.
``_queue`` has the name it has in asyncpg, because the stores look at it. All cases run in virtual time.
The same cases on real PostgreSQL are in ``tests/realinfra/event-plane/test_ws06_f1_silent_connection_pg.py``.
"""
from __future__ import annotations

import asyncio
import inspect
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any
from uuid import uuid4

import asyncpg
import pytest
import structlog

from solace_events import postgres_stores as stores
from solace_events import publisher as publisher_module
from solace_events.consumer import EventConsumer, MockKafkaConsumerAdapter, ProcessingStatus
from solace_events.dead_letter import DeadLetterRecord
from solace_events.errors import EventPublishError
from solace_events.postgres_stores import (
    PostgresDLQStore,
    PostgresIdempotencyStore,
    PostgresOutboxStore,
)
from solace_events.publisher import (
    EventPublisher,
    MockKafkaProducerAdapter,
    OutboxPoller,
    OutboxRecord,
)
from solace_events.reaper import HANDLER_TIMEOUT_SECONDS, DLQReaper
from solace_events.schemas import CrisisDetectedEvent, CrisisLevel

ACQUIRE, QUERY, RELEASE = 0.3, 0.2, 0.1
METRICS_ACQUIRE, SPARE_AFTER, RESET, OPEN = 0.1, 0.1, 0.4, 5.0
OPENING_KEPT, LAST_OPENING, YOUNG_ONES_KEPT = 0.39, 0.15, 0.48
BOUND = 2.0  # seconds: far over the sum of the three, far under a hang
SERVICE = "svc-06-f1"


_SHORT = {"STORE_ACQUIRE_TIMEOUT_SECONDS": ACQUIRE, "STORE_QUERY_TIMEOUT_SECONDS": QUERY,
          "STORE_RELEASE_TIMEOUT_SECONDS": RELEASE, "_METRICS_ACQUIRE_TIMEOUT_SECONDS": METRICS_ACQUIRE,
          "_ASYNCPG_GRACE_SECONDS": 0.1, "_SPARE_AFTER_SECONDS": SPARE_AFTER, "_RESET_TIMEOUT_SECONDS": RESET,
          "_OPEN_TIMEOUT_SECONDS": OPEN, "_SPARE_CHECK_SECONDS": 0.005,
          "_OPENING_KEPT_SECONDS": OPENING_KEPT, "_LAST_OPENING_SECONDS": LAST_OPENING,
          "_YOUNG_ONES_KEPT_SECONDS": YOUNG_ONES_KEPT}
_REAL = {name: getattr(stores, name, None) for name in _SHORT}


class _VirtualTime(asyncio.SelectorEventLoop):
    """Nothing is waited for: the clock jumps to the next timer. A busy machine makes nothing late."""

    def __init__(self) -> None:
        self._now = 0.0
        super().__init__()
        select = self._selector.select  # type: ignore[attr-defined]

        def jump(timeout: float | None = None) -> Any:
            assert timeout is not None, "nothing will ever happen again"
            self._now += max(timeout, 0)
            return select(0)

        self._selector.select = jump  # type: ignore[attr-defined]

    def time(self) -> float:
        return self._now


@pytest.fixture(scope="module")
def event_loop_policy() -> asyncio.AbstractEventLoopPolicy:
    class _Policy(asyncio.DefaultEventLoopPolicy):
        _loop_factory = _VirtualTime

    return _Policy()


def _now() -> float:
    return asyncio.get_running_loop().time()


@pytest.fixture(autouse=True)
def _short_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, seconds in _SHORT.items():
        monkeypatch.setattr(stores, name, seconds, raising=False)


@pytest.fixture(autouse=True)
async def _no_task_left_behind() -> AsyncIterator[None]:
    """A call that hangs fails its own test only: one cancellation may just move the hang into the release."""
    before = asyncio.all_tasks()
    yield
    for _ in range(20):
        if left := asyncio.all_tasks() - before - {asyncio.current_task()}:
            for task in left:
                task.cancel()
            await asyncio.wait(left, timeout=0.02)


class _Conn:
    def __init__(self, pool: _Pool) -> None:
        self._pool = pool
        self.silent = pool.new_are_silent
        self.closed = False
        pool._live.add(self)
        self.queries = 0
        self.silent_after: int | None = None  # answers this many queries, and then never again
        self.transaction = False

    async def _answer(self, answer: Any) -> Any:
        if self.silent:
            await asyncio.Event().wait()
        self.queries += 1
        if self.silent_after is not None and self.queries >= self.silent_after:
            self.silent = True
        await asyncio.sleep(self._pool.query_seconds)
        return answer

    async def execute(self, sql: str, *args: Any) -> str:
        return await self._answer("UPDATE 1")

    async def fetch(self, sql: str, *args: Any) -> list[Any]:
        if "information_schema.columns" in sql:
            return await self._answer([{"table_name": t, "column_name": c}
                                       for t in args[0] for c in stores.REQUIRED_COLUMNS[t]])
        return await self._answer(self._pool.rows)

    async def fetchrow(self, sql: str, *args: Any) -> Any:
        return await self._answer(self._pool.row)

    def is_in_transaction(self) -> bool:
        return self.transaction

    def terminate(self) -> None:
        if not self.closed:
            self.closed = True
            self._pool._live.discard(self)
            self._pool.dropped.append(self)
            self._pool.put_back(None)


class _Acquire:
    """asyncpg's ``PoolAcquireContext``: awaitable, or a context manager that releases with the acquire's timeout."""

    def __init__(self, pool: _Pool, timeout: float | None) -> None:
        self._pool, self._timeout = pool, timeout

    def __await__(self) -> Any:
        return self._pool.open(self._timeout).__await__()

    async def __aenter__(self) -> _Conn:
        self._conn = await self._pool.open(self._timeout)
        return self._conn

    async def __aexit__(self, *exc: Any) -> None:
        await self._pool.release(self._conn, timeout=self._timeout)


class _Pool:
    def __init__(self, size: int = 1, *, row: Any = None) -> None:
        self.new_are_silent = False
        self.query_seconds = self.reset_seconds = self.open_seconds = 0.0
        self.openings_are_silent = False
        self.opened = self.resets = 0
        self.rows: list[Any] = []
        self.row = row
        self.dropped: list[_Conn] = []
        self.releasing: set[asyncio.Task[None]] = set()
        self._size = size
        self._live: set[_Conn] = set()
        self._queue: asyncio.LifoQueue[_Conn | None] = asyncio.LifoQueue()
        self.connections = [_Conn(self) for _ in range(size)]
        for conn in self.connections:
            self._queue.put_nowait(conn)

    def put_back(self, conn: _Conn | None) -> None:
        self._queue.put_nowait(conn)

    @property
    def all_free(self) -> bool:
        return self._queue.qsize() == self._size

    def get_max_size(self) -> int:
        return self._size

    def get_size(self) -> int:
        return len(self._live)

    def get_idle_size(self) -> int:
        return sum(conn is not None for conn in self._queue._queue)  # type: ignore[attr-defined]

    async def open(self, timeout: float | None) -> _Conn:
        async with asyncio.timeout(timeout):
            conn = await self._queue.get()
            if conn is None:
                try:
                    if self.openings_are_silent:
                        try:
                            await asyncio.Event().wait()
                        finally:  # asyncpg closes it, which waits without limit, until it is cancelled once more
                            await asyncio.Event().wait()
                    await asyncio.sleep(self.open_seconds)
                except asyncio.CancelledError:
                    self.put_back(None)
                    raise
                self.opened += 1
                conn = _Conn(self)
            return conn

    def acquire(self, *, timeout: float | None = None) -> _Acquire:
        return _Acquire(self, timeout)

    async def release(self, conn: _Conn, *, timeout: float | None = None) -> None:
        task = asyncio.create_task(self._release(conn, timeout))
        self.releasing.add(task)
        await asyncio.shield(task)

    async def _release(self, conn: _Conn, timeout: float | None) -> None:
        if conn.closed:
            return
        try:
            async with asyncio.timeout(timeout):
                if conn.silent:
                    await asyncio.Event().wait()
                self.resets += 1
                await asyncio.sleep(self.reset_seconds)
        except TimeoutError:
            conn.terminate()
            raise
        self.put_back(conn)

    def silence(self) -> None:
        for conn in self.connections:
            conn.silent = True

    async def drop(self, count: int) -> None:
        """Close ``count`` connections: their empty places are the next ones to be taken."""
        for conn in [await self.acquire() for _ in range(count)]:
            conn.terminate()


async def _within(call: Awaitable[Any], seconds: float = BOUND) -> Any:
    """The result or the error of ``call``; it fails when that hangs."""
    task = asyncio.ensure_future(call)
    done, _ = await asyncio.wait({task}, timeout=seconds)
    assert done, f"still waiting after {seconds} s"
    return task.result()


async def _until(condition: Callable[[], Any]) -> None:
    async with asyncio.timeout(BOUND):
        while not condition():
            await asyncio.sleep(0.005)


@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch, _short_limits: None) -> Callable[[Coroutine[Any, Any, Any]], Any]:
    """Runs a coroutine from second 0 and with the limits of production."""
    for name, seconds in _REAL.items():
        monkeypatch.setattr(stores, name, seconds, raising=False)

    async def without_leftovers(main: Coroutine[Any, Any, Any]) -> Any:
        try:
            return await main
        finally:
            while left := asyncio.all_tasks() - {asyncio.current_task()}:
                for task in left:
                    task.cancel()
                await asyncio.wait(left, timeout=0.02)

    def run_it(main: Coroutine[Any, Any, Any]) -> Any:
        with asyncio.Runner(loop_factory=_VirtualTime) as runner:
            return runner.run(without_leftovers(main))

    return run_it


def _crisis() -> CrisisDetectedEvent:
    return CrisisDetectedEvent(user_id=uuid4(), session_id=uuid4(), crisis_level=CrisisLevel.CRITICAL,
                               trigger_indicators=["synthetic_indicator"], detection_layer=1,
                               confidence=Decimal("0.9"), escalation_action="page_on_call")


def _outbox_row(event: CrisisDetectedEvent) -> dict[str, Any]:
    record = OutboxRecord.from_event(event, "test.f1")
    return {**record.model_dump(), "source_service": SERVICE, "status": "PUBLISHING", "claimed_at": datetime.now(UTC)}


def _dlq_record() -> DeadLetterRecord:
    event = _crisis()
    return DeadLetterRecord(original_topic="test.f1", dlq_topic="test.f1.dlq", original_event=event.to_dict(),
                            event_type=event.event_type, event_id=event.metadata.event_id, user_id=event.user_id,
                            consumer_group="g-f1", error_message="synthetic", error_type="RuntimeError")


# Every public coroutine of the three stores. ``test_every_store_method_is_covered`` keeps the list complete.
CALLS: dict[tuple[type, str], Callable[[Any], Awaitable[Any]]] = {
    (PostgresOutboxStore, "ensure_table"): lambda s: s.ensure_table(),
    (PostgresOutboxStore, "save"): lambda s: s.save(OutboxRecord.from_event(_crisis(), "test.f1")),
    (PostgresOutboxStore, "get_pending"): lambda s: s.get_pending(),
    (PostgresOutboxStore, "pending_stats"): lambda s: s.pending_stats(),
    (PostgresOutboxStore, "mark_published"): lambda s: s.mark_published(uuid4()),
    (PostgresOutboxStore, "reset_to_pending"): lambda s: s.reset_to_pending(uuid4()),
    (PostgresOutboxStore, "mark_failed"): lambda s: s.mark_failed(uuid4(), "RuntimeError"),
    (PostgresOutboxStore, "increment_retry"): lambda s: s.increment_retry(uuid4()),
    (PostgresOutboxStore, "delete_for_user"): lambda s: s.delete_for_user(
        uuid4(), keep_event_types=(), keep_unsent_event_types=()),
    (PostgresOutboxStore, "count_unsent_for_user"): lambda s: s.count_unsent_for_user(uuid4(), ()),
    (PostgresOutboxStore, "purge_published"): lambda s: s.purge_published(timedelta(days=7)),
    (PostgresOutboxStore, "purge_failed"): lambda s: s.purge_failed(timedelta(days=30)),
    (PostgresOutboxStore, "count_failed_without_dead_letter"): lambda s: s.count_failed_without_dead_letter(),
    (PostgresIdempotencyStore, "ensure_table"): lambda s: s.ensure_table(),
    (PostgresIdempotencyStore, "mark_processed"): lambda s: s.mark_processed(uuid4(), "g-f1"),
    (PostgresIdempotencyStore, "was_processed"): lambda s: s.was_processed(uuid4(), "g-f1"),
    (PostgresIdempotencyStore, "purge"): lambda s: s.purge(["g-f1"], timedelta(days=30)),
    (PostgresDLQStore, "ensure_table"): lambda s: s.ensure_table(),
    (PostgresDLQStore, "save"): lambda s: s.save(_dlq_record()),
    (PostgresDLQStore, "get"): lambda s: s.get(uuid4()),
    (PostgresDLQStore, "get_retriable"): lambda s: s.get_retriable(),
    (PostgresDLQStore, "get_by_topic"): lambda s: s.get_by_topic("test.f1.dlq"),
    (PostgresDLQStore, "mark_resolved"): lambda s: s.mark_resolved(uuid4()),
    (PostgresDLQStore, "delete"): lambda s: s.delete(uuid4()),
    (PostgresDLQStore, "count_by_topic"): lambda s: s.count_by_topic(),
    (PostgresDLQStore, "count_unresolved"): lambda s: s.count_unresolved(),
    (PostgresDLQStore, "claim_redrivable"): lambda s: s.claim_redrivable(["g-f1"], 10, 60.0),
    (PostgresDLQStore, "record_redrive_failure"): lambda s: s.record_redrive_failure(uuid4(), "x", None, False),
    (PostgresDLQStore, "release_redrivable"): lambda s: s.release_redrivable([_dlq_record()]),
    (PostgresDLQStore, "count_unresolved_by_group"): lambda s: s.count_unresolved_by_group(["g-f1"]),
    (PostgresDLQStore, "delete_for_user"): lambda s: s.delete_for_user(
        uuid4(), ["g-f1"], keep_event_types=(), keep_unresolved_event_types=()),
    (PostgresDLQStore, "count_unresolved_for_user"): lambda s: s.count_unresolved_for_user(uuid4(), ["g-f1"], ()),
    (PostgresDLQStore, "purge_resolved"): lambda s: s.purge_resolved(["g-f1"], timedelta(days=30)),
}
_ANSWERS_WITH_A_ROW = {"pending_stats": {"pending": 0, "oldest_seconds": 0.0}, "increment_retry": {"retry_count": 1},
                       "count_unresolved": {"cnt": 0}, "count_unsent_for_user": {"cnt": 0},
                       "count_failed_without_dead_letter": {"cnt": 0}, "count_unresolved_for_user": {"cnt": 0}}
every_method = pytest.mark.parametrize(
    ("cls", "method"), CALLS, ids=[f"{cls.__name__}.{method}" for cls, method in CALLS])


def _store(cls: type, pool: _Pool) -> Any:
    return cls(pool, source_service=SERVICE) if cls is PostgresOutboxStore else cls(pool)


def test_every_store_method_is_covered():
    assert set(CALLS) == {
        (cls, name) for cls in (PostgresOutboxStore, PostgresIdempotencyStore, PostgresDLQStore)
        for name, member in vars(cls).items() if inspect.iscoroutinefunction(member) and not name.startswith("_")}


# --- 1. every method is bounded, and drops the silent connection ------------------------------------------------------


@every_method
async def test_a_silent_connection_fails_the_call_in_time_and_leaves_the_pool(cls, method):
    pool = _Pool(row=_ANSWERS_WITH_A_ROW.get(method))
    pool.silence()
    store, call = _store(cls, pool), CALLS[cls, method]
    with pytest.raises(TimeoutError):
        await _within(call(store))
    assert pool.dropped == pool.connections and pool.all_free
    await _within(call(store))  # the pool's one place holds a new connection


@every_method
async def test_a_connection_that_goes_silent_after_its_answer_does_not_undo_the_answer(cls, method):
    """The statement is committed. An error now would send an event twice, or leave a claim until it is stale."""
    pool = _Pool(row=_ANSWERS_WITH_A_ROW.get(method))
    pool.connections[0].silent_after = 1
    with structlog.testing.capture_logs() as logs:
        await _within(CALLS[cls, method](_store(cls, pool)))
        await _until(lambda: any(e["event"] == "event_store_connection_dropped" for e in logs))
        await _until(lambda: pool.dropped == pool.connections and pool.all_free)
    (line,) = (e for e in logs if e["event"] == "event_store_connection_dropped")
    assert line["log_level"] == "warning" and line["error_type"] == "TimeoutError"


async def test_a_claim_whose_connection_goes_silent_after_the_answer_still_hands_out_its_rows():
    pool, event = _Pool(), _crisis()
    pool.rows, pool.connections[0].silent_after = [_outbox_row(event)], 1
    (record,) = await _within(PostgresOutboxStore(pool, source_service=SERVICE).get_pending())
    assert record.event_id == event.metadata.event_id


async def test_a_pool_without_a_free_connection_fails_the_call_in_time():
    pool = _Pool()
    held = await pool.acquire()
    store = PostgresOutboxStore(pool, source_service=SERVICE)
    with pytest.raises(TimeoutError):
        await _within(store.get_pending())
    await pool.release(held)
    assert await _within(store.get_pending()) == [] and pool.dropped == []


@every_method
async def test_a_call_waits_for_a_busy_pool_as_long_as_its_kind_may(cls, method):
    """MVP-353: a read for the metrics waits less than a call that moves an event."""
    pool = _Pool()
    await pool.acquire()
    started = _now()
    with pytest.raises(TimeoutError):
        await _within(CALLS[cls, method](_store(cls, pool)))
    waited = _now() - started
    if method in ("pending_stats", "count_unresolved_by_group"):
        assert METRICS_ACQUIRE * 0.9 <= waited < ACQUIRE * 0.9
    else:
        assert waited >= ACQUIRE * 0.9


async def test_a_slow_answer_within_the_limit_is_not_cut_off():
    pool = _Pool()
    pool.query_seconds = QUERY * 0.7
    store = PostgresOutboxStore(pool, source_service=SERVICE)
    for _ in range(3):  # each call has its own limit
        assert await _within(store.mark_published(uuid4())) is True
    assert pool.dropped == []


async def test_a_query_error_is_raised_as_it_is_and_keeps_the_connection():
    class _RefusedError(Exception):
        pass

    async def refuse(sql: str, *args: Any) -> None:
        raise _RefusedError

    pool = _Pool()
    pool.connections[0].execute = refuse  # type: ignore[method-assign]
    with pytest.raises(_RefusedError):
        await _within(PostgresOutboxStore(pool, source_service=SERVICE).mark_published(uuid4()))
    assert pool.all_free and pool.dropped == []


# --- a slow database is not a silent one ------------------------------------------------------------------------------


@every_method
async def test_a_slow_reset_after_an_answer_keeps_the_connection_and_does_not_hold_the_caller(cls, method):
    """asyncpg resets a connection at every release. A database that answers that late is slow, not silent."""
    pool = _Pool(row=_ANSWERS_WITH_A_ROW.get(method))
    pool.reset_seconds = (RELEASE + 0.1 + RESET) / 2
    started = _now()
    await _within(CALLS[cls, method](_store(cls, pool)))
    assert _now() - started < pool.reset_seconds
    await _until(lambda: pool.all_free)
    assert pool.dropped == []


async def test_a_slow_reset_after_a_query_error_keeps_the_connection():
    async def refuse(sql: str, *args: Any) -> None:
        raise ValueError

    pool = _Pool()
    pool.reset_seconds = (RELEASE + 0.1 + RESET) / 2
    pool.connections[0].execute = refuse  # type: ignore[method-assign]
    with pytest.raises(ValueError):
        await _within(PostgresOutboxStore(pool, source_service=SERVICE).mark_published(uuid4()))
    await _until(lambda: pool.all_free)
    assert pool.dropped == []


@pytest.mark.parametrize("empty", [1, 2, 4])
async def test_empty_places_do_not_hide_the_live_connections_below_them(empty):
    """The pool hands out the place released last. Opening a connection there can take longer than a call may."""
    pool = _Pool(5)
    await pool.drop(empty)
    pool.open_seconds = ACQUIRE * 2
    store = PostgresOutboxStore(pool, source_service=SERVICE)
    for _ in range(3):
        assert await _within(store.mark_published(uuid4())) is True
    # The places are filled in the background, except the last of several, which stays free for a new attempt.
    await _until(lambda: pool.all_free and pool.opened == max(empty - 1, 1))
    assert len(pool.dropped) == empty


async def test_a_connection_that_becomes_free_while_the_call_opens_another_one_is_used():
    pool = _Pool(2)
    held = await pool.acquire()
    await pool.drop(1)
    pool.open_seconds = ACQUIRE * 2
    call = asyncio.create_task(PostgresOutboxStore(pool, source_service=SERVICE).mark_published(uuid4()))
    await asyncio.sleep(SPARE_AFTER + 0.03)
    await pool.release(held)
    assert await _within(call) is True


@pytest.mark.parametrize("given_up", ["timeout", "cancelled"])
async def test_a_connection_that_opens_too_late_for_its_call_serves_the_next_one(given_up):
    pool = _Pool()
    await pool.drop(1)
    pool.open_seconds = ACQUIRE * 1.5
    pool.reset_seconds = (RELEASE + 0.1 + RESET) / 2  # slow, not silent
    store = PostgresOutboxStore(pool, source_service=SERVICE)
    call = asyncio.create_task(store.mark_published(uuid4()))
    if given_up == "cancelled":
        await asyncio.sleep(0.02)
        call.cancel()
    with pytest.raises(TimeoutError if given_up == "timeout" else asyncio.CancelledError):
        await _within(call)
    await _until(lambda: pool.all_free)
    assert await _within(store.mark_published(uuid4())) is True and pool.opened == 1


async def test_a_normal_opening_is_waited_for_and_takes_no_second_connection():
    """The live connections of a pool may all be silent: the new one is the better choice, if it comes soon."""
    pool = _Pool(3)
    await pool.drop(1)
    pool.silence()
    pool.open_seconds = SPARE_AFTER / 3
    assert await _within(PostgresOutboxStore(pool, source_service=SERVICE).mark_published(uuid4())) is True
    assert pool.opened == 1 and pool.resets == 1


async def test_calls_that_gave_up_waiting_for_a_busy_pool_do_not_queue_for_it():
    pool = _Pool()
    held = await pool.acquire()
    store = PostgresOutboxStore(pool, source_service=SERVICE)
    results = await _within(asyncio.gather(*(store.get_pending() for _ in range(10)), return_exceptions=True))
    assert [type(r) for r in results] == [TimeoutError] * 10
    await pool.release(held)
    await asyncio.sleep(0.05)
    assert pool.all_free and pool.resets == 1


@pytest.mark.parametrize("size", [1, 2, 5])
async def test_openings_that_went_silent_do_not_take_every_place(size):
    """A frozen host accepts connections and does not answer. When it is back, the old attempts hang on."""
    pool = _Pool(size)
    await pool.drop(size)
    pool.openings_are_silent = True
    store = PostgresOutboxStore(pool, source_service=SERVICE)
    results = await _within(asyncio.gather(*(store.get_pending() for _ in range(size * 2)), return_exceptions=True))
    assert [type(r) for r in results] == [TimeoutError] * size * 2
    pool.openings_are_silent = False
    assert await _within(store.get_pending(), ACQUIRE + 0.1) == []


async def _hold_an_opening(pool: _Pool) -> None:
    """As a repository does: without a limit, so the place is taken until asyncpg gives the connection up."""
    async with pool.acquire():
        pass


@pytest.mark.parametrize(("size", "others"), [(1, 0), (2, 1), (5, 1), (5, 4), (5, 7)])
async def test_openings_nobody_waits_for_give_way_to_a_call_when_others_use_the_pool_too(size, others):
    """The host is back, and all places are taken by openings that began before. The next call may not fail."""
    pool = _Pool(size)
    await pool.drop(size)
    pool.openings_are_silent = True
    store = PostgresOutboxStore(pool, source_service=SERVICE)
    given_up = [asyncio.create_task(store.get_pending()) for _ in range(max(size - others, 1))]
    await asyncio.sleep(0.02)
    hanging = [asyncio.create_task(_hold_an_opening(pool)) for _ in range(others)]
    results = await _within(asyncio.gather(*given_up, return_exceptions=True))
    assert [type(r) for r in results] == [TimeoutError] * len(given_up)
    pool.openings_are_silent = False
    assert await _within(store.get_pending(), ACQUIRE + 0.1) == []
    # Who queues ahead of the call is served as well.
    assert sum(not task.done() for task in hanging) == min(others, size - 1)


@pytest.mark.parametrize("given_up_after", [0.02, SPARE_AFTER * 1.5])
async def test_an_opening_given_up_early_gives_way_to_the_next_call(given_up_after):
    """A caller with a shorter limit leaves an opening that is still young when the next call begins."""
    pool = _Pool()
    await pool.drop(1)
    pool.openings_are_silent = True
    store = PostgresOutboxStore(pool, source_service=SERVICE)
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(given_up_after):
            await store.get_pending()
    pool.openings_are_silent = False
    assert await _within(store.get_pending(), ACQUIRE + 0.1) == []


def test_after_a_long_outage_the_next_call_works_in_a_pool_of_one(run):
    """Each call of the outage replaced the opening of the one before. That must not make the last one too young."""

    async def main() -> None:
        pool = _Pool()
        await pool.drop(1)
        pool.openings_are_silent = True
        store = PostgresOutboxStore(pool, source_service=SERVICE)
        for calls in range(1, 6):
            with pytest.raises(TimeoutError):
                await _within(store.get_pending(), 11)
            assert pool.opened == 0, calls
        pool.openings_are_silent = False
        assert await _within(store.get_pending(), 11) == []

    run(main())


async def test_a_slow_opening_is_not_given_up_for_the_calls_that_wait_for_its_place():
    """Slow, not silent: it takes longer than a call may wait. Begun again for each call, it would never end."""
    pool = _Pool()
    await pool.drop(1)
    pool.open_seconds = ACQUIRE * 1.17  # as 11.7 s to 10 s: nine answers of 1.3 s
    store = PostgresOutboxStore(pool, source_service=SERVICE)
    calls = []
    for _ in range(12):
        calls.append(asyncio.create_task(store.mark_published(uuid4())))
        await asyncio.sleep(ACQUIRE / 10)
    results = await _within(asyncio.gather(*calls, return_exceptions=True))
    assert pool.opened == 1 and results[-6:] == [True] * 6


async def test_a_very_slow_opening_goes_on_while_calls_find_a_place_of_their_own():
    pool = _Pool(5)
    await pool.drop(5)
    pool.open_seconds = ACQUIRE * 3.5
    store = PostgresOutboxStore(pool, source_service=SERVICE)
    started, results = _now(), []
    while _now() - started < pool.open_seconds:
        results += await _within(asyncio.gather(store.mark_published(uuid4()), return_exceptions=True))
    assert [type(r) for r in results[:-1]] == [TimeoutError] * 3 and results[-1] is True


def _kept_openings(pool: _Pool) -> int:
    return sum(opening.pool is pool and not opening.cancelled for opening in stores._openings.values())


async def test_the_age_of_an_opening_does_not_count_the_time_its_call_queued():
    pool = _Pool()
    held = await pool.acquire()
    pool.open_seconds = ACQUIRE
    store = PostgresOutboxStore(pool, source_service=SERVICE)
    first = asyncio.create_task(store.mark_published(uuid4()))
    await asyncio.sleep(ACQUIRE * 0.7)
    held.terminate()  # the first call begins to open a connection, and gives up soon after
    await asyncio.sleep(ACQUIRE * 0.15)
    second = asyncio.create_task(store.mark_published(uuid4()))
    with pytest.raises(TimeoutError):
        await _within(first)
    assert await _within(second) is True and pool.opened == 1


async def test_a_call_takes_back_one_place_and_not_every_one():
    """asyncpg can need a second cancellation to give a place back. Meanwhile the other openings go on."""
    pool = _Pool(3)
    await pool.drop(3)
    pool.openings_are_silent = True
    store = PostgresOutboxStore(pool, source_service=SERVICE)
    calls = [asyncio.create_task(store.get_pending()) for _ in range(2)]
    await _within(asyncio.gather(*calls, return_exceptions=True))
    assert _kept_openings(pool) == 2
    hanging = asyncio.create_task(_hold_an_opening(pool))  # takes the last place
    await asyncio.sleep(0.02)
    pool.openings_are_silent = False
    assert await _within(store.get_pending(), ACQUIRE + 0.1) == []
    assert _kept_openings(pool) == 1 and not hanging.done()


async def test_openings_give_their_places_to_the_calls_that_queue_when_their_own_calls_end():
    pool = _Pool(3)
    await pool.drop(3)
    pool.open_seconds = BOUND
    store = PostgresOutboxStore(pool, source_service=SERVICE)
    calls = [asyncio.create_task(store.get_pending()) for _ in range(3)]
    await asyncio.sleep(ACQUIRE / 2)
    queued = [asyncio.create_task(store.get_pending()) for _ in range(2)]
    await asyncio.sleep(0.02)
    pool.open_seconds = 0.0
    results = await _within(asyncio.gather(*calls, return_exceptions=True))
    assert [type(r) for r in results] == [TimeoutError] * 3 and _kept_openings(pool) == 1
    assert await _within(asyncio.gather(*queued)) == [[], []]


async def test_an_attempt_that_only_queues_is_not_kept_although_the_pool_has_empty_places():
    """Others are opening a connection there. Kept, it would be served before the calls somebody waits for."""
    pool = _Pool(3)
    await pool.drop(3)
    pool.openings_are_silent = True
    hanging = [asyncio.create_task(_hold_an_opening(pool)) for _ in range(3)]
    await asyncio.sleep(0.02)
    store = PostgresOutboxStore(pool, source_service=SERVICE)
    for _ in range(2):
        with pytest.raises(TimeoutError):
            await _within(store.get_pending())
    await asyncio.sleep(0.02)
    assert not pool._queue._getters and not any(task.done() for task in hanging)  # type: ignore[attr-defined]


async def test_a_pool_that_does_not_show_its_queue_keeps_no_opening():
    """asyncpg can change what is not public. Then an opening ends with its call: slower to recover, never blocked."""

    class _Closed:
        def __init__(self, pool: _Pool) -> None:
            self.acquire, self.release, self.get_idle_size = pool.acquire, pool.release, pool.get_idle_size
            self.get_size, self.get_max_size = pool.get_size, pool.get_max_size

    pool = _Pool(2)
    await pool.drop(2)
    pool.openings_are_silent = True
    store = PostgresOutboxStore(_Closed(pool), source_service=SERVICE)
    results = await _within(asyncio.gather(*(store.get_pending() for _ in range(2)), return_exceptions=True))
    assert [type(r) for r in results] == [TimeoutError] * 2
    await _until(lambda: pool.all_free)


async def test_the_pool_of_asyncpg_shows_its_queue_and_a_kept_opening_gives_way():
    """The real pool, without a database: this fails when an upgrade of asyncpg changes what the stores look at."""
    opening = 0

    async def connect(*args: Any, **kwargs: Any) -> Any:
        nonlocal opening
        opening += 1
        try:
            await asyncio.Event().wait()
        finally:
            opening -= 1

    pool = await asyncpg.create_pool(connect=connect, min_size=0, max_size=2)
    store = PostgresOutboxStore(pool, source_service=SERVICE)
    other = asyncio.create_task(pool.acquire(timeout=BOUND * 5).__aenter__())
    await asyncio.sleep(0.01)
    with pytest.raises(TimeoutError):
        await _within(store.get_pending())
    assert opening == 2  # one is of the call that gave up
    (kept,) = (a for a in stores._openings if not a.done())
    with pytest.raises(TimeoutError):
        await _within(store.get_pending())
    assert kept.cancelled() and opening == 2
    other.cancel()


# --- with the limits of production ------------------------------------------------------------------------------------


async def _calls_after_an_outage(size: int, *, gap: float, answer: float, outage: float, seconds: float,
                                 one_by_one: bool = False) -> list[tuple[float, float, bool]]:
    """No open connection, and a silent host for ``outage`` seconds. Then it answers, each time after ``answer`` s.

    Calls go on all the time: one each ``gap`` seconds, or ``gap`` seconds after the last one ended. The result has
    those that began after the return: begin and end, in seconds since then, and whether the call worked.
    """
    loop = asyncio.get_running_loop()
    pool = _Pool(size)
    await pool.drop(size)
    pool.openings_are_silent = True
    pool.query_seconds = pool.reset_seconds = answer
    pool.open_seconds = answer * 9
    store = PostgresOutboxStore(pool, source_service=SERVICE)
    calls: list[tuple[float, float, bool]] = []

    async def call() -> None:
        began = loop.time() - outage
        works = False
        try:
            works = await store.mark_published(uuid4())
        except TimeoutError:
            pass
        calls.append((began, loop.time() - outage, works))

    running = []
    loop.call_at(outage, setattr, pool, "openings_are_silent", False)
    while loop.time() < outage + seconds:
        running.append(asyncio.ensure_future(call()))
        if one_by_one:
            await running[-1]
        await asyncio.sleep(gap)
    await asyncio.gather(*running)
    return [call for call in calls if call[0] >= 0]


@pytest.mark.parametrize("one_by_one", [False, True], ids=["overlapping", "one-by-one"])
@pytest.mark.parametrize(("size", "gap", "answer"), [
    (1, 0.5, 1.0), (1, 0.5, 1.3), (1, 1, 1.3), (2, 1, 1.1), (2, 1, 1.3), (2, 2, 1.3), (5, 1, 1.3),
    (8, 0.5, 1.2), (8, 0.5, 1.3), (20, 0.3, 1.3)])
def test_a_slow_database_gets_a_connection_after_an_outage_that_took_every_place(run, size, gap, answer, one_by_one):
    """An opening takes longer than a call may wait. Each call may not cancel what the call before it began."""
    # One caller alone never queues in a pool of two: it takes back nothing, and the hung opening has its 60 s.
    bound = 85 if one_by_one and size == 2 else 45
    for outage in range(50, 63, 4):
        calls = run(_calls_after_an_outage(size, gap=gap, answer=answer, outage=outage,
                                           seconds=bound, one_by_one=one_by_one))
        first = min((end for _, end, works in calls if works), default=None)
        assert first is not None and first < bound, f"outage of {outage} s, first success after {first} s"


@pytest.mark.parametrize("gap", [0, 0.01, 0.5, 1, 3])
@pytest.mark.parametrize("size", [1, 2])
def test_a_fast_database_serves_the_first_call_after_an_outage_of_any_length(run, size, gap):
    """A caller that goes on through the outage, as the poller does. The last hung opening may not cost a call."""
    for outage in range(40, 80):
        calls = run(_calls_after_an_outage(size, gap=gap, answer=0.05, outage=outage, seconds=15, one_by_one=True))
        assert calls and all(works for _, _, works in calls), f"outage of {outage} s"


def test_two_pools_recover_from_an_outage_without_waiting_for_each_other(run):
    """A process can have a pool for each database. What one of them cancelled says nothing about the other."""

    async def main(outage: float) -> list[Any]:
        one = _calls_after_an_outage(1, gap=0.5, answer=0.05, outage=outage, seconds=15, one_by_one=True)
        other = _calls_after_an_outage(1, gap=0.5, answer=0.05, outage=outage, seconds=15, one_by_one=True)
        return [call for calls in await asyncio.gather(one, other) for call in calls]

    for outage in range(40, 80, 2):
        assert all(works for _, _, works in run(main(outage))), f"outage of {outage} s"


@pytest.mark.parametrize("opening", [10.5, 11.7, 12.9])
@pytest.mark.parametrize("gap", [0.01, 0.5, 2.0])
def test_a_slow_opening_ends_although_a_caller_with_a_short_limit_began_it(run, opening, gap):
    """The metrics give up after 3 s, so their opening is still young when the next calls reach their end."""

    async def main() -> tuple[list[bool], int]:
        pool = _Pool(row={"pending": 0, "oldest_seconds": 0.0})
        await pool.drop(1)
        pool.open_seconds = opening
        store = PostgresOutboxStore(pool, source_service=SERVICE)
        with pytest.raises(TimeoutError):
            await store.pending_stats()
        results = []
        for _ in range(6):
            await asyncio.sleep(gap)
            results.append(await asyncio.gather(store.mark_published(uuid4()), return_exceptions=True) == [True])
        return results, pool.opened

    results, opened = run(main())
    assert results[2:] == [True] * 4 and opened == 1


def test_a_hung_opening_gives_its_place_back_by_itself_after_its_limit(run):
    """No store call comes that could take the place back. Without the limit it is held for as long as TCP waits."""

    async def main() -> None:
        pool = _Pool(2)
        await pool.drop(2)
        pool.openings_are_silent = True
        store = PostgresOutboxStore(pool, source_service=SERVICE)
        with pytest.raises(TimeoutError):
            await store.get_pending()
        pool.openings_are_silent = False
        await asyncio.sleep(45)  # at 55 s
        assert _kept_openings(pool) == 1 and not pool.all_free
        await asyncio.sleep(6)  # the limit of 60 s, and the second cancellation
        assert _kept_openings(pool) == 0 and pool.all_free

    run(main())


def test_a_waiting_call_takes_the_place_of_an_opening_that_was_left_after_the_call_began(run):
    """It may be a slow one until it is 13 s old. Then the call takes the place, and need not fail for the next."""

    async def main() -> None:
        loop = asyncio.get_running_loop()
        pool = _Pool()
        await pool.drop(1)
        pool.openings_are_silent = True
        store = PostgresOutboxStore(pool, source_service=SERVICE)
        first = asyncio.create_task(store.get_pending())
        await asyncio.sleep(5)
        waiting = asyncio.create_task(store.get_pending())
        with pytest.raises(TimeoutError):
            await first
        pool.openings_are_silent = False
        await asyncio.sleep(2.5)  # past the last chance of the call, which is not meant for this opening
        assert _kept_openings(pool) == 1
        assert await waiting == [] and 13 <= loop.time() < 14

    run(main())


def test_openings_are_taken_back_one_at_a_time_and_each_is_cancelled_with_time_to_end(run):
    """A cancelled opening can need a second cancellation to give its place back. Until then the others go on."""

    async def main() -> None:
        pool = _Pool(3)
        await pool.drop(3)
        pool.openings_are_silent = True
        store = PostgresOutboxStore(pool, source_service=SERVICE)
        await asyncio.gather(*(store.get_pending() for _ in range(2)), return_exceptions=True)
        kept = [(a, o) for a, o in stores._openings.items() if o.pool is pool]
        assert len(kept) == 2
        hanging = asyncio.create_task(_hold_an_opening(pool))  # takes the last place
        await asyncio.sleep(0.01)
        waiting = asyncio.create_task(store.get_pending())
        pool.openings_are_silent = False
        await asyncio.sleep(3.4)  # both openings are older than 13 s now, and the call has cancelled one
        assert not waiting.done()
        assert [(o.cancelled, a.cancelling()) for a, o in kept] == [(True, 1), (False, 0)]
        assert await waiting == [] and not hanging.done()
        assert [o.cancelled for _, o in kept] == [True, False]

    run(main())


# --- asyncpg's own limits do not cover everything ---------------------------------------------------------------------


async def test_an_acquire_that_ignores_its_limit_is_left_behind():
    """asyncpg closes a connection that fails in its ``init``, and that close waits without limit if it is silent."""
    pool, late = _Pool(), asyncio.Event()

    async def stuck(timeout: float | None) -> _Conn:
        while not late.is_set():
            try:
                await late.wait()
            except asyncio.CancelledError:
                pass
        return await pool._queue.get() or _Conn(pool)

    pool.open = stuck  # type: ignore[method-assign]
    store = PostgresOutboxStore(pool, source_service=SERVICE)
    try:
        with pytest.raises(TimeoutError):
            await _within(store.get_pending())
        call = asyncio.create_task(store.get_pending())
        await asyncio.sleep(0.02)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await _within(call)
    finally:
        late.set()
    await asyncio.sleep(0.05)
    assert pool.all_free  # a connection that arrives late goes back


async def test_a_release_that_ignores_its_limit_is_left_behind_and_the_connection_is_closed():
    """asyncpg closes a connection after ``max_queries``, and that close waits for a cancelled query without limit."""
    pool = _Pool()
    pool.silence()

    async def stuck(conn: _Conn, *, timeout: float | None = None) -> None:
        await asyncio.shield(asyncio.create_task(asyncio.Event().wait()))

    pool.release = stuck  # type: ignore[method-assign]
    with pytest.raises(TimeoutError):
        await _within(PostgresOutboxStore(pool, source_service=SERVICE).mark_published(uuid4()))
    assert pool.dropped == pool.connections and pool.all_free


async def test_a_call_cancelled_during_such_a_release_still_has_its_connection_closed():
    """Only the caller is cancelled. The release goes on under its own limit, or the place in the pool is lost."""
    pool, releasing = _Pool(), asyncio.Event()

    async def stuck(conn: _Conn, *, timeout: float | None = None) -> None:
        releasing.set()
        await asyncio.shield(asyncio.create_task(asyncio.Event().wait()))

    pool.release = stuck  # type: ignore[method-assign]
    call = asyncio.create_task(PostgresOutboxStore(pool, source_service=SERVICE).mark_published(uuid4()))
    await _within(releasing.wait())
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await _within(call)
    await _until(lambda: pool.dropped == pool.connections and pool.all_free)


# --- 4. a cancelled call stays cancelled ------------------------------------------------------------------------------


@every_method
async def test_a_cancelled_call_ends_at_once_as_cancelled_and_still_drops_the_connection(cls, method, monkeypatch):
    # The connection did not answer, so the short limit of a release applies, not the one of a reset.
    monkeypatch.setattr(stores, "_RESET_TIMEOUT_SECONDS", BOUND * 5, raising=False)
    pool = _Pool()
    pool.silence()
    call = asyncio.ensure_future(CALLS[cls, method](_store(cls, pool)))
    await asyncio.sleep(0.02)  # in the query
    started = _now()
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await _within(call)
    assert _now() - started < RELEASE  # the caller's own limit does not wait for the release
    await _until(lambda: pool.dropped == pool.connections and pool.all_free)


@pytest.mark.parametrize("silent_after", [None, 1], ids=["after-a-timeout", "after-an-answer"])
async def test_a_call_cancelled_during_the_release_stays_cancelled(silent_after, monkeypatch):
    monkeypatch.setattr(stores, "STORE_RELEASE_TIMEOUT_SECONDS", 0.5, raising=False)
    pool = _Pool()
    if silent_after is None:
        pool.silence()
    pool.connections[0].silent_after = silent_after
    call = asyncio.create_task(PostgresOutboxStore(pool, source_service=SERVICE).mark_published(uuid4()))
    await _until(lambda: pool.releasing)
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await _within(call)
    assert call.cancelled()
    await _until(lambda: pool.dropped == pool.connections and pool.all_free)


async def test_a_release_that_raises_cancelled_error_by_itself_does_not_cancel_the_call():
    pool = _Pool()

    async def broken(conn: _Conn, *, timeout: float | None = None) -> None:
        raise asyncio.CancelledError

    pool.release = broken  # type: ignore[method-assign]
    assert await _within(PostgresOutboxStore(pool, source_service=SERVICE).mark_published(uuid4())) is True
    assert pool.dropped == pool.connections


async def test_the_limit_of_the_caller_keeps_its_form():
    """The reaper bounds each write at 5 s, under the store's own limit."""
    pool = _Pool()
    pool.silence()

    async def write() -> None:
        async with asyncio.timeout(0.05):
            await PostgresDLQStore(pool).mark_resolved(uuid4())

    started = _now()
    with pytest.raises(TimeoutError):
        await _within(write())
    assert _now() - started < 0.05 + RELEASE


# --- 2. the poller, the reaper and the consumer go on -----------------------------------------------------------------


async def test_a_poller_counts_the_failed_flush_backs_off_and_goes_on_with_another_connection():
    pool = _Pool(2)
    pool.new_are_silent = True  # the first new connection is no better
    pool.silence()
    producer, event = MockKafkaProducerAdapter(), _crisis()
    publisher = EventPublisher(producer, PostgresOutboxStore(pool, source_service=SERVICE))
    await producer.start()
    publisher._started = publisher._connected = True
    poller = OutboxPoller(publisher, poll_interval_ms=10)
    with structlog.testing.capture_logs() as logs:
        await poller.start()
        try:
            await _until(lambda: poller.consecutive_failures == 2)
            pool.new_are_silent, pool.rows = False, [_outbox_row(event)]
            await _until(lambda: producer.get_messages() and poller.consecutive_failures == 0)
        finally:
            pool.rows = []
            await _within(poller.stop())
    errors = [e for e in logs if e["event"] == "Outbox poll error"]
    assert [e["error_type"] for e in errors] == ["TimeoutError"]
    assert producer.get_messages()[0][2]["metadata"]["event_id"] == str(event.metadata.event_id)


async def test_a_stopping_poller_does_not_wait_for_a_silent_claim(monkeypatch):
    monkeypatch.setattr(stores, "STORE_QUERY_TIMEOUT_SECONDS", 60.0, raising=False)
    monkeypatch.setattr(publisher_module, "CLAIM_RELEASE_TIMEOUT_SECONDS", 0.1)
    pool = _Pool()
    pool.silence()
    publisher = EventPublisher(MockKafkaProducerAdapter(), PostgresOutboxStore(pool, source_service=SERVICE))
    publisher._started = publisher._connected = True
    poller = OutboxPoller(publisher, poll_interval_ms=10, stop_timeout_seconds=0.05)
    await poller.start()
    await asyncio.sleep(0.02)
    await _within(poller.stop())
    assert poller._task.done()


async def test_a_reaper_run_fails_in_time_and_the_next_one_works():
    pool = _Pool()
    pool.silence()

    async def handler(event: Any) -> None:
        raise AssertionError("nothing is due")

    reaper = DLQReaper(PostgresDLQStore(pool), handlers={"g-f1": {"safety.crisis.detected": handler}},
                       interval_seconds=0.02)
    with structlog.testing.capture_logs() as logs:
        await reaper.start()
        await _until(lambda: any(e["event"] == "dlq_reaper_run_failed" for e in logs))
        await _until(lambda: pool.all_free and pool.dropped)
        await asyncio.sleep(0.1)
        assert not reaper._task.done()
        await _within(reaper.stop())
    assert [e["error_type"] for e in logs if e["event"] == "dlq_reaper_run_failed"] == ["TimeoutError"]


async def test_a_consumer_handles_the_event_although_its_ledger_connections_are_silent():
    pool, handled = _Pool(2), []
    pool.silence()

    async def handler(event: Any) -> None:
        handled.append(event.metadata.event_id)

    event = _crisis()
    consumer = EventConsumer(MockKafkaConsumerAdapter(), idempotency_store=PostgresIdempotencyStore(pool),
                             consumer_group="g-f1")
    consumer.register_handler(event.event_type, handler)
    result = await _within(consumer._process_message("test.f1", 0, 1, event.to_dict()))
    assert result.status is ProcessingStatus.SUCCESS and handled == [event.metadata.event_id]


# --- 3. publish -------------------------------------------------------------------------------------------------------


async def test_publish_fails_in_time_and_the_next_one_works():
    pool = _Pool()
    pool.silence()
    publisher = EventPublisher(MockKafkaProducerAdapter(), PostgresOutboxStore(pool, source_service=SERVICE))
    publisher._started = True
    with pytest.raises(EventPublishError) as error:
        await _within(publisher.publish(_crisis()))
    assert isinstance(error.value.__cause__, TimeoutError)
    event = _crisis()
    assert await _within(publisher.publish(event)) == event.metadata.event_id


async def test_publish_on_a_callers_connection_is_bounded_and_leaves_the_connection_alone():
    pool = _Pool()
    conn = await pool.acquire()
    conn.silent = conn.transaction = True
    publisher = EventPublisher(MockKafkaProducerAdapter(), PostgresOutboxStore(pool, source_service=SERVICE))
    publisher._started = True
    with pytest.raises(EventPublishError):
        await _within(publisher.publish(_crisis(), conn=conn))
    assert not conn.closed and not pool.releasing and conn.is_in_transaction()


async def test_every_connection_silent_queued_events_and_new_publishes_go_out_in_time():
    """The addendum's case, with callers that give up long before the store does, as the crisis retrier will."""
    pool = _Pool(5)
    pool.silence()
    store = PostgresOutboxStore(pool, source_service=SERVICE)
    saved: list[int] = []

    async def deliver(n: int) -> None:
        while True:
            try:
                async with asyncio.timeout(0.02):
                    await store.save(OutboxRecord.from_event(_crisis(), "test.f1"))
            except TimeoutError:
                continue
            saved.append(n)
            return

    await _within(asyncio.gather(*(deliver(n) for n in range(6))))
    assert sorted(saved) == list(range(6))


# --- the numbers ------------------------------------------------------------------------------------------------------


def test_the_limits_leave_room_for_a_slow_database_and_fit_into_the_limits_around_them():
    acquire, query, release, metrics, grace, spare_after, reset, opening, _, kept, last, young = _REAL.values()
    call = acquire + query + release + grace
    # A loaded database is slow, not silent. The first statement on a connection takes three answers, its reset one.
    assert acquire >= 10 and query >= 3 * 3.5 and release >= 3 and reset >= 10
    assert metrics < acquire and spare_after + 5 <= acquire
    assert opening >= 9 * 5  # a new connection takes nine answers
    # An opening gives way only after it had more time than a call gives it, and early enough for a new one.
    assert acquire + 2 <= kept <= acquire + spare_after and 3 <= last < acquire - spare_after
    # After a young one, the one that follows has its full time, and gives way in time for the call after its own.
    assert kept + 2 * grace <= young < 2 * acquire and kept + 2 * grace + 1 <= last + acquire
    assert call < HANDLER_TIMEOUT_SECONDS  # the reaper's requeue is one ``save``
    # The last send of a flush starts within half the stale window. The row is marked, and the rest handed back,
    # before another poller may take them.
    stale = publisher_module.DEFAULT_CLAIM_STALE_SECONDS
    assert (stale / 2 + publisher_module.SEND_TIMEOUT_SECONDS + call
            + publisher_module.CLAIM_RELEASE_TIMEOUT_SECONDS) < stale
