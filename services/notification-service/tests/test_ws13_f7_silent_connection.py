"""WS-13.F7 (crisis-1): no call of the pager's two repositories waits for a database connection that went silent.

``_Conn`` behaves as asyncpg's: a statement after a cancelled one waits for the answer to the cancellation, so the
ROLLBACK and a release without a limit wait forever. ``tests/realinfra/notification-alert-delivery`` has the same on
real PostgreSQL (``test_ws13_f7_silent_connection_pg.py``).
"""
from __future__ import annotations

import asyncio
import inspect
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest

sys.path.insert(0, str(Path(__file__).parent))  # the shared helpers, also under the repository's importlib import mode

from solace_events import postgres_stores as stores
from src.infrastructure.crisis_alert_repository import PostgresCrisisAlertRepository
from src.infrastructure.delivery_repository import DeliveryClaim, PostgresDeliveryRepository

NOW, ID, HASH = datetime(2026, 10, 19, 8, 0, tzinfo=UTC), uuid4(), "a" * 64
BOUND = 2.0  # seconds: far over the short limits below, far under a hang


@pytest.fixture(autouse=True)
def _short_limits(monkeypatch) -> None:
    for name, seconds in (("STORE_ACQUIRE_TIMEOUT_SECONDS", 0.2), ("STORE_QUERY_TIMEOUT_SECONDS", 0.1),
                          ("STORE_RELEASE_TIMEOUT_SECONDS", 0.1), ("_ASYNCPG_GRACE_SECONDS", 0.05)):
        monkeypatch.setattr(stores, name, seconds)


@pytest.fixture(autouse=True)
async def _no_task_left_behind():
    """A call that hangs fails its own test only: one cancellation may just move the hang into the release."""
    before = asyncio.all_tasks()
    yield
    for _ in range(20):
        if left := asyncio.all_tasks() - before - {asyncio.current_task()}:
            for task in left:
                task.cancel()
            await asyncio.wait(left, timeout=0.02)


class _Transaction:
    def __init__(self, conn: _Conn) -> None:
        self._conn = conn

    async def start(self) -> None:
        await self._conn.execute("BEGIN")

    async def commit(self) -> None:
        await self._conn.execute("COMMIT")

    async def rollback(self) -> None:
        await self._conn.execute("ROLLBACK")

    async def __aenter__(self) -> None:
        await self.start()

    async def __aexit__(self, kind, *_: object) -> None:
        await (self.commit() if kind is None else self.rollback())


class _Conn:
    """Answers so many statements with a row, and then never again."""

    def __init__(self, answers: int) -> None:
        self.answers, self.statements, self.closed = answers, [], False

    async def execute(self, sql: str, *_: object, **__: object):
        self.statements.append(sql)
        if len(self.statements) > self.answers:
            await asyncio.Event().wait()
        return {"alert_id": ID, "expires_at": NOW.replace(year=2030)}

    fetch = fetchrow = fetchval = execute

    def transaction(self) -> _Transaction:
        return _Transaction(self)

    def terminate(self) -> None:
        self.closed = True


class _Pool:
    def __init__(self, answers: int) -> None:
        self.conn = _Conn(answers)

    def acquire(self, *, timeout: float | None = None):
        pool = self

        class _Acquire:
            def __await__(self):
                async def conn():
                    return pool.conn
                return conn().__await__()

            async def __aenter__(self):
                return pool.conn

            async def __aexit__(self, *_: object) -> None:
                await asyncio.shield(pool.release(pool.conn))
        return _Acquire()

    async def release(self, conn: _Conn, *, timeout: float | None = None) -> None:
        async with asyncio.timeout(timeout):
            await asyncio.Event().wait()

    def get_idle_size(self) -> int:
        return 0


async def _within_bound(call) -> asyncio.Future:
    """``call`` when it has ended; it fails when that hangs."""
    task = asyncio.ensure_future(call)
    done, _ = await asyncio.wait({task}, timeout=BOUND)
    assert done, "the call waits for the silent connection"
    return task


async def _decide(repo: PostgresCrisisAlertRepository) -> None:
    async with repo.transaction() as tx:
        await repo.lock_user(tx, ID)
        await repo.latest_for_user(tx, ID)


EPISODES = {
    "transaction": _decide,
    "get": lambda r: r.get(ID),
    "mark_page_complete": lambda r: r.mark_page_complete(ID, page_seq=1, paged_at=NOW),
    "issue_ack_token": lambda r: r.issue_ack_token(ID, recipient_hash=HASH, now=NOW, ttl_seconds=60),
    "purge_ack_tokens": lambda r: r.purge_ack_tokens(ended_before=NOW, limit=1),
    "peek_ack_token": lambda r: r.peek_ack_token("x", now=NOW),
    "acknowledge_with_token": lambda r: r.acknowledge_with_token("x", now=NOW),
    "acknowledge": lambda r: r.acknowledge(ID, clinician_id=ID, now=NOW),
    "resolve": lambda r: r.resolve(ID, clinician_id=ID, now=NOW),
    "list_episodes": lambda r: r.list_episodes(statuses=["open"]),
    "pending_pages": lambda r: r.pending_pages(),
    "owed_updates": lambda r: r.owed_updates(window_seconds=900),
    "due_for_repage": lambda r: r.due_for_repage(now=NOW, after_seconds=900, max_repages=3),
    "claim_repage": lambda r: r.claim_repage(ID, expected_repage_count=0, now=NOW),
    "mark_update_sent": lambda r: r.mark_update_sent(ID, now=NOW, acknowledged_at=NOW, acknowledged_by=ID),
    "count_open": lambda r: r.count_open(),
    "record_risk": lambda r: r.record_risk(user_id=ID, level="ELEVATED", categories=[], now=NOW),
    "due_risk_windows": lambda r: r.due_risk_windows(now=NOW, window_seconds=900),
    "has_risk_window": lambda r: r.has_risk_window(ID, started_at=NOW),
    "mark_risk_sent": lambda r: r.mark_risk_sent(ID, now=NOW),
    "mark_risk_failed_attempt": lambda r: r.mark_risk_failed_attempt(ID),
    "delete_risk_window": lambda r: r.delete_risk_window(ID),
    "pseudonymize_user": lambda r: r.pseudonymize_user(ID, pseudonym=uuid4(), now=NOW),
}
DELIVERIES = {
    "claim": lambda r: r.claim(kind="risk_digest", channel="email", template_id="risk_alert", now=NOW),
    "record_attempt": lambda r: r.record_attempt(DeliveryClaim(ID, False, 1), delivered=True, error_code=None,
                                                 duration_ms=1, now=NOW),
    "page_status": lambda r: r.page_status(alert_id=ID, page_seq=1),
    "erase_subject": lambda r: r.erase_subject(ID),
}
TRANSACTIONS = {"transaction", "acknowledge_with_token", "acknowledge", "resolve", "pseudonymize_user", "record_attempt"}
CALLS = [(cls, name, call, answers)
         for cls, calls in ((PostgresCrisisAlertRepository, EPISODES), (PostgresDeliveryRepository, DELIVERIES))
         for name, call in calls.items()
         for answers in ((0, 2) if name in TRANSACTIONS else (0,))]


def test_every_method_that_takes_a_connection_is_tried_here() -> None:
    in_the_callers_transaction = {"lock_user", "find_by_correlation", "latest_for_user", "insert", "save"}
    for cls, calls in ((PostgresCrisisAlertRepository, EPISODES), (PostgresDeliveryRepository, DELIVERIES)):
        public = {name for name, _ in inspect.getmembers(cls, inspect.isfunction) if not name.startswith("_")}
        assert public - in_the_callers_transaction == set(calls)


@pytest.mark.parametrize(("cls", "name", "call", "answers"), CALLS, ids=[f"{name}-{n}" for _, name, _, n in CALLS])
async def test_a_silent_connection_ends_the_call_and_is_closed(cls, name, call, answers) -> None:
    pool = _Pool(answers)
    task = await _within_bound(call(cls(pool)))
    assert isinstance(task.exception(), TimeoutError)
    assert pool.conn.closed and len(pool.conn.statements) > answers


async def test_a_decision_that_is_cut_off_does_not_keep_its_lock_on_the_server() -> None:
    """The server hears nothing of a lost connection for hours. Until then every other decision about the user would wait."""
    pool = _Pool(100)
    repo = PostgresCrisisAlertRepository(pool)

    async def lock() -> None:
        async with repo.transaction() as tx:
            await repo.lock_user(tx, ID)

    assert (await _within_bound(lock())).exception() is None
    begin, limit, *_, last = pool.conn.statements
    seconds = re.fullmatch(r"SET LOCAL idle_in_transaction_session_timeout = '(\d+)s'", limit)
    assert (begin, last) == ("BEGIN", "COMMIT") and seconds and int(seconds[1]) <= 5


async def test_the_error_of_a_decision_reaches_the_caller_when_the_rollback_hangs(monkeypatch) -> None:
    monkeypatch.setattr(stores, "STORE_QUERY_TIMEOUT_SECONDS", 1.0)
    pool = _Pool(2)

    async def fails() -> None:
        async with PostgresCrisisAlertRepository(pool).transaction():
            raise ValueError("synthetic")

    task = await _within_bound(fails())
    assert isinstance(task.exception(), ValueError) and "ROLLBACK" in pool.conn.statements


def test_a_silent_attempt_ends_before_the_consumer_gives_the_handler_up(monkeypatch) -> None:
    """The next attempt must be able to start: the consumer waits 30 s for a handler."""
    monkeypatch.undo()
    worst = (stores.STORE_QUERY_TIMEOUT_SECONDS + 2 * stores.STORE_RELEASE_TIMEOUT_SECONDS + stores._ASYNCPG_GRACE_SECONDS)
    assert worst < 30 - 10


def test_no_module_of_the_service_takes_a_connection_without_limits() -> None:
    root = Path(__file__).resolve().parents[1] / "src"
    assert [p.name for p in root.rglob("*.py") if re.search(r"\.acquire\(", p.read_text(encoding="utf-8"))] == []


class _PoolThatRecovers(_Pool):
    """The first ``silent`` connections stop after ``answers`` statements; each later one is new and answers."""

    def __init__(self, answers: int, *, silent: int = 1) -> None:
        super().__init__(answers)
        self.used, self._answers, self._silent = [], answers, silent

    def acquire(self, *, timeout: float | None = None):
        self.conn = _Conn(self._answers if len(self.used) < self._silent else 100)
        self.used.append(self.conn)
        return super().acquire(timeout=timeout)

    async def release(self, conn: _Conn, *, timeout: float | None = None) -> None:
        if len(conn.statements) > conn.answers:
            await super().release(conn, timeout=timeout)


def _record(pool: _Pool, *, delivered: bool):
    return PostgresDeliveryRepository(pool).record_attempt(
        DeliveryClaim(ID, False, 1), delivered=delivered, error_code=None, duration_ms=1, now=NOW)


@pytest.mark.parametrize("answers", [0, 2, 4])  # it goes silent at BEGIN, at the first write, at COMMIT
async def test_the_record_of_a_mail_that_arrived_is_repeated_on_another_connection(answers, monkeypatch) -> None:
    """Without the record the pager takes the clinician for not reached: it mails the next tier, and them again."""
    inserted, execute = [], _Conn.execute

    async def note_the_insert(self, sql, *args, **kwargs):
        if sql.startswith("INSERT INTO delivery_attempts"):
            inserted.append((args[0], "ON CONFLICT (id) DO NOTHING" in sql))
        return await execute(self, sql, *args, **kwargs)

    monkeypatch.setattr(_Conn, "execute", note_the_insert)
    pool = _PoolThatRecovers(answers)
    assert (await _within_bound(_record(pool, delivered=True))).exception() is None
    assert len(pool.used) == 2 and pool.used[0].closed and pool.used[1].statements[-1] == "COMMIT"
    assert len(set(inserted)) == 1 and inserted[0][1]  # the first one may be stored: still one attempt


async def test_the_record_is_repeated_once_only() -> None:
    pool = _PoolThatRecovers(0, silent=9)
    assert isinstance((await _within_bound(_record(pool, delivered=True))).exception(), TimeoutError)
    assert len(pool.used) == 2


async def test_the_record_of_a_mail_that_failed_holds_up_the_next_recipient_only_once() -> None:
    pool = _PoolThatRecovers(0)
    assert isinstance((await _within_bound(_record(pool, delivered=False))).exception(), TimeoutError)
    assert len(pool.used) == 1


async def test_a_record_that_the_erasure_removed_is_not_repeated(monkeypatch) -> None:
    pool = _PoolThatRecovers(100)

    async def nothing(self, sql, *_: object, **__: object):
        self.statements.append(sql)

    monkeypatch.setattr(_Conn, "fetchval", nothing)
    assert isinstance((await _within_bound(_record(pool, delivered=True))).exception(), LookupError)
    assert len(pool.used) == 1
