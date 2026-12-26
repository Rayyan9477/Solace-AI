"""WS-06.F4 on real PostgreSQL: a call on a shared pool ends although its connection went silent, and a statement that is
only slow is not cut off.

The connections go through the proxy of WS-06.F1: it drops everything on the open ones, or only the answers, and keeps
accepting new ones. ``delay`` makes every answer late; with an hour of it the host accepts connections and never answers.
"""
from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import socket
import ssl
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from decimal import Decimal
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit
from uuid import uuid4

import asyncpg
import pytest

from services.safety_service.src.domain.escalation import PostgresEscalationRepository
from solace_common.exceptions import DatabaseError
from solace_common.request_context import acting_as_user
from solace_events.errors import EventPublishError
from solace_events.postgres_stores import PostgresOutboxStore
from solace_events.publisher import EventPublisher, MockKafkaProducerAdapter
from solace_events.schemas import CrisisDetectedEvent, CrisisLevel
from solace_infrastructure import postgres, silent_connections
from solace_infrastructure.database.connection_manager import ConnectionPoolManager as CPM
from solace_infrastructure.postgres import PostgresClient, PostgresSettings
from solace_security.authorization import PostgresSubjectAccessChecker

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

USER = "06f40000-0000-4000-8000-000000000001"
WHO = "SELECT current_setting('app.current_user_id', true)"
PID = "SELECT pg_backend_pid()"
HOUR = 3600.0


def _proxy_of_ws06_f1() -> type:
    """By path: this directory is no package."""
    path = Path(__file__).with_name("test_ws06_f1_silent_connection_pg.py")
    spec = importlib.util.spec_from_file_location("_ws06_f4_ws06_f1", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._Proxy


_Proxy = _proxy_of_ws06_f1()


def _settings(dsn: str, size: int, **more: Any) -> PostgresSettings:
    url = urlsplit(dsn)
    return PostgresSettings(_env_file=None, host=url.hostname, port=url.port, database=url.path[1:],
                            user=unquote(url.username), password=unquote(url.password), ssl_mode="disable",
                            min_pool_size=size, max_pool_size=size, **more)


class _Shared:
    """A pool of ``ConnectionPoolManager`` behind a proxy of its own."""

    def __init__(self, name: str, proxy: Any, pool: asyncpg.Pool) -> None:
        self.name, self.proxy, self.pool = name, proxy, pool

    def acquire(self) -> Any:
        return CPM.acquire(self.name)

    def transaction(self) -> Any:
        return CPM.transaction(self.name)

    def silence(self, **how: Any) -> None:
        self.proxy.silence_open_connections(**how)

    async def pid(self) -> int:
        async with self.acquire() as conn:
            return await conn.fetchval(PID)


@contextlib.asynccontextmanager
async def _shared(pg: Any, *, size: int = 1, **settings: Any) -> AsyncIterator[_Shared]:
    name = f"ws06f4_{uuid4().hex[:8]}"
    async with _Proxy(pg.dsn_app) as proxy:
        await CPM.register_pool(name, _settings(proxy.dsn, size, **settings))
        try:
            pool = await CPM.get_pool(name)
            yield _Shared(name, proxy, pool)
        finally:
            for registry in (CPM._pools, CPM._pool_configs, CPM._locks):
                registry.pop(name, None)
            pool.terminate()


@pytest.fixture(autouse=True)
async def _no_task_left_behind() -> AsyncIterator[None]:
    """A call that hangs fails its own test only."""
    before = asyncio.all_tasks()
    yield
    for _ in range(20):
        if left := asyncio.all_tasks() - before - {asyncio.current_task()}:
            for task in left:
                task.cancel()
            await asyncio.wait(left, timeout=0.02)


@pytest.fixture
def short_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, seconds in (("ANSWER_DUE_SECONDS", 0.8), ("HOST_ANSWER_SECONDS", 0.6), ("LOOK_AGAIN_SECONDS", 0.4),
                          ("CANCEL_ANSWER_SECONDS", 0.5), ("RELEASE_SECONDS", 1.0), ("CLOSE_SECONDS", 0.5)):
        monkeypatch.setattr(silent_connections, name, seconds)
    monkeypatch.setattr(postgres, "RLS_RESET_TIMEOUT_SECONDS", 1.0)


async def _within(call: Awaitable[Any], seconds: float) -> Any:
    """The result or the error of ``call``; it fails when that hangs."""
    task = asyncio.ensure_future(call)
    done, _ = await asyncio.wait({task}, timeout=seconds)
    assert done, f"still waiting after {seconds} s"
    return task.result()


# --- with the limits of production: every kind of path, each on a connection of its own -------------------------------


async def _read(it: _Shared) -> None:
    it.silence()
    async with it.acquire() as conn:
        await conn.fetchval("SELECT 1")


async def _read_as_user(it: _Shared) -> None:
    with acting_as_user(USER):
        await _read(it)


async def _read_whose_answer_is_lost(it: _Shared) -> None:
    it.silence(answers_only=True)
    async with it.acquire() as conn:
        await conn.fetchval("SELECT 1 + $1::int", 1)


async def _write(it: _Shared) -> None:
    with acting_as_user(USER):
        async with it.transaction() as conn:
            it.silence()
            await conn.execute("SELECT 1")


async def _commit(it: _Shared) -> None:
    async with it.transaction() as conn:
        await conn.execute("SELECT 1")
        it.silence()


async def _reset_of_the_user(it: _Shared) -> None:
    with acting_as_user(USER):
        async with it.acquire() as conn:
            assert await conn.fetchval("SELECT 1") == 1
            it.silence()


async def _release(it: _Shared) -> None:
    async with it.acquire() as conn:
        assert await conn.fetchval("SELECT 1") == 1
        it.silence()


async def _timeout(it: _Shared) -> None:
    with acting_as_user(USER):
        async with it.acquire() as conn:
            it.silence()
            async with asyncio.timeout(1):
                await conn.fetchval("SELECT 1")


async def _timeout_around_a_write(it: _Shared) -> None:
    async with asyncio.timeout(1), it.transaction() as conn:
        it.silence()
        await conn.execute("SELECT 1")


async def _cancelled(it: _Shared, path: Callable[[_Shared], Awaitable[None]]) -> None:
    call = asyncio.ensure_future(path(it))
    await asyncio.sleep(1)
    call.cancel()
    await call


async def _cancelled_read(it: _Shared) -> None:
    await _cancelled(it, _read)


async def _cancelled_write(it: _Shared) -> None:
    await _cancelled(it, _write)


async def _pool_itself(it: _Shared) -> None:
    it.silence()
    await it.pool.fetchval("SELECT 1")


async def _pool_itself_timeout(it: _Shared) -> None:
    async with asyncio.timeout(1):
        await _pool_itself(it)


async def _pool_itself_release(it: _Shared) -> None:
    async with it.pool.acquire() as conn:
        assert await conn.fetchval("SELECT 1") == 1
        it.silence()


async def _escalation_read(it: _Shared) -> None:
    it.silence()
    await PostgresEscalationRepository(it.pool).get_escalation(uuid4())


async def _escalation_erasure(it: _Shared) -> None:
    it.silence()
    await PostgresEscalationRepository(it.pool).delete_user_data(uuid4())


async def _access_check(it: _Shared) -> None:
    it.silence()
    await PostgresSubjectAccessChecker(it.pool).is_assigned(USER, USER)


async def _client(it: _Shared) -> None:
    (await it.pool.acquire()).terminate()  # only the connection of the client goes silent
    client = PostgresClient(_settings(it.proxy.dsn, 1))
    await client.connect()
    it.silence()
    try:
        await client.fetch_one("SELECT 1")
    finally:
        client._pool.terminate()


async def _opening(it: _Shared) -> None:
    (await it.pool.acquire()).terminate()
    it.proxy.delay = HOUR
    await it.pid()


async def _pool_itself_opening(it: _Shared) -> None:
    (await it.pool.acquire()).terminate()
    it.proxy.delay = HOUR
    await it.pool.fetchval("SELECT 1")


async def _host_that_stays_silent(it: _Shared) -> None:
    it.proxy.delay = HOUR
    await _read(it)


LOST = asyncpg.ConnectionDoesNotExistError
PATHS: dict[Callable[[_Shared], Awaitable[None]], type[BaseException] | None] = {
    _read: LOST, _read_as_user: LOST, _read_whose_answer_is_lost: LOST, _write: LOST, _commit: LOST,
    _reset_of_the_user: None, _release: None, _timeout: TimeoutError, _timeout_around_a_write: TimeoutError,
    _cancelled_read: asyncio.CancelledError, _cancelled_write: asyncio.CancelledError,
    _pool_itself: LOST, _pool_itself_timeout: TimeoutError, _pool_itself_release: None,
    _escalation_read: LOST, _escalation_erasure: LOST, _access_check: LOST, _client: DatabaseError,
    _opening: DatabaseError, _pool_itself_opening: TimeoutError, _host_that_stays_silent: LOST,
}


async def test_every_path_ends_within_20_seconds_and_the_pool_works_again(pg_migrated):
    async def run(path: Callable[[_Shared], Awaitable[None]]) -> tuple[type[BaseException] | None | str, float, bool]:
        async with _shared(pg_migrated) as it:
            began = time.monotonic()
            call = asyncio.ensure_future(path(it))
            done, _ = await asyncio.wait({call}, timeout=20)
            took = time.monotonic() - began
            if not done:
                return "still waiting", took, False
            error = asyncio.CancelledError if call.cancelled() else type(call.exception()) if call.exception() else None
            it.proxy.delay = 0.0
            works = await _within(it.pool.fetchval(WHO), 5) in (None, "")
            return error, took, works

    results = dict(zip(PATHS, await asyncio.gather(*map(run, PATHS)), strict=True))
    print("\n".join(f"{path.__name__:30} {took:5.1f} s  {error}" for path, (error, took, _) in results.items()))
    assert {p.__name__: (error, works) for p, (error, _, works) in results.items()} == {
        p.__name__: (error, True) for p, error in PATHS.items()}


async def test_a_statement_of_25_seconds_is_answered(pg_migrated):
    """Three times as long as an answer may take before somebody asks the server about it."""
    async with _shared(pg_migrated) as it:
        pid = await it.pid()
        async with it.acquire() as conn:
            assert await conn.fetchval("SELECT 7 FROM pg_sleep(25)") == 7
        assert await it.pid() == pid


async def _silent_release(pg: Any, *, lost_after: float | None, hold: float) -> dict[str, Any]:
    """A silent connection comes back to a pool of one while two others wait for it. The second one is a user in a
    transaction, for ``hold`` seconds. ``lost_after`` seconds the network closes the silent connection."""
    seen: dict[str, Any] = {}
    order: list[str] = []

    async def first() -> None:
        async with it.acquire() as conn:
            assert await conn.fetchval("SELECT 1") == 1
            it.silence()
            ends = list(it.proxy._writers)
            if lost_after is not None:
                asyncio.get_running_loop().call_later(lost_after, lambda: [end.transport.abort() for end in ends])

    async def second() -> None:
        look = f"SELECT pg_backend_pid(), pg_current_xact_id()::text, ({WHO})"
        with acting_as_user(USER):
            async with CPM.acquire(it.name, timeout=30) as conn, conn.transaction():
                until = time.monotonic() + hold
                looks = {tuple(await conn.fetchrow(look))}
                while time.monotonic() < until:
                    await asyncio.sleep(0.2)
                    looks.add(tuple(await conn.fetchrow(look)))
                order.append("second is done")
        seen["second"] = [who for _, _, who in looks]  # one backend and one transaction all along

    async def third() -> None:
        async with CPM.acquire(it.name, timeout=45) as conn:
            order.append("third begins")
            seen["third"] = (await conn.fetchval(WHO) or "", conn.is_in_transaction())

    async with _shared(pg) as it:
        calls = []
        for call in (first, second, third):
            calls.append(asyncio.ensure_future(call()))
            await asyncio.sleep(0.2)
        await asyncio.wait(calls, timeout=20 + hold)
        seen["errors"] = [repr(call.exception()) if call.done() else "still waiting" for call in calls
                          if not call.done() or call.exception()]
        seen["order"] = order
        seen["idle"] = it.pool.get_idle_size()
    return seen


async def test_a_silent_release_never_takes_the_connection_of_the_next_borrower(pg_migrated):
    """asyncpg goes on with its release when the reset is over, on whatever connection has the place in the pool then.
    With the limits of production, whose order decides it: the reset ends after 10 s, the wait for its answer after 13."""
    cases = {"found by the pool": {"lost_after": None, "hold": 4}, "a short borrower": {"lost_after": None, "hold": 0},
             "lost during the reset": {"lost_after": 5, "hold": 9},
             "lost in the wait for its answer": {"lost_after": 11, "hold": 4},
             "lost in that wait, a short borrower": {"lost_after": 11, "hold": 0}}
    results = dict(zip(cases, await asyncio.gather(*(_silent_release(pg_migrated, **how) for how in cases.values())),
                       strict=True))
    assert results == {case: {"errors": [], "order": ["second is done", "third begins"], "second": [USER],
                              "third": ("", False), "idle": 1} for case in cases}


@pytest.mark.parametrize("max_queries", [50_000, 1], ids=["reset", "worn out, so closed"])
async def test_a_long_wait_for_a_connection_is_no_limit_for_its_release(pg_migrated, short_limits, max_queries):
    """asyncpg takes the timeout of ``acquire`` for the release too. The check cannot log in here, so it does not help."""
    async with _Proxy(pg_migrated.dsn_app) as proxy:
        wrong = proxy.dsn.replace("solace_app:", "solace_nobody:")
        async with asyncpg.create_pool(proxy.dsn, min_size=1, max_size=1, max_queries=max_queries,
                                       **silent_connections.watched_pool_options(wrong, None)) as pool:

            async def borrow() -> None:
                async with pool.acquire(timeout=30) as conn:
                    assert await conn.fetchval("SELECT 1") == 1
                    proxy.silence_open_connections()

            await _within(borrow(), 3)
            assert await _within(pool.fetchval("SELECT 1"), 2) == 1


# --- slow is not silent -----------------------------------------------------------------------------------------------


async def test_a_slow_write_keeps_its_connection_and_is_committed(pg_migrated, short_limits):
    async with _shared(pg_migrated) as it:
        pid = await it.pid()
        async with it.transaction() as conn:
            await conn.execute("CREATE TEMP TABLE kept (n int)")
            await conn.execute("SELECT pg_sleep(3)")
            await conn.executemany("INSERT INTO kept SELECT $1::int FROM pg_sleep(0.5)", [(n,) for n in range(6)])
        async with it.acquire() as conn:
            assert await conn.fetchval("SELECT count(*) FROM kept") == 6
            assert await conn.fetchval(PID) == pid


@pytest.mark.parametrize("statement", ["SELECT count(*) FROM escalations", "SELECT count(*) + $1::int FROM escalations"])
async def test_a_statement_that_waits_for_a_lock_is_not_cut_off(pg_migrated, short_limits, statement):
    """The second one waits while it is prepared, before the server has a plan."""
    owner = await asyncpg.connect(pg_migrated.dsn_superuser)
    try:
        async with _shared(pg_migrated) as it:
            pid = await it.pid()
            transaction = owner.transaction()
            await transaction.start()
            await owner.execute("LOCK TABLE escalations IN ACCESS EXCLUSIVE MODE")
            waiting = asyncio.create_task(it.pool.fetchval(statement, *([0] if "$1" in statement else [])))
            await asyncio.sleep(3)
            assert not waiting.done()
            await transaction.rollback()
            assert await _within(waiting, 5) >= 0
            assert await it.pid() == pid
    finally:
        await owner.close()


async def test_a_database_that_is_late_with_every_answer_is_not_cut_off(pg_migrated, short_limits):
    """0.35 s for each answer: the first statement of its kind takes two, and the login of a check at least four."""
    async with _shared(pg_migrated) as it:
        pid = await it.pid()
        it.proxy.delay = 0.35
        with acting_as_user(USER):
            async with it.acquire() as conn:
                assert await conn.fetchval("SELECT 5 + $1::int FROM pg_sleep(2)", 1) == 6
        it.proxy.delay = 0.0
        assert await it.pid() == pid


async def test_a_slow_statement_goes_on_when_the_server_cannot_be_asked(pg_migrated, short_limits):
    """The check cannot log in: the server is there, but nobody knows what it does. ``command_timeout`` still holds."""
    async with _Proxy(pg_migrated.dsn_app) as proxy:
        wrong = proxy.dsn.replace("solace_app:", "solace_nobody:")
        async with asyncpg.create_pool(proxy.dsn, min_size=1, max_size=1, command_timeout=4,
                                       **silent_connections.watched_pool_options(wrong, None)) as pool:
            assert await _within(pool.fetchval("SELECT 7 FROM pg_sleep(2.5)"), 4) == 7
            proxy.silence_open_connections()
            with pytest.raises(TimeoutError):
                await _within(pool.fetchval("SELECT 1"), 6)
            assert await _within(pool.fetchval("SELECT 1"), 2) == 1


async def test_a_cancelled_statement_on_a_healthy_connection_keeps_it(pg_migrated, short_limits):
    async with _shared(pg_migrated) as it:
        pid = await it.pid()
        for _ in range(3):
            with pytest.raises(TimeoutError), acting_as_user(USER):
                async with asyncio.timeout(0.2), it.transaction() as conn:
                    await conn.execute("SELECT pg_sleep(30)")
        async with it.acquire() as conn:
            assert (await conn.fetchval(PID), await conn.fetchval(WHO)) == (pid, "")


@contextlib.asynccontextmanager
async def _thin_link(dsn: str, bytes_per_second: int, tls: ssl.SSLContext | None = None) -> AsyncIterator[str]:
    """The DSN of a way to the server that loses nothing, but takes its time with what we send. TLS ends there."""
    url = urlsplit(dsn)
    pumps: set[asyncio.Task[None]] = set()

    async def pump(source: asyncio.StreamReader, target: asyncio.StreamWriter, pause: float) -> None:
        with contextlib.suppress(ConnectionError):
            while data := await source.read(4096):
                target.write(data)
                await target.drain()
                await asyncio.sleep(len(data) * pause)
        target.close()

    async def accept(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if tls is not None:
            await reader.readexactly(8)  # the SSLRequest
            writer.write(b"S")
            try:
                await writer.start_tls(tls)
            except OSError:  # the check of the host only wants the byte
                return
        there_reader, there_writer = await asyncio.open_connection(url.hostname, url.port)
        pumps.add(asyncio.create_task(pump(reader, there_writer, 1 / bytes_per_second)))
        pumps.add(asyncio.create_task(pump(there_reader, writer, 0)))

    listener = socket.create_server(("127.0.0.1", 0))
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8192)  # what waits here counts as arrived, so it is little
    server = await asyncio.start_server(accept, sock=listener, limit=4096)
    try:
        yield dsn.replace(f"{url.hostname}:{url.port}", f"127.0.0.1:{listener.getsockname()[1]}")
    finally:
        server.close()
        for task in pumps:
            task.cancel()
        await asyncio.gather(*pumps, return_exceptions=True)


def _tls(protocol: int) -> ssl.SSLContext:
    """Without a certificate, so nobody is verified."""
    context = ssl.SSLContext(protocol)
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    context.maximum_version = ssl.TLSVersion.TLSv1_2
    context.set_ciphers("AECDH-AES128-SHA:@SECLEVEL=0")
    return context


@pytest.mark.parametrize(("size", "rate", "tls"), [(6_000_000, 2_000_000, False), (400_000, 130_000, False),
                                                   (6_000_000, 2_000_000, True)],
                         ids=["in the process", "in the kernel", "over TLS on uvloop, as in the services"])
async def test_a_large_statement_that_is_still_on_its_way_is_not_cut_off(pg_migrated, short_limits, size, rate, tls):
    """The server waits for the end of it all the time, as for a connection that went silent."""
    here, there = (_tls(ssl.PROTOCOL_TLS_CLIENT), _tls(ssl.PROTOCOL_TLS_SERVER)) if tls else (None, None)

    async def send() -> None:
        async with asyncpg.create_pool(dsn, ssl=here, min_size=1, max_size=1, command_timeout=30,
                                       **silent_connections.watched_pool_options(dsn, here)) as pool:
            pid = await pool.fetchval(PID)
            began = time.monotonic()
            assert await pool.fetchval("SELECT length($1::text)", "x" * size) == size
            assert time.monotonic() - began > 2.5
            assert await pool.fetchval(PID) == pid

    async with _thin_link(pg_migrated.dsn_app, rate, there) as dsn:
        await (asyncio.to_thread(pytest.importorskip("uvloop").run, send()) if tls else send())


async def test_a_large_statement_on_a_silent_connection_ends(pg_migrated, short_limits):
    """Most of it never leaves this process."""
    async with _shared(pg_migrated) as it:
        it.silence()
        with pytest.raises(LOST):
            await _within(it.pool.fetchval("SELECT length($1::text)", "x" * 20_000_000), 4)
        assert await _within(it.pid(), 2)


# --- the RLS user -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("reset", "kept"), [("healthy", True), ("slow", True), ("silent", False)])
async def test_the_user_never_reaches_the_next_borrower(pg_migrated, short_limits, reset, kept):
    async with _shared(pg_migrated) as it:
        began = time.monotonic()

        async def borrow() -> int:
            with acting_as_user(USER):
                async with it.acquire() as conn:
                    pid = await conn.fetchval(PID)
                    assert await conn.fetchval(WHO) == USER
                    if reset == "slow":
                        it.proxy.delay = 0.6
                    elif reset == "silent":
                        it.silence()
            return pid

        pid = await _within(borrow(), 4)
        assert reset != "slow" or time.monotonic() - began > 0.6
        it.proxy.delay = 0.0
        async with it.acquire() as conn:
            assert await conn.fetchval(WHO) in (None, "")
            assert (await conn.fetchval(PID) == pid) is kept


# --- what the caller sees ---------------------------------------------------------------------------------------------


async def test_the_error_of_the_caller_survives_a_rollback_that_is_not_answered(pg_migrated, short_limits):
    async def write() -> None:
        async with it.transaction() as conn:
            await conn.execute("SELECT 1")
            it.silence()
            raise ValueError("of the caller")

    async with _shared(pg_migrated) as it:
        with pytest.raises(ValueError, match="of the caller"):
            await _within(write(), 5)
        assert await _within(it.pid(), 2)


async def test_a_backend_that_is_gone_is_noticed(pg_migrated, short_limits):
    """The state after a failover: the new server does not know the old session."""
    async with _shared(pg_migrated) as it:
        pid = await it.pid()
        call = asyncio.create_task(it.pool.fetchval("SELECT 1 FROM pg_sleep(60)"))
        await asyncio.sleep(0.3)
        it.silence()
        await pg_migrated.superuser_fetch("SELECT pg_terminate_backend($1)", pid)
        with pytest.raises(LOST):
            await _within(call, 3)
        assert await _within(it.pid(), 2) != pid


async def test_a_publish_on_a_silent_connection_of_a_shared_pool_fails_as_a_publish(pg_migrated, short_limits):
    """The event stores have limits of their own; here the pool is first, so they see a closed connection."""
    event = CrisisDetectedEvent(user_id=uuid4(), session_id=uuid4(), crisis_level=CrisisLevel.CRITICAL,
                                trigger_indicators=["synthetic_indicator"], detection_layer=1,
                                confidence=Decimal("0.9"), escalation_action="page_on_call")
    async with _shared(pg_migrated) as it:
        store = PostgresOutboxStore(it.pool, source_service=f"svc-06f4-{uuid4().hex[:8]}")
        publisher = EventPublisher(MockKafkaProducerAdapter(), store)
        await publisher.start()
        it.silence()
        with pytest.raises(EventPublishError):
            await _within(publisher.publish(event, "test.ws06f4"), 5)
        await _within(publisher.publish(event, "test.ws06f4"), 5)
        assert await publisher.flush_outbox() == 1


async def test_after_ten_silent_connections_the_pool_has_ten_that_work(pg_migrated, short_limits):
    async def query() -> int:
        with acting_as_user(USER):
            async with it.acquire() as conn:
                pid = await conn.fetchval(PID)
                await conn.execute("SELECT pg_sleep(0.2)")
                return pid

    async with _shared(pg_migrated, size=10) as it:
        before = set(await asyncio.gather(*(query() for _ in range(10))))
        assert len(before) == 10
        it.silence()
        lost = await _within(asyncio.gather(*(query() for _ in range(10)), return_exceptions=True), 5)
        assert [type(e) for e in lost] == [LOST] * 10
        after = set(await _within(asyncio.gather(*(query() for _ in range(10))), 5))
        assert len(after) == 10 and not after & before
        assert (it.pool.get_size(), it.pool.get_idle_size()) == (10, 10)
        assert {await conn.fetchval(WHO) for conn in [await it.pool.acquire() for _ in range(10)]} <= {None, ""}


async def test_a_connection_that_goes_silent_while_it_is_opened_does_not_hold_up_the_caller(pg_migrated, short_limits):
    """After the login, when the pool sets up the codecs: asyncpg waits to close such a connection without a limit."""
    async with _shared(pg_migrated) as it:
        (await it.pool.acquire()).terminate()
        it.proxy.silent_after = b"server_version"
        with pytest.raises(DatabaseError):
            await _within(CPM.acquire(it.name, timeout=0.5).__aenter__(), 3)
        assert it.proxy.silent_after is None
        assert await _within(it.pid(), 3)


async def test_a_pool_with_silent_connections_can_be_closed(pg_migrated, short_limits):
    async with _shared(pg_migrated, size=3) as it:
        it.silence()
        with pytest.raises(TimeoutError):
            await _within(it.pool.fetchval("SELECT 1", timeout=0.2), 3)
        await _within(CPM.close_pool(it.name), 3)
