"""WS-06.F4 without a database: every shared pool is watched, and the pieces the real PostgreSQL cannot be made to show.

The behaviour is tested in ``tests/realinfra/event-plane/test_ws06_f4_no_call_hangs_pg.py``.
"""
from __future__ import annotations

import asyncio
import contextlib
import socket
import ssl
import sys
from collections.abc import AsyncIterator, Callable
from types import SimpleNamespace
from typing import Any

import asyncpg
import pytest

from solace_common.request_context import acting_as_user
from solace_infrastructure import postgres, silent_connections
from solace_infrastructure.database.connection_manager import ConnectionPoolManager as CPM
from solace_infrastructure.postgres import PostgresClient, PostgresSettings

SETTINGS = {"_env_file": None, "host": "db.internal", "password": "synthetic-pw-06f4"}


@pytest.fixture
def created(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    async def create_pool(**kwargs: Any) -> Any:
        calls.append(kwargs)
        return SimpleNamespace()

    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.setattr(asyncpg, "create_pool", create_pool)
    return calls


async def test_both_kinds_of_shared_pool_open_watched_connections(created):
    await CPM.register_pool("ws06f4", PostgresSettings(**SETTINGS))
    try:
        await CPM.get_pool("ws06f4")
    finally:
        for registry in (CPM._pools, CPM._pool_configs, CPM._locks):
            registry.pop("ws06f4", None)
    await PostgresClient(PostgresSettings(**SETTINGS)).connect()
    assert len(created) == 2
    for options in created:
        assert issubclass(options["connection_class"], silent_connections._WatchedConnection)
        assert options["timeout"] == silent_connections.CONNECT_SECONDS
        assert options["connection_class"]._watch._dsn == options["dsn"]
    # Two pools can lead to two servers, so each has a watch of its own.
    assert created[0]["connection_class"]._watch is not created[1]["connection_class"]._watch


def test_a_caller_gets_its_error_within_20_seconds():
    limits = silent_connections
    assert limits.ANSWER_DUE_SECONDS + limits.HOST_ANSWER_SECONDS <= 20
    assert limits.ANSWER_DUE_SECONDS + 2 * limits.LOOK_AGAIN_SECONDS <= 20
    assert limits.RELEASE_SECONDS + limits.CANCEL_ANSWER_SECONDS <= 20
    assert postgres.RLS_RESET_TIMEOUT_SECONDS + limits.CANCEL_ANSWER_SECONDS <= 20
    assert limits.CONNECT_SECONDS <= 20


async def test_a_reset_of_the_user_that_is_not_answered_closes_the_connection(monkeypatch):
    class Conn:
        terminated = False

        async def execute(self, sql: str, *args: Any) -> None:
            if not args:
                await asyncio.Event().wait()

        def terminate(self) -> None:
            self.terminated = True

    monkeypatch.setattr(postgres, "RLS_RESET_TIMEOUT_SECONDS", 0.05)
    conn = Conn()
    with acting_as_user("06f40000-0000-4000-8000-000000000002"):
        async with asyncio.timeout(2):
            await postgres._reset_rls_user(conn)
    assert conn.terminated


class _FailsToEnd:
    """A connection whose COMMIT or ROLLBACK fails, and which may be closed by that."""

    _top_xact, _pool_release_ctr = None, 0
    _protocol = SimpleNamespace(is_in_transaction=lambda: False)

    def __init__(self, *, closes: bool) -> None:
        self._closes, self._closed = closes, False

    def is_closed(self) -> bool:
        return self._closed

    async def execute(self, sql: str) -> None:
        if not sql.startswith("BEGIN"):
            self._closed = self._closes
            raise RuntimeError(f"of the {sql.rstrip(';').lower()}")


@pytest.mark.parametrize(("closes", "seen"), [(True, "of the caller"), (False, "of the rollback")])
async def test_a_failed_rollback_hides_the_error_of_the_block_only_while_the_connection_lives(closes, seen):
    """On a living connection the work may not be undone (a savepoint, for one), so the caller must hear of it."""

    async def block() -> None:
        async with silent_connections._Transaction(_FailsToEnd(closes=closes), None, False, False):
            raise ValueError("of the caller")

    with pytest.raises((ValueError, RuntimeError), match=seen):
        await block()


async def test_a_failed_commit_is_always_an_error():
    with pytest.raises(RuntimeError, match="of the commit"):
        async with silent_connections._Transaction(_FailsToEnd(closes=True), None, False, False):
            pass


def _row(pid: int, wait_event: str | None, since: object, mine: bool = False) -> dict[str, Any]:
    return {"pid": pid, "wait_event": wait_event, "state_change": since, "mine": mine}


class _Probe:
    """Answers the looks in turn, as a server where this login has the pid 1."""

    def __init__(self, *looks: list[dict[str, Any]], peer: tuple[str, int] = ("10.0.0.1", 5432)) -> None:
        self._looks = list(looks)
        self._transport = SimpleNamespace(get_extra_info=lambda _: peer)

    def get_server_pid(self) -> int:
        return 1

    async def fetch(self, sql: str, pids: list[int]) -> list[dict[str, Any]]:
        return self._looks.pop(0)


class _Late:
    peer = ("10.0.0.1", 5432)
    dropped: str | None = None

    def __init__(self, *arrived: int) -> None:
        self._arrived = list(arrived)

    def arrived(self) -> int:
        return self._arrived.pop(0) if self._arrived else 0

    def get_server_pid(self) -> int:
        return 42

    def is_closed(self) -> bool:
        return False

    def drop(self, reason: str) -> None:
        self.dropped = reason


ME = _row(1, None, "now", mine=True)


@pytest.mark.parametrize(("probe", "dropped"), [
    (_Probe([ME]), "unknown_to_the_server"),
    (_Probe([ME, _row(42, "ClientRead", "t1")], [ME, _row(42, "ClientRead", "t1")]), "server_waits_for_us"),
    (_Probe([ME, _row(42, "ClientRead", "t1")], [ME, _row(42, "ClientRead", "t2")]), None),  # a next step arrived
    (_Probe([ME, _row(42, "ClientRead", "t1")], [ME, _row(42, None, "t1")]), None),
    (_Probe([ME, _row(42, "DataFileRead", "t1")]), None),
    (_Probe([ME, _row(42, None, None)]), None),  # this login may not see what the other one does
    (_Probe([ME, _row(42, "ClientRead", None)]), None),  # track_activities is off
    (_Probe([_row(7, None, "now", mine=True)]), None),  # a pooler: our id is not that of the server
    (_Probe([ME], peer=("10.0.0.2", 5432)), None),  # another server, which cannot know the connection
])
async def test_only_a_connection_that_cannot_answer_is_dropped(monkeypatch, probe, dropped):
    monkeypatch.setattr(silent_connections, "LOOK_AGAIN_SECONDS", 0.0)
    watch, conn = silent_connections._Watch("postgresql://db.internal", None), _Late()
    watch._late[object()] = conn
    await watch._compare(probe)
    assert conn.dropped == dropped
    assert len(watch._late) == (dropped is None)


@pytest.mark.parametrize(("arrived", "dropped"), [([400, 900], None), ([900, 900], "server_waits_for_us")])
async def test_a_statement_that_is_still_being_sent_is_no_silence(monkeypatch, arrived, dropped):
    monkeypatch.setattr(silent_connections, "LOOK_AGAIN_SECONDS", 0.0)
    watch, conn = silent_connections._Watch("postgresql://db.internal", None), _Late(*arrived)
    watch._late[object()] = conn
    await watch._compare(_Probe(*[[ME, _row(42, "ClientRead", "t1")]] * 2))
    assert conn.dropped == dropped


def _tls(protocol: int) -> ssl.SSLContext:
    """Without a certificate, so nobody is verified."""
    context = ssl.SSLContext(protocol)
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    context.maximum_version = ssl.TLSVersion.TLSv1_2
    context.set_ciphers("AECDH-AES128-SHA:@SECLEVEL=0")
    return context


class _OnTheNetwork(silent_connections._WatchedConnection):
    """A real one, as far as the network goes."""

    dropped: str | None = None

    def __init__(self, transport: Any) -> None:
        self._transport, self._protocol = transport, None

    def get_server_pid(self) -> int:
        return 42

    def is_closed(self) -> bool:
        return False

    def drop(self, reason: str) -> None:
        self.dropped = reason


@contextlib.asynccontextmanager
async def _large_statement(*, tls: bool) -> AsyncIterator[tuple[_OnTheNetwork, Callable[[], None]]]:
    """A connection with 8 MB to send, of which most still waits here, and what makes the host take some of it."""
    loop = asyncio.get_running_loop()

    def accept() -> socket.socket:
        there = listener.accept()[0]
        there.settimeout(5)
        return _tls(ssl.PROTOCOL_TLS_SERVER).wrap_socket(there, server_side=True) if tls else there

    def take(size: int = 130_000) -> None:
        while size > 0:
            size -= len(host.recv(16384))

    with socket.create_server(("127.0.0.1", 0)) as listener, socket.socket() as here:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 65536)
        here.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 65536)
        here.connect(listener.getsockname())
        here.setblocking(False)
        accepted = asyncio.create_task(asyncio.to_thread(accept))
        transport, protocol = await loop.create_connection(asyncio.Protocol, sock=here)
        if tls:
            transport = await loop.start_tls(transport, protocol, _tls(ssl.PROTOCOL_TLS_CLIENT))
        with await accepted as host:
            transport.write(bytes(8_000_000))
            await asyncio.to_thread(take, 1_000_000)
            await asyncio.sleep(0.1)
            try:
                yield _OnTheNetwork(transport), take
            finally:
                transport.abort()
                await asyncio.sleep(0)


@pytest.mark.skipif(sys.platform != "linux", reason="the other kernels do not tell what has arrived")
@pytest.mark.parametrize("loop", ["asyncio", "uvloop"])  # the services run on uvloop
@pytest.mark.parametrize("tls", [False, True], ids=["plain", "tls"])
@pytest.mark.parametrize(("arrives", "dropped"), [(True, None), (False, "server_waits_for_us")])
def test_what_arrives_at_the_host_is_seen_on_every_kind_of_connection(monkeypatch, loop, tls, arrives, dropped):
    """The second look comes when the kernel's queue was filled up to the same length again, so that tells nothing."""
    from fcntl import ioctl
    from termios import TIOCOUTQ

    monkeypatch.setattr(silent_connections, "LOOK_AGAIN_SECONDS", 0.1)

    async def look_twice() -> str | None:
        async with _large_statement(tls=tls) as (conn, take):

            def queue() -> bytes:
                return ioctl(conn._transport.get_extra_info("socket").fileno(), TIOCOUTQ, bytes(4))

            before = queue()

            class Probe(_Probe):
                async def fetch(self, sql: str, pids: list[int]) -> list[dict[str, Any]]:
                    if arrives and len(self._looks) == 1:
                        for _ in range(40):  # nearly always found within a few
                            await asyncio.to_thread(take)
                            await asyncio.sleep(0.02)
                            if queue() == before:
                                break
                    return await super().fetch(sql, pids)

            watch = silent_connections._Watch("postgresql://db.internal", None)
            watch._late[object()] = conn
            await watch._compare(Probe(*[[ME, _row(42, "ClientRead", "t1")]] * 2, peer=conn.peer))
            return conn.dropped

    with asyncio.Runner(loop_factory=pytest.importorskip("uvloop").new_event_loop if loop == "uvloop" else None) as run:
        assert run.run(look_twice()) == dropped


@pytest.mark.parametrize("tls", [False, True], ids=["plain", "tls"])
async def test_a_connection_that_is_lost_between_the_looks_does_not_hide_the_others(monkeypatch, tls):
    monkeypatch.setattr(silent_connections, "LOOK_AGAIN_SECONDS", 0.1)
    async with _large_statement(tls=tls) as (conn, _):
        watch, other = silent_connections._Watch("postgresql://db.internal", None), _Late()
        other.peer = conn.peer
        watch._late = {object(): conn, object(): other}
        asyncio.get_running_loop().call_later(0.05, conn._transport.abort)
        await watch._compare(_Probe(*[[ME, _row(42, "ClientRead", "t1")]] * 2, peer=conn.peer))
        assert other.dropped == "server_waits_for_us"
