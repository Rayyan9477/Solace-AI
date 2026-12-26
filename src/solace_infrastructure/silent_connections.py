"""Finds and closes database connections that went silent (WS-06.F4).

After a failover, a frozen host or a dropped route nothing answers on a pooled connection, and nobody closes it. asyncpg
then holds its caller for ``command_timeout``, and without any limit once a statement was cancelled. A short limit on
statements would also cut off the slow ones (an erasure, an export, a wait for a lock), so a statement that is not
answered in time only makes the pool ask, on connections of its own:

1. Does the host of the connection answer at all?
2. What does the server do for the connection? One that works on the statement is slow, and stays. One that is gone, or
   that waits for us while we wait for it, will never answer.

A silent connection is closed. Its statement fails with ``asyncpg.ConnectionDoesNotExistError``, as when the server
closes a connection, and the pool opens another one. When nobody can tell, the statement goes on until its
``command_timeout``: the server cannot be asked (no login, a pooler between), or it is stuck in the middle of a large
result, which looks the same on a slow network.

A large statement that is still on its way looks to the server like a silent connection. It is told apart by what arrives
at the other end of our own connection. So something in between that takes the statement quickly, and passes it on slowly,
makes it look silent: it is closed after about 12 s, or later when it takes longer to be taken.

:func:`watched_pool_options` gives a pool such connections, also to those who use the pool without
``ConnectionPoolManager``. Not watched, because no service uses them: COPY, cursors and explicitly prepared statements.
"""
from __future__ import annotations

import asyncio
import contextlib
import functools
import socket
import ssl
import struct
import sys
from collections.abc import Callable, Coroutine, Iterable
from typing import Any, ClassVar, Final

import asyncpg
import structlog
from asyncpg.transaction import Transaction

logger = structlog.get_logger(__name__)

# A caller on a silent connection gets its error after about 8 s when the server no longer knows the connection, 12 s
# when only the route was dropped, and 14 s when the host does not answer.
ANSWER_DUE_SECONDS = 8.0
HOST_ANSWER_SECONDS = 6.0
# Between two looks. An answer that is under way for so long is as good as lost. The first statement of its kind takes
# two answers, so a database that is late with every one of them is not cut off.
LOOK_AGAIN_SECONDS = 4.0
# To log in and look twice. A server that takes longer is alive, and is asked again.
ACTIVITY_SECONDS = 20.0
# How long the answer to a cancelled statement may take. Its caller waits for it: the connection must be free, or
# closed, before the ROLLBACK, the reset of the RLS user and the release, which would all wait for it without a limit.
CANCEL_ANSWER_SECONDS = 3.0
# For the reset, or the goodbye, when a connection comes back to the pool. A borrower may give a shorter one, but not a
# longer one: asyncpg takes the time that they would have waited for a connection.
RELEASE_SECONDS = 10.0
CLOSE_SECONDS = 5.0
# For the login of a new connection; asyncpg waits 60 s. It takes about five answers.
CONNECT_SECONDS = 15.0

_SSL_REQUEST: Final = struct.pack("!II", 8, 80877103)  # every server answers it with one byte, before any login
_BYTES_ACKED: Final = slice(120, 128)  # tcpi_bytes_acked in the tcp_info of Linux
_ACTIVITY_SQL: Final = """
SELECT pid, wait_event, state_change, pid = pg_backend_pid() AS mine
FROM pg_catalog.pg_stat_activity WHERE pid = ANY($1::int[]) OR pid = pg_backend_pid()
"""


def watched_pool_options(dsn: str, ssl_context: ssl.SSLContext | None) -> dict[str, Any]:
    """Arguments for ``asyncpg.create_pool``, for one pool that connects with ``dsn`` and ``ssl_context``."""
    watch = _Watch(dsn, ssl_context)
    return {
        "connection_class": type("WatchedConnection", (_WatchedConnection,), {"__slots__": (), "_watch": watch}),
        "timeout": CONNECT_SECONDS,
    }


def _statement(name: str) -> Callable[..., Coroutine[Any, Any, Any]]:
    """The method ``name`` of an asyncpg connection, watched."""
    method = getattr(asyncpg.Connection, name)

    @functools.wraps(method)
    async def watched(self: _WatchedConnection, *args: Any, **kwargs: Any) -> Any:
        return await self._answered(method(self, *args, **kwargs))

    return watched


class _WatchedConnection(asyncpg.Connection):
    __slots__ = ("_in_reset",)
    _watch: ClassVar[_Watch]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._in_reset = False

    execute = _statement("execute")
    executemany = _statement("executemany")
    fetch = _statement("fetch")
    fetchmany = _statement("fetchmany")
    fetchrow = _statement("fetchrow")
    fetchval = _statement("fetchval")
    set_type_codec = _statement("set_type_codec")  # queries the server, when a pool opens a connection

    @property
    def peer(self) -> Any:
        return self._transport.get_extra_info("peername")

    def arrived(self) -> int:
        """A number that changes when something that we sent arrives at the host. Linux counts the bytes, with TLS too.
        Elsewhere it is what waits in this process, and nothing with TLS: a large statement can be cut off there."""
        sock = self._transport.get_extra_info("socket")
        if sys.platform == "linux" and sock is not None:
            with contextlib.suppress(OSError, ValueError):  # closed, or a unix socket
                info = sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_INFO, _BYTES_ACKED.stop)
                return int.from_bytes(info[_BYTES_ACKED], sys.byteorder)
        return self._transport.get_write_buffer_size()

    async def _answered(self, statement: Coroutine[Any, Any, Any]) -> Any:
        token = object()
        timer = self._loop.call_later(ANSWER_DUE_SECONDS, self._watch.is_late, token, self)
        try:
            return await statement
        except (TimeoutError, asyncio.CancelledError):
            await self._wait_for_cancelled_statement()
            raise
        finally:
            timer.cancel()
            self._watch.is_done(token)

    async def _wait_for_cancelled_statement(self) -> None:
        if self.is_closed() or not self._protocol._is_cancelling():
            return
        try:
            async with asyncio.timeout(CANCEL_ANSWER_SECONDS):
                await self._protocol._wait_for_cancellation()
        except BaseException as exc:
            self.drop("cancelled_statement_not_answered", exc)
            if not isinstance(exc, Exception):  # cancelled once more
                raise

    def drop(self, reason: str, exc: BaseException | None = None) -> None:
        logger.warning("database_connection_dropped", reason=reason, error_type=type(exc).__name__ if exc else None)
        self.terminate()

    def transaction(
        self, *, isolation: str | None = None, readonly: bool = False, deferrable: bool = False
    ) -> _Transaction:
        self._check_open()
        return _Transaction(self, isolation, readonly, deferrable)

    async def reset(self, *, timeout: float | None = None) -> None:
        """The pool resets every connection that comes back. The work of the borrower is done by then, or has failed
        with an error of its own, so a reset that fails closes the connection, and is only logged."""
        self._in_reset = True
        try:
            await super().reset(timeout=RELEASE_SECONDS if timeout is None else min(timeout, RELEASE_SECONDS))
        except Exception as exc:
            self.drop("reset_failed", exc)
        finally:
            self._in_reset = False
            if self.is_closed():
                self._cleanup()

    def _cleanup(self) -> None:
        """Gives the place in the pool back when the connection is closed, whoever closed it. The release goes on after
        the reset, with the connection that has the place by then. So the place stays taken until the reset is over;
        otherwise that is the connection of the next borrower, which is handed out twice, with user and transaction."""
        if not self._in_reset:
            super()._cleanup()

    async def close(self, *, timeout: float | None = None) -> None:
        """Says goodbye and waits for the server to hang up, which a silent one never does."""
        try:
            await super().close(timeout=CLOSE_SECONDS if timeout is None else min(timeout, RELEASE_SECONDS))
        except TimeoutError as exc:
            self.drop("close_not_answered", exc)


class _Transaction(Transaction):
    """A transaction whose block failed keeps that error when its connection is closed: it is rolled back then."""

    async def __aexit__(self, extype: Any, ex: Any, tb: Any) -> None:
        try:
            await super().__aexit__(extype, ex, tb)
        except Exception:
            if ex is None or not self._connection.is_closed():
                raise


class _Watch:
    """Asks about the late statements of one pool, for all of them at once."""

    def __init__(self, dsn: str, ssl_context: ssl.SSLContext | None) -> None:
        self._dsn, self._ssl = dsn, ssl_context
        self._late: dict[object, _WatchedConnection] = {}
        self._task: asyncio.Task[None] | None = None

    def is_late(self, token: object, conn: _WatchedConnection) -> None:
        self._late[token] = conn
        if self._task is None:
            self._task = asyncio.get_running_loop().create_task(self._run())

    def is_done(self, token: object) -> None:
        if self._late.pop(token, None) is not None and not self._late and self._task is not None:
            self._task.cancel()
            self._task = None

    async def _run(self) -> None:
        try:
            while self._late:
                asked = set(self._late)
                try:
                    await self._look()
                except Exception as exc:  # the server is there, but does not tell
                    logger.warning("silent_connection_check_failed", error_type=type(exc).__name__)
                if self._late.keys() <= asked:
                    await asyncio.sleep(LOOK_AGAIN_SECONDS)
        finally:
            if self._task is asyncio.current_task():
                self._task = None

    def _drop(self, tokens: Iterable[object], reason: str) -> None:
        for token in tokens:
            if conn := self._late.pop(token, None):
                conn.drop(reason)

    async def _look(self) -> None:
        hosts = list({conn.peer for conn in self._late.values()})
        answers = await asyncio.gather(*map(_host_answers, hosts))
        dead = {host for host, answered in zip(hosts, answers, strict=True) if not answered}
        self._drop([token for token, conn in self._late.items() if conn.peer in dead], "host_does_not_answer")
        if not self._late:
            return
        async with asyncio.timeout(ACTIVITY_SECONDS):
            probe = await asyncpg.connect(self._dsn, ssl=self._ssl, statement_cache_size=0)
            try:
                await self._compare(probe)
            finally:
                probe.terminate()

    async def _compare(self, probe: asyncpg.Connection) -> None:
        # The name of the host can lead to another server by now, which knows nothing about the old connections.
        peer = probe._transport.get_extra_info("peername")
        pids = {token: conn.get_server_pid() for token, conn in self._late.items()
                if conn.peer == peer and not conn.is_closed()}
        before = await self._activity(probe, pids.values())
        if before is None:
            return
        self._drop([token for token, pid in pids.items() if pid not in before], "unknown_to_the_server")
        waiting = {token: pid for token, pid in pids.items() if token in self._late and _waits_for_us(before[pid])}
        if not waiting:
            return
        arrived = {token: self._late[token].arrived() for token in waiting}
        await asyncio.sleep(LOOK_AGAIN_SECONDS)
        after = await self._activity(probe, waiting.values()) or {}
        # The same row means that the server got no whole message from us in between. A large one can still be on its
        # way, and then more of it has arrived.
        self._drop([token for token, pid in waiting.items() if after.get(pid) == before[pid]
                    and token in self._late and self._late[token].arrived() == arrived[token]], "server_waits_for_us")

    async def _activity(self, probe: asyncpg.Connection, pids: Iterable[int]) -> dict[int, asyncpg.Record] | None:
        """What the server does for each of ``pids``; None behind a pooler, whose ids are not those of the server."""
        rows = {row["pid"]: row for row in await probe.fetch(_ACTIVITY_SQL, list(pids))}
        mine = rows.get(probe.get_server_pid())
        return rows if mine is not None and mine["mine"] else None


def _waits_for_us(row: asyncpg.Record) -> bool:
    """Between two statements, and between the steps of one. Without ``track_activities`` there is no time."""
    return row["wait_event"] == "ClientRead" and row["state_change"] is not None


async def _host_answers(peer: Any) -> bool:
    """Whether a server answers at ``peer``, the address that a connection leads to. A unix socket always does."""
    if not isinstance(peer, tuple):
        return True
    with contextlib.suppress(TimeoutError):
        async with asyncio.timeout(HOST_ANSWER_SECONDS):
            while True:
                with contextlib.suppress(OSError):
                    reader, writer = await asyncio.open_connection(*peer[:2])
                    try:
                        writer.write(_SSL_REQUEST)
                        if await reader.read(1):
                            return True
                    finally:
                        writer.close()
                await asyncio.sleep(HOST_ANSWER_SECONDS / 10)
    return False
