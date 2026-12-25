"""
Solace-AI Orchestrator Service - Thread Registry (MVP-070).

Which user owns a chat thread. A thread is bound to the user who names it first; nobody else can use or read it. The
rows of ``orchestrator_threads`` (slot 016) hold ids, counters and times, never message text.

Every statement of the Postgres registry runs as ``solace_app`` on behalf of the user it is asked for, so row level
security applies also when a caller forgets to act as that user.
"""
from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal, Protocol
from uuid import UUID

import structlog

from solace_common.request_context import acting_as_user
from solace_infrastructure.database.connection_manager import ConnectionPoolManager
from solace_infrastructure.gdpr.erasure import UserDataErasure, run_within
from solace_infrastructure.runtime import StartupDependencyError
from solace_infrastructure.runtime.http import spec_is_strict
from solace_security.production_guards import is_strict_environment

if TYPE_CHECKING:
    from solace_infrastructure.runtime import ServiceRuntime

    from ..langgraph.graph_builder import OrchestratorGraphBuilder

logger = structlog.get_logger(__name__)

COMPONENT = "thread_registry"
# The width of the columns ``thread_id`` and ``session_id``.
MAX_ID_LENGTH = 200
# The names under which an erasure reports the two stores (IF-16, the contract ``orchestrator__user``).
CHECKPOINTS_STORE = "orchestrator_checkpoints"
THREADS_STORE = "orchestrator_threads"
# A close first screens for 1 s what still waits in the socket. An erasure has about 3 s for each of its parts, and a
# client that is gone never answers a close.
CLOSE_SOCKETS_SECONDS = 2.0

Channel = Literal["rest", "ws"]
Provider = Literal["therapy", "diagnosis"]
# Closes the open sockets of a user id, with 4401.
CloseSockets = Callable[[str], Awaitable[object]]

_UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
_THREAD_ID = re.compile(rf"({_UUID})(?::(.+))?", re.IGNORECASE | re.ASCII | re.DOTALL)
# Both return the fields of ``ThreadBinding``.
_BIND = """
    INSERT INTO orchestrator_threads (thread_id, user_id, session_id, channel) VALUES ($1, $2, $3, $4)
    ON CONFLICT (thread_id) DO NOTHING
    RETURNING thread_id, user_id, session_id, channel, therapy_session_id, diagnosis_session_id, diagnosis_turns, last_turn_id
"""
_FIND = """
    SELECT thread_id, user_id, session_id, channel, therapy_session_id, diagnosis_session_id, diagnosis_turns, last_turn_id
    FROM orchestrator_threads WHERE thread_id = $1 AND user_id = $2
"""
# The provider picks one of these texts; no value from outside becomes a part of the SQL.
_SET_PROVIDER_SESSION = {
    "therapy": "UPDATE orchestrator_threads SET therapy_session_id = $3 WHERE thread_id = $1 AND user_id = $2",
    "diagnosis": "UPDATE orchestrator_threads SET diagnosis_session_id = $3, "
                 "diagnosis_turns = COALESCE($4, diagnosis_turns) WHERE thread_id = $1 AND user_id = $2",
}


@dataclass(frozen=True)
class ThreadBinding:
    """A thread and its owner, with the provider sessions that belong to it. ``user_id`` is a lower-case UUID."""
    thread_id: str
    user_id: str
    session_id: str
    channel: str
    therapy_session_id: UUID | None = None
    diagnosis_session_id: UUID | None = None
    diagnosis_turns: int = 0
    last_turn_id: UUID | None = None


class ThreadNotOwned(Exception):  # noqa: N818 - the name of the published interface
    """The thread is another user's, or the id can be nobody's. The message never says which, and names no id."""

    def __init__(self) -> None:
        super().__init__("the thread does not belong to this user")


class ThreadRegistry(Protocol):
    """Who owns a thread. ``user_id`` is a UUID; another value raises ``ValueError``."""

    async def bind_or_verify(self, *, thread_id: str, user_id: str, session_id: str, channel: Channel) -> ThreadBinding:
        """
        The user's binding of the thread; a thread that nobody has used becomes the user's.

        Raises:
            ThreadNotOwned: The thread is another user's, or one of the ids cannot be a thread or session id.
        """
        ...

    async def get_binding(self, thread_id: str, user_id: str) -> ThreadBinding | None:
        """The binding when the thread is the user's, else None."""
        ...

    async def set_provider_session(
        self, thread_id: str, user_id: str, provider: Provider, session_id: UUID | None, *,
        diagnosis_turns: int | None = None,
    ) -> None:
        """Store or clear a provider session. ``diagnosis_turns`` stays as it is when omitted. No-op when not bound."""
        ...

    async def record_turn(self, thread_id: str, user_id: str, turn_id: UUID) -> None:
        """Note the last answered turn. No-op when the thread is not bound to the user. Never raises."""
        ...

    async def list_threads(self, user_id: str) -> list[str]:
        """The user's threads, oldest first."""
        ...

    async def delete_user_threads(self, user_id: str) -> int:
        """Forget every thread of the user (erasure only, never behind a route). Returns how many there were."""
        ...


def _is_storable(value: str) -> bool:
    """Whether Postgres can keep ``value`` in a column of this width."""
    try:
        value.encode()
    except UnicodeEncodeError:
        return False
    return len(value) <= MAX_ID_LENGTH and "\x00" not in value


def _canonical(user_id: str) -> str:
    """The user id as Postgres writes it."""
    try:
        return str(UUID(str(user_id)))
    except ValueError:
        raise ValueError("the thread registry needs a UUID user id") from None


def validate_thread_id(thread_id: str, user_id: str) -> bool:
    """
    Whether ``user_id`` may name this thread at all: a UUID, or the user's own id with a session, ``<user>:<session>``.

    Another user's session thread is refused by its name, so nobody can bind it before that user does.
    """
    match = _THREAD_ID.fullmatch(thread_id)
    if match is None or not _is_storable(thread_id):
        return False
    return match[2] is None or match[1].lower() == str(user_id).lower()


def _check_ids(thread_id: str, user_id: str, session_id: str) -> None:
    if not validate_thread_id(thread_id, user_id) or not _is_storable(session_id):
        raise ThreadNotOwned


def _check_provider(provider: str) -> None:
    if provider not in _SET_PROVIDER_SESSION:
        raise ValueError("provider must be 'therapy' or 'diagnosis'")


class PostgresThreadRegistry:
    """The registry in ``orchestrator_threads``."""

    def __init__(self, pool_name: str = "default") -> None:
        self._pool_name = pool_name

    @asynccontextmanager
    async def _acting(self, user_id: str) -> AsyncIterator[tuple[Any, UUID]]:
        """A connection that sees the rows of ``user_id`` only."""
        owner = UUID(_canonical(user_id))
        with acting_as_user(owner):
            async with ConnectionPoolManager.acquire(self._pool_name) as conn:
                yield conn, owner

    async def bind_or_verify(self, *, thread_id: str, user_id: str, session_id: str, channel: Channel) -> ThreadBinding:
        _check_ids(thread_id, _canonical(user_id), session_id)
        async with self._acting(user_id) as (conn, owner):
            row = await conn.fetchrow(_BIND, thread_id, owner, session_id, channel)
            if row is None:
                # Somebody has it. A statement of its own, so that it sees a row that was bound a moment ago; row level
                # security hides the row of another user.
                row = await conn.fetchrow(_FIND, thread_id, owner)
        if row is None:
            raise ThreadNotOwned
        return _binding(row)

    async def get_binding(self, thread_id: str, user_id: str) -> ThreadBinding | None:
        if not validate_thread_id(thread_id, _canonical(user_id)):
            return None
        async with self._acting(user_id) as (conn, owner):
            row = await conn.fetchrow(_FIND, thread_id, owner)
        return _binding(row) if row is not None else None

    async def set_provider_session(
        self, thread_id: str, user_id: str, provider: Provider, session_id: UUID | None, *,
        diagnosis_turns: int | None = None,
    ) -> None:
        _check_provider(provider)
        values = [session_id, diagnosis_turns] if provider == "diagnosis" else [session_id]
        async with self._acting(user_id) as (conn, owner):
            await conn.execute(_SET_PROVIDER_SESSION[provider], thread_id, owner, *values)

    async def record_turn(self, thread_id: str, user_id: str, turn_id: UUID) -> None:
        try:
            async with self._acting(user_id) as (conn, owner):
                await conn.execute(
                    "UPDATE orchestrator_threads SET last_turn_id = $3, last_turn_at = now() "
                    "WHERE thread_id = $1 AND user_id = $2",
                    thread_id, owner, turn_id,
                )
        except Exception as e:
            logger.warning("thread_turn_not_recorded", error_type=type(e).__name__, turn_id=str(turn_id))

    async def list_threads(self, user_id: str) -> list[str]:
        async with self._acting(user_id) as (conn, owner):
            rows = await conn.fetch(
                "SELECT thread_id FROM orchestrator_threads WHERE user_id = $1 ORDER BY created_at, thread_id", owner
            )
        return [row["thread_id"] for row in rows]

    async def delete_user_threads(self, user_id: str) -> int:
        async with self._acting(user_id) as (conn, owner):
            rows = await conn.fetch("DELETE FROM orchestrator_threads WHERE user_id = $1 RETURNING 1", owner)
        return len(rows)


def _binding(row: Any) -> ThreadBinding:
    return ThreadBinding(**{**dict(row), "user_id": str(row["user_id"])})


class InMemoryThreadRegistry:
    """The same in this process only, for development and tests. It forgets every owner at a restart."""

    def __init__(self) -> None:
        """
        Raises:
            StartupDependencyError: In staging and production.
        """
        if is_strict_environment():
            raise StartupDependencyError(COMPONENT, "the in-memory thread registry is not allowed in this environment")
        self._bindings: dict[str, ThreadBinding] = {}

    async def bind_or_verify(self, *, thread_id: str, user_id: str, session_id: str, channel: Channel) -> ThreadBinding:
        owner = _canonical(user_id)
        _check_ids(thread_id, owner, session_id)
        bound = self._bindings.setdefault(thread_id, ThreadBinding(thread_id, owner, session_id, channel))
        if bound.user_id != owner:
            raise ThreadNotOwned
        return bound

    async def get_binding(self, thread_id: str, user_id: str) -> ThreadBinding | None:
        bound = self._bindings.get(thread_id)
        return bound if bound is not None and bound.user_id == _canonical(user_id) else None

    async def set_provider_session(
        self, thread_id: str, user_id: str, provider: Provider, session_id: UUID | None, *,
        diagnosis_turns: int | None = None,
    ) -> None:
        _check_provider(provider)
        bound = await self.get_binding(thread_id, user_id)
        if bound is None:
            return
        if provider == "therapy":
            bound = replace(bound, therapy_session_id=session_id)
        else:
            turns = bound.diagnosis_turns if diagnosis_turns is None else diagnosis_turns
            bound = replace(bound, diagnosis_session_id=session_id, diagnosis_turns=turns)
        self._bindings[thread_id] = bound

    async def record_turn(self, thread_id: str, user_id: str, turn_id: UUID) -> None:
        bound = self._bindings.get(thread_id)
        if bound is not None and bound.user_id == str(user_id).lower():
            self._bindings[thread_id] = replace(bound, last_turn_id=turn_id)

    async def list_threads(self, user_id: str) -> list[str]:
        owner = _canonical(user_id)
        return [thread_id for thread_id, bound in self._bindings.items() if bound.user_id == owner]

    async def delete_user_threads(self, user_id: str) -> int:
        threads = await self.list_threads(user_id)
        for thread_id in threads:
            del self._bindings[thread_id]
        return len(threads)


async def create_thread_registry(runtime: ServiceRuntime) -> ThreadRegistry:
    """
    The registry of the service: in Postgres when the runtime has a pool.

    Raises:
        StartupDependencyError: There is no Postgres, in staging or production.
    """
    if runtime.pg_pool is not None:
        return PostgresThreadRegistry()
    if spec_is_strict(runtime.spec):
        raise StartupDependencyError(COMPONENT, "thread ownership needs Postgres")
    logger.warning("thread_registry_in_memory", reason="no Postgres; the owners of threads are lost at a restart")
    return InMemoryThreadRegistry()


class CheckpointsNotErasedError(Exception):
    """The threads of a user are kept, because a checkpoint may be left. The message names no user."""


async def close_user_sockets(close_sockets: CloseSockets | None, user_id: str) -> None:
    """
    Close the user's sockets, if there is a way to.

    Raises:
        TimeoutError: They were not closed within ``CLOSE_SOCKETS_SECONDS``.
    """
    if close_sockets is not None:
        await run_within(close_sockets(user_id), CLOSE_SOCKETS_SECONDS)


def build_orchestrator_erasure(
    *,
    registry: ThreadRegistry,
    graph_builder: OrchestratorGraphBuilder | asyncio.Future[OrchestratorGraphBuilder],
    close_sockets: CloseSockets | None = None,
) -> UserDataErasure:
    """
    What the orchestrator erases of a deleted user (D-24): every checkpoint, then the threads.

    The checkpoints are found by their user, so one whose thread was never registered goes as well. The sockets are
    closed first, because an open one goes on writing to its thread. When a checkpoint may be left, the threads stay
    too and the erasure is incomplete; it can be repeated.

    Args:
        registry: The threads
        graph_builder: The checkpoints, or a future of it for a consumer that starts before the graph
        close_sockets: How to close the user's sockets. A failure stops nothing here: whoever purges the caches after
            the stores closes the sockets again, and reports it (``close_user_sockets``).
    """
    not_erased: set[str] = set()  # the users whose last deletion of checkpoints has failed, or still runs

    async def checkpoints(user_id: str) -> int:
        not_erased.add(user_id)
        try:
            await close_user_sockets(close_sockets, user_id)
        except Exception as e:
            logger.warning("erased_user_sockets_not_closed", error_type=type(e).__name__)
        # Shielded: an attempt that is cut off would otherwise cancel the future for everybody.
        graph = await asyncio.shield(graph_builder) if asyncio.isfuture(graph_builder) else graph_builder
        deleted = await graph.delete_user_checkpoints(user_id)
        not_erased.discard(user_id)
        return deleted

    async def threads(user_id: str) -> int:
        if user_id in not_erased:
            raise CheckpointsNotErasedError("the checkpoints of the user are not deleted yet")
        return await registry.delete_user_threads(user_id)

    erasure = UserDataErasure()
    erasure.register(CHECKPOINTS_STORE, checkpoints)
    erasure.register(THREADS_STORE, threads)
    return erasure
