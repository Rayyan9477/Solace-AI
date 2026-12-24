"""
Solace-AI Orchestrator Service - Durable LangGraph checkpoints (MVP-066).

A thread's state is PHI: the messages, the replies and the crisis watch. It is stored in the Postgres tables of slot 017
as IF-13 envelopes that only their owner can read. The owner is the user that the turn acts as.

The tables have no row level security, and the library's own bookkeeping stays readable: that a thread exists, its times
and the names of its channels and nodes (so also that the crisis handler ran), but no value. Nothing here creates a
table: ``AsyncPostgresSaver.setup`` is never called.

Staging and production do not start without this store, and refuse a stored value that is not encrypted.
"""
from __future__ import annotations

import asyncio
import base64
import copy
import socket
from collections.abc import Callable, Collection, Iterator
from contextlib import AbstractAsyncContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from typing import Any

import structlog
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.encrypted import EncryptedSerializer
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.serde.types import _DeltaSnapshot
from psycopg import AsyncConnection
from psycopg import Error as PsycopgError
from psycopg.conninfo import conninfo_to_dict, make_conninfo
from psycopg.rows import DictRow, dict_row
from psycopg_pool import AsyncConnectionPool

from solace_common.request_context import get_current_user_id
from solace_infrastructure.postgres import STRICT_SSL_MODE, PostgresSettings, build_ssl_context
from solace_infrastructure.runtime import StartupDependencyError
from solace_security.phi_codec import PHICodec
from solace_security.production_guards import is_strict_environment

logger = structlog.get_logger(__name__)

CIPHER_NAME = "solace-phi-v1"
# The field that the envelopes are bound to. Part of the stored format: another name makes every checkpoint unreadable.
CHECKPOINT_FIELD = "orchestrator_checkpoint"
# The owner outside staging and production when nobody is acting, for example with a user id that is no UUID.
UNBOUND_OWNER = "unbound"

COMPONENT = "checkpointer"
POOL_NAME = "orchestrator-checkpoints"
# How long a turn may wait for a connection.
POOL_WAIT_SECONDS = 3.0
# The runtime gives a closer 5 s.
POOL_CLOSE_SECONDS = 4.0
# The saver runs one statement at a time for all threads, so one that hangs would hold up every turn. The server ends a
# slow one after 10 s. When nothing comes back at all the client gives the connection up, a little later.
ANSWER_SECONDS = 12.0
# How long a connection may take to show that it is alive; the wait for a connection leaves time for another one.
CHECK_SECONDS = 1.0
_CONNECTION_DEFAULTS: dict[str, Any] = {
    "connect_timeout": 3,
    "keepalives": 1,
    "keepalives_idle": 15,
    "keepalives_interval": 5,
    "keepalives_count": 3,
    "tcp_user_timeout": 10000,
    "options": "-c statement_timeout=10000",
}
# The janitor has its own connection and nobody waits for it.
_JANITOR_STATEMENT_SECONDS = 300
# In the stored checkpoint: the names of the channels whose values are in the table of blobs.
_SEALED_CHANNELS = "sealed_channels"


class CheckpointAccessError(Exception):
    """The checkpoint is not the caller's, or cannot be read. Not a ``ValueError``: the runtime maps those to 400."""


def _is_strict(environment: str | None) -> bool:
    """A service is strict when its own environment or the bare ``ENVIRONMENT`` is."""
    return is_strict_environment() or (environment is not None and is_strict_environment(environment))


def checkpoint_owner(*, strict: bool) -> str:
    """
    The user whose checkpoint is read or written.

    Raises:
        CheckpointAccessError: Nobody is acting, in a strict environment.
    """
    owner = get_current_user_id()
    if owner:
        return owner
    if strict:
        raise CheckpointAccessError("a checkpoint is read and written on behalf of a user")
    return UNBOUND_OWNER


class PHICodecCipher:
    """LangGraph's ``CipherProtocol`` on the PHI codec: every value is bound to the acting user."""

    def __init__(self, codec: PHICodec, *, strict: bool = True) -> None:
        self._codec = codec
        self._strict = strict

    def encrypt(self, plaintext: bytes) -> tuple[str, bytes]:
        owner = checkpoint_owner(strict=self._strict)
        text = base64.b64encode(plaintext).decode("ascii")
        return CIPHER_NAME, self._codec.encrypt(text, field=CHECKPOINT_FIELD, owner_id=owner).encode("ascii")

    def decrypt(self, ciphername: str, ciphertext: bytes) -> bytes:
        """
        The plain value.

        Raises:
            CheckpointAccessError: Another owner, an unknown key, or no envelope of ours.
        """
        owner = checkpoint_owner(strict=self._strict)
        if ciphername != CIPHER_NAME:
            raise CheckpointAccessError("the checkpoint was encrypted with another cipher")
        try:
            text = self._codec.decrypt(bytes(ciphertext).decode("ascii"), field=CHECKPOINT_FIELD, owner_id=owner)
            return base64.b64decode(text, validate=True)
        except Exception as e:
            failure = type(e).__name__
        # Raised out here, so that no error with a stored value in it is chained.
        raise CheckpointAccessError(f"the checkpoint cannot be decrypted for this user ({failure})")


class OwnerBoundEncryptedSerializer(EncryptedSerializer):
    """
    Encrypts every value for the acting user, and when ``strict`` refuses a stored value that is not encrypted.

    Only the types on LangGraph's list of safe ones are rebuilt from a stored value, whether or not
    ``LANGGRAPH_STRICT_MSGPACK`` is set (PYSEC-2026-83).
    """

    def __init__(self, cipher: PHICodecCipher, serde: JsonPlusSerializer | None = None, *, strict: bool = True) -> None:
        super().__init__(cipher, serde or JsonPlusSerializer(allowed_msgpack_modules=None))
        self.strict = strict

    def loads_typed(self, data: tuple[str, bytes]) -> Any:
        if self.strict and data[0].partition("+")[2] != CIPHER_NAME:
            raise CheckpointAccessError("a stored checkpoint value is not encrypted")
        return super().loads_typed(data)

    def with_msgpack_allowlist(self, extra_allowlist: Collection[tuple[str, ...]]) -> OwnerBoundEncryptedSerializer:
        """The same serializer that also rebuilds the types of ``extra_allowlist``."""
        return type(self)(self.cipher, self.serde.with_msgpack_allowlist(extra_allowlist), strict=self.strict)


class _Sealed:
    """Hides a channel's value from the library, which writes a plain string or number into the row as it is."""

    __slots__ = ("value",)

    def __init__(self, value: Any) -> None:
        self.value = value


def _cancellations() -> int:
    """How often the running task was cancelled. A block that ends its own, such as ``wait_for``, takes it back."""
    task = asyncio.current_task()
    return task.cancelling() if task is not None else 0


class _BoundedConnection(AsyncConnection[DictRow]):
    """
    A connection that is given up when the server says nothing.

    ``statement_timeout`` does not help when the server or the way to it is silent, and cancelling the task does not
    either: psycopg then waits for the same answer again, without a limit. So the socket is shut down, which ends both
    waits with an ``OperationalError``. It is not closed here, because the event loop may still watch its number.

    Between those two waits psycopg asks the server to cancel the query, over a new connection and for up to 5 s, which
    the limit does not cut. So with a server that is silent there too, a cancelled task ends up to 5 s after the limit.

    In a cancelled task that error stays a cancellation: a turn that was given up would otherwise take it for a failed
    read, and go on.
    """

    _answer_seconds: float | None = None

    @contextmanager
    def answers_within(self, seconds: float) -> Iterator[None]:
        """Another limit than ``ANSWER_SECONDS`` for each answer in this block."""
        self._answer_seconds = seconds
        try:
            yield
        finally:
            self._answer_seconds = None

    async def wait(self, *args: Any, **kwargs: Any) -> Any:
        """Everything that is sent or received on an open connection goes through here."""
        limit = ANSWER_SECONDS if self._answer_seconds is None else self._answer_seconds
        timer = asyncio.get_running_loop().call_later(limit, self._give_up, limit)
        try:
            return await super().wait(*args, **kwargs)
        except PsycopgError:
            if _cancellations():
                raise asyncio.CancelledError from None
            raise
        finally:
            timer.cancel()

    def _give_up(self, limit: float) -> None:
        logger.error("orchestrator_checkpoint_connection_silent", after_seconds=limit)
        try:
            with socket.socket(fileno=socket.dup(self.pgconn.socket)) as connection:
                connection.shutdown(socket.SHUT_RDWR)
        except (OSError, PsycopgError):
            pass  # it is closed already


async def _check_connection(conn: _BoundedConnection) -> None:
    with conn.answers_within(CHECK_SECONDS):
        await AsyncConnectionPool.check_connection(conn)


class _CheckpointPool(AsyncConnectionPool[_BoundedConnection]):
    """
    A pool that keeps a cancellation. The library takes a check that is cancelled for one that failed, and goes on with
    another connection.
    """

    async def getconn(self, timeout: float | None = None) -> _BoundedConnection:
        before = _cancellations()
        try:
            conn = await super().getconn(timeout)
        except PsycopgError:
            if _cancellations() > before:
                raise asyncio.CancelledError from None
            raise
        if _cancellations() > before:
            await self.putconn(conn)
            raise asyncio.CancelledError
        return conn


class OwnerBoundPostgresSaver(AsyncPostgresSaver):
    """
    ``AsyncPostgresSaver`` that puts every channel value, a string or number too, through its serializer.

    It also notes which values it stored. The library leaves out a value whose row is gone, so a damaged thread would
    look like an empty one, without its crisis watch.
    """

    serde: OwnerBoundEncryptedSerializer

    def with_allowlist(self, extra_allowlist: Collection[tuple[str, ...]]) -> OwnerBoundPostgresSaver:
        """
        LangGraph calls this in ``compile`` when ``LANGGRAPH_STRICT_MSGPACK`` is set. Its own version rebuilds a plain
        ``EncryptedSerializer``, which accepts a value that is not encrypted.
        """
        clone = copy.copy(self)
        clone.serde = self.serde.with_msgpack_allowlist(extra_allowlist)
        return clone

    async def aput(
        self, config: Any, checkpoint: Checkpoint, metadata: CheckpointMetadata, new_versions: ChannelVersions
    ) -> Any:
        sealed = {
            channel: value if isinstance(value, _DeltaSnapshot) else _Sealed(value)
            for channel, value in checkpoint["channel_values"].items()
        }
        names = sorted(channel for channel, value in sealed.items() if isinstance(value, _Sealed))
        stored = {**checkpoint, "channel_values": sealed, _SEALED_CHANNELS: names}
        return await super().aput(config, stored, metadata, new_versions)

    def _dump_blobs(
        self, thread_id: str, checkpoint_ns: str, values: dict[str, Any], versions: ChannelVersions
    ) -> list[tuple[str, str, str, str, str, bytes | None]]:
        plain = {channel: value.value if isinstance(value, _Sealed) else value for channel, value in values.items()}
        return super()._dump_blobs(thread_id, checkpoint_ns, plain, versions)

    async def _load_checkpoint_tuple(self, value: DictRow) -> CheckpointTuple:
        if self.serde.strict and value["checkpoint"].get("channel_values"):
            raise CheckpointAccessError("a stored checkpoint value is not encrypted")
        names = value["checkpoint"].pop(_SEALED_CHANNELS, None)
        if names is None or not {channel.decode() for channel, *_ in value["channel_values"] or ()}.issuperset(names):
            raise CheckpointAccessError("a value of the stored checkpoint is missing")
        return await super()._load_checkpoint_tuple(value)

    async def ahas_thread(self, thread_id: str) -> bool:
        """Whether the thread has a checkpoint. Reads no value, so it needs no owner."""
        async with self._cursor() as cur:
            await cur.execute("SELECT 1 FROM checkpoints WHERE thread_id = %s LIMIT 1", (thread_id,))
            return await cur.fetchone() is not None


async def has_thread(saver: BaseCheckpointSaver, thread_id: str) -> bool:
    """Whether ``saver`` holds a checkpoint of the thread, whoever asks."""
    if isinstance(saver, OwnerBoundPostgresSaver):
        return await saver.ahas_thread(thread_id)
    return await saver.aget_tuple({"configurable": {"thread_id": thread_id}}) is not None


@dataclass
class CheckpointerHandle:
    """A checkpointer and the pool that it owns. Not ``durable``: the threads are gone when the process ends."""
    saver: BaseCheckpointSaver
    pool: AsyncConnectionPool | None
    durable: bool

    async def aclose(self) -> None:
        """Close the pool. Can be called again."""
        if self.pool is not None:
            await self.pool.close(timeout=POOL_CLOSE_SECONDS)


def build_conninfo(settings: PostgresSettings, *, environment: str | None = None) -> str:
    """
    The libpq connection string of the service's own database settings. It holds the password: never log it.

    In staging and production (``environment`` or the bare ``ENVIRONMENT``) it is always ``verify-full`` (D-15).

    Raises:
        DatabaseConfigError: Settings that a strict environment must not connect with.
    """
    strict_name = environment if environment is not None and is_strict_environment(environment) else None
    settings.validate_for_environment(strict_name)
    # Only for its checks, among them a root certificate that can be read. libpq loads the file itself.
    build_ssl_context(settings.ssl_mode, settings.ssl_root_cert, environment=strict_name)
    mode = STRICT_SSL_MODE if _is_strict(environment) else settings.ssl_mode.strip() or "prefer"
    root_cert = (settings.ssl_root_cert or "").strip()
    return make_conninfo(
        "",
        # asyncpg wants an IPv6 address in brackets, libpq without them.
        host=",".join(host.strip().removeprefix("[").removesuffix("]") for host in settings.host.split(",")),
        port=settings.port,
        dbname=settings.database,
        user=settings.user,
        password=settings.password.get_secret_value(),
        sslmode=mode,
        **({"sslrootcert": root_cert} if root_cert and mode.startswith("verify-") else {}),
    )


async def _verify_schema(pool: AsyncConnectionPool[_BoundedConnection]) -> None:
    async with pool.connection() as conn:
        row = await (await conn.execute("SELECT max(v) AS version FROM checkpoint_migrations")).fetchone()
    if row["version"] != len(OwnerBoundPostgresSaver.MIGRATIONS) - 1:
        raise RuntimeError("the checkpoint tables belong to another version of langgraph-checkpoint-postgres")


async def _open(
    conninfo: str, codec: PHICodec, *, strict: bool, max_pool_size: int, open_timeout_seconds: float
) -> CheckpointerHandle:
    pool = _CheckpointPool(
        make_conninfo("", **{**_CONNECTION_DEFAULTS, **conninfo_to_dict(conninfo)}),
        connection_class=_BoundedConnection,
        min_size=1,
        max_size=max_pool_size,
        open=False,
        timeout=POOL_WAIT_SECONDS,
        # The pool waits twice as long after each failed attempt to connect. After this time it stops, and the next turn
        # starts again at once. With the default, 300 s, turns would go on failing for minutes after an outage.
        reconnect_timeout=open_timeout_seconds,
        check=_check_connection,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        name=POOL_NAME,
    )
    try:
        await pool.open(wait=True, timeout=open_timeout_seconds)
        await _verify_schema(pool)
        serde = OwnerBoundEncryptedSerializer(PHICodecCipher(codec, strict=strict), strict=strict)
        return CheckpointerHandle(saver=OwnerBoundPostgresSaver(pool, serde=serde), pool=pool, durable=True)
    except BaseException:
        await pool.close()
        raise


async def create_checkpointer(
    *,
    environment: str,
    conninfo: str | None,
    codec: PHICodec | None,
    max_pool_size: int = 4,
    open_timeout_seconds: float = 10.0,
) -> CheckpointerHandle:
    """
    Open the durable, encrypted checkpointer (IF-10).

    Outside staging and production, a missing database or codec gives an in-memory checkpointer and a WARNING; plaintext
    is never written to Postgres.

    Args:
        environment: The service's own environment; the bare ``ENVIRONMENT`` counts too
        conninfo: From ``build_conninfo``; None without a database
        codec: The runtime's PHI codec
        max_pool_size: How many connections the pool may open
        open_timeout_seconds: How long to wait for the first connection

    Raises:
        StartupDependencyError: In staging and production, when it cannot be opened or its tables are not those of the
            installed library.
    """
    strict = _is_strict(environment)
    if codec is None:
        reason = "there is no PHI codec to encrypt with"
    elif conninfo is None:
        reason = "there is no database"
    else:
        try:
            return await _open(conninfo, codec, strict=strict, max_pool_size=max_pool_size,
                               open_timeout_seconds=open_timeout_seconds)
        except Exception as e:  # the class name only: the text can quote the connection
            reason = f"the checkpoint database is not usable ({type(e).__name__})"
    if strict:
        raise StartupDependencyError(COMPONENT, reason)
    logger.warning("orchestrator_checkpoints_in_memory", reason=reason, effect="conversations are lost at a restart")
    return CheckpointerHandle(saver=InMemorySaver(), pool=None, durable=False)


@dataclass(frozen=True)
class JanitorReport:
    """What one run of the janitor deleted."""
    threads_deleted: int
    checkpoints_pruned: int


# Each is one statement that compares with the rows it sees itself. A turn may save between any two of them: to read
# "the newest checkpoint" first and delete later would then take the values that the turn's checkpoint refers to.
_IDLE = "HAVING max((checkpoint->>'ts')::timestamptz) < now() - make_interval(days => %s)"
_FIND_IDLE_THREADS = f"SELECT thread_id FROM checkpoints GROUP BY thread_id {_IDLE}"  # noqa: S608 - a constant
_DELETE_IDLE_THREAD = f"""
WITH gone AS (
    DELETE FROM checkpoints WHERE thread_id IN (
        SELECT thread_id FROM checkpoints WHERE thread_id = %s GROUP BY thread_id {_IDLE}
    ) RETURNING thread_id
) SELECT count(DISTINCT thread_id) AS deleted FROM gone"""  # noqa: S608 - a constant
_DELETE_OLD_CHECKPOINTS = """
WITH gone AS (
    DELETE FROM checkpoints c USING (
        SELECT thread_id, checkpoint_ns, checkpoint_id,
               row_number() OVER (PARTITION BY thread_id, checkpoint_ns ORDER BY checkpoint_id DESC) AS place
        FROM checkpoints
    ) ranked
    WHERE c.thread_id = ranked.thread_id AND c.checkpoint_ns = ranked.checkpoint_ns
      AND c.checkpoint_id = ranked.checkpoint_id AND ranked.place > %s
    RETURNING c.thread_id
) SELECT count(*) AS deleted FROM gone"""
_DELETE_UNUSED_BLOBS = """
WITH gone AS (
    DELETE FROM checkpoint_blobs b WHERE NOT EXISTS (
        SELECT 1 FROM checkpoints c
        WHERE c.thread_id = b.thread_id AND c.checkpoint_ns = b.checkpoint_ns
          AND c.checkpoint->'channel_versions'->>b.channel = b.version
    ) RETURNING b.thread_id
) SELECT count(*) AS deleted FROM gone"""
_DELETE_UNUSED_WRITES = """
WITH gone AS (
    DELETE FROM checkpoint_writes w WHERE NOT EXISTS (
        SELECT 1 FROM checkpoints c
        WHERE c.thread_id = w.thread_id AND c.checkpoint_ns = w.checkpoint_ns AND c.checkpoint_id = w.checkpoint_id
    ) RETURNING w.thread_id
) SELECT count(*) AS deleted FROM gone"""


class CheckpointJanitor:
    """
    Deletes the threads that have been idle for ``ttl_days`` (D-24), and of every other thread all but the newest
    ``keep_last`` checkpoints. It acts for no user and decrypts nothing.

    A turn saves only the values that it changes, so an idle thread must not be deleted between the read and the write
    of a turn that resumes it. ``thread_lock`` returns the lock under which the turns of a thread run, or None while the
    thread is in use; it is then left alone. Without it, no turn may run. It covers the turns of this process only.
    """

    def __init__(
        self,
        pool: AsyncConnectionPool,
        *,
        ttl_days: int,
        keep_last: int = 1,
        thread_lock: Callable[[str], AbstractAsyncContextManager[None] | None] | None = None,
    ) -> None:
        if ttl_days < 1 or keep_last < 1:
            raise ValueError("ttl_days and keep_last must be at least 1")
        self._pool = pool
        self._ttl_days = ttl_days
        self._keep_last = keep_last
        self._thread_lock = thread_lock or (lambda thread_id: nullcontext())

    async def run_once(self) -> JanitorReport:
        """Clean up once. Safe while turns run that ``thread_lock`` knows of, and safe to repeat after a failure."""
        threads = 0
        for row in await self._run(_FIND_IDLE_THREADS, self._ttl_days):
            lock = self._thread_lock(row["thread_id"])
            if lock is not None:
                async with lock:
                    threads += await self._delete_idle(row["thread_id"])
        checkpoints = await self._delete(_DELETE_OLD_CHECKPOINTS, self._keep_last)
        await self._delete(_DELETE_UNUSED_BLOBS)
        await self._delete(_DELETE_UNUSED_WRITES)
        return JanitorReport(threads_deleted=threads, checkpoints_pruned=checkpoints)

    async def run(self, *, interval_seconds: float) -> None:
        """Clean up now and then every ``interval_seconds``, until cancelled. A run that fails is logged."""
        while True:
            try:
                report = await self.run_once()
                logger.info("checkpoint_janitor_done", threads_deleted=report.threads_deleted,
                            checkpoints_pruned=report.checkpoints_pruned)
            except Exception as e:
                logger.error("checkpoint_janitor_failed", error_type=type(e).__name__)
            await asyncio.sleep(interval_seconds)

    async def _delete_idle(self, thread_id: str) -> int:
        """Under the thread's lock, so with the limits of a turn's statements."""
        async with self._pool.connection() as conn:
            row = await (await conn.execute(_DELETE_IDLE_THREAD, (thread_id, self._ttl_days))).fetchone()
            return row["deleted"]

    async def _delete(self, statement: str, *params: Any) -> int:
        return (await self._run(statement, *params))[0]["deleted"]

    async def _run(self, statement: str, *params: Any) -> list[DictRow]:
        seconds = _JANITOR_STATEMENT_SECONDS
        async with self._pool.connection() as conn, conn.transaction():
            await conn.execute("SELECT set_config('statement_timeout', %s, true)", (f"{seconds}s",))
            with conn.answers_within(seconds + 2):
                return await (await conn.execute(statement, params)).fetchall()
