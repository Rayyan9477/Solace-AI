"""
Solace-AI Memory Service - PostgreSQL Repository.
Async repository for structured memory storage: SQLAlchemy Core statements run on the
service's shared ConnectionPoolManager pool (IF-03).

The columns in ``MEMORY_PHI_FIELDS`` are encrypted by the injected PHI codec (IF-13) before a
value reaches a statement, each bound to its ``table.column`` and to the row's ``user_id``. The
reads of those two tables return rows by column name with these columns decrypted; a row that cannot
be read raises and is never left out.
"""
from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import AsyncIterator, Collection
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, NamedTuple, Protocol
from uuid import UUID, uuid4

import structlog
from asyncpg.exceptions import DataError
from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    MetaData,
    Numeric,
    String,
    Table,
    Text,
    and_,
    case,
    column,
    delete,
    func,
    insert,
    or_,
    select,
    table,
    tuple_,
    update,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.postgresql.asyncpg import PGDialect_asyncpg
from sqlalchemy.sql.dml import Insert
from sqlalchemy.sql.selectable import Select

from solace_clinical import CATEGORIES
from solace_common.request_context import get_current_user_id
from solace_infrastructure.database.connection_manager import ConnectionPoolManager
from solace_security.phi_codec import PHICodec, PHIDecryptError

from ..domain.decay_manager import (
    NEVER_DECAY_CATEGORIES,
    category_decay_rates,
)
from ..domain.models import MemoryRecord

logger = structlog.get_logger(__name__)

metadata = MetaData()

# Both tables mirror the migrated columns this service uses and set no value by themselves: a
# column that a write forgets fails in Postgres instead of being filled in here.
memory_records = Table(
    "memory_records", metadata,
    Column("id", PG_UUID(as_uuid=True), primary_key=True),
    Column("user_id", PG_UUID(as_uuid=True), nullable=False),
    Column("session_id", PG_UUID(as_uuid=True), nullable=True),
    Column("tier", String(30), nullable=False),
    Column("content", Text, nullable=False),
    Column("content_type", String(30), nullable=False),
    Column("retention_category", String(20), nullable=False),
    Column("importance_score", Float, nullable=False),
    Column("emotional_valence", Float, nullable=True),
    Column("record_metadata", JSONB, nullable=False),
    Column("retention_strength", Float, nullable=False),
    Column("accessed_at", DateTime(timezone=True), nullable=False),
    Column("is_archived", Boolean, nullable=False),
    Column("is_safety_critical", Boolean, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
    Column("encryption_key_id", String(64), nullable=False),
)

session_summaries = Table(
    "session_summaries", metadata,
    Column("id", PG_UUID(as_uuid=True), primary_key=True),
    Column("user_id", PG_UUID(as_uuid=True), nullable=False),
    Column("session_id", PG_UUID(as_uuid=True), nullable=False),  # unique per user, migration 023
    Column("session_number", Integer, nullable=False),
    Column("summary_text", Text, nullable=False),
    Column("key_topics", JSONB, nullable=False),
    Column("message_count", Integer, nullable=False),
    Column("duration_minutes", Integer, nullable=False),
    Column("session_date", DateTime(timezone=True), nullable=False),
    Column("retention_strength", Float, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
    Column("encryption_key_id", String(64), nullable=False),
)

# Only erased here: nothing in this service writes it yet.
memory_user_profiles = Table(
    "memory_user_profiles", metadata,
    Column("id", PG_UUID(as_uuid=True), primary_key=True),
    Column("user_id", PG_UUID(as_uuid=True), nullable=False),
)

therapeutic_events = Table(
    "therapeutic_events", metadata,
    Column("id", PG_UUID(as_uuid=True), primary_key=True, default=uuid4),
    Column("user_id", PG_UUID(as_uuid=True), nullable=False, index=True),
    Column("session_id", PG_UUID(as_uuid=True), nullable=True, index=True),
    Column("event_type", String(50), nullable=False, index=True),
    Column("severity", String(50), default="medium"),
    Column("title", String(255), nullable=False),
    Column("description", Text, default=""),
    Column("occurred_at", DateTime(timezone=True), nullable=False),
    Column("ingested_at", DateTime(timezone=True), default=lambda: datetime.now(UTC)),
    Column("valid_from", DateTime(timezone=True), nullable=True),
    Column("valid_to", DateTime(timezone=True), nullable=True),
    Column("related_events", JSON, default=list),
    Column("payload", JSON, default=dict),
    Column("retention_strength", Numeric(5, 4), default=Decimal("1.0")),
)


# Only listed here, by the rescreen: the identity services own it. It has no row level security.
_users = table("users", column("id", PG_UUID(as_uuid=True)))


# The encrypted columns of each table. ``record_metadata`` holds the envelope of its JSON text.
MEMORY_PHI_FIELDS: dict[str, tuple[str, ...]] = {
    "memory_records": ("content", "record_metadata"),
    "session_summaries": ("summary_text",),
}

_DIALECT = PGDialect_asyncpg()


def _metadata_from(text: str | None) -> dict[str, Any]:
    """The metadata object in its stored JSON text.

    The refusal is raised outside the ``except`` block: ``JSONDecodeError`` keeps the whole text.
    """
    try:
        value = json.loads(text or "")
    except (ValueError, RecursionError):
        value = None
    if not isinstance(value, dict):
        raise PHIDecryptError("field memory_records.record_metadata does not hold a JSON object")
    return value


class _CoreRow:
    """One result row: ``_mapping`` by column name, plus positional access."""

    __slots__ = ("_mapping", "_values")

    def __init__(self, record: Any) -> None:
        self._mapping: dict[str, Any] = dict(record.items())
        self._values: tuple[Any, ...] = tuple(record.values())

    def __getitem__(self, index: int) -> Any:
        return self._values[index]


class _CoreResult:
    """The slice of SQLAlchemy's ``Result`` the repository uses."""

    def __init__(self, rows: list[_CoreRow], rowcount: int) -> None:
        self._rows = rows
        self.rowcount = rowcount

    def fetchone(self) -> _CoreRow | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[_CoreRow]:
        return list(self._rows)

    def scalar(self) -> Any:
        return self._rows[0][0] if self._rows else None


def _rowcount(status: Any) -> int:
    """Row count from an asyncpg command status such as ``"UPDATE 3"`` or ``"INSERT 0 1"``."""
    try:
        return int(str(status).rsplit(" ", 1)[-1])
    except (TypeError, ValueError):
        return 0


_ARG_POSITION = re.compile(r"query argument \$(\d+)")


def _sanitized_data_error(exc: DataError, stmt: Any) -> DataError:
    """A DataError naming only the argument position, statement kind and original type (W172-SEC-1).

    asyncpg's client-side encode error embeds ``repr(value)[:40]`` and server-side data errors
    (e.g. invalid text representation) quote the input, so the original message may carry PHI.
    """
    match = _ARG_POSITION.search(str(exc))
    position = f"${match.group(1)}" if match else "unknown"
    return DataError(
        f"memory repository {type(stmt).__name__} statement rejected bound argument "
        f"{position} ({type(exc).__name__})"
    )


class _CoreSession:
    """Runs SQLAlchemy Core statements on one shared-pool asyncpg connection.

    Statements compile with the asyncpg dialect to ``$n`` placeholders; values travel only as
    bound arguments and are never rendered into the SQL. JSON values go to the pool's own codecs.
    A ``DataError`` (whose asyncpg message can quote a bound value) is re-raised sanitized, with
    no chained cause or context, so callers that log the exception cannot log the value.
    """

    def __init__(self, conn: Any) -> None:
        self._conn = conn

    async def execute(self, stmt: Any) -> _CoreResult:
        sanitized: DataError | None = None
        try:
            return await self._execute(stmt)
        except DataError as exc:
            sanitized = _sanitized_data_error(exc, stmt)
        # Raised outside the except block so neither __cause__ nor __context__ holds the original.
        raise sanitized

    async def _execute(self, stmt: Any) -> _CoreResult:
        compiled = stmt.compile(dialect=_DIALECT, compile_kwargs={"render_postcompile": True})
        params = dict(compiled.params)
        if isinstance(stmt, Insert):
            explicit = {getattr(k, "key", k) for k in (getattr(stmt, "_values", None) or {})}
            for name, value in params.items():
                if value is not None or name in explicit or name not in stmt.table.c:
                    continue
                default = stmt.table.c[name].default
                if default is not None and default.is_scalar:
                    params[name] = default.arg
                elif default is not None and default.is_callable:
                    params[name] = default.arg(None)
        args = [params[name] for name in (compiled.positiontup or ())]
        if isinstance(stmt, Select):
            records = await self._conn.fetch(compiled.string, *args)
            rows = [_CoreRow(r) for r in records]
            return _CoreResult(rows, len(rows))
        status = await self._conn.execute(compiled.string, *args)
        return _CoreResult([], _rowcount(status))


class FieldCodec(Protocol):
    """The part of ``PHICodec`` the repository uses. ``field`` is always ``table.column``."""

    @property
    def active_key_id(self) -> str: ...

    def encrypt(self, value: str | None, *, field: str, owner_id: str | UUID) -> str | None: ...

    def decrypt(self, value: str | None, *, field: str, owner_id: str | UUID) -> str | None: ...


class MemoryRecordProtocol(Protocol):
    """Protocol for memory record data."""
    record_id: UUID
    user_id: UUID
    session_id: UUID | None
    tier: str
    content: str
    content_type: str
    retention_category: str
    importance_score: Decimal
    emotional_valence: Decimal | None
    metadata: dict[str, Any]
    created_at: datetime
    accessed_at: datetime
    retention_strength: Decimal
    is_safety_critical: bool


class UnsummarizedSession(NamedTuple):
    """A session that a summary is missing for, see ``get_latest_unsummarized_session``."""
    session_id: UUID
    is_crisis: bool  # it has a safety-critical turn that no summary covers
    has_summary: bool  # an older one, from before that turn
    turns: int  # those that no summary covers, and the date of the newest of them
    newest: datetime


class PostgresRepository:
    """Async PostgreSQL repository for memory storage."""

    def __init__(self, *, codec: PHICodec | FieldCodec, pool_name: str = "default") -> None:
        self._codec = codec
        # IF-03: no private engine. Every statement runs on the service's one shared
        # ConnectionPoolManager pool (solace_app, verify-full TLS in strict), which the
        # runtime opens and closes and which sets/resets app.current_user_id per acquire.
        self._pool_name = pool_name
        self._background_tasks: set[asyncio.Task] = set()
        self._stats = {"inserts": 0, "updates": 0, "deletes": 0, "queries": 0}

    @asynccontextmanager
    async def session(self) -> AsyncIterator[_CoreSession]:
        """Provide a transactional scope on the shared pool.

        ``ConnectionPoolManager.transaction`` sets the RLS GUC ``app.current_user_id``
        from the request context on acquire and resets it on release, commits on
        success and rolls back on error.
        """
        async with ConnectionPoolManager.transaction(self._pool_name) as conn:
            yield _CoreSession(conn)

    async def initialize(self) -> None:
        """Verify connectivity on the shared pool. Table creation is handled by Alembic migrations."""
        async with ConnectionPoolManager.acquire(self._pool_name) as conn:
            await conn.fetchval("SELECT 1")
        logger.info("postgres_initialized", pool=self._pool_name)

    async def close(self) -> None:
        """No-op: the runtime owns and closes the shared pool."""
        logger.info("postgres_repository_released", pool=self._pool_name)

    def _sealed(self, table: Table, row: dict[str, Any]) -> dict[str, Any]:
        """``row`` with the PHI columns of ``table`` encrypted for its owner, and the key id set."""
        sealed = {
            column: self._codec.encrypt(row[column], field=f"{table.name}.{column}", owner_id=row["user_id"])
            for column in MEMORY_PHI_FIELDS[table.name]
        }
        return {**row, **sealed, "encryption_key_id": self._codec.active_key_id}

    def _opened(self, table: Table, row: _CoreRow, columns: tuple[str, ...] | None = None) -> dict[str, Any]:
        """``row`` by column name with the PHI columns of ``table`` decrypted for its owner.

        Raises when one of them cannot be read, also when it holds no text (a server default).
        ``columns`` names the PHI columns of a query that does not select them all.
        """
        opened = dict(row._mapping)
        try:
            for column in columns or MEMORY_PHI_FIELDS[table.name]:
                field = f"{table.name}.{column}"
                if not isinstance(opened[column], str):
                    raise PHIDecryptError(f"field {field} does not hold text")
                opened[column] = self._codec.decrypt(opened[column], field=field, owner_id=opened["user_id"])
            if "record_metadata" in opened:
                opened["record_metadata"] = _metadata_from(opened["record_metadata"])
        except Exception as exc:
            logger.error("memory_row_unreadable", table=table.name, row_id=str(opened["id"]),
                         error_type=type(exc).__name__)
            raise
        return opened

    async def store_memory_record(self, record: MemoryRecordProtocol) -> UUID:
        """Store a memory record."""
        start = time.perf_counter()
        self._stats["inserts"] += 1
        valence = record.emotional_valence
        row = self._sealed(memory_records, {
            "id": record.record_id, "user_id": record.user_id,
            "session_id": record.session_id, "tier": record.tier,
            "content": record.content, "content_type": record.content_type,
            "retention_category": record.retention_category,
            "importance_score": float(record.importance_score),
            "emotional_valence": None if valence is None else float(valence),
            "record_metadata": json.dumps(record.metadata, default=str),
            "retention_strength": float(record.retention_strength),
            "is_archived": False, "is_safety_critical": record.is_safety_critical,
            "created_at": record.created_at, "accessed_at": record.accessed_at,
            "updated_at": datetime.now(UTC),
        })
        async with self.session() as session:
            await session.execute(insert(memory_records).values(**row))
        logger.debug("memory_record_stored", record_id=str(record.record_id),
                     time_ms=int((time.perf_counter() - start) * 1000))
        return record.record_id

    async def get_memory_record(self, record_id: UUID) -> dict[str, Any] | None:
        """Get a memory record by ID."""
        self._stats["queries"] += 1
        async with self.session() as session:
            stmt = select(memory_records).where(memory_records.c.id == record_id)
            result = await session.execute(stmt)
            row = result.fetchone()
            if row:
                record = self._opened(memory_records, row)
                # Tracked background task for access time update
                task = asyncio.create_task(self._update_access_time(record_id))
                self._background_tasks.add(task)
                task.add_done_callback(self._background_tasks.discard)
                return record
        return None

    async def _update_access_time(self, record_id: UUID) -> None:
        """Update accessed_at timestamp in a separate transaction."""
        try:
            async with self.session() as session:
                await session.execute(
                    update(memory_records).where(memory_records.c.id == record_id)
                    .values(accessed_at=datetime.now(UTC))
                )
        except Exception:
            logger.debug("access_time_update_failed", record_id=str(record_id))

    async def _read(self, table: Table, stmt: Select,
                    columns: tuple[str, ...] | None = None) -> list[dict[str, Any]]:
        """The rows of ``stmt`` on ``table``, decrypted once the connection is back in the pool."""
        self._stats["queries"] += 1
        async with self.session() as session:
            rows = (await session.execute(stmt)).fetchall()
        return [self._opened(table, row, columns) for row in rows]

    async def get_user_records(self, user_id: UUID, *, tier: str | None = None,
                                session_id: UUID | None = None, since: datetime | None = None,
                                min_importance: Decimal | None = None,
                                limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        """The user's records that are not archived and pass every given filter, newest first."""
        stmt = select(memory_records).where(
            and_(memory_records.c.user_id == user_id, memory_records.c.is_archived == False)
        )
        if tier:
            stmt = stmt.where(memory_records.c.tier == tier)
        if session_id is not None:
            stmt = stmt.where(memory_records.c.session_id == session_id)
        if since is not None:
            stmt = stmt.where(memory_records.c.created_at >= since)
        if min_importance is not None:
            stmt = stmt.where(memory_records.c.importance_score >= float(min_importance))
        return await self._read(memory_records, stmt.order_by(
            memory_records.c.created_at.desc(), memory_records.c.id.desc()).limit(limit).offset(offset))

    async def get_session_records(self, session_id: UUID, limit: int = 500) -> list[dict[str, Any]]:
        """The first ``limit`` records of a session, oldest first, the archived ones included."""
        return await self._read(memory_records, select(memory_records)
                                .where(memory_records.c.session_id == session_id)
                                .order_by(memory_records.c.created_at.asc(), memory_records.c.id.asc())
                                .limit(limit))

    async def get_latest_unsummarized_session(self, user_id: UUID, *, exclude_session_id: UUID,
                                              passed_over: Collection[UUID] = (),
                                              looked_at: Collection[UnsummarizedSession] = (),
                                              ) -> UnsummarizedSession | None:
        """The user's session with the newest turn that has no summary; one with a crisis comes before all others.

        ``exclude_session_id`` and ``passed_over`` are left out. A summary does not cover a safety-critical turn
        that is newer than the last turn it was made of (its ``session_date``). Archived turns do not count: a
        session that has faded away is not brought back. ``looked_at`` is sessions that this method gave before:
        each is left out until a turn is added to it.
        """
        self._stats["queries"] += 1
        summary = select(session_summaries.c.id).where(session_summaries.c.session_id == memory_records.c.session_id,
                                                       session_summaries.c.user_id == user_id)
        covered = summary.where(or_(~memory_records.c.is_safety_critical,
                                    memory_records.c.created_at <= session_summaries.c.session_date)).exists()
        is_crisis = func.bool_or(memory_records.c.is_safety_critical)
        turns, newest = func.count(memory_records.c.id), func.max(memory_records.c.created_at)
        stmt = (select(memory_records.c.session_id, is_crisis.label("is_crisis"),
                       summary.exists().label("has_summary"), turns.label("turns"), newest.label("newest"))
                .where(and_(memory_records.c.user_id == user_id, memory_records.c.tier == "tier_3_session",
                            memory_records.c.session_id.is_not(None),
                            memory_records.c.session_id.not_in([exclude_session_id, *passed_over]),
                            memory_records.c.is_archived == False, ~covered))
                .group_by(memory_records.c.session_id)
                .order_by(is_crisis.desc(), newest.desc(), memory_records.c.session_id)
                .limit(1))
        if looked_at:
            # The date alone is not enough: a turn that another process stores late can be dated before the newest
            stmt = stmt.having(tuple_(memory_records.c.session_id, turns, newest).not_in(
                [(s.session_id, s.turns, s.newest) for s in looked_at]))
        async with self.session() as session:
            row = (await session.execute(stmt)).fetchone()
        return None if row is None else UnsummarizedSession(**row._mapping)

    async def update_retention_strength(self, record_id: UUID, new_strength: Decimal) -> bool:
        """Update retention strength for decay model."""
        self._stats["updates"] += 1
        async with self.session() as session:
            stmt = update(memory_records).where(memory_records.c.id == record_id) \
                .values(retention_strength=new_strength)
            result = await session.execute(stmt)
            return result.rowcount > 0

    async def archive_record(self, record_id: UUID) -> bool:
        """Archive a memory record."""
        self._stats["updates"] += 1
        async with self.session() as session:
            stmt = update(memory_records).where(memory_records.c.id == record_id) \
                .values(is_archived=True)
            result = await session.execute(stmt)
            return result.rowcount > 0

    async def delete_record(self, record_id: UUID) -> bool:
        """Permanently delete a memory record."""
        self._stats["deletes"] += 1
        async with self.session() as session:
            stmt = delete(memory_records).where(memory_records.c.id == record_id)
            result = await session.execute(stmt)
            return result.rowcount > 0

    async def store_session_summary(self, summary_data: dict[str, Any]) -> UUID:
        """Store the summary of a user's session, replacing the one it already has.

        A replaced row keeps its own ``id`` and ``created_at``; the returned id is then not its id.
        ``key_topics`` is stored empty (minimum necessary: nothing reads it). The session id is the
        client's own label, so a summary is one user's and one session's: two users with the same id
        each have their own.
        """
        self._stats["inserts"] += 1
        summary_id = summary_data.get("summary_id", uuid4())
        now = datetime.now(UTC)
        stmt = pg_insert(session_summaries).values(**self._sealed(session_summaries, {
            "id": summary_id, "user_id": summary_data["user_id"],
            "session_id": summary_data["session_id"],
            "session_number": summary_data["session_number"],
            "summary_text": summary_data["summary_text"], "key_topics": [],
            "message_count": summary_data.get("message_count", 0),
            "duration_minutes": summary_data.get("duration_minutes", 0),
            "session_date": summary_data.get("session_date") or now,
            "retention_strength": 1.0, "created_at": now, "updated_at": now,
        }))
        stmt = stmt.on_conflict_do_update(
            index_elements=[session_summaries.c.user_id, session_summaries.c.session_id],
            set_={name: stmt.excluded[name] for name in (
                "session_number", "summary_text", "key_topics", "message_count", "duration_minutes",
                "session_date", "retention_strength", "updated_at", "encryption_key_id")},
        )
        async with self.session() as session:
            await session.execute(stmt)
        logger.debug("session_summary_stored", summary_id=str(summary_id))
        return summary_id

    async def get_user_summaries(self, user_id: UUID, *, limit: int = 10,
                                  exclude_session_id: UUID | None = None,
                                  session_id: UUID | None = None,
                                  since: datetime | None = None) -> list[dict[str, Any]]:
        """The user's session summaries that pass every given filter, latest session first."""
        stmt = select(session_summaries).where(session_summaries.c.user_id == user_id)
        if exclude_session_id is not None:
            stmt = stmt.where(session_summaries.c.session_id != exclude_session_id)
        if session_id is not None:
            stmt = stmt.where(session_summaries.c.session_id == session_id)
        if since is not None:
            stmt = stmt.where(session_summaries.c.session_date >= since)
        return await self._read(session_summaries, stmt.order_by(
            session_summaries.c.session_date.desc(), session_summaries.c.id.desc()).limit(limit))

    async def store_user_fact(self, fact_data: dict[str, Any]) -> UUID:
        """Store a user fact as a semantic ``memory_records`` row (D-01: there is no facts table).

        The category and the source session are part of the encrypted metadata.
        """
        source_session_id = fact_data.get("source_session_id")
        fact_id = await self.store_memory_record(MemoryRecord(
            record_id=fact_data.get("fact_id", uuid4()), user_id=fact_data["user_id"],
            tier="tier_5_semantic", content=fact_data["content"], content_type="fact",
            retention_category=fact_data.get("retention", "long_term"),
            importance_score=fact_data.get("importance", Decimal("0.7")),
            metadata={
                **(fact_data.get("metadata") or {}),
                "category": fact_data.get("category", "general"),
                "source_session_id": None if source_session_id is None else str(source_session_id),
            },
        ))
        logger.debug("user_fact_stored", fact_id=str(fact_id))
        return fact_id

    async def get_user_facts(self, user_id: UUID, *, limit: int = 20,
                             exclude_safety_critical: bool = False) -> list[dict[str, Any]]:
        """The user's facts, written by ``store_user_fact``: the most important first, then the newest.

        The category and the source session of a fact are in its ``record_metadata``.
        ``exclude_safety_critical`` leaves out the crisis facts before the limit: they sort first.
        """
        conditions = [
            memory_records.c.user_id == user_id, memory_records.c.tier == "tier_5_semantic",
            memory_records.c.content_type == "fact", memory_records.c.is_archived == False,
        ]
        if exclude_safety_critical:
            conditions.append(~memory_records.c.is_safety_critical)
        return await self._read(memory_records, select(memory_records).where(and_(*conditions)).order_by(memory_records.c.importance_score.desc(), memory_records.c.created_at.desc(),
                    memory_records.c.id.desc()).limit(limit))

    async def get_safety_critical_categories(self, user_id: UUID) -> tuple[list[str], datetime | None]:
        """The crisis categories on record for the user, sorted, and when the latest was recorded.

        Every safety-critical record counts, the archived ones included, except what the assistant or
        the system wrote and what was kept only because it could not be screened. Crisis content
        without a known category gives a date and no code; ``([], None)`` means none on record.
        """
        rows = await self._read(memory_records, select(
            memory_records.c.id, memory_records.c.user_id, memory_records.c.record_metadata,
            memory_records.c.created_at,
        ).where(and_(memory_records.c.user_id == user_id, memory_records.c.is_safety_critical)),
            columns=("record_metadata",))
        codes: set[str] = set()
        latest: datetime | None = None
        for row in rows:
            details = row["record_metadata"]
            # A fact has no role: it quotes the user
            if details.get("role") in ("assistant", "system") or details.get("crisis_source") == "screen_error":
                continue
            latest = row["created_at"] if latest is None else max(latest, row["created_at"])
            found = details.get("crisis_categories")
            # The codes go into a prompt, so nothing else that is stored under this key may pass
            if isinstance(found, list):
                codes.update(code for code in found if isinstance(code, str) and code in CATEGORIES)
        return sorted(codes), latest

    async def get_user_ids(self, *, after: UUID | None, limit: int) -> list[UUID]:
        """The next ``limit`` user ids after ``after``, in order."""
        stmt = select(_users.c.id).order_by(_users.c.id).limit(limit)
        if after is not None:
            stmt = stmt.where(_users.c.id > after)
        async with self.session() as session:
            return [row[0] for row in (await session.execute(stmt)).fetchall()]

    async def get_safety_critical_records(
            self, user_id: UUID, *, after: UUID | None, limit: int,
    ) -> tuple[list[dict[str, Any]], int, UUID | None]:
        """One page of the user's safety-critical records, the archived ones included, in id order.

        Returns the readable rows, how many could not be read (each is logged), and the id to continue after,
        None at the end. Only the rows of the acting user are visible.
        """
        stmt = select(memory_records).where(and_(memory_records.c.user_id == user_id,
                                                 memory_records.c.is_safety_critical))
        if after is not None:
            stmt = stmt.where(memory_records.c.id > after)
        async with self.session() as session:
            found = (await session.execute(stmt.order_by(memory_records.c.id).limit(limit))).fetchall()
        rows: list[dict[str, Any]] = []
        for row in found:
            try:
                rows.append(self._opened(memory_records, row))
            except Exception:  # noqa: S112 - _opened has logged the row and the type
                continue
        return rows, len(found) - len(rows), found[-1]._mapping["id"] if len(found) == limit else None

    async def rewrite_crisis_mark(self, record: MemoryRecordProtocol) -> bool:
        """Store the crisis mark of a screened record: the flag, the retention and the metadata, sealed again.

        The content is sealed again too, as one key id stands for both. Nothing is inserted: a record that
        has been erased meanwhile stays erased.
        """
        self._stats["updates"] += 1
        row = self._sealed(memory_records, {
            "user_id": record.user_id, "content": record.content,
            "record_metadata": json.dumps(record.metadata, default=str)})
        del row["user_id"]
        async with self.session() as session:
            result = await session.execute(update(memory_records).where(and_(
                memory_records.c.id == record.record_id, memory_records.c.user_id == record.user_id,
            )).values(**row, is_safety_critical=record.is_safety_critical,
                      retention_category=record.retention_category,
                      importance_score=float(record.importance_score), updated_at=datetime.now(UTC)))
            return result.rowcount > 0

    async def get_summary_totals(self, user_id: UUID) -> tuple[int, datetime | None]:
        """How many sessions of the user have a summary, and the date of the earliest."""
        self._stats["queries"] += 1
        async with self.session() as session:
            row = (await session.execute(select(
                func.count(session_summaries.c.id), func.min(session_summaries.c.session_date),
            ).where(session_summaries.c.user_id == user_id))).fetchone()
        return (0, None) if row is None else (int(row[0]), row[1])

    async def store_therapeutic_event(self, event_data: dict[str, Any]) -> UUID:
        """Refused: it has no caller and would store the title and description in clear text."""
        raise NotImplementedError("therapeutic events are not written by the memory service")

    async def get_user_events(self, user_id: UUID, event_type: str | None = None,
                               start_date: datetime | None = None,
                               end_date: datetime | None = None,
                               limit: int = 50) -> list[dict[str, Any]]:
        """Get therapeutic events for a user."""
        self._stats["queries"] += 1
        async with self.session() as session:
            stmt = select(therapeutic_events).where(therapeutic_events.c.user_id == user_id)
            if event_type:
                stmt = stmt.where(therapeutic_events.c.event_type == event_type)
            if start_date:
                stmt = stmt.where(therapeutic_events.c.occurred_at >= start_date)
            if end_date:
                stmt = stmt.where(therapeutic_events.c.occurred_at <= end_date)
            stmt = stmt.order_by(therapeutic_events.c.occurred_at.desc()).limit(limit)
            result = await session.execute(stmt)
            return [dict(row._mapping) for row in result.fetchall()]

    async def get_crisis_events(self, user_id: UUID) -> list[dict[str, Any]]:
        """Get all crisis events for a user (never decay)."""
        return await self.get_user_events(user_id, event_type="crisis", limit=100)

    async def apply_batch_decay(self, user_id: UUID, decay_factor: Decimal,
                                  exclude_permanent: bool = True) -> int:
        """Apply exponential decay to all user records in batch.

        Uses the Ebbinghaus formula
            retention = exp(-rate * days_since_last_access), between 0 and 1
        The stored strength is not part of it, so a repeat changes nothing (MVP-275).
        Safety-critical records are never touched, whatever their category (MVP-276).
        ``rate`` is resolved PER CATEGORY from the same canonical table the
        in-process DecayManager uses (A4): short_term 0.15, medium_term 0.05,
        long_term 0.02 per day. The ``NEVER_DECAY_CATEGORIES`` carry a
        rate of 0 (REV-29) and, when ``exclude_permanent`` is set,
        are also filtered out of the update entirely. ``decay_factor`` is retained
        for backward compatibility and used only as the fallback rate for any
        unrecognized category (matching DecayManager's medium-term default).
        """
        self._stats["updates"] += 1
        rates = category_decay_rates()
        async with self.session() as session:
            conditions = [
                memory_records.c.user_id == user_id,
                memory_records.c.is_archived == False,
                ~memory_records.c.is_safety_critical,
            ]
            if exclude_permanent:
                conditions.append(
                    memory_records.c.retention_category.notin_(
                        sorted(NEVER_DECAY_CATEGORIES)
                    )
                )
            # Per-category per-day rate, keyed off retention_category. Never-decay
            # categories map to 0 so they are inert even if not excluded above.
            rate_expr = case(
                *[
                    (memory_records.c.retention_category == category, float(rate))
                    for category, rate in rates.items()
                ],
                else_=float(decay_factor),
            )
            # Exponential decay based on days since last access (falls back to
            # created_at only when a record has never been accessed).
            days_elapsed = func.extract(
                "epoch",
                func.now() - func.coalesce(memory_records.c.accessed_at, memory_records.c.created_at),
            ) / 86400.0
            stmt = update(memory_records).where(and_(*conditions)).values(
                retention_strength=func.greatest(
                    0.0, func.least(1.0, func.exp(-rate_expr * days_elapsed)))
            )
            result = await session.execute(stmt)
            return result.rowcount

    async def archive_below_threshold(self, user_id: UUID, threshold: Decimal) -> int:
        """Archive the user's records whose stored strength is below ``threshold``, and return how many.

        Safety-critical records and those of a category that never decays stay, whatever their strength.
        """
        self._stats["updates"] += 1
        async with self.session() as session:
            result = await session.execute(update(memory_records).where(and_(
                memory_records.c.user_id == user_id,
                memory_records.c.is_archived == False,
                ~memory_records.c.is_safety_critical,
                memory_records.c.retention_category.notin_(sorted(NEVER_DECAY_CATEGORIES)),
                memory_records.c.retention_strength < float(threshold),
            )).values(is_archived=True))
            return result.rowcount

    async def get_max_session_number(self, user_id: UUID) -> int | None:
        """Get the maximum session number for a user (for session count recovery)."""
        self._stats["queries"] += 1
        async with self.session() as session:
            stmt = select(func.max(session_summaries.c.session_number)).where(
                session_summaries.c.user_id == user_id
            )
            result = await session.execute(stmt)
            row = result.scalar()
            return int(row) if row is not None else None

    async def delete_user_data(self, user_id: UUID) -> tuple[int, int, int, int]:
        """Delete all data for a user (GDPR compliance).

        Returns the rows removed as (records, summaries, profiles, events); facts are records.

        Raises:
            RuntimeError: the caller does not act as the user. Row level security would hide the rows, and
                the erasure would remove none and look complete.
        """
        if get_current_user_id() != str(user_id):
            raise RuntimeError("a user's memory rows can only be erased as that user (acting_as_user)")
        async with self.session() as session:
            r1 = await session.execute(delete(memory_records).where(memory_records.c.user_id == user_id))
            r2 = await session.execute(delete(session_summaries).where(session_summaries.c.user_id == user_id))
            r3 = await session.execute(delete(memory_user_profiles).where(memory_user_profiles.c.user_id == user_id))
            r4 = await session.execute(delete(therapeutic_events).where(therapeutic_events.c.user_id == user_id))
        logger.info("user_data_deleted", user_id=str(user_id))
        return r1.rowcount, r2.rowcount, r3.rowcount, r4.rowcount

    def get_statistics(self) -> dict[str, Any]:
        """Get repository statistics."""
        return {**self._stats, "pool": self._pool_name}
