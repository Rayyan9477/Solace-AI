"""
Solace-AI Escalation Manager - the record of each escalation decision.

Safety only records a decision; its events go into the same transaction (WS-12.9). notification-service is the only
pager and owns the state of the episode (D-28), so nothing here contacts a clinician.
"""
from __future__ import annotations

import asyncio
import contextlib
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import AsyncIterator, Iterable, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from enum import Enum
from typing import Any, Literal
from uuid import UUID, uuid4, uuid5

import structlog
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from solace_clinical import CATEGORIES, crisis_resources, format_escalation_reason, level_rank
from solace_common.enums import CrisisLevel
from solace_security.phi_codec import PHICodec, PHIDecryptError, crisis_pseudonym, get_phi_codec

logger = structlog.get_logger(__name__)

# The encrypted column, as IF-13 names it. The owner that the text is bound to is the ``user_id`` of its row.
_REASON_FIELD = "escalations.reason"
# Stored in clear in place of a reason that could not be encrypted, or not be read when the user was erased.
REASON_UNAVAILABLE = "reason_unavailable"


class EscalationPriority(str, Enum):
    """Escalation priority levels."""
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"

    @classmethod
    def from_crisis_level(cls, crisis_level: str) -> EscalationPriority:
        """Map crisis level to escalation priority."""
        mapping = {"NONE": cls.LOW, "LOW": cls.LOW, "ELEVATED": cls.MEDIUM,
            "HIGH": cls.HIGH, "CRITICAL": cls.CRITICAL}
        return mapping.get(crisis_level, cls.MEDIUM)

    @property
    def pages(self) -> bool:
        """Whether notification-service pages for an escalation event of this priority. A lower one is only listed."""
        return self in (EscalationPriority.HIGH, EscalationPriority.CRITICAL)


class EscalationStatus(str, Enum):
    """Status of an escalation request."""
    PENDING = "PENDING"
    ACKNOWLEDGED = "ACKNOWLEDGED"
    IN_PROGRESS = "IN_PROGRESS"
    RESOLVED = "RESOLVED"
    CLOSED = "CLOSED"
    EXPIRED = "EXPIRED"


class NotificationType(str, Enum):
    """Types of notifications for escalation."""
    SMS = "SMS"
    EMAIL = "EMAIL"
    PUSH = "PUSH"
    PAGER = "PAGER"
    IN_APP = "IN_APP"


class EscalationSettings(BaseSettings):
    """Configuration for escalation behavior."""
    auto_escalate_critical: bool = Field(default=True, description="No effect: a CRITICAL crisis always pages")
    auto_escalate_high: bool = Field(default=True, description="No effect: a HIGH crisis always pages")
    critical_response_sla_minutes: int = Field(default=5, description="CRITICAL response SLA")
    high_response_sla_minutes: int = Field(default=15, description="HIGH response SLA")
    medium_response_sla_minutes: int = Field(default=60, description="No effect: a MEDIUM escalation pages nobody")
    low_response_sla_minutes: int = Field(default=240, description="No effect: a LOW escalation pages nobody")
    model_config = SettingsConfigDict(env_prefix="ESCALATION_", env_file=".env", extra="ignore")


class EscalationResult(BaseModel):
    """Result of an escalation request."""
    escalation_id: UUID = Field(default_factory=uuid4, description="Unique escalation identifier")
    status: str = Field(default=EscalationStatus.PENDING.value, description="Escalation status")
    priority: str = Field(..., description="Escalation priority")
    assigned_clinician_id: UUID | None = Field(default=None, description="Assigned clinician")
    notification_sent: bool = Field(default=False, description="Whether notification was sent")
    actions_taken: list[str] = Field(default_factory=list, description="Actions taken")
    estimated_response_minutes: int | None = Field(default=None, description="Estimated response time")
    resources_provided: bool = Field(default=False, description="Crisis resources provided")
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


@dataclass
class EscalationRecord:
    """Internal record of an escalation decision. ``reason`` is in the IF-06 format: codes, never message text."""
    escalation_id: UUID = field(default_factory=uuid4)
    user_id: UUID = field(default_factory=uuid4)
    session_id: UUID | None = None
    crisis_level: str = "NONE"
    priority: EscalationPriority = EscalationPriority.LOW
    status: EscalationStatus = EscalationStatus.PENDING
    reason: str = ""
    assigned_clinician_id: UUID | None = None
    notifications_sent: list[NotificationType] = field(default_factory=list)
    actions_taken: list[str] = field(default_factory=list)
    context: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    acknowledged_at: datetime | None = None
    resolved_at: datetime | None = None
    correlation_id: UUID | None = None
    source: str = "auto"
    categories: list[str] = field(default_factory=list)
    detection_layer: int | None = None


class EscalationNotRecordedError(RuntimeError):
    """It is not confirmed that an escalation and its event were stored, so the caller must not count on a page."""


def _is_of_the_user(stored: EscalationRecord, user_id: UUID) -> bool:
    """Whether ``stored`` belongs to ``user_id``, also when an erasure gave it the pseudonym since (WS-12.12)."""
    if stored.user_id == user_id:
        return True
    try:
        return stored.user_id == crisis_pseudonym(user_id)
    except Exception as e:  # without the salt it is somebody else's, which pages once too often and never too little
        logger.error("escalation_pseudonym_unavailable", error_type=type(e).__name__)
        return False


class EscalationRepository(ABC):
    """Repository interface for escalation storage."""

    @abstractmethod
    def transaction(self) -> AbstractAsyncContextManager[Any]:
        """A transaction, for ``insert_decision`` and the events that belong to the decision. Yields its connection."""
        ...

    @abstractmethod
    async def _insert_or_get(self, record: EscalationRecord, conn: Any) -> EscalationRecord | None:
        """Insert ``record`` and return None, or return the auto decision that has its correlation id already."""
        ...

    @abstractmethod
    async def _raise_level(self, record: EscalationRecord, conn: Any) -> None:
        """Store the level, priority, reason, categories and layer of ``record`` in its row."""
        ...

    async def insert_decision(self, record: EscalationRecord, *, conn: Any = None) -> tuple[EscalationRecord, bool]:
        """Store a decision. Returns the stored record, and whether this call has changed it, so that it must page.

        A turn (``correlation_id``) has one auto decision (MVP-177). The same or a lower level for it changes nothing;
        a higher one raises the record. A turn id that another user already has gets an id of its own, always the same
        one, because it must not hide a crisis. Without ``conn`` the call is a transaction of its own.
        """
        if conn is None:
            async with self.transaction() as own:
                return await self.insert_decision(record, conn=own)
        stored = await self._insert_or_get(record, conn)
        if stored is None:
            return record, True
        if not _is_of_the_user(stored, record.user_id):
            own_id = uuid5(record.correlation_id, str(record.user_id))
            logger.critical("safety_crisis_correlation_reused", correlation_id=str(record.correlation_id),
                            user_id=str(record.user_id), new_correlation_id=str(own_id))
            return await self.insert_decision(replace(record, correlation_id=own_id), conn=conn)
        if level_rank(record.crisis_level) <= level_rank(stored.crisis_level):
            return stored, False
        categories = sorted({*stored.categories, *record.categories})
        raised = replace(stored, crisis_level=record.crisis_level, priority=record.priority, categories=categories,
                         detection_layer=record.detection_layer,
                         reason=format_escalation_reason("auto", record.crisis_level, categories))
        await self._raise_level(raised, conn)
        return raised, True

    @abstractmethod
    async def save_escalation(self, record: EscalationRecord) -> None: ...

    @abstractmethod
    async def get_escalation(self, escalation_id: UUID) -> EscalationRecord | None: ...

    @abstractmethod
    async def get_active_escalations(self, user_id: UUID | None = None) -> list[EscalationRecord]: ...

    @abstractmethod
    async def update_status(self, escalation_id: UUID, status: EscalationStatus) -> None: ...

    @abstractmethod
    async def delete_user_data(self, user_id: UUID) -> int:
        """Delete ALL of a user's escalation rows (GDPR Art. 17 / REV-17). An erasure uses ``pseudonymize_user``."""
        ...

    @abstractmethod
    async def pseudonymize_user(self, user_id: UUID | str) -> int:
        """Keep the user's records for the duty of care, but no longer as theirs (D-24). Returns how many changed.

        ``user_id`` becomes ``crisis_pseudonym(user_id)``, and the session and the context go. The level, the codes,
        the turn and the times stay. Safe to repeat: a second call finds nothing.
        """
        ...


class InMemoryEscalationRepository(EscalationRepository):
    """Escalation records in process memory, for development and test only (see ``build_escalation_repository``)."""

    def __init__(self) -> None:
        self._records: dict[UUID, EscalationRecord] = {}
        self._writing = asyncio.Lock()  # a rollback must not undo the write of somebody else

    @contextlib.asynccontextmanager
    async def transaction(self) -> AsyncIterator[Any]:
        """One transaction at a time. It yields a sentinel, and an error puts the records back as they were."""
        async with self._writing:
            before = dict(self._records)
            try:
                yield object()
            except BaseException:
                self._records = before
                raise

    async def _insert_or_get(self, record: EscalationRecord, conn: Any) -> EscalationRecord | None:
        if record.source == "auto" and record.correlation_id is not None:
            for stored in self._records.values():
                if stored.source == "auto" and stored.correlation_id == record.correlation_id:
                    return stored
        self._records[record.escalation_id] = record
        return None

    async def _raise_level(self, record: EscalationRecord, conn: Any) -> None:
        self._records[record.escalation_id] = record

    async def save_escalation(self, record: EscalationRecord) -> None:
        async with self._writing:
            self._records[record.escalation_id] = record

    async def get_escalation(self, escalation_id: UUID) -> EscalationRecord | None:
        return self._records.get(escalation_id)

    async def get_active_escalations(self, user_id: UUID | None = None) -> list[EscalationRecord]:
        records = list(self._records.values())
        if user_id:
            records = [r for r in records if r.user_id == user_id]
        return [r for r in records if r.status in (EscalationStatus.PENDING, EscalationStatus.IN_PROGRESS)]

    async def update_status(self, escalation_id: UUID, status: EscalationStatus) -> None:
        if escalation_id in self._records:
            self._records[escalation_id].status = status

    async def delete_user_data(self, user_id: UUID) -> int:
        """Delete ALL of a user's escalation rows (GDPR / REV-17)."""
        uid = user_id if isinstance(user_id, UUID) else UUID(str(user_id))
        async with self._writing:
            to_remove = [eid for eid, r in self._records.items() if r.user_id == uid]
            for eid in to_remove:
                del self._records[eid]
        return len(to_remove)

    async def pseudonymize_user(self, user_id: UUID | str) -> int:
        uid = UUID(str(user_id))
        pseudonym = crisis_pseudonym(uid)
        async with self._writing:
            records = [record for record in self._records.values() if record.user_id == uid]
            for record in records:
                self._records[record.escalation_id] = replace(record, user_id=pseudonym, session_id=None, context={})
        return len(records)


# Limits on a silent database connection. A transaction that failed or was given up is rolled back, and a connection
# that does not answer that is closed, so it does not hold a place in the pool until TCP gives up (about 15 minutes).
_ACQUIRE_TIMEOUT_SECONDS = 10.0
_CLEAN_UP_TIMEOUT_SECONDS = 3.0
# The server ends a transaction that waits this long for its next statement. Without it the transaction of a connection
# that went silent keeps the uncommitted row of its turn for about two hours, and every retry of the turn waits for that.
# Less than the 4 s of the last attempts at shutdown.
_IDLE_TRANSACTION_TIMEOUT_SECONDS = 3


class PostgresEscalationRepository(EscalationRepository):
    """PostgreSQL-backed EscalationRepository for production persistence.

    H-04: replaces the in-memory repository so escalation state survives
    process restarts. Schema is provisioned by the Alembic migrations
    ``003_safety_escalations_table`` and ``014_safety``.

    Expects an ``asyncpg.Pool`` wired up at service startup (the safety
    service lifespan creates the pool from ``DatabaseConfig``).

    Schema shape (see migration for full DDL):
        escalations (
            escalation_id UUID PK,
            user_id UUID NOT NULL,
            session_id UUID NULL,
            crisis_level VARCHAR(16) NOT NULL,
            priority VARCHAR(16) NOT NULL,
            status VARCHAR(32) NOT NULL,
            reason TEXT NOT NULL,
            assigned_clinician_id UUID NULL,
            notifications_sent JSONB NOT NULL DEFAULT '[]',
            actions_taken JSONB NOT NULL DEFAULT '[]',
            context JSONB NOT NULL DEFAULT '{}',
            created_at TIMESTAMPTZ NOT NULL,
            acknowledged_at TIMESTAMPTZ NULL,
            resolved_at TIMESTAMPTZ NULL,
            correlation_id UUID NULL,            -- slot 014_safety from here
            source VARCHAR(16) NOT NULL DEFAULT 'auto',
            categories TEXT[] NOT NULL DEFAULT '{}',
            detection_layer SMALLINT NULL,
            encryption_key_id VARCHAR(64) NULL,
            pseudonymized_at TIMESTAMPTZ NULL
        )
        UNIQUE (correlation_id) WHERE source = 'auto' AND correlation_id IS NOT NULL

    The table has no row level security (IF-03), so no call needs a user context. JSONB parameters are Python objects:
    the codec of the pool encodes them.

    ``reason`` is encrypted (IF-13), with the id of its key in ``encryption_key_id``. ``context`` is PHI that nothing
    reads, so it is never stored.
    """

    _TABLE = "escalations"

    def __init__(self, pool: Any, *, strict: bool | None = None) -> None:
        """Args:
            pool: an ``asyncpg.Pool`` (or anything exposing ``acquire()``).
            strict: the service is strict by its own environment, see ``get_phi_codec``.
        """
        self._pool = pool
        self._strict = strict

    def _codec(self) -> PHICodec:
        """The codec of the process. Not at construction: a missing key must not stop the crisis path."""
        return get_phi_codec(strict=self._strict)

    def _sealed_reason(self, record: EscalationRecord) -> tuple[str, str | None]:
        """The stored form of ``reason`` and the id of its key. Never raises: a page must not depend on encryption.

        The record and its page are one transaction, and ``reason`` only repeats codes that are stored in clear.
        """
        try:
            codec = self._codec()
            sealed = codec.encrypt(record.reason, field=_REASON_FIELD, owner_id=record.user_id)
            if sealed is None:
                raise ValueError("no reason")
            return sealed, codec.active_key_id
        except Exception as e:
            logger.critical("escalation_reason_not_encrypted", error_type=type(e).__name__,
                            escalation_id=str(record.escalation_id))
            return REASON_UNAVAILABLE, None

    def _open_reason(self, row: Any) -> str:
        """The reason of ``row``.

        Raises:
            PHIDecryptError: it cannot be read. In strict that includes a clear text from before WS-12.12.
        """
        if row["reason"] == REASON_UNAVAILABLE:
            return REASON_UNAVAILABLE
        return self._codec().decrypt(row["reason"], field=_REASON_FIELD, owner_id=row["user_id"]) or ""

    # {_TABLE} and {_INSERT} are class-level constants; all values bind via $N parameters.
    _INSERT = f"""
        INSERT INTO {_TABLE} (
            escalation_id, user_id, session_id, crisis_level,
            priority, status, reason, assigned_clinician_id,
            notifications_sent, actions_taken, context,
            created_at, acknowledged_at, resolved_at,
            correlation_id, source, categories, detection_layer, encryption_key_id
        )
        VALUES (
            $1, $2, $3, $4, $5, $6, $7, $8,
            $9::jsonb, $10::jsonb, $11::jsonb,
            $12, $13, $14, $15, $16, $17::text[], $18, $19
        )
        """  # noqa: S608

    def _values(self, record: EscalationRecord) -> tuple[Any, ...]:
        """The parameters of ``_INSERT``."""
        reason, key_id = self._sealed_reason(record)
        if record.context:
            logger.warning("escalation_context_dropped", keys=len(record.context),
                           escalation_id=str(record.escalation_id))
        return (
            record.escalation_id, record.user_id, record.session_id, record.crisis_level,
            record.priority.value if isinstance(record.priority, Enum) else str(record.priority),
            record.status.value, reason, record.assigned_clinician_id,
            [n.value for n in record.notifications_sent], list(record.actions_taken), {},
            record.created_at, record.acknowledged_at, record.resolved_at,
            record.correlation_id, record.source, list(record.categories), record.detection_layer, key_id,
        )

    @contextlib.asynccontextmanager
    async def transaction(self) -> AsyncIterator[Any]:
        """A connection of the pool in an open transaction: committed at the end, rolled back on an error.

        A cancelled transaction ends after the clean-up, which takes seconds on a silent connection.
        """
        conn = await self._pool.acquire(timeout=_ACQUIRE_TIMEOUT_SECONDS)
        try:
            transaction = conn.transaction()
            await transaction.start()
            try:
                await conn.execute(
                    f"SET LOCAL idle_in_transaction_session_timeout = '{_IDLE_TRANSACTION_TIMEOUT_SECONDS}s'")
                yield conn
            except BaseException:
                with contextlib.suppress(Exception):  # the error of the caller counts, and the release closes a bad one
                    async with asyncio.timeout(_CLEAN_UP_TIMEOUT_SECONDS):
                        await transaction.rollback()
                raise
            await transaction.commit()
        finally:
            await self._release(conn)

    async def _release(self, conn: Any) -> None:
        """Give ``conn`` back, or close it when it does not answer. Never an error: the transaction has ended by now."""
        try:
            async with asyncio.timeout(_CLEAN_UP_TIMEOUT_SECONDS + 0.5):  # asyncpg does not apply its own limit always
                await self._pool.release(conn, timeout=_CLEAN_UP_TIMEOUT_SECONDS)
        except Exception as e:
            logger.warning("escalation_connection_dropped", error_type=type(e).__name__)
            with contextlib.suppress(Exception):  # asyncpg has closed it already
                conn.terminate()

    async def _insert_or_get(self, record: EscalationRecord, conn: Any) -> EscalationRecord | None:
        # The conflict target must name the partial index ux_escalations_auto_correlation exactly.
        inserted = await conn.fetchval(
            self._INSERT + "ON CONFLICT (correlation_id) WHERE source = 'auto' AND correlation_id IS NOT NULL "
                           "DO NOTHING RETURNING escalation_id",
            *self._values(record),
        )
        if inserted is not None:
            return None
        row = await conn.fetchrow(
            f"SELECT * FROM {self._TABLE} WHERE correlation_id = $1 AND source = 'auto' FOR UPDATE",  # noqa: S608
            record.correlation_id,
        )
        if row is None:
            raise EscalationNotRecordedError("the decision of this turn was deleted meanwhile")
        # The caller does not use the stored reason: a raise writes a new one. So one that cannot be read, or a
        # codec that is broken, must not hold up the page.
        try:
            reason = self._open_reason(row)
        except Exception as e:
            logger.error("escalation_reason_unreadable", error_type=type(e).__name__,
                         escalation_id=str(row["escalation_id"]))
            reason = REASON_UNAVAILABLE
        return self._row_to_record(row, reason)

    async def _raise_level(self, record: EscalationRecord, conn: Any) -> None:
        reason, key_id = self._sealed_reason(record)
        await conn.execute(
            f"""UPDATE {self._TABLE} SET crisis_level = $2, priority = $3, reason = $4, categories = $5::text[],
                detection_layer = $6, encryption_key_id = $7 WHERE escalation_id = $1""",  # noqa: S608
            record.escalation_id, record.crisis_level, record.priority.value, reason, record.categories,
            record.detection_layer, key_id,
        )

    async def save_escalation(self, record: EscalationRecord) -> None:
        """Upsert on escalation_id: a later save updates the state of the escalation, not the decision."""
        async with self._pool.acquire() as conn:
            await conn.execute(
                self._INSERT + """
                ON CONFLICT (escalation_id) DO UPDATE SET
                    status = EXCLUDED.status,
                    assigned_clinician_id = EXCLUDED.assigned_clinician_id,
                    notifications_sent = EXCLUDED.notifications_sent,
                    actions_taken = EXCLUDED.actions_taken,
                    acknowledged_at = EXCLUDED.acknowledged_at,
                    resolved_at = EXCLUDED.resolved_at
                """,
                *self._values(record),
            )

    async def get_escalation(self, escalation_id: UUID) -> EscalationRecord | None:
        # {self._TABLE} is a class-level constant, not user input.
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                f"SELECT * FROM {self._TABLE} WHERE escalation_id = $1",  # noqa: S608
                escalation_id,
            )
        return self._read(row) if row else None

    async def get_active_escalations(
        self, user_id: UUID | None = None
    ) -> list[EscalationRecord]:
        """Return PENDING / ACKNOWLEDGED / IN_PROGRESS escalations.

        {self._TABLE} is a class constant; parameters bind via $N.
        """
        active_statuses = [
            EscalationStatus.PENDING.value,
            EscalationStatus.ACKNOWLEDGED.value,
            EscalationStatus.IN_PROGRESS.value,
        ]
        async with self._pool.acquire() as conn:
            if user_id:
                rows = await conn.fetch(
                    f"""SELECT * FROM {self._TABLE}
                        WHERE status = ANY($1::text[]) AND user_id = $2
                        ORDER BY created_at ASC""",  # noqa: S608
                    active_statuses,
                    user_id,
                )
            else:
                rows = await conn.fetch(
                    f"""SELECT * FROM {self._TABLE}
                        WHERE status = ANY($1::text[])
                        ORDER BY created_at ASC""",  # noqa: S608
                    active_statuses,
                )
        return [self._read(row) for row in rows]

    async def update_status(
        self, escalation_id: UUID, status: EscalationStatus
    ) -> None:
        async with self._pool.acquire() as conn:
            await conn.execute(
                f"UPDATE {self._TABLE} SET status = $2 WHERE escalation_id = $1",  # noqa: S608
                escalation_id,
                status.value,
            )

    async def delete_user_data(self, user_id: UUID) -> int:
        """Delete ALL of a user's escalation rows (GDPR Art. 17 / REV-17).

        The ``escalations`` table stores crisis PHI (``crisis_level``, free-text
        ``reason``, ``session_id`` and a ``context`` JSONB blob) keyed on
        ``user_id NOT NULL``, so an Art. 17 erasure that omitted it would leave
        crisis records behind while falsely attesting completion. Accepts either a
        ``UUID`` or the ``str`` the erasure orchestrator passes, and returns the
        row count from the asyncpg ``DELETE N`` command tag.
        """
        uid = user_id if isinstance(user_id, UUID) else UUID(str(user_id))
        async with self._pool.acquire() as conn:
            # {self._TABLE} is a class-level constant; user_id binds via $1.
            result = await conn.execute(
                f"DELETE FROM {self._TABLE} WHERE user_id = $1",  # noqa: S608
                uid,
            )
        deleted = int(result.split()[-1])
        logger.info("escalations_user_data_deleted", user_id=str(uid), deleted=deleted)
        return deleted

    async def pseudonymize_user(self, user_id: UUID | str) -> int:
        """See ``EscalationRepository``. One transaction; ``reason`` is encrypted again, bound to the pseudonym.

        Raises:
            PHIConfigError: the codec or the salt cannot be loaded. Nothing has changed then, so try it again.
        """
        uid = UUID(str(user_id))
        pseudonym, codec = crisis_pseudonym(uid, strict=self._strict), self._codec()
        async with self.transaction() as conn:
            rows = await conn.fetch(
                f"SELECT escalation_id, user_id, reason FROM {self._TABLE} WHERE user_id = $1 FOR UPDATE",  # noqa: S608
                uid,
            )
            if rows:
                await conn.executemany(
                    f"""UPDATE {self._TABLE} SET user_id = $2, session_id = NULL, context = '{{}}'::jsonb,
                        reason = $3, encryption_key_id = $4, pseudonymized_at = now()
                        WHERE escalation_id = $1""",  # noqa: S608
                    [(row["escalation_id"], pseudonym, *self._resealed_reason(codec, row, pseudonym)) for row in rows],
                )
        # The user and the pseudonym never stand in one log line: that would undo the pseudonym.
        logger.info("escalations_pseudonymized", records=len(rows))
        return len(rows)

    def _resealed_reason(self, codec: PHICodec, row: Any, owner: UUID) -> tuple[str, str | None]:
        """The reason of ``row`` for its new owner, and the id of its key. One that is unreadable is given up."""
        try:
            reason = self._open_reason(row)
        except PHIDecryptError:
            logger.error("escalation_reason_lost", escalation_id=str(row["escalation_id"]))
            reason = REASON_UNAVAILABLE
        if reason == REASON_UNAVAILABLE:
            return REASON_UNAVAILABLE, None
        return codec.encrypt(reason, field=_REASON_FIELD, owner_id=owner) or "", codec.active_key_id

    def _read(self, row: Any) -> EscalationRecord:
        """The record of ``row``. A reason that cannot be read is an error, never an empty text."""
        return self._row_to_record(row, self._open_reason(row))

    @staticmethod
    def _row_to_record(row: Any, reason: str) -> EscalationRecord:
        import json

        def _loads(v: Any, default: Any) -> Any:
            if v is None:
                return default
            if isinstance(v, list | dict):
                return v
            return json.loads(v)  # a row from before WS-12.9 holds a JSON string

        notifications_raw = _loads(row["notifications_sent"], [])
        actions_raw = _loads(row["actions_taken"], [])
        context_raw = _loads(row["context"], {})

        return EscalationRecord(
            escalation_id=row["escalation_id"],
            user_id=row["user_id"],
            session_id=row["session_id"],
            crisis_level=row["crisis_level"],
            priority=EscalationPriority(row["priority"]),
            status=EscalationStatus(row["status"]),
            reason=reason,
            assigned_clinician_id=row["assigned_clinician_id"],
            notifications_sent=[NotificationType(n) for n in notifications_raw],
            actions_taken=list(actions_raw),
            context=dict(context_raw),
            created_at=row["created_at"],
            acknowledged_at=row["acknowledged_at"],
            resolved_at=row["resolved_at"],
            correlation_id=row["correlation_id"],
            source=row["source"],
            categories=list(row["categories"]),
            detection_layer=row["detection_layer"],
        )


class EscalationManager:
    """Records escalation decisions. The caller publishes their events in the same transaction (``SafetyService``)."""

    def __init__(
        self,
        settings: EscalationSettings | None = None,
        repository: EscalationRepository | None = None,
    ) -> None:
        self._settings = settings or EscalationSettings()
        self._repository = repository or InMemoryEscalationRepository()
        self._recorded: Counter[EscalationPriority] = Counter()
        logger.info("escalation_manager_initialized", repository=type(self._repository).__name__)

    async def shutdown(self) -> None:
        """Nothing to release: the pool belongs to the runtime."""
        logger.info("escalation_manager_shutdown")

    def transaction(self) -> AbstractAsyncContextManager[Any]:
        """The transaction for one decision and its events. Yields the connection for ``conn=``."""
        return self._repository.transaction()

    async def record_decision(
        self,
        *,
        user_id: UUID,
        session_id: UUID | None,
        crisis_level: str,
        categories: Sequence[str],
        correlation_id: UUID,
        source: Literal["auto", "manual"],
        detection_layer: int | None = 1,
        priority: EscalationPriority | None = None,
        conn: Any = None,
    ) -> tuple[EscalationRecord, bool]:
        """Store a decision, see ``EscalationRepository.insert_decision``. The page is requested by its events.

        ``priority`` can raise the priority of the level but never lower it: below HIGH nobody is paged.

        Raises:
            ValueError: ``crisis_level`` is not a crisis level.
        """
        level = CrisisLevel.from_string(crisis_level).value
        of_level = EscalationPriority.from_crisis_level(level)
        priority = max(of_level, priority or of_level, key=list(EscalationPriority).index)
        record = EscalationRecord(
            user_id=user_id,
            session_id=session_id,
            crisis_level=level,
            priority=priority,
            reason=format_escalation_reason(source, level, categories),
            actions_taken=["escalation_recorded", *(["page_requested"] if priority.pages else [])],
            correlation_id=correlation_id,
            source=source,
            categories=sorted({code for code in categories if code in CATEGORIES}),
            detection_layer=detection_layer,
        )
        return await self._repository.insert_decision(record, conn=conn)

    async def escalate(self, user_id: UUID, session_id: UUID | None, crisis_level: str,
                       reason: str, context: dict[str, Any] | None = None,
                       priority_override: str | None = None, *, correlation_id: UUID | None = None,
                       categories: Iterable[str] = (), conn: Any = None) -> EscalationResult:
        """Record a manual escalation. ``reason`` and ``context`` can hold what a user said, so they are not stored."""
        record, _ = await self.record_decision(
            user_id=user_id, session_id=session_id, crisis_level=crisis_level, categories=tuple(categories),
            correlation_id=correlation_id or uuid4(), source="manual", detection_layer=None,
            priority=EscalationPriority(priority_override) if priority_override else None, conn=conn)
        return EscalationResult(
            escalation_id=record.escalation_id,
            status=record.status.value,
            priority=record.priority.value,
            actions_taken=list(record.actions_taken),
            estimated_response_minutes=(
                self._get_estimated_response_time(record.priority) if record.priority.pages else None),
        )

    def count_recorded(self, priority: EscalationPriority) -> None:
        """Count a decision for ``get_statistics``, once its transaction is committed."""
        self._recorded[priority] += 1

    def _get_estimated_response_time(self, priority: EscalationPriority) -> int:
        """Get estimated response time based on priority."""
        times = {EscalationPriority.CRITICAL: self._settings.critical_response_sla_minutes,
            EscalationPriority.HIGH: self._settings.high_response_sla_minutes,
            EscalationPriority.MEDIUM: self._settings.medium_response_sla_minutes,
            EscalationPriority.LOW: self._settings.low_response_sla_minutes}
        return times.get(priority, 60)

    def get_crisis_resources(self, crisis_level: str) -> list[dict[str, str]]:
        """The shared crisis resources (D-29): the same list at every level."""
        return crisis_resources()

    async def get_active_escalations(self, user_id: UUID | None = None) -> list[EscalationRecord]:
        """Get active escalations, optionally filtered by user."""
        return await self._repository.get_active_escalations(user_id)

    async def pseudonymize_user(self, user_id: UUID | str) -> int:
        """See ``EscalationRepository.pseudonymize_user``."""
        return await self._repository.pseudonymize_user(user_id)

    def get_statistics(self) -> dict[str, Any]:
        """The decisions that this process has recorded since it started. notification-service has their state now."""
        total = self._recorded.total()
        return {
            "total_active": total,
            "by_priority": {p.value: self._recorded[p] for p in EscalationPriority},
            "by_status": {s.value: total if s == EscalationStatus.PENDING else 0 for s in EscalationStatus},
        }
