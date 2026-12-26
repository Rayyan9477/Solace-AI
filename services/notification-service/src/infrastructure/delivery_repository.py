"""
Solace-AI Notification Service - Delivery records (MVP-150) and one record per recipient and page (MVP-151).

A record holds codes, ids, times and the hash of the recipient address. The body is never written, and no server text
is stored: an SMTP reply can quote the address.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import partial
from typing import Any, Protocol
from uuid import UUID, uuid4

import structlog

from solace_events.postgres_stores import bounded_connection, bounded_transaction

logger = structlog.get_logger(__name__)

CRISIS_PAGE = "crisis_page"
PENDING, DELIVERED, FAILED = "PENDING", "DELIVERED", "FAILED"

_SHA256_HEX = re.compile(r"[0-9a-f]{64}")
_ERROR_CODE = re.compile(r"[A-Za-z0-9_.]+")
_MESSAGE_ID = re.compile(r"[A-Za-z0-9_-]+")
# Column widths of 001: a long value is cut, because a failed insert would lose the record of a delivery.
_ERROR_CODE_LENGTH, _TITLE_LENGTH, _MESSAGE_ID_LENGTH = 50, 200, 256


@dataclass(frozen=True)
class DeliveryClaim:
    """One recipient's record of one message. ``already_delivered`` means: do not send again."""

    notification_id: UUID
    already_delivered: bool
    attempt_number: int


@dataclass(frozen=True)
class DeliveryRecord:
    """What ``InMemoryDeliveryRepository.records()`` shows to a test."""

    notification_id: UUID
    kind: str
    channel: str
    template_id: str
    alert_id: UUID | None = None
    page_seq: int | None = None
    recipient_hash: str | None = None
    recipient_role: str | None = None
    subject_user_id: UUID | None = None
    title: str | None = None
    status: str = PENDING
    attempts: int = 0


def require_recipient_hash(value: str) -> str:
    """Return ``value`` when it is a lower-case sha256 hex digest; anything else could be the address itself."""
    if not _SHA256_HEX.fullmatch(value):
        raise ValueError("recipient_hash must be a sha256 hex digest")
    return value


def safe_error_code(value: str | None) -> str | None:
    """An exception class name or SMTP reply code, cut to the column; anything else becomes ``unclassified``."""
    if not value:
        return None
    return value[:_ERROR_CODE_LENGTH] if _ERROR_CODE.fullmatch(value) else "unclassified"


def safe_message_id(value: str | None) -> str | None:
    """A provider's message id, cut to the column; anything else is dropped.

    The email channel reports the relay's reply to DATA as the message id, and that text can quote the address.
    """
    return value[:_MESSAGE_ID_LENGTH] if value and _MESSAGE_ID.fullmatch(value) else None


def _check_claim(kind: str, alert_id: UUID | None, page_seq: int | None, recipient_hash: str | None) -> None:
    if recipient_hash is not None:
        require_recipient_hash(recipient_hash)
    if kind == CRISIS_PAGE and None in (alert_id, page_seq, recipient_hash):
        # The unique index treats NULLs as distinct, so such a page would be sent again on every retry.
        raise ValueError("a crisis page needs alert_id, page_seq and recipient_hash")


class DeliveryRepository(Protocol):
    """Delivery records. Both implementations keep the contract in ``tests/notification_repo_contract.py``."""

    async def claim(self, *, kind: str, channel: str, template_id: str, alert_id: UUID | None = None,
                    page_seq: int | None = None, recipient_hash: str | None = None, recipient_role: str | None = None,
                    subject_user_id: UUID | None = None, title: str | None = None,
                    now: datetime | None = None) -> DeliveryClaim:
        """Create the record of a message before it is sent, or return the existing one for the same page.

        Claims of the same ``(alert_id, page_seq, recipient_hash, channel)`` share one record. Without all four every
        claim is a new record, which is what updates, digests and API mail need; ``crisis_page`` refuses it. A claim
        is not a lock: two passes over the same page can both send, so the pager must not run them together.
        """
        ...

    async def record_attempt(self, claim: DeliveryClaim, *, delivered: bool, error_code: str | None, duration_ms: int,
                             now: datetime | None = None, external_message_id: str | None = None) -> None:
        """Store one attempt and its result. A record that is ``DELIVERED`` stays so when a late failure arrives.

        ``error_code`` and ``external_message_id`` are stored only when they have the shape of a code or an id.

        A mail that arrived and has no record is sent again, so PostgreSQL gets that record a second time, on another
        connection, when the first try fails. The record of a failure is tried once: the next recipient is waiting.
        """
        ...

    async def page_status(self, *, alert_id: UUID, page_seq: int) -> dict[tuple[str, str], str]:
        """``(recipient_hash, channel)`` to status, for every recipient of one page."""
        ...

    async def erase_subject(self, user_id: UUID) -> int:
        """Delete every record about this user with its attempts, and return how many records (D-24).

        ``record_attempt`` raises for a mail in hand. A page then stays pending and is sent once more;
        a digest ends there.
        """
        ...


class PostgresDeliveryRepository:
    """``notifications`` and ``delivery_attempts`` (not under row level security, IF-03) as ``solace_app``.

    Every call ends in a bounded time, with ``TimeoutError`` when its connection went silent (WS-13.F7).
    """

    def __init__(self, pool: Any) -> None:
        self._pool = pool

    async def claim(self, *, kind: str, channel: str, template_id: str, alert_id: UUID | None = None,
                    page_seq: int | None = None, recipient_hash: str | None = None, recipient_role: str | None = None,
                    subject_user_id: UUID | None = None, title: str | None = None,
                    now: datetime | None = None) -> DeliveryClaim:
        _check_claim(kind, alert_id, page_seq, recipient_hash)
        async with bounded_connection(self._pool) as conn:
            created = await conn.fetchval(
                "INSERT INTO notifications (id, created_at, updated_at, category, title, channel, status, template_id, "
                "alert_id, page_seq, recipient_hash, recipient_role, subject_user_id, kind) "
                "VALUES ($1, $2, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13) ON CONFLICT DO NOTHING RETURNING id",
                uuid4(), now or datetime.now(UTC), "transactional" if kind.startswith("api_") else "safety",
                title[:_TITLE_LENGTH] if title else None, channel, PENDING, template_id, alert_id, page_seq,
                recipient_hash, recipient_role, subject_user_id, kind)
            if created is not None:
                return DeliveryClaim(notification_id=created, already_delivered=False, attempt_number=1)
            row = await conn.fetchrow(
                "SELECT n.id, n.status, (SELECT count(*) FROM delivery_attempts a WHERE a.notification_id = n.id) AS attempts "
                "FROM notifications n WHERE n.alert_id = $1 AND n.page_seq = $2 AND n.recipient_hash = $3 AND n.channel = $4",
                alert_id, page_seq, recipient_hash, channel)
        if row is None:
            raise LookupError("the delivery record was removed while it was claimed")
        return DeliveryClaim(notification_id=row["id"], already_delivered=row["status"] == DELIVERED,
                             attempt_number=row["attempts"] + 1)

    async def record_attempt(self, claim: DeliveryClaim, *, delivered: bool, error_code: str | None, duration_ms: int,
                             now: datetime | None = None, external_message_id: str | None = None) -> None:
        # The id of the attempt is chosen here: a first try whose answer was lost may be stored.
        write = partial(self._write_attempt, uuid4(), claim, delivered=delivered, error_code=safe_error_code(error_code),
                        duration_ms=duration_ms, at=now or datetime.now(UTC),
                        message_id=safe_message_id(external_message_id))
        try:
            await write()
        except LookupError:
            raise
        except Exception as exc:
            logger.error("delivery_record_failed", delivered=delivered, error_type=type(exc).__name__)
            if not delivered:
                raise
            await write()

    async def _write_attempt(self, attempt_id: UUID, claim: DeliveryClaim, *, delivered: bool, error_code: str | None,
                             duration_ms: int, at: datetime, message_id: str | None) -> None:
        status = DELIVERED if delivered else FAILED
        async with bounded_transaction(self._pool) as conn:
            channel = await conn.fetchval(
                "UPDATE notifications SET updated_at = $2, "
                "status = CASE WHEN status = 'DELIVERED' THEN status ELSE $3 END, "
                "sent_at = CASE WHEN $4 THEN COALESCE(sent_at, $2) ELSE sent_at END, "
                "delivered_at = CASE WHEN $4 THEN COALESCE(delivered_at, $2) ELSE delivered_at END, "
                "external_message_id = COALESCE(external_message_id, $5) WHERE id = $1 RETURNING channel",
                claim.notification_id, at, status, delivered, message_id)
            if channel is None:
                raise LookupError("no delivery record for this claim")
            await conn.execute(
                "INSERT INTO delivery_attempts (id, created_at, updated_at, notification_id, channel, attempt_number, status, "
                "external_message_id, error_code, duration_ms, attempted_at) VALUES ($1, $2, $2, $3, $4, $5, $6, $7, $8, $9, $2) "
                "ON CONFLICT (id) DO NOTHING",
                attempt_id, at, claim.notification_id, channel, claim.attempt_number, status, message_id, error_code,
                duration_ms)

    async def page_status(self, *, alert_id: UUID, page_seq: int) -> dict[tuple[str, str], str]:
        async with bounded_connection(self._pool) as conn:
            rows = await conn.fetch("SELECT recipient_hash, channel, status FROM notifications "
                                    "WHERE alert_id = $1 AND page_seq = $2 AND recipient_hash IS NOT NULL", alert_id, page_seq)
        return {(row["recipient_hash"], row["channel"]): row["status"] for row in rows}

    async def erase_subject(self, user_id: UUID) -> int:
        async with bounded_connection(self._pool) as conn:
            # user_id is the account column of slot 001. This service leaves it empty; an older row can have it.
            deleted = await conn.execute("DELETE FROM notifications WHERE subject_user_id = $1 OR user_id = $1", user_id)
        return int(deleted.split()[-1])


class InMemoryDeliveryRepository:
    """Development and test only: a restart forgets which recipients were paged. No method yields, so each is atomic."""

    def __init__(self) -> None:
        self._records: dict[UUID, DeliveryRecord] = {}

    async def claim(self, *, kind: str, channel: str, template_id: str, alert_id: UUID | None = None,
                    page_seq: int | None = None, recipient_hash: str | None = None, recipient_role: str | None = None,
                    subject_user_id: UUID | None = None, title: str | None = None,
                    now: datetime | None = None) -> DeliveryClaim:
        _check_claim(kind, alert_id, page_seq, recipient_hash)
        key = (alert_id, page_seq, recipient_hash, channel)
        if None not in key:
            for record in self._records.values():
                if (record.alert_id, record.page_seq, record.recipient_hash, record.channel) == key:
                    return DeliveryClaim(record.notification_id, record.status == DELIVERED, record.attempts + 1)
        record = DeliveryRecord(
            notification_id=uuid4(), kind=kind, channel=channel, template_id=template_id, alert_id=alert_id,
            page_seq=page_seq, recipient_hash=recipient_hash, recipient_role=recipient_role,
            subject_user_id=subject_user_id, title=title[:_TITLE_LENGTH] if title else None)
        self._records[record.notification_id] = record
        return DeliveryClaim(record.notification_id, already_delivered=False, attempt_number=1)

    async def record_attempt(self, claim: DeliveryClaim, *, delivered: bool, error_code: str | None, duration_ms: int,
                             now: datetime | None = None, external_message_id: str | None = None) -> None:
        record = self._records.get(claim.notification_id)
        if record is None:
            raise LookupError("no delivery record for this claim")
        status = DELIVERED if delivered or record.status == DELIVERED else FAILED
        self._records[record.notification_id] = replace(record, status=status, attempts=record.attempts + 1)

    async def page_status(self, *, alert_id: UUID, page_seq: int) -> dict[tuple[str, str], str]:
        return {(r.recipient_hash, r.channel): r.status for r in self._records.values()
                if (r.alert_id, r.page_seq) == (alert_id, page_seq) and r.recipient_hash is not None}

    async def erase_subject(self, user_id: UUID) -> int:
        about = [r.notification_id for r in self._records.values() if r.subject_user_id == user_id]
        for notification_id in about:
            del self._records[notification_id]
        return len(about)

    def records(self) -> list[DeliveryRecord]:
        """Every record in the order it was claimed (test inspection)."""
        return list(self._records.values())
