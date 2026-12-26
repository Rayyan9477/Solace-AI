"""The audit trail every service writes (IF-14, D-10): one HMAC chain in ``audit_events`` (slot 011).

    await configure_service_audit("user-service", runtime.pg_pool, strict=spec_is_strict(spec))
    await audit(AuditEventType.PHI_READ, actor_id=..., actor_type="user", action="GET /x/{id}",
                outcome=AuditOutcome.SUCCESS, resource_type="therapy_notes")

All services share one chain: each write takes one advisory lock, reads the tip and adds a row whose HMAC covers every
column and the hash of the row before. ``verify_chain`` recomputes it. Rows hold ids and codes only, never free text.

``audit()`` never raises: a login or a crisis page must not depend on it. A lost row shows as the log line
``audit_write_failed`` and on ``solace_audit_write_failures_total``.

A route that reads or changes PHI gets its row from ``audit_phi_access``, or from ``audit_phi_service_access`` when
it takes a service token only. user-service runs ``audit_chain_verifier``.

On demand and from the nightly job:

    python -m solace_security.audit_runtime verify [--start-seq N] [--expect-tip SEQ:HASH] [--textfile PATH]

In a running container the entrypoint must load the secrets first, which a plain ``exec`` skips:

    docker compose exec -T user-service /app/docker/entrypoint.sh python -m solace_security.audit_runtime verify

This module is not exported by ``solace_security/__init__.py``: ``python -m`` would load it twice.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import hmac
import json
import re
import sys
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID, uuid4

import structlog
from fastapi import Depends, Request, Response
from fastapi.exceptions import RequestValidationError
from prometheus_client import REGISTRY, CollectorRegistry, Gauge, write_to_textfile
from pydantic import TypeAdapter, ValidationError
from starlette.exceptions import HTTPException

from .audit import AuditEventType, AuditOutcome, AuditSettings
from .middleware import (
    AuthenticatedService,
    AuthenticatedUser,
    get_current_service,
    get_current_user,
)
from .production_guards import is_strict_environment

if TYPE_CHECKING:
    import asyncpg

logger = structlog.get_logger(__name__)

MIN_KEY_BYTES = 32
REDACTED = "[REDACTED]"
ALLOWED_DETAIL_KEYS = frozenset({
    "route", "method", "status_code", "reason_code", "count", "stores", "service", "channel", "template_id", "level",
    "categories", "attempt", "mfa", "amr", "erasure_request_id", "alert_id", "kid", "role", "on_call", "backup",
    "consent_type", "consent_version", "granted", "via_service", "on_behalf_of", "sid",
})

_MAX_DETAIL_CHARS = 128
_DETAIL_TEXT = re.compile(rf"[A-Za-z0-9_.:/{{}}=,\-]{{0,{_MAX_DETAIL_CHARS}}}")
_MAX_INT = 2**63 - 1
_MIN_INT = -(2**63)
_UNSTORABLE = re.compile(r"[\x00\ud800-\udfff]")  # PostgreSQL text holds neither NUL nor a lone surrogate
_ACTOR_TYPES = frozenset({"user", "service", "system"})

# audit() ends within 5 s, retries included. The server-side limits keep one stuck writer from stopping all services:
# every writer waits for the same lock, and the server frees it when its holder goes silent. That limit is the shortest,
# so that the writers behind it still get their turn before their own lock_timeout and deadline.
_DEADLINE_S = 4.5
_STRICT_BACKOFF_S = (0.05, 0.1, 0.2)
_ACQUIRE_TIMEOUT_S = 2.0
_MAX_WRITES_PER_PROCESS = 2  # a write that waits for the lock holds a connection the service needs
_VERIFY_ACQUIRE_TIMEOUT_S = 10.0
_CLOSE_TIMEOUT_S = 10.0
_VERIFY_RETRY_S = 300.0  # audit_chain_verifier, after a check that could not run
_SET_LIMITS = (
    "SET LOCAL lock_timeout = '2s'; SET LOCAL statement_timeout = '3s';"
    " SET LOCAL idle_in_transaction_session_timeout = '1s'"
)
_LOCK_CHAIN = "SELECT pg_advisory_xact_lock(hashtext('solace_audit_chain'))"
_NEXT_SEQ = "SELECT nextval('audit_events_chain_seq_seq')"
_TIP = "SELECT chain_seq, event_hash::text AS event_hash FROM audit_events ORDER BY chain_seq DESC LIMIT 1"
_TIP_UP_TO = (
    "SELECT chain_seq, event_hash::text AS event_hash FROM audit_events WHERE chain_seq <= $1"
    " ORDER BY chain_seq DESC LIMIT 1"
)
_PREDECESSOR = "SELECT event_hash::text FROM audit_events WHERE chain_seq < $1 ORDER BY chain_seq DESC LIMIT 1"
# No ON CONFLICT: PostgreSQL refuses it on a table with an UPDATE rule.
_INSERT = (
    "INSERT INTO audit_events (chain_seq, event_id, occurred_at, writer_service, event_type, actor_id, actor_type,"
    " action, outcome, resource_type, resource_id, subject_user_id, request_id, correlation_id, details_sha256,"
    " hmac_key_id, details, previous_hash, event_hash) VALUES ($1, $2::text::uuid, $3::text::timestamptz, $4, $5, $6,"
    " $7, $8, $9, $10, $11, $12::text::uuid, $13, $14, $15, $16, $17::text::jsonb, $18, $19)"
)
# The fields under the HMAC, in the order of _INSERT; previous_hash is added by compute_event_hash.
_HASHED_FIELDS = (
    "chain_seq", "event_id", "occurred_at", "writer_service", "event_type", "actor_id", "actor_type", "action",
    "outcome", "resource_type", "resource_id", "subject_user_id", "request_id", "correlation_id", "details_sha256",
    "hmac_key_id",
)
# The time is read as text, in the form datetime.isoformat(timespec="microseconds") gives: asyncpg cannot decode every
# value a tampered row can hold.
_ROWS = (
    "SELECT chain_seq, event_id::text AS event_id,"
    " CASE WHEN occurred_at >= '0001-01-01 00:00:00+00' THEN"
    " to_char(occurred_at AT TIME ZONE 'UTC', 'YYYY-MM-DD\"T\"HH24:MI:SS.US\"+00:00\"') END AS occurred_at,"
    " writer_service, event_type, actor_id, actor_type, action, outcome, resource_type, resource_id,"
    " subject_user_id::text AS subject_user_id, request_id, correlation_id, details::text AS details,"
    " details_sha256::text AS details_sha256, hmac_key_id, previous_hash::text AS previous_hash,"
    " event_hash::text AS event_hash"
    " FROM audit_events WHERE chain_seq >= $1 AND chain_seq <= $2 ORDER BY chain_seq LIMIT $3"
)

ActorType = Literal["user", "service", "system"]
VerifyReason = Literal[
    "ok", "details_mismatch", "unknown_key", "hash_mismatch", "link_mismatch", "not_configured", "tip_regressed",
]


class AuditConfigError(RuntimeError):
    """The audit trail cannot be configured. The text names a variable, never a value."""


class AuditChainError(RuntimeError):
    """A row cannot be added without breaking the chain."""


def _gauge(name: str, documentation: str) -> Gauge:
    """A gauge that starts as NaN ("unknown"), or the one an earlier import of this module made.

    A new gauge exports 0, which here means "chain broken", and most services never verify the chain.
    """
    try:
        gauge = Gauge(name, documentation)
    except ValueError:
        existing = getattr(REGISTRY, "_names_to_collectors", {}).get(name)
        if isinstance(existing, Gauge):
            return existing
        raise
    gauge.set(float("nan"))
    return gauge


AUDIT_CHAIN_VERIFY_OK = _gauge(
    "solace_audit_chain_verify_ok", "1 when the audit chain verified at the last check, 0 when not, NaN when unknown.")
AUDIT_CHAIN_TIP_SEQ = _gauge(
    "solace_audit_chain_tip_seq", "Sequence number of the last audit row at the last check, NaN when unknown.")


# --- keys ----------------------------------------------------------------------------------------------------------


def _key_bytes(key: str) -> bytes | None:
    """The key as bytes, or None when it is too short, blank-padded to length, or not encodable."""
    try:
        long_enough = len(key.strip().encode()) >= MIN_KEY_BYTES
        return key.encode() if long_enough else None
    except UnicodeEncodeError:
        return None


class AuditKeyring:
    """The active HMAC key and the retired ones, which only verify. Not a dataclass: its repr must show no key."""

    __slots__ = ("_keys", "active_key_id")

    def __init__(self, active_key_id: str, keys: Mapping[str, bytes]) -> None:
        self.active_key_id = active_key_id
        self._keys = dict(keys)

    @classmethod
    def from_keys(cls, active: str, retired: Sequence[str] = ()) -> AuditKeyring:
        """Build the keyring.

        Raises:
            AuditConfigError: when a key has fewer than 32 UTF-8 bytes, not counting blanks at its ends.
        """
        active_key = _key_bytes(active)
        if active_key is None:
            raise AuditConfigError(f"AUDIT_HMAC_KEY must have at least {MIN_KEY_BYTES} bytes")
        keys: dict[str, bytes] = {}
        for old in retired:
            old_key = _key_bytes(old)
            if old_key is None:
                raise AuditConfigError(
                    f"every key in AUDIT_HMAC_RETIRED_KEYS_JSON must have at least {MIN_KEY_BYTES} bytes")
            keys[cls.key_id_for(old)] = old_key
        active_key_id = cls.key_id_for(active)
        keys[active_key_id] = active_key
        return cls(active_key_id, keys)

    @staticmethod
    def key_id_for(key: str) -> str:
        """The public id of a key, stored in every row it signs."""
        return hashlib.sha256(b"solace-audit-key-id:" + key.encode()).hexdigest()[:12]

    @property
    def active_key(self) -> bytes:
        return self._keys[self.active_key_id]

    def key_for(self, key_id: str) -> bytes | None:
        return self._keys.get(key_id)

    def __repr__(self) -> str:
        return f"AuditKeyring(active_key_id={self.active_key_id!r}, key_ids={sorted(self._keys)!r})"


def _parse_retired_keys(raw: str) -> list[str]:
    """The keys of ``AUDIT_HMAC_RETIRED_KEYS_JSON``: a JSON array of strings; blank means none."""
    if not raw.strip():
        return []
    keys: Any = None
    with contextlib.suppress(ValueError, RecursionError):
        keys = json.loads(raw)
    # Raised outside the except block: a JSON error keeps the whole document.
    if not isinstance(keys, list) or not all(isinstance(key, str) for key in keys):
        raise AuditConfigError("AUDIT_HMAC_RETIRED_KEYS_JSON must be a JSON array of strings")
    return keys


def _keyring_from_environment() -> AuditKeyring:
    settings: AuditSettings | None = None
    with contextlib.suppress(Exception):
        settings = AuditSettings()
    # Raised outside the except block: a settings error quotes its input, which holds the key.
    if settings is None:
        raise AuditConfigError("the AUDIT_* settings are not valid")
    return AuditKeyring.from_keys(settings.hmac_key, _parse_retired_keys(settings.hmac_retired_keys_json))


# --- one record ----------------------------------------------------------------------------------------------------


def _text(value: Any, limit: int) -> str:
    """``value`` as text that fits a column of ``limit`` characters."""
    if isinstance(value, Enum):
        value = value.value
    text = str.__str__(value) if isinstance(value, str) else str(value)
    return _UNSTORABLE.sub("\ufffd", text[:limit])


def _required(value: Any, limit: int) -> str:
    return "unknown" if value is None else _text(value, limit)


def _optional(value: Any, limit: int) -> str | None:
    return None if value is None else _text(value, limit)


def _uuid_or_none(value: Any) -> str | None:
    """The canonical form of a UUID, or None. Strict: ``UUID()`` alone also takes texts such as ``1_1...``."""
    text = str(value).lower()
    try:
        parsed = UUID(text)
    except ValueError:
        return None
    return str(parsed) if text in (str(parsed), parsed.hex) else None


def sanitize_details(details: Mapping[str, Any] | None) -> dict[str, str | int | bool]:
    """Keep the allowed keys with a code, a number or a flag.

    A text that is not a code (or is too long) and a number beyond 64 bits become ``"[REDACTED]"``. Other keys and
    other types are dropped, with a warning that names the keys only.
    """
    kept: dict[str, str | int | bool] = {}
    if not isinstance(details, Mapping):
        return kept
    dropped: list[str] = []
    for key, value in details.items():
        if key not in ALLOWED_DETAIL_KEYS or not isinstance(value, str | int):
            dropped.append(key if isinstance(key, str) and _DETAIL_TEXT.fullmatch(key) else REDACTED)
        elif isinstance(value, bool):
            kept[key] = value
        elif isinstance(value, int):
            kept[key] = int(value) if _MIN_INT <= value <= _MAX_INT else REDACTED
        else:
            kept[key] = str.__str__(value) if _DETAIL_TEXT.fullmatch(value) else REDACTED
    if dropped:
        logger.warning("audit_details_key_dropped", keys=dropped[:10], count=len(dropped))
    return kept


def _add_reason(details: dict[str, str | int | bool], reason: str) -> None:
    """Add ``reason`` to the caller's ``reason_code``, which it does not replace."""
    given = details.get("reason_code")
    if given is not None:
        reason = f"{str(given)[:_MAX_DETAIL_CHARS - len(reason) - 1]},{reason}"
    details["reason_code"] = reason


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def compute_event_hash(fields: Mapping[str, Any], previous_hash: str | None, key: bytes) -> str:
    """HMAC-SHA256 over the canonical JSON of ``fields`` and the hash of the row before."""
    message = _canonical({**fields, "previous_hash": previous_hash})
    return hmac.new(key, message.encode(), hashlib.sha256).hexdigest()


class AuditWriter:
    """Adds rows to the chain in the name of one service."""

    def __init__(self, service_name: str, pool: asyncpg.Pool, keyring: AuditKeyring) -> None:
        self.service_name = _text(service_name, 64)
        self._pool = pool
        self._keyring = keyring
        self._slots = asyncio.Semaphore(_MAX_WRITES_PER_PROCESS)

    async def write(
        self,
        event_type: AuditEventType,
        *,
        actor_id: str,
        actor_type: ActorType,
        action: str,
        outcome: AuditOutcome,
        resource_type: str,
        resource_id: str | None = None,
        subject_user_id: str | None = None,
        details: Mapping[str, str | int | bool] | None = None,
        request_id: str | None = None,
        correlation_id: str | None = None,
    ) -> int:
        """Write one row and return its ``chain_seq``. Raises when it could not be written.

        Services call ``audit()``, which bounds the time, retries, and survives a cancelled caller.
        """
        return await self._append(self._prepare(
            event_type, actor_id=actor_id, actor_type=actor_type, action=action, outcome=outcome,
            resource_type=resource_type, resource_id=resource_id, subject_user_id=subject_user_id, details=details,
            request_id=request_id, correlation_id=correlation_id,
        ))

    def _prepare(
        self,
        event_type: AuditEventType,
        *,
        actor_id: Any,
        actor_type: Any,
        action: Any,
        outcome: Any,
        resource_type: Any,
        resource_id: Any = None,
        subject_user_id: Any = None,
        details: Mapping[str, Any] | None = None,
        request_id: Any = None,
        correlation_id: Any = None,
    ) -> dict[str, Any]:
        """The row without its place in the chain.

        Every value fits its column: ids come from callers, and none of them may keep a row out of the trail. The event
        id is fixed here, so a retry after a lost answer to COMMIT cannot write the event twice.
        """
        clean = sanitize_details(details)
        subject = None
        if subject_user_id is not None:
            subject = _uuid_or_none(subject_user_id)
            if subject is None:
                _add_reason(clean, "subject_not_a_uuid")
        actor_kind = _required(actor_type, 16)
        if actor_kind not in _ACTOR_TYPES:
            actor_kind = "system"
            _add_reason(clean, "actor_type_unknown")
        canonical_details = _canonical(clean)
        return {
            "event_id": str(uuid4()),
            "occurred_at": datetime.now(UTC).isoformat(timespec="microseconds"),
            "writer_service": self.service_name,
            "event_type": _required(event_type, 64),
            "actor_id": _required(actor_id, 128),
            "actor_type": actor_kind,
            "action": _required(action, 128),
            "outcome": _required(outcome, 16),
            "resource_type": _required(resource_type, 64),
            "resource_id": _optional(resource_id, 128),
            "subject_user_id": subject,
            "request_id": _optional(request_id, 128),
            "correlation_id": _optional(correlation_id, 128),
            "details_sha256": hashlib.sha256(canonical_details.encode()).hexdigest(),
            "details": canonical_details,
        }

    async def _append(self, record: Mapping[str, Any]) -> int:
        """Add the row at the tip of the chain, in one transaction under the chain lock.

        A write that does not end well gives its connection up: no ROLLBACK, whose answer may never come. asyncpg waits
        for that without a limit, and the write would keep its slot; two of them would end the trail of this process.
        The server rolls back when the connection closes, or after its own limits.
        """
        async with self._slots, self._pool.acquire(timeout=_ACQUIRE_TIMEOUT_S) as conn:
            try:
                # Named: with a snapshot older than the lock, two writers would read the same tip.
                transaction = conn.transaction(isolation="read_committed")
                await transaction.start()
                sequence = await self._insert(conn, record)
                await transaction.commit()
            except BaseException:  # a cancellation above all
                with contextlib.suppress(Exception):  # it raises when the connection is gone already
                    conn.terminate()
                raise
        return sequence

    async def _insert(self, conn: Any, record: Mapping[str, Any]) -> int:
        await conn.execute(_SET_LIMITS)
        await conn.execute(_LOCK_CHAIN)
        sequence = int(await conn.fetchval(_NEXT_SEQ))
        tip = await conn.fetchrow(_TIP)
        if tip is not None and sequence <= tip["chain_seq"]:
            raise AuditChainError("audit_events_chain_seq_seq is behind the last row of audit_events")
        previous_hash = tip["event_hash"] if tip is not None else None
        row = {**record, "chain_seq": sequence, "hmac_key_id": self._keyring.active_key_id}
        fields = {name: row[name] for name in _HASHED_FIELDS}
        event_hash = compute_event_hash(fields, previous_hash, self._keyring.active_key)
        await conn.execute(_INSERT, *fields.values(), row["details"], previous_hash, event_hash)
        return sequence


# --- verification --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ChainVerification:
    """The result of a check. ``tip_*`` is the last row in range when the check began, also when the chain is broken.

    ``checked`` counts the rows looked at, the bad one included: the check stops there.
    """

    ok: bool
    checked: int
    first_bad_seq: int | None
    reason: VerifyReason
    tip_seq: int | None
    tip_hash: str | None


def _row_fault(row: Mapping[str, Any], previous_hash: str | None, keyring: AuditKeyring) -> VerifyReason | None:
    """Why the row is not the one that was written after ``previous_hash``, or None. Never raises on stored content."""
    try:
        details = _canonical(json.loads(row["details"]))
    except (ValueError, RecursionError):
        return "details_mismatch"
    if hashlib.sha256(details.encode()).hexdigest() != row["details_sha256"]:
        return "details_mismatch"
    key = keyring.key_for(row["hmac_key_id"])
    if key is None:
        return "unknown_key"
    expected = compute_event_hash({name: row[name] for name in _HASHED_FIELDS}, row["previous_hash"], key)
    if not hmac.compare_digest(expected.encode(), row["event_hash"].encode()):
        return "hash_mismatch"
    return None if row["previous_hash"] == previous_hash else "link_mismatch"


async def verify_chain_on(
    pool: asyncpg.Pool,
    keyring: AuditKeyring,
    *,
    start_seq: int | None = None,
    end_seq: int | None = None,
    batch_size: int = 1000,
) -> ChainVerification:
    """Recompute the chain from ``start_seq`` to ``end_seq``, both included; the whole trail by default.

    Rows added after the start are left for the next check. A gap in the numbers is no fault, since a failed write
    leaves one. Rows deleted from the end do not show: for that, check that the row of an earlier tip is still there. A
    higher tip proves nothing, since the numbers are not wound back. Raises when the database cannot be read.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    async with pool.acquire(timeout=_VERIFY_ACQUIRE_TIMEOUT_S) as conn:
        tip = await conn.fetchrow(_TIP_UP_TO, _MAX_INT if end_seq is None else end_seq)
        previous_hash = None if start_seq is None else await conn.fetchval(_PREDECESSOR, start_seq)
    if tip is None:
        return ChainVerification(True, 0, None, "ok", None, None)
    tip_seq, tip_hash = tip["chain_seq"], tip["event_hash"]
    next_seq = _MIN_INT if start_seq is None else start_seq
    checked = 0
    while next_seq <= tip_seq:
        async with pool.acquire(timeout=_VERIFY_ACQUIRE_TIMEOUT_S) as conn:
            rows = await conn.fetch(_ROWS, next_seq, tip_seq, batch_size)
        if not rows:
            break
        for row in rows:
            checked += 1
            fault = _row_fault(row, previous_hash, keyring)
            if fault is not None:
                return ChainVerification(False, checked, row["chain_seq"], fault, tip_seq, tip_hash)
            previous_hash = row["event_hash"]
        next_seq = rows[-1]["chain_seq"] + 1
    return ChainVerification(True, checked, None, "ok", tip_seq, tip_hash)


# --- the service-wide runtime --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _AuditRuntime:
    pool: Any
    keyring: AuditKeyring
    writer: AuditWriter
    strict: bool


_runtime: _AuditRuntime | None = None
_unconfigured_logged = False
_running: set[asyncio.Future[Any]] = set()  # the event loop keeps only weak references


def _finished(work: asyncio.Future[Any]) -> None:
    _running.discard(work)
    if not work.cancelled():
        work.exception()  # retrieved, or asyncio logs its text


def _spawn(awaitable: Awaitable[Any]) -> asyncio.Future[Any]:
    """Run ``awaitable`` as its own task, which a cancelled caller does not take down."""
    work = asyncio.ensure_future(awaitable)
    _running.add(work)
    work.add_done_callback(_finished)
    return work


def _failure_counter(service: str) -> Any:
    # Imported here: solace_infrastructure imports solace_security.
    from solace_infrastructure.runtime.metrics import AUDIT_WRITE_FAILURES

    return AUDIT_WRITE_FAILURES.labels(service=service)


def _report_lost(runtime: _AuditRuntime, event_type: str, error_type: str, attempts: int) -> None:
    """Count and log a lost row. No ids and no error text: a database error can quote the row."""
    service = runtime.writer.service_name
    with contextlib.suppress(Exception):
        _failure_counter(service).inc()
    with contextlib.suppress(Exception):
        log = logger.critical if runtime.strict else logger.warning
        log("audit_write_failed", service=service, event_type=event_type, error_type=error_type, attempts=attempts)


def _report_unconfigured() -> None:
    global _unconfigured_logged
    with contextlib.suppress(Exception):
        _failure_counter("unconfigured").inc()
    if _unconfigured_logged:
        return
    _unconfigured_logged = True
    with contextlib.suppress(Exception):
        log = logger.critical if is_strict_environment() else logger.warning
        log("audit_unconfigured", detail="no audit row is written until configure_service_audit() has run")


def _already_written(error: BaseException) -> bool:
    """Whether an earlier attempt did commit: its event id is in the table."""
    return (
        getattr(error, "sqlstate", None) == "23505"
        and getattr(error, "constraint_name", None) == "audit_events_event_id_key"
    )


async def _deliver(runtime: _AuditRuntime, record: Mapping[str, Any]) -> None:
    """Write the record, with retries in strict, before the deadline; report it when that fails."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + _DEADLINE_S
    pauses: Iterable[float] = (0.0, *_STRICT_BACKOFF_S) if runtime.strict else (0.0,)
    error_type, attempts = "TimeoutError", 0
    try:
        for pause in pauses:
            if pause:
                await asyncio.sleep(pause)
            remaining = deadline - loop.time()
            if remaining <= 0:
                break
            attempts += 1
            # Its own task: the caller does not wait for a cancelled attempt to give its connection back.
            attempt = _spawn(runtime.writer._append(record))
            await asyncio.wait({attempt}, timeout=remaining)
            if not attempt.done():
                attempt.cancel()
                error_type = "TimeoutError"
                break
            error = attempt.exception()
            if error is None or (attempts > 1 and _already_written(error)):
                return
            error_type = type(error).__name__
    except asyncio.CancelledError:  # the event loop is closing
        _report_lost(runtime, record["event_type"], "CancelledError", attempts)
        raise
    _report_lost(runtime, record["event_type"], error_type, attempts)


async def configure_service_audit(service_name: str, pool: asyncpg.Pool, *, strict: bool | None = None) -> None:
    """Let ``audit()`` write as ``service_name`` through ``pool``. Runs no query.

    Reads ``AUDIT_HMAC_KEY`` and ``AUDIT_HMAC_RETIRED_KEYS_JSON``. The writes are strict when ``strict`` is true or the
    bare ``ENVIRONMENT`` is staging or production. ``AUDIT_ENABLED`` does not switch this trail off.

    Raises:
        AuditConfigError: in every environment, when the key is missing or shorter than 32 bytes, the retired keys are
            not valid, or there is no service name or pool. The text holds no value.
    """
    global _runtime
    if not service_name.strip():
        raise AuditConfigError("the audit trail needs a service name")
    if pool is None:
        raise AuditConfigError("the audit trail needs a PostgreSQL pool")
    keyring = _keyring_from_environment()
    writer = AuditWriter(service_name, pool, keyring)
    _runtime = _AuditRuntime(pool, keyring, writer, strict=bool(strict) or is_strict_environment())
    # At 0 from the start: increase() misses the first failure of a series that is born at 1.
    _failure_counter(writer.service_name)


async def audit(
    event_type: AuditEventType,
    *,
    actor_id: str,
    actor_type: ActorType,
    action: str,
    outcome: AuditOutcome,
    resource_type: str,
    resource_id: str | None = None,
    subject_user_id: str | None = None,
    details: Mapping[str, str | int | bool] | None = None,
) -> None:
    """Write one audit row; the request and correlation ids come from the log context.

    Never raises, except ``CancelledError`` when the caller is cancelled; the write then goes on without it. Returns
    within 5 seconds: strict makes 4 attempts, other environments 1. Pass ids, codes and the route template, never free
    text. A caller that cannot wait uses ``await bounded(audit(...))``.

    Do not call this while holding a pooled connection. The write needs one of its own, so as many requests as the pool
    has connections would wait for each other.
    """
    runtime = _runtime
    if runtime is None:
        _report_unconfigured()
        return
    try:
        context = structlog.contextvars.get_contextvars()
        record = runtime.writer._prepare(
            event_type, actor_id=actor_id, actor_type=actor_type, action=action, outcome=outcome,
            resource_type=resource_type, resource_id=resource_id, subject_user_id=subject_user_id, details=details,
            request_id=context.get("request_id"), correlation_id=context.get("correlation_id"),
        )
    except Exception as exc:
        code = event_type.value if isinstance(event_type, AuditEventType) else "unknown"
        _report_lost(runtime, code, type(exc).__name__, 0)
        return
    await asyncio.wait({_spawn(_deliver(runtime, record))})


def _log_failed_work(work: asyncio.Future[Any]) -> None:
    if not work.cancelled() and (error := work.exception()) is not None:
        logger.warning("bounded_task_failed", error_type=type(error).__name__)


async def bounded(awaitable: Awaitable[Any], *, seconds: float = 1.0) -> None:
    """Wait at most ``seconds`` for ``awaitable``, which runs on as its own task and is never cancelled.

    ``await bounded(audit(...))`` keeps an audit from delaying a crisis page or reply. An error in the work is logged by
    type, not raised.
    """
    work = _spawn(awaitable)
    work.add_done_callback(_log_failed_work)
    await asyncio.wait({work}, timeout=seconds)


async def verify_chain(start_seq: int | None = None, end_seq: int | None = None) -> ChainVerification:
    """``verify_chain_on`` with the configured pool and keys; ``not_configured`` before configuration."""
    runtime = _runtime
    if runtime is None:
        return ChainVerification(False, 0, None, "not_configured", None, None)
    return await verify_chain_on(runtime.pool, runtime.keyring, start_seq=start_seq, end_seq=end_seq)


async def _tip_is_gone(last: tuple[int, str], result: ChainVerification) -> bool:
    """Whether the row that was the tip at an earlier check is missing or has another hash."""
    if (result.tip_seq, result.tip_hash) == last:
        return False
    row = await verify_chain(start_seq=last[0], end_seq=last[0])
    return (row.tip_seq, row.tip_hash) != last


async def audit_chain_verifier(*, interval_seconds: float = 86400.0, stop_event: asyncio.Event | None = None) -> None:
    """Check the whole chain now and every ``interval_seconds``, until ``stop_event`` is set or the task is cancelled.

    Sets ``solace_audit_chain_verify_ok`` (1 or 0) and ``solace_audit_chain_tip_seq``; a chain that is not intact is
    logged as CRITICAL ``audit_chain_verify_failed``. A check that could not run makes both NaN ("unknown", which is not
    "broken") and is repeated after 5 minutes at most. A break that was found is reported in any case, also when the
    lookup of the last tip fails; ``tip_regressed`` is None in that line.

    Rows deleted from the end leave an intact chain. So this remembers the last tip and reports ``tip_regressed`` when
    that row is gone or changed; ``first_bad_seq`` is its number. It is reported once, then the new tip counts. A
    restart forgets the tip.
    """
    stop = asyncio.Event() if stop_event is None else stop_event
    last: tuple[int, str] | None = None
    while not stop.is_set():
        pause = min(interval_seconds, _VERIFY_RETRY_S)
        result: ChainVerification | None = None
        configured = False
        tip_regressed: bool | None = False
        try:
            result = await verify_chain()
            configured = result.reason != "not_configured"
            if configured and last is not None:
                tip_regressed = None  # not known until the lookup has answered
                tip_regressed = await _tip_is_gone(last, result)
        except Exception as exc:
            logger.error("audit_chain_verify_error", error_type=type(exc).__name__)
        if result is None or (result.ok and tip_regressed is None):
            AUDIT_CHAIN_VERIFY_OK.set(float("nan"))
            AUDIT_CHAIN_TIP_SEQ.set(float("nan"))
        else:
            if tip_regressed and result.ok:
                result = replace(result, ok=False, reason="tip_regressed", first_bad_seq=last[0])
            AUDIT_CHAIN_VERIFY_OK.set(1 if result.ok else 0)
            AUDIT_CHAIN_TIP_SEQ.set((result.tip_seq or 0) if configured else float("nan"))
            if not result.ok:
                logger.critical(
                    "audit_chain_verify_failed", first_bad_seq=result.first_bad_seq, reason=result.reason,
                    checked=result.checked, tip_seq=result.tip_seq, tip_regressed=tip_regressed,
                )
            if configured and tip_regressed is not None:  # else the old tip is still to be looked up
                pause = interval_seconds
                last = None if result.tip_seq is None else (result.tip_seq, result.tip_hash)
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), pause)


# --- PHI routes ----------------------------------------------------------------------------------------------------

_EVENT_BY_METHOD = {
    "GET": AuditEventType.PHI_READ, "HEAD": AuditEventType.PHI_READ, "DELETE": AuditEventType.PHI_DELETE,
}
_PHI_EVENTS = (AuditEventType.PHI_READ, AuditEventType.PHI_WRITE, AuditEventType.PHI_DELETE)
_DENIED_STATUS = frozenset({401, 403, 404})
_UNMATCHED_ROUTE = "__unmatched__"  # as in the metrics; the raw path holds ids
_ROUTE_UUID = TypeAdapter(UUID)  # the parser that FastAPI uses for an id in a path


def _status_of(error: BaseException) -> int:
    if isinstance(error, HTTPException):
        return error.status_code
    return 422 if isinstance(error, RequestValidationError) else 500


def _outcome_of(status_code: int) -> AuditOutcome:
    if status_code < 400:
        return AuditOutcome.SUCCESS
    return AuditOutcome.DENIED if status_code in _DENIED_STATUS else AuditOutcome.FAILURE


def route_uuid(value: object) -> str | None:
    """The canonical form of every spelling of an id that a route accepts (``urn:uuid:<id>`` too), else None."""
    try:
        return str(_ROUTE_UUID.validate_python(value))
    except ValidationError:  # its text quotes the input, so it is not logged
        return None


def _subject_of(request: Request, subject: Callable[[Request], str | None]) -> str | None:
    """What ``subject`` names. A spelling that only a route takes is rewritten, or the writer would lose the person.

    Anything else goes on as it is: the writer stores no text that is no id, only that it was none.
    """
    try:
        named = subject(request)
    except Exception as exc:
        logger.warning("audit_subject_unknown", error_type=type(exc).__name__)
        return None
    if named is None or _uuid_or_none(named) is not None:
        return named
    return route_uuid(named) or named


def _resource_of(request: Request, resource_id: Callable[[Request], str | None] | None) -> str | None:
    """The canonical id of the record that ``resource_id`` names, or None; a text that is no id names nothing."""
    try:
        named = None if resource_id is None else resource_id(request)
    except Exception as exc:
        logger.warning("audit_resource_unknown", error_type=type(exc).__name__)
        return None
    return None if named is None else route_uuid(named)


def _check_event_type(event_type: AuditEventType | None) -> None:
    if event_type is not None and not (isinstance(event_type, AuditEventType) and event_type in _PHI_EVENTS):
        raise ValueError("event_type must be PHI_READ, PHI_WRITE or PHI_DELETE")


@dataclass(frozen=True)
class _Access:
    """Who did it and to whom. ``via_service`` is set for a service that acts for the user ``acting_for``."""

    actor_id: str
    actor_type: ActorType
    subject_user_id: str | None
    via_service: str | None
    acting_for: str | None


@contextlib.asynccontextmanager
async def _audited(
    request: Request, response: Response, resource_type: str, event_type: AuditEventType | None,
    access: Callable[[], _Access], resource_id: Callable[[Request], str | None] | None = None,
) -> AsyncIterator[None]:
    """Run the request and write its row; ``access`` is called after the handler."""
    route = request.scope.get("route")
    status_code = 500
    try:
        yield
        # FastAPI hands one Response, without a status, to all dependencies and the handler.
        status_code = response.status_code or getattr(route, "status_code", None) or 200
    except BaseException as exc:  # a cancelled request too: the data may have been read
        status_code = _status_of(exc)
        raise
    finally:
        template = getattr(route, "path", None) or _UNMATCHED_ROUTE
        details: dict[str, str | int | bool] = {
            "method": request.method, "route": template, "status_code": status_code,
        }
        who = access()
        if who.via_service:
            details["via_service"] = who.via_service
            if _uuid_or_none(who.subject_user_id) != who.acting_for:  # else the subject column names the user
                details["on_behalf_of"] = who.acting_for
        record = _resource_of(request, resource_id)
        await bounded(audit(
            event_type or _EVENT_BY_METHOD.get(request.method, AuditEventType.PHI_WRITE),
            actor_id=who.actor_id,
            actor_type=who.actor_type,
            action=f"{request.method} {template}",
            outcome=_outcome_of(status_code),
            resource_type=resource_type,
            subject_user_id=who.subject_user_id,
            details=details,
            **({} if record is None else {"resource_id": record}),
        ))


def audit_phi_access(
    resource_type: str, *, subject: Callable[[Request], str | None] | None = None,
    event_type: AuditEventType | None = None, resource_id: Callable[[Request], str | None] | None = None,
) -> Callable[..., AsyncIterator[None]]:
    """A dependency that writes one audit row for each request to a PHI route.

        @router.get("/patients/{user_id}/notes", dependencies=[
            Depends(audit_phi_access("therapy_notes", subject=lambda request: request.path_params["user_id"]))])

    Put it in ``dependencies=[...]`` of the route or the router, first in the list: FastAPI solves those before the
    parameters, and this one does not see a refusal by a dependency that ran before it. A request without a valid
    caller (401 from ``get_current_user``) gives no row.

    ``subject`` names the patient. It runs after the handler, so a route that reads the patient from its body can keep
    the id while it runs. Without it the subject is the caller: pass it on every route where a clinician can ask for
    the data of another person. It may return any spelling of a UUID that a route accepts; other text is never stored.

    ``event_type`` is ``PHI_READ``, ``PHI_WRITE`` or ``PHI_DELETE`` (``ValueError`` for any other value). Without it
    the method decides: GET and HEAD read, DELETE deletes, every other one writes. Set it on a read by POST.

    ``resource_id`` names the record that the request asked for, by an id in any spelling that a route accepts; it runs
    after the handler too. Pass it where a row without a patient would else not say what was asked for, as for somebody
    else's session (WS-13.F6). Without it, or when it names no id, the row has no record.

    For an on-behalf-of token the actor is the calling service. The detail ``on_behalf_of`` then names the user it acted
    for, unless that user is the subject.

    The row holds the method, the route template and the status, never a path, a query or a body. The status is the one
    of the raised ``HTTPException``, 422 for a request that is not valid, 500 for any other error, and else the one set
    on the injected ``Response`` or declared for the route. The status of a ``Response`` that the handler returns is not
    visible here, so refuse with ``HTTPException``.

    A normal reply is sent before the row is written. An error reply is sent after it and waits a second at most.
    """
    _check_event_type(event_type)

    async def _dependency(
        request: Request, response: Response, principal: AuthenticatedUser = Depends(get_current_user),
    ) -> AsyncIterator[None]:
        def _access() -> _Access:
            via_service = None
            if principal.is_service_token:  # a user token can carry this name in its own claims
                via_service = principal.via_service or principal.metadata.get("via_service")
            return _Access(
                actor_id=via_service or principal.user_id,
                actor_type="service" if via_service else "user",
                subject_user_id=principal.user_id if subject is None else _subject_of(request, subject),
                via_service=via_service,
                acting_for=principal.user_id,
            )

        async with _audited(request, response, resource_type, event_type, _access, resource_id):
            yield

    return _dependency


def audit_phi_service_access(
    resource_type: str, *, subject: Callable[[Request], str | None], event_type: AuditEventType | None = None,
) -> Callable[..., AsyncIterator[None]]:
    """``audit_phi_access`` for a route behind a service token (``get_current_service``), which has no user.

    The actor is the calling service. ``subject`` is required: a service has no data of its own. For an on-behalf-of
    token ``via_service`` is set, and ``on_behalf_of`` names that user when the subject column does not.
    """
    _check_event_type(event_type)

    async def _dependency(
        request: Request, response: Response, service: AuthenticatedService = Depends(get_current_service),
    ) -> AsyncIterator[None]:
        def _access() -> _Access:
            return _Access(
                actor_id=service.service_name,
                actor_type="service",
                subject_user_id=_subject_of(request, subject),
                via_service=service.service_name if service.on_behalf_of else None,
                acting_for=service.on_behalf_of,
            )

        async with _audited(request, response, resource_type, event_type, _access):
            yield

    return _dependency


def reset_audit_runtime() -> None:
    """Forget the configuration (tests, and the verify command). Writes already under way finish."""
    global _runtime, _unconfigured_logged
    _runtime = None
    _unconfigured_logged = False


# --- the verify command --------------------------------------------------------------------------------------------


async def _check_once(
    start_seq: int | None, expected_tip: tuple[int, str] | None,
    pool_factory: Callable[[], Awaitable[asyncpg.Pool]] | None,
) -> tuple[ChainVerification, bool | None, str | None]:
    """The result, whether the expected tip is gone (None: not asked for, or no answer), and why there is no answer."""
    try:
        if pool_factory is not None:
            pool = await pool_factory()
        else:
            # Imported here: solace_infrastructure imports solace_security.
            from solace_infrastructure.database.connection_manager import ConnectionPoolManager

            pool = await ConnectionPoolManager.get_pool("default")
        await configure_service_audit("audit-verify-cli", pool)
        result = await verify_chain(start_seq=start_seq)
        if expected_tip is None:
            return result, None, None
        try:
            tip_regressed = await _tip_is_gone(expected_tip, result)
        except Exception as exc:
            if result.ok:
                raise
            return result, None, type(exc).__name__  # the break is proven, whatever happened to the tail
        if tip_regressed and result.ok:
            result = replace(result, ok=False, reason="tip_regressed", first_bad_seq=expected_tip[0])
        return result, tip_regressed, None
    finally:
        reset_audit_runtime()
        if pool_factory is None:
            with contextlib.suppress(Exception):  # the result stands, also when the pool does not close
                await asyncio.wait_for(ConnectionPoolManager.close_all_pools(), _CLOSE_TIMEOUT_S)


def _write_gauges(path: str, ok: bool, tip_seq: int | None) -> None:
    """The two gauges for the node exporter, replaced as a whole."""
    registry = CollectorRegistry()
    Gauge("solace_audit_chain_verify_ok", "1 when the audit chain verified at the last run, else 0.",
          registry=registry).set(1 if ok else 0)
    Gauge("solace_audit_chain_tip_seq", "Sequence number of the last audit row at the last run, 0 when unknown.",
          registry=registry).set(tip_seq or 0)
    write_to_textfile(path, registry)


async def _run_verify(
    args: argparse.Namespace, pool_factory: Callable[[], Awaitable[asyncpg.Pool]] | None,
) -> int:
    ok, first_bad_seq, checked, tip_seq, tip_hash = False, None, 0, None, None
    reason, tip_regressed, error = "check_failed", None, None
    try:
        result, tip_regressed, error = await _check_once(args.start_seq, args.expect_tip, pool_factory)
        ok, first_bad_seq, reason = result.ok, result.first_bad_seq, result.reason
        checked, tip_seq, tip_hash = result.checked, result.tip_seq, result.tip_hash
    except Exception as exc:  # by type only: a database error can quote the DSN or a row
        reason = "config_error" if isinstance(exc, AuditConfigError) else "check_failed"
        error = type(exc).__name__
    if args.textfile is not None:
        try:
            _write_gauges(args.textfile, ok, tip_seq)
        except Exception as exc:  # the file from the last run may still say 1
            ok, reason, error = False, "textfile_failed", type(exc).__name__
    print(json.dumps({"event": "audit_chain_verify_cli", "reason": reason, "checked": checked, "tip_seq": tip_seq,
                      "tip_hash": tip_hash, "tip_regressed": tip_regressed, "error": error}),
          file=sys.stderr, flush=True)
    print(json.dumps({"ok": ok, "first_bad_seq": first_bad_seq}), flush=True)
    return 0 if ok else 1


def _tip_argument(value: str) -> tuple[int, str]:
    if not re.fullmatch(r"[0-9]{1,19}:[0-9a-f]{64}", value):
        raise argparse.ArgumentTypeError("expected SEQ:HASH, the tip_seq and tip_hash of an earlier run")
    sequence, event_hash = value.split(":")
    return int(sequence), event_hash


def main(
    argv: Sequence[str] | None = None, *, pool_factory: Callable[[], Awaitable[asyncpg.Pool]] | None = None,
) -> int:
    """Check the chain once. Prints ``{"ok": ..., "first_bad_seq": ...}`` as the last line of stdout.

    Returns 0 when the chain verifies and 1 for everything else: a broken chain, a missing key, a database error, a
    text file that could not be written. An invalid command line exits with 2, checks nothing and writes neither the
    JSON lines nor the text file. One JSON line on stderr says why, and how many rows were checked: an empty table
    verifies too.

    Never writes a row. Rows deleted from the end leave an intact chain, and the tip does not show them either: the next
    row gets a higher number than the deleted ones. So store ``tip_seq`` and ``tip_hash`` (an HMAC, no key material) of
    the stderr line and give them to the next run as ``--expect-tip``. It fails when that row is gone or has another
    hash: ``tip_regressed`` is then true on stderr. It is also the reason, unless the chain itself is broken, which
    keeps its own. Null means that no tip was given or that the check or the lookup could not run.

    Replace the stored tip only after a run that exits 0 and has a ``tip_seq``. After any other run keep the older one:
    a run that could not check, or found no rows, has none, and the tip of a trail that was cut would hide the cut from
    the next run. Until there is one, leave the option out.
    """
    parser = argparse.ArgumentParser(prog="python -m solace_security.audit_runtime", allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify", help="check the audit chain", allow_abbrev=False)
    verify.add_argument("--start-seq", type=int, metavar="N", help="first chain_seq to check (default: the whole trail)")
    verify.add_argument("--expect-tip", type=_tip_argument, metavar="SEQ:HASH",
                        help="tip_seq and tip_hash of the last run that exited 0 with a tip_seq (leave the option out"
                             " before that): fail when that row is gone or has another hash")
    verify.add_argument("--textfile", metavar="PATH", help="also write the result for the node exporter (*.prom)")
    return asyncio.run(_run_verify(parser.parse_args(argv), pool_factory))


if __name__ == "__main__":
    # Before anything logs: structlog writes to stdout by default, which holds the result line only.
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(sys.stderr))
    raise SystemExit(main())
