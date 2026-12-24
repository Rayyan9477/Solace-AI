"""Solace-AI Audit - Immutable audit logging for HIPAA compliance."""
from __future__ import annotations
import hashlib
import hmac as hmac_mod
import json
import os
import threading
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Protocol
from uuid import uuid4
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict
import structlog
from .production_guards import is_strict_environment

logger = structlog.get_logger(__name__)


class AuditEventType(str, Enum):
    """Types of auditable events."""
    AUTHENTICATION = "authentication"
    AUTHORIZATION = "authorization"
    DATA_ACCESS = "data_access"
    DATA_MODIFICATION = "data_modification"
    DATA_DELETION = "data_deletion"
    PHI_ACCESS = "phi_access"
    PHI_EXPORT = "phi_export"
    CONFIGURATION_CHANGE = "configuration_change"
    SESSION_START = "session_start"
    SESSION_END = "session_end"
    API_CALL = "api_call"
    SECURITY_EVENT = "security_event"
    SYSTEM_EVENT = "system_event"
    USER_ACTION = "user_action"
    ADMIN_ACTION = "admin_action"
    # IF-14: the event types written by solace_security.audit_runtime.
    AUTH_LOGIN_SUCCEEDED = "auth_login_succeeded"
    AUTH_LOGIN_FAILED = "auth_login_failed"
    AUTH_LOCKOUT = "auth_lockout"
    AUTH_LOGOUT = "auth_logout"
    AUTH_TOKEN_REFRESHED = "auth_token_refreshed"  # noqa: S105 - event name
    AUTH_TOKEN_REVOKED = "auth_token_revoked"  # noqa: S105 - event name
    AUTH_PASSWORD_CHANGED = "auth_password_changed"  # noqa: S105 - event name
    AUTH_PASSWORD_RESET = "auth_password_reset"  # noqa: S105 - event name
    AUTH_MFA_ENROLLED = "auth_mfa_enrolled"
    AUTH_MFA_FAILED = "auth_mfa_failed"
    AUTH_OAUTH_LOGIN = "auth_oauth_login"
    ACCOUNT_DELETED = "account_deleted"
    ACCOUNT_ERASED_IN_SERVICE = "account_erased_in_service"
    PHI_READ = "phi_read"
    PHI_WRITE = "phi_write"
    PHI_DELETE = "phi_delete"
    CRISIS_ALERT_SENT = "crisis_alert_sent"
    CRISIS_ALERT_FAILED = "crisis_alert_failed"
    CRISIS_ALERT_ACKNOWLEDGED = "crisis_alert_acknowledged"
    ADMIN_CLINICIAN_PROVISIONED = "admin_clinician_provisioned"
    ADMIN_ONCALL_CHANGED = "admin_oncall_changed"
    ADMIN_ASSIGNMENT_CHANGED = "admin_assignment_changed"
    CONSENT_CHANGED = "consent_changed"


class AuditOutcome(str, Enum):
    """Outcome of audited operation."""
    SUCCESS = "success"
    FAILURE = "failure"
    DENIED = "denied"
    ERROR = "error"
    PARTIAL = "partial"


class AuditSeverity(str, Enum):
    """Severity level of audit event."""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


class AuditSettings(BaseSettings):
    """Audit logging configuration."""
    enabled: bool = Field(default=True)
    log_phi_access: bool = Field(default=True)
    log_api_calls: bool = Field(default=True)
    retention_days: int = Field(default=2190)
    hash_algorithm: str = Field(default="sha256")
    enable_chain_verification: bool = Field(default=True)
    async_logging: bool = Field(default=False)
    hmac_key: str = Field(
        default="",
        repr=False,
        description="HMAC key for audit chain integrity. Set via AUDIT_HMAC_KEY env var.",
    )
    hmac_retired_keys_json: str = Field(
        default="[]",
        repr=False,
        description="JSON array of earlier HMAC keys, which only verify. Set via AUDIT_HMAC_RETIRED_KEYS_JSON.",
    )
    model_config = SettingsConfigDict(env_prefix="AUDIT_", env_file=".env", extra="ignore")

    def validate_hmac_key_for_environment(self) -> None:
        """Validate HMAC key configuration based on the deployment environment.

        An empty or blank HMAC key compromises audit chain integrity (HIPAA
        compliance). Raises RuntimeError in strict environments (staging and
        production), logs a critical message in the others.
        """
        if self.hmac_key.strip():
            return
        if is_strict_environment():
            raise RuntimeError(
                "AUDIT_HMAC_KEY must be set in staging and production. An empty HMAC key "
                "disables tamper-resistant audit chain verification, violating "
                "HIPAA audit log integrity requirements."
            )
        logger.critical(
            "audit_hmac_key_empty",
            environment=os.getenv("ENVIRONMENT", "development").lower(),
            message="AUDIT_HMAC_KEY is empty. Audit chain integrity uses plain "
                    "hashes instead of HMAC. Set AUDIT_HMAC_KEY before deploying "
                    "to staging or production.",
        )


class AuditActor(BaseModel):
    """Actor performing the audited action."""
    actor_id: str = Field(..., description="User/service ID")
    actor_type: str = Field(default="user", description="Type: user, service, system")
    ip_address: str | None = Field(default=None)
    user_agent: str | None = Field(default=None)
    session_id: str | None = Field(default=None)
    roles: list[str] = Field(default_factory=list)


class AuditResource(BaseModel):
    """Resource being accessed or modified."""
    resource_type: str = Field(..., description="Type of resource")
    resource_id: str = Field(..., description="Resource identifier")
    resource_name: str | None = Field(default=None)
    owner_id: str | None = Field(default=None)
    contains_phi: bool = Field(default=False)


class AuditEvent(BaseModel):
    """Immutable audit log entry."""
    event_id: str = Field(default_factory=lambda: str(uuid4()))
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    event_type: AuditEventType
    action: str = Field(..., description="Specific action performed")
    outcome: AuditOutcome
    severity: AuditSeverity = Field(default=AuditSeverity.INFO)
    actor: AuditActor
    resource: AuditResource | None = None
    details: dict[str, Any] = Field(default_factory=dict)
    request_id: str | None = Field(default=None)
    correlation_id: str | None = Field(default=None)
    duration_ms: float | None = Field(default=None)
    error_message: str | None = Field(default=None)
    previous_hash: str | None = Field(default=None)
    event_hash: str | None = Field(default=None)
    model_config = {"frozen": True}

    def compute_hash(self, algorithm: str = "sha256", hmac_key: str = "") -> str:
        """Compute hash of event for integrity verification.

        Covers every field except ``event_hash`` itself, so a changed owner, role,
        address or detail shows. Raises ValueError (or TypeError) when the event
        holds a value that JSON cannot represent.

        Uses HMAC when hmac_key is provided for tamper-resistant chain integrity.
        Falls back to plain hash when no key is available (testing only).
        """
        # warnings=False: pydantic's warnings quote the field value.
        data = self.model_dump(mode="json", exclude={"event_hash"}, warnings=False)
        data["actor"]["roles"] = sorted(data["actor"]["roles"])
        canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
        if hmac_key:
            return hmac_mod.new(
                hmac_key.encode(), canonical.encode(), algorithm,
            ).hexdigest()
        return hashlib.new(algorithm, canonical.encode()).hexdigest()

    def sealed(self, algorithm: str, hmac_key: str) -> AuditEvent:
        """Return a detached copy in its stored (JSON) form, with its ``event_hash``.

        The copy shares nothing with this event, so a later change to the caller's
        actor or details cannot look like tampering. ``log`` gives the store a copy of
        its own as well, so the event it returns is safe to change too.
        """
        detached = AuditEvent.model_validate(
            self.model_dump(mode="json", exclude={"event_hash"}, warnings=False),
        )
        return detached.model_copy(update={"event_hash": detached.compute_hash(algorithm, hmac_key)})

    def to_log_dict(self) -> dict[str, Any]:
        """Convert to dictionary for logging."""
        return {
            "event_id": self.event_id,
            "timestamp": self.timestamp.isoformat(),
            "event_type": self.event_type.value,
            "action": self.action,
            "outcome": self.outcome.value,
            "severity": self.severity.value,
            "actor_id": self.actor.actor_id,
            "actor_type": self.actor.actor_type,
            "ip_address": self.actor.ip_address,
            "resource_type": self.resource.resource_type if self.resource else None,
            "resource_id": self.resource.resource_id if self.resource else None,
            "contains_phi": self.resource.contains_phi if self.resource else False,
            "request_id": self.request_id,
            "correlation_id": self.correlation_id,
            "duration_ms": self.duration_ms,
            "event_hash": self.event_hash,
        }


def _is_intact(events: list[AuditEvent], start_id: str, end_id: str,
               settings: AuditSettings) -> bool:
    """Recompute every hash of ``events`` and check that they link from start to end."""
    if not events or events[0].event_id != start_id or events[-1].event_id != end_id:
        return False
    previous: AuditEvent | None = None
    for event in events:
        try:
            expected = event.compute_hash(settings.hash_algorithm, settings.hmac_key)
        except (TypeError, ValueError):  # log() never stores such an event
            return False
        if event.event_hash != expected:
            return False
        if previous is not None and event.previous_hash != previous.event_hash:
            return False
        previous = event
    return True


class AuditStore(ABC):
    """Abstract base for audit storage backends."""

    @abstractmethod
    def store(self, event: AuditEvent) -> None:
        """Store audit event."""
        pass

    @abstractmethod
    def query(self, filters: dict[str, Any], limit: int = 100,
              offset: int = 0) -> list[AuditEvent]:
        """Query audit events."""
        pass

    @abstractmethod
    def get_by_id(self, event_id: str) -> AuditEvent | None:
        """Get specific audit event."""
        pass

    @abstractmethod
    def verify_chain(self, start_id: str, end_id: str) -> bool:
        """Verify integrity of audit chain."""
        pass

    def iter_range(self, start_id: str, end_id: str) -> list[AuditEvent]:
        """Return the events from start to end, both included, in chain order.

        Empty when an id is unknown or the range is reversed. Not abstract: a store
        without it still works, but ``AuditLogger.verify_integrity`` returns False.
        """
        raise NotImplementedError

    def get_latest_hash(self) -> str | None:
        """Return the most recent event's ``event_hash`` (the chain tip), or None.

        REV-14: an AuditLogger rehydrates ``_last_hash`` from this on startup so
        the tamper-evident chain continues across process restarts instead of
        forking with ``previous_hash=None``, and reads it again for every event.
        The default returns None (the logger then keeps its own tip); durable
        stores override it.
        """
        return None


class InMemoryAuditStore(AuditStore):
    """In-memory audit store for testing and development.

    Takes and returns copies: ``frozen`` does not protect an event's details, actor
    and resource, so a shared one could change the stored record.
    """

    def __init__(self) -> None:
        self._events: list[AuditEvent] = []
        self._index: dict[str, int] = {}
        self._lock = threading.Lock()
        # Held by every AuditLogger on this store from reading the tip to the append.
        self.chain_lock = threading.RLock()

    @staticmethod
    def _copies(events: list[AuditEvent]) -> list[AuditEvent]:
        return [event.model_copy(deep=True) for event in events]

    def store(self, event: AuditEvent) -> None:
        event = event.model_copy(deep=True)
        with self._lock:
            self._index[event.event_id] = len(self._events)
            self._events.append(event)

    def query(self, filters: dict[str, Any], limit: int = 100,
              offset: int = 0) -> list[AuditEvent]:
        with self._lock:
            results = self._events
            if "event_type" in filters:
                results = [e for e in results if e.event_type == filters["event_type"]]
            if "actor_id" in filters:
                results = [e for e in results if e.actor.actor_id == filters["actor_id"]]
            if "resource_id" in filters:
                results = [e for e in results if e.resource and e.resource.resource_id == filters["resource_id"]]
            if "outcome" in filters:
                results = [e for e in results if e.outcome == filters["outcome"]]
            if "start_time" in filters:
                results = [e for e in results if e.timestamp >= filters["start_time"]]
            if "end_time" in filters:
                results = [e for e in results if e.timestamp <= filters["end_time"]]
            return self._copies(results[offset:offset + limit])

    def get_by_id(self, event_id: str) -> AuditEvent | None:
        with self._lock:
            idx = self._index.get(event_id)
            return self._events[idx].model_copy(deep=True) if idx is not None else None

    def verify_chain(self, start_id: str, end_id: str) -> bool:
        with self._lock:
            start_idx = self._index.get(start_id)
            end_idx = self._index.get(end_id)
            if start_idx is None or end_idx is None or start_idx > end_idx:
                return False
            for i in range(start_idx + 1, end_idx + 1):
                event = self._events[i]
                prev_event = self._events[i - 1]
                if event.previous_hash != prev_event.event_hash:
                    return False
            return True

    def iter_range(self, start_id: str, end_id: str) -> list[AuditEvent]:
        with self._lock:
            start_idx = self._index.get(start_id)
            end_idx = self._index.get(end_id)
            if start_idx is None or end_idx is None or start_idx > end_idx:
                return []
            return self._copies(self._events[start_idx:end_idx + 1])

    def get_all(self) -> list[AuditEvent]:
        with self._lock:
            return self._copies(self._events)

    def get_latest_hash(self) -> str | None:
        with self._lock:
            return self._events[-1].event_hash if self._events else None

    def clear(self) -> None:
        with self._lock:
            self._events.clear()
            self._index.clear()


class AsyncAuditStore(ABC):
    """Abstract base for async audit storage backends."""

    @abstractmethod
    async def initialize(self) -> None:
        """Initialize store (create tables, etc.)."""
        pass

    @abstractmethod
    async def store(self, event: AuditEvent) -> None:
        """Store audit event."""
        pass

    @abstractmethod
    async def query(self, filters: dict[str, Any], limit: int = 100,
                    offset: int = 0) -> list[AuditEvent]:
        """Query audit events."""
        pass

    @abstractmethod
    async def get_by_id(self, event_id: str) -> AuditEvent | None:
        """Get specific audit event."""
        pass

    @abstractmethod
    async def verify_chain(self, start_id: str, end_id: str) -> bool:
        """Verify integrity of audit chain."""
        pass

    @abstractmethod
    async def close(self) -> None:
        """Close store connections."""
        pass

    async def iter_range(self, start_id: str, end_id: str) -> list[AuditEvent]:
        """Async counterpart of ``AuditStore.iter_range``."""
        raise NotImplementedError

    async def get_latest_hash(self) -> str | None:
        """Return the most recent event's ``event_hash`` (the chain tip), or None.

        REV-14: an AsyncAuditLogger rehydrates ``_last_hash`` from this in
        ``initialize()`` so the chain survives restarts. Default: no rehydration.
        """
        return None


class PostgresAuditStore(AsyncAuditStore):
    """Retired PostgreSQL store: ``initialize()`` refuses.

    The authoritative trail is the ``audit_events`` table of migration slot 011,
    written by ``solace_security.audit_runtime`` (D-10). This class described a
    different table of the same name.
    """

    INSERT_SQL = """
    INSERT INTO audit_events (
        event_id, timestamp, event_type, action, outcome, severity,
        actor_id, actor_type, ip_address, user_agent, session_id, actor_roles,
        resource_type, resource_id, resource_name, resource_owner_id, contains_phi,
        details, request_id, correlation_id, duration_ms, error_message,
        previous_hash, event_hash
    ) VALUES (
        $1, $2, $3, $4, $5, $6,
        $7, $8, $9, $10, $11, $12,
        $13, $14, $15, $16, $17,
        $18, $19, $20, $21, $22,
        $23, $24
    )
    """

    def __init__(self, dsn: str, min_size: int = 2, max_size: int = 10) -> None:
        self._dsn = dsn
        self._min_size = min_size
        self._max_size = max_size
        self._pool: Any = None

    async def initialize(self) -> None:
        """Refuse: this store is retired."""
        raise RuntimeError(
            "PostgresAuditStore is retired. Write audit events with "
            "solace_security.audit_runtime."
        )

    async def store(self, event: AuditEvent) -> None:
        """Store audit event in PostgreSQL."""
        if self._pool is None:
            raise RuntimeError("PostgresAuditStore not initialized — call initialize() first")

        async with self._pool.acquire() as conn:
            await conn.execute(
                self.INSERT_SQL,
                event.event_id,
                event.timestamp,
                event.event_type.value,
                event.action,
                event.outcome.value,
                event.severity.value,
                event.actor.actor_id,
                event.actor.actor_type,
                event.actor.ip_address,
                event.actor.user_agent,
                event.actor.session_id,
                json.dumps(event.actor.roles),
                event.resource.resource_type if event.resource else None,
                event.resource.resource_id if event.resource else None,
                event.resource.resource_name if event.resource else None,
                event.resource.owner_id if event.resource else None,
                event.resource.contains_phi if event.resource else False,
                json.dumps(event.details),
                event.request_id,
                event.correlation_id,
                event.duration_ms,
                event.error_message,
                event.previous_hash,
                event.event_hash,
            )

    async def get_latest_hash(self) -> str | None:
        """REV-14: fetch the chain tip (most recent event_hash) to survive restarts."""
        if self._pool is None:
            raise RuntimeError("PostgresAuditStore not initialized")
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT event_hash FROM audit_events "
                "ORDER BY timestamp DESC, created_at DESC LIMIT 1"
            )
        return row["event_hash"] if row else None

    async def query(self, filters: dict[str, Any], limit: int = 100,
                    offset: int = 0) -> list[AuditEvent]:
        """Query audit events with filters."""
        if self._pool is None:
            raise RuntimeError("PostgresAuditStore not initialized")

        conditions: list[str] = []
        params: list[Any] = []
        param_idx = 1

        if "event_type" in filters:
            conditions.append(f"event_type = ${param_idx}")
            params.append(filters["event_type"].value if isinstance(filters["event_type"], Enum) else filters["event_type"])
            param_idx += 1
        if "actor_id" in filters:
            conditions.append(f"actor_id = ${param_idx}")
            params.append(filters["actor_id"])
            param_idx += 1
        if "resource_id" in filters:
            conditions.append(f"resource_id = ${param_idx}")
            params.append(filters["resource_id"])
            param_idx += 1
        if "outcome" in filters:
            conditions.append(f"outcome = ${param_idx}")
            params.append(filters["outcome"].value if isinstance(filters["outcome"], Enum) else filters["outcome"])
            param_idx += 1
        if "start_time" in filters:
            conditions.append(f"timestamp >= ${param_idx}")
            params.append(filters["start_time"])
            param_idx += 1
        if "end_time" in filters:
            conditions.append(f"timestamp <= ${param_idx}")
            params.append(filters["end_time"])
            param_idx += 1

        where = f" WHERE {' AND '.join(conditions)}" if conditions else ""
        query = f"SELECT * FROM audit_events{where} ORDER BY timestamp ASC LIMIT ${param_idx} OFFSET ${param_idx + 1}"
        params.extend([limit, offset])

        async with self._pool.acquire() as conn:
            rows = await conn.fetch(query, *params)
        return [self._row_to_event(row) for row in rows]

    async def get_by_id(self, event_id: str) -> AuditEvent | None:
        """Get specific audit event by ID."""
        if self._pool is None:
            raise RuntimeError("PostgresAuditStore not initialized")

        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM audit_events WHERE event_id = $1", event_id,
            )
        return self._row_to_event(row) if row else None

    async def verify_chain(self, start_id: str, end_id: str) -> bool:
        """Verify integrity of audit chain between two events."""
        if self._pool is None:
            raise RuntimeError("PostgresAuditStore not initialized")

        async with self._pool.acquire() as conn:
            start_row = await conn.fetchrow(
                "SELECT timestamp FROM audit_events WHERE event_id = $1", start_id,
            )
            end_row = await conn.fetchrow(
                "SELECT timestamp FROM audit_events WHERE event_id = $1", end_id,
            )
            if not start_row or not end_row:
                return False

            rows = await conn.fetch(
                "SELECT event_hash, previous_hash FROM audit_events "
                "WHERE timestamp >= $1 AND timestamp <= $2 ORDER BY timestamp ASC",
                start_row["timestamp"], end_row["timestamp"],
            )

        if len(rows) < 2:
            return True

        for i in range(1, len(rows)):
            if rows[i]["previous_hash"] != rows[i - 1]["event_hash"]:
                return False
        return True

    async def close(self) -> None:
        """Close connection pool."""
        if self._pool:
            await self._pool.close()
            self._pool = None

    @staticmethod
    def _row_to_event(row: Any) -> AuditEvent:
        """Convert a database row to an AuditEvent."""
        actor = AuditActor(
            actor_id=row["actor_id"],
            actor_type=row["actor_type"],
            ip_address=row["ip_address"],
            user_agent=row["user_agent"],
            session_id=row["session_id"],
            roles=json.loads(row["actor_roles"]) if isinstance(row["actor_roles"], str) else (row["actor_roles"] or []),
        )
        resource = None
        if row["resource_type"] and row["resource_id"]:
            resource = AuditResource(
                resource_type=row["resource_type"],
                resource_id=row["resource_id"],
                resource_name=row["resource_name"],
                owner_id=row["resource_owner_id"],
                contains_phi=row["contains_phi"],
            )
        return AuditEvent(
            event_id=row["event_id"],
            timestamp=row["timestamp"],
            event_type=AuditEventType(row["event_type"]),
            action=row["action"],
            outcome=AuditOutcome(row["outcome"]),
            severity=AuditSeverity(row["severity"]),
            actor=actor,
            resource=resource,
            details=json.loads(row["details"]) if isinstance(row["details"], str) else (row["details"] or {}),
            request_id=row["request_id"],
            correlation_id=row["correlation_id"],
            duration_ms=row["duration_ms"],
            error_message=row["error_message"],
            previous_hash=row["previous_hash"],
            event_hash=row["event_hash"],
        )


class AuditLogger:
    """High-level audit logging interface."""

    def __init__(self, store: AuditStore,
                 settings: AuditSettings | None = None) -> None:
        self._store = store
        self._settings = settings or AuditSettings()
        self._settings.validate_hmac_key_for_environment()
        # REV-14: rehydrate the chain tip so a restart continues the tamper-evident
        # chain instead of forking it with previous_hash=None.
        self._last_hash: str | None = None
        self._last_hash = self._read_tip(reason="rehydrate_failed")
        # Loggers that share a store must share its lock, or two of them can read
        # the same tip and fork the chain.
        shared_lock = getattr(store, "chain_lock", None)
        self._lock = shared_lock if shared_lock is not None else threading.Lock()

    def _read_tip(self, reason: str) -> str | None:
        """Return the store's chain tip, or the last known hash when it has none to give."""
        try:
            tip = self._store.get_latest_hash()
        except Exception as exc:  # durable store unreachable — don't crash startup or lose the event
            # Elevated: the chain continues from the last known hash (None at startup), a
            # possible continuity gap a later verify_integrity will flag. Alert on it.
            logger.error("audit_chain_continuity_at_risk", reason=reason, error_type=type(exc).__name__)
            return self._last_hash
        return tip if tip is not None else self._last_hash

    def log(self, event_type: AuditEventType, action: str, outcome: AuditOutcome,
            actor: AuditActor, resource: AuditResource | None = None,
            severity: AuditSeverity = AuditSeverity.INFO, **kwargs: Any) -> AuditEvent:
        """Log an audit event."""
        if not self._settings.enabled:
            return self._create_event(event_type, action, outcome, actor, resource, severity, **kwargs)
        with self._lock:
            self._last_hash = self._read_tip(reason="tip_read_failed")
            event = self._create_event(event_type, action, outcome, actor, resource, severity,
                                       previous_hash=self._last_hash, **kwargs)
            # Raises before the store is touched when the event cannot be hashed.
            event = event.sealed(self._settings.hash_algorithm, self._settings.hmac_key)
            self._store.store(event.model_copy(deep=True))
            self._last_hash = event.event_hash
            logger.info("audit_event", **event.to_log_dict())
            return event

    def _create_event(self, event_type: AuditEventType, action: str, outcome: AuditOutcome,
                      actor: AuditActor, resource: AuditResource | None,
                      severity: AuditSeverity, **kwargs: Any) -> AuditEvent:
        return AuditEvent(
            event_type=event_type, action=action, outcome=outcome,
            severity=severity, actor=actor, resource=resource,
            details=kwargs.get("details", {}), request_id=kwargs.get("request_id"),
            correlation_id=kwargs.get("correlation_id"),
            duration_ms=kwargs.get("duration_ms"), error_message=kwargs.get("error_message"),
            previous_hash=kwargs.get("previous_hash"),
        )

    def log_authentication(self, actor: AuditActor, success: bool,
                           method: str = "password", **kwargs: Any) -> AuditEvent:
        return self.log(
            AuditEventType.AUTHENTICATION, f"login:{method}",
            AuditOutcome.SUCCESS if success else AuditOutcome.FAILURE,
            actor, severity=AuditSeverity.INFO if success else AuditSeverity.WARNING, **kwargs,
        )

    def log_authorization(self, actor: AuditActor, resource: AuditResource,
                          action: str, allowed: bool, **kwargs: Any) -> AuditEvent:
        return self.log(
            AuditEventType.AUTHORIZATION, f"authorize:{action}",
            AuditOutcome.SUCCESS if allowed else AuditOutcome.DENIED,
            actor, resource, severity=AuditSeverity.WARNING if not allowed else AuditSeverity.INFO, **kwargs,
        )

    def log_data_access(self, actor: AuditActor, resource: AuditResource, **kwargs: Any) -> AuditEvent:
        event_type = AuditEventType.PHI_ACCESS if resource.contains_phi else AuditEventType.DATA_ACCESS
        return self.log(event_type, "read", AuditOutcome.SUCCESS, actor, resource, **kwargs)

    def log_data_modification(self, actor: AuditActor, resource: AuditResource,
                              operation: str = "update", **kwargs: Any) -> AuditEvent:
        return self.log(AuditEventType.DATA_MODIFICATION, operation, AuditOutcome.SUCCESS, actor, resource, **kwargs)

    def log_data_deletion(self, actor: AuditActor, resource: AuditResource, **kwargs: Any) -> AuditEvent:
        return self.log(AuditEventType.DATA_DELETION, "delete", AuditOutcome.SUCCESS, actor, resource,
                        severity=AuditSeverity.WARNING, **kwargs)

    def log_phi_export(self, actor: AuditActor, resource: AuditResource,
                       format: str = "json", **kwargs: Any) -> AuditEvent:
        return self.log(AuditEventType.PHI_EXPORT, f"export:{format}", AuditOutcome.SUCCESS, actor, resource,
                        severity=AuditSeverity.WARNING, **kwargs)

    def log_security_event(self, actor: AuditActor, event_name: str, severity: AuditSeverity,
                           resource: AuditResource | None = None, **kwargs: Any) -> AuditEvent:
        return self.log(AuditEventType.SECURITY_EVENT, event_name, AuditOutcome.SUCCESS,
                        actor, resource, severity, **kwargs)

    def query(self, filters: dict[str, Any], limit: int = 100, offset: int = 0) -> list[AuditEvent]:
        return self._store.query(filters, limit, offset)

    def get_by_id(self, event_id: str) -> AuditEvent | None:
        return self._store.get_by_id(event_id)

    def verify_integrity(self, start_id: str, end_id: str) -> bool:
        """Recompute every hash from start to end and check the links.

        False when an event was changed or removed, when an id is unknown, when the
        range is reversed and when the store cannot return the events.
        """
        try:
            events = self._store.iter_range(start_id, end_id)
        except NotImplementedError:
            logger.error("audit_chain_not_verifiable", store=type(self._store).__name__)
            return False
        return _is_intact(events, start_id, end_id, self._settings)


class AsyncAuditLogger:
    """Async counterpart of AuditLogger. Production writes go through solace_security.audit_runtime."""

    def __init__(self, store: AsyncAuditStore,
                 settings: AuditSettings | None = None) -> None:
        self._store = store
        self._settings = settings or AuditSettings()
        self._settings.validate_hmac_key_for_environment()
        self._last_hash: str | None = None
        import asyncio
        self._lock = asyncio.Lock()

    async def initialize(self) -> None:
        """Initialize the underlying store and rehydrate the chain tip (REV-14)."""
        await self._store.initialize()
        try:
            self._last_hash = await self._store.get_latest_hash()
        except Exception as exc:  # durable store unreachable — start fresh, don't crash startup
            # Elevated: begins a NEW chain segment (previous_hash=None) — alert on it.
            logger.error("audit_chain_continuity_at_risk", reason="rehydrate_failed", error_type=type(exc).__name__)

    async def close(self) -> None:
        """Close the underlying store."""
        await self._store.close()

    async def log(self, event_type: AuditEventType, action: str, outcome: AuditOutcome,
                  actor: AuditActor, resource: AuditResource | None = None,
                  severity: AuditSeverity = AuditSeverity.INFO, **kwargs: Any) -> AuditEvent:
        """Log an audit event asynchronously."""
        if not self._settings.enabled:
            return self._create_event(event_type, action, outcome, actor, resource, severity, **kwargs)
        async with self._lock:
            event = self._create_event(event_type, action, outcome, actor, resource, severity,
                                       previous_hash=self._last_hash, **kwargs)
            # Raises before the store is touched when the event cannot be hashed.
            event = event.sealed(self._settings.hash_algorithm, self._settings.hmac_key)
            await self._store.store(event.model_copy(deep=True))
            self._last_hash = event.event_hash
            logger.info("audit_event", **event.to_log_dict())
            return event

    def _create_event(self, event_type: AuditEventType, action: str, outcome: AuditOutcome,
                      actor: AuditActor, resource: AuditResource | None,
                      severity: AuditSeverity, **kwargs: Any) -> AuditEvent:
        return AuditEvent(
            event_type=event_type, action=action, outcome=outcome,
            severity=severity, actor=actor, resource=resource,
            details=kwargs.get("details", {}), request_id=kwargs.get("request_id"),
            correlation_id=kwargs.get("correlation_id"),
            duration_ms=kwargs.get("duration_ms"), error_message=kwargs.get("error_message"),
            previous_hash=kwargs.get("previous_hash"),
        )

    async def log_authentication(self, actor: AuditActor, success: bool,
                                  method: str = "password", **kwargs: Any) -> AuditEvent:
        return await self.log(
            AuditEventType.AUTHENTICATION, f"login:{method}",
            AuditOutcome.SUCCESS if success else AuditOutcome.FAILURE,
            actor, severity=AuditSeverity.INFO if success else AuditSeverity.WARNING, **kwargs,
        )

    async def log_data_access(self, actor: AuditActor, resource: AuditResource, **kwargs: Any) -> AuditEvent:
        event_type = AuditEventType.PHI_ACCESS if resource.contains_phi else AuditEventType.DATA_ACCESS
        return await self.log(event_type, "read", AuditOutcome.SUCCESS, actor, resource, **kwargs)

    async def log_data_modification(self, actor: AuditActor, resource: AuditResource,
                                     operation: str = "update", **kwargs: Any) -> AuditEvent:
        return await self.log(AuditEventType.DATA_MODIFICATION, operation, AuditOutcome.SUCCESS, actor, resource, **kwargs)

    async def query(self, filters: dict[str, Any], limit: int = 100, offset: int = 0) -> list[AuditEvent]:
        return await self._store.query(filters, limit, offset)

    async def get_by_id(self, event_id: str) -> AuditEvent | None:
        return await self._store.get_by_id(event_id)

    async def verify_integrity(self, start_id: str, end_id: str) -> bool:
        """Recompute every hash from start to end and check the links.

        False when an event was changed or removed, when an id is unknown, when the
        range is reversed and when the store cannot return the events.
        """
        try:
            events = await self._store.iter_range(start_id, end_id)
        except NotImplementedError:
            logger.error("audit_chain_not_verifiable", store=type(self._store).__name__)
            return False
        return _is_intact(events, start_id, end_id, self._settings)


_audit_logger: AuditLogger | None = None
_async_audit_logger: AsyncAuditLogger | None = None
_audit_logger_lock = threading.Lock()


def configure_audit_logger(store: AuditStore,
                           settings: AuditSettings | None = None) -> AuditLogger:
    """Configure and set the global sync audit logger."""
    global _audit_logger
    with _audit_logger_lock:
        _audit_logger = AuditLogger(store, settings)
    return _audit_logger


def configure_async_audit_logger(store: AsyncAuditStore,
                                  settings: AuditSettings | None = None) -> AsyncAuditLogger:
    """Configure and set the global async audit logger."""
    global _async_audit_logger
    _async_audit_logger = AsyncAuditLogger(store, settings)
    return _async_audit_logger


def get_audit_logger() -> AuditLogger:
    """Get global audit logger singleton (thread-safe).

    Raises RuntimeError if not configured. Use configure_audit_logger() first.
    In test environments, use InMemoryAuditStore.
    """
    if _audit_logger is None:
        raise RuntimeError(
            "Audit logger not configured. Call configure_audit_logger() during startup. "
            "For tests, use: configure_audit_logger(InMemoryAuditStore())"
        )
    return _audit_logger


def get_async_audit_logger() -> AsyncAuditLogger:
    """Get global async audit logger singleton.

    Raises RuntimeError if not configured. Use configure_async_audit_logger() first.
    """
    if _async_audit_logger is None:
        raise RuntimeError(
            "Async audit logger not configured. Call configure_async_audit_logger() during startup."
        )
    return _async_audit_logger


def create_audit_logger(store: AuditStore,
                        settings: AuditSettings | None = None) -> AuditLogger:
    """Factory function to create audit logger."""
    return AuditLogger(store, settings)
