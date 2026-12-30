"""
Solace-AI User Service - Authentication and Session Management.

Handles user authentication workflows, session lifecycle, and token management.
Integrates with JWT service for token operations.

``AuthenticationService`` is no part of that: it is unused and waits for WS-12.13. A session begins in :func:`open_session`.

Architecture Layer: Application
Principles: Single Responsibility, Separation of Concerns
"""
from __future__ import annotations

import asyncio
import math
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from typing import Any, Literal, Protocol
from uuid import UUID, uuid4

import os

from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
import structlog

from solace_security import audit_runtime
from solace_security.audit import AuditEventType, AuditOutcome
from solace_security.phi_codec import get_phi_codec
from solace_security.production_guards import is_strict_environment

from .domain.entities import User, normalize_locale
from .domain.service import UserService
from .domain.value_objects import UserRole
from .infrastructure.jwt_service import JWTService, TokenBlacklist, TokenExpiredError, TokenPair, identity_backend
from .infrastructure.repository import UserRepository

logger = structlog.get_logger(__name__)


# --- Configuration ---


class SessionConfig(BaseSettings):
    """Session management configuration."""

    secret_key: str = Field(
        default="your-secret-key-change-in-production-32-chars",
        min_length=32,
        description="Secret key for session signing",
    )
    access_token_expire_minutes: int = Field(
        default=30,
        ge=1,
        le=1440,
        description="Access token expiry in minutes",
    )
    refresh_token_expire_days: int = Field(
        default=7,
        ge=1,
        le=365,
        description="Refresh token expiry in days",
    )
    session_timeout_minutes: int = Field(
        default=60,
        ge=1,
        le=1440,
        description="Session inactivity timeout in minutes",
    )
    session_max_age_days: int = Field(
        default=30,
        ge=1,
        le=365,
        description="Days after sign-in when a session ends, however active it is",
    )
    max_sessions_per_user: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum concurrent sessions per user",
    )
    enable_session_tracking: bool = Field(
        default=True,
        description="Enable session tracking",
    )

    model_config = SettingsConfigDict(
        env_prefix="SESSION_",
        env_file=".env",
        extra="ignore",
    )

    @model_validator(mode="after")
    def _reject_insecure_defaults_in_strict(self) -> SessionConfig:
        """Reject the insecure default secret key in staging and production (D-14).

        Strict when the service's own ``USER_SERVICE_ENV`` OR the bare ``ENVIRONMENT`` is
        staging or production (WS-04.F2, SEC-4).
        """
        _INSECURE_DEFAULTS = {"your-secret-key-change-in-production-32-chars"}
        strict = is_strict_environment(os.environ.get("USER_SERVICE_ENV") or "") or is_strict_environment()
        if strict and self.secret_key in _INSECURE_DEFAULTS:
            raise ValueError(
                "SESSION_SECRET_KEY must be set to a unique, cryptographically "
                "secure value in staging and production. The default key is not allowed."
            )
        return self


# --- Audit Trail ---


async def audit_auth_event(
    event_type: AuditEventType,
    *,
    outcome: AuditOutcome,
    action: str,
    user_id: UUID | None,
    reason_code: str | None = None,
    session_id: UUID | None = None,
    amr: Sequence[str] | None = None,
    mfa: bool | None = None,
    email_for_hash: str | None = None,
    extra: Mapping[str, str | int | bool] | None = None,
) -> None:
    """Write one authentication event to the audit trail (MVP-347). Never raises.

    Call it once the answer is decided and what the row says is done, and before the answer goes out.

    Args:
        event_type: What happened
        outcome: ``FAILURE`` for a wrong credential, ``DENIED`` for a refusal that has another reason, ``ERROR`` when a
            store failed and the thing may have happened half way
        action: Method and route template, such as ``POST /api/v1/auth/login``
        user_id: The account, or None when it is not known
        reason_code: Why, as a code
        session_id: The session, when there is one
        amr: The sign-in methods of the session
        mfa: Whether a second factor was used
        email_for_hash: The address typed for an account that does not exist. Only its keyed hash is stored.
        extra: More details; the audit trail keeps only its own allowed keys
    """
    resource_id = None if session_id is None else str(session_id)
    if resource_id is None and email_for_hash is not None:
        resource_id = _hashed_address(email_for_hash)
    details: dict[str, str | int | bool] = dict(extra or {})
    if reason_code is not None:
        details["reason_code"] = reason_code
    if session_id is not None:
        details["sid"] = str(session_id)
    if amr is not None:
        details["amr"] = ",".join(amr)
    if mfa is not None:
        details["mfa"] = mfa
    try:
        await audit_runtime.audit(
            event_type,
            actor_id="anonymous" if user_id is None else str(user_id),
            actor_type="user",
            action=action,
            outcome=outcome,
            resource_type="account" if session_id is None else "session",
            resource_id=resource_id,
            subject_user_id=None if user_id is None else str(user_id),
            details=details,
        )
    except Exception as e:
        logger.error("auth_audit_failed", event_type=event_type.value, error_type=type(e).__name__)


def _hashed_address(email: str) -> str | None:
    """The address as a keyed hash that links the attempts on it, or None if the codec fails.

    The purpose is its own, so that the hash does not match ``users.email_hash``.
    """
    try:
        return "emailhash:" + get_phi_codec().search_hash(email.strip().lower(), purpose="auth_login_email")
    except Exception as e:
        logger.error("audit_email_hash_failed", error_type=type(e).__name__)
        return None


# The reasons of a refused login that mean a wrong credential. Every other one is a refusal.
_WRONG_CREDENTIAL = frozenset({"bad_password", "unknown_account", "reauth_failed"})
# The credential was right, and a store failed before the user had a session.
_SESSION_UNAVAILABLE = "session_unavailable"


async def audit_login_refused(
    reason_code: str,
    *,
    action: str,
    user_id: UUID | None,
    session_id: UUID | None = None,
    email_for_hash: str | None = None,
) -> None:
    """Write the one row of a login, or of another proof of who is asking, that was refused. Never raises."""
    outcome = AuditOutcome.FAILURE if reason_code in _WRONG_CREDENTIAL else AuditOutcome.DENIED
    if reason_code == _SESSION_UNAVAILABLE:
        outcome = AuditOutcome.ERROR
    await audit_auth_event(
        AuditEventType.AUTH_LOGIN_FAILED, outcome=outcome, action=action, user_id=user_id, reason_code=reason_code,
        session_id=session_id, email_for_hash=email_for_hash,
    )


# Only the wrong password that locks an account asks the counter, so its answer must not wait for one that hangs.
LOCKOUT_CLAIM_TIMEOUT_SECONDS = 0.1


async def audit_wrong_password(
    user_repository: UserRepository, guard: StepUpGuard | None, user_id: UUID, *, action: str,
) -> None:
    """Write the one row of a wrong password that was counted: ``AUTH_LOCKOUT`` if it locked the account. Never raises.

    The caller has seen the account unlocked before it checked the password. ``guard`` picks one of the parallel wrong
    passwords that all see the same lock; without its answer each is recorded as the lockout, because one too many is
    better than none.

    A lockout has no row besides that of its wrong password. All rows wait for each other, so a second one would slow
    this answer or the next, and an unknown address has none: a slow answer would tell that the account exists.
    """
    if await _is_new_lock(user_repository, guard, user_id):
        await audit_auth_event(
            AuditEventType.AUTH_LOCKOUT, outcome=AuditOutcome.FAILURE, action=action, user_id=user_id,
            reason_code="bad_password")
    else:
        await audit_login_refused("bad_password", action=action, user_id=user_id)


async def _is_new_lock(user_repository: UserRepository, guard: StepUpGuard | None, user_id: UUID) -> bool:
    """Whether the account is locked and no other wrong password has recorded this lock."""
    try:
        user = await user_repository.get_by_id(user_id)
    except Exception as e:
        logger.error("lockout_recheck_failed", user_id=str(user_id), error_type=type(e).__name__)
        return False
    if user is None or user.locked_until is None or not user.is_locked():
        return False
    if guard is None:
        return True
    try:
        async with asyncio.timeout(LOCKOUT_CLAIM_TIMEOUT_SECONDS):
            return await guard.is_first_report(user_id, user.locked_until)
    except Exception as e:
        logger.warning("lockout_claim_failed", user_id=str(user_id), error_type=type(e).__name__)
        return True


async def audit_together(*rows: Awaitable[None]) -> None:
    """Begin every row at once and wait for all of them a second at most (WS-14.F6).

    For the rows in a ``finally``, which a cancelled request passes too: a stop that cancelled it closes the store next.
    """
    await audit_runtime.bounded(asyncio.gather(*rows))


# A request that was cancelled once it had done something (WS-14.F6).
CANCELLED = "cancelled"


async def audit_unanswered(event_type: AuditEventType, *, action: str, user_id: UUID | None, reason_code: str) -> None:
    """The ERROR row of an act that may be done and has no answer (WS-14.F6). Never raises for the trail.

    It names the account and no session or token. Waits for the row a second at most: a stop may be what cancelled.
    """
    await audit_runtime.bounded(audit_auth_event(
        event_type, outcome=AuditOutcome.ERROR, action=action, user_id=user_id, reason_code=reason_code))


@dataclass
class SignInProgress:
    """How far a sign-in came: the session, once there is one."""

    session_id: UUID | None = None
    session_begun: bool = False  # the session store was asked for a session, so there may be one
    row_begun: bool = False  # the request has its row; its write goes on when the request is cancelled


@asynccontextmanager
async def audited_sign_in(user_id: UUID, *, action: str) -> AsyncIterator[SignInProgress]:
    """Around everything between the right credential and the tokens: an outage in there leaves a row (MVP-347).

    Its answer differs from that of a wrong password, so whoever guesses learns that this one was right. A refusal (an
    error with a status below 500) writes its own row, with its own reason.

    A request that is cancelled once a session was asked for gets one row too, unless it has one (WS-14.F6).
    """
    progress = SignInProgress()
    try:
        yield progress
    except asyncio.CancelledError:
        if progress.session_begun and not progress.row_begun:
            await audit_unanswered(
                AuditEventType.AUTH_LOGIN_FAILED, action=action, user_id=user_id, reason_code=CANCELLED)
        raise
    except Exception as e:
        if getattr(e, "status_code", 500) >= 500:
            await audit_login_refused(
                _SESSION_UNAVAILABLE, action=action, user_id=user_id, session_id=progress.session_id)
        raise


@dataclass
class RefreshProgress:
    """What a refresh has done so far. A store that was asked and did not answer may have done it all the same."""

    extended: bool = False  # the session got, or may have got, its full time again
    token_used: bool = False  # the refresh token is, or may be, used up


@asynccontextmanager
async def audited_refresh(user_id: UUID, *, action: str) -> AsyncIterator[RefreshProgress]:
    """Around a refresh: one row when it ends half way (WS-14.F6).

    Cancelled once it did something, or failed once its token may be used up. A store that fails before that leaves the
    token as it was, for the client to send again.
    """
    progress = RefreshProgress()
    try:
        yield progress
    except asyncio.CancelledError:
        if progress.extended or progress.token_used:
            await audit_unanswered(
                AuditEventType.AUTH_TOKEN_REFRESHED, action=action, user_id=user_id, reason_code=CANCELLED)
        raise
    except Exception as e:
        if progress.token_used and getattr(e, "status_code", 500) >= 500:
            await audit_unanswered(
                AuditEventType.AUTH_TOKEN_REFRESHED, action=action, user_id=user_id, reason_code="refresh_unavailable")
        raise


async def open_session(
    session_manager: SessionManager | RedisSessionManager, user: User, *, action: str, ip_address: str | None,
    user_agent: str | None,
) -> UserSession:
    """Start the session of a sign-in, and write a row for each older one that the session limit ended for it.

    Raises:
        IdentityBackendUnavailable: If the session store fails; older sessions may have ended all the same
    """
    displaced: list[UUID] = []
    outcome = AuditOutcome.ERROR
    try:
        with identity_backend("session_create"):
            session = await session_manager.create_session(
                user=user, ip_address=ip_address, user_agent=user_agent, displaced=displaced)
        outcome = AuditOutcome.SUCCESS
        return session
    finally:
        if displaced:
            await audit_together(*(
                audit_auth_event(AuditEventType.AUTH_TOKEN_REVOKED, outcome=outcome, action=action,
                                 user_id=user.user_id, reason_code="session_limit", session_id=session_id)
                for session_id in displaced))


# --- Session Models ---


class UserSession(BaseModel):
    """
    User session representation.

    Tracks active user sessions with metadata for audit and security.
    """

    session_id: UUID = Field(default_factory=uuid4, description="Unique session ID")
    user_id: UUID = Field(..., description="User identifier")
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Session creation time",
    )
    last_activity: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Last activity time",
    )
    ip_address: str | None = Field(default=None, description="Client IP address")
    user_agent: str | None = Field(default=None, description="Client user agent")
    device_info: dict[str, str] = Field(
        default_factory=dict,
        description="Device information",
    )
    is_active: bool = Field(default=True, description="Session active status")

    def ends_at(self, max_age_days: int) -> datetime:
        """The absolute limit, counted from the sign-in. No activity moves it."""
        return self.created_at + timedelta(days=max_age_days)

    def update_activity(self) -> None:
        """Update last activity timestamp."""
        self.last_activity = datetime.now(timezone.utc)

    def is_expired(self, timeout_minutes: int) -> bool:
        """Check if session has expired due to inactivity."""
        if not self.is_active:
            return True
        expiry_time = self.last_activity + timedelta(minutes=timeout_minutes)
        return datetime.now(timezone.utc) > expiry_time

    def deactivate(self) -> None:
        """Deactivate the session."""
        self.is_active = False


# --- Result Types ---


@dataclass
class AuthenticationResult:
    """Result of authentication operation."""

    success: bool = False
    user: User | None = None
    session: UserSession | None = None
    access_token: str | None = None
    refresh_token: str | None = None
    error: str | None = None
    error_code: str | None = None


@dataclass
class TokenRefreshResult:
    """Result of token refresh operation."""

    success: bool = False
    access_token: str | None = None
    refresh_token: str | None = None
    error: str | None = None
    error_code: str | None = None


@dataclass
class SessionValidationResult:
    """Result of session validation."""

    valid: bool = False
    user_id: UUID | None = None
    session_id: UUID | None = None
    email: str | None = None
    role: str | None = None
    error: str | None = None
    error_code: str | None = None


# --- Session Manager ---


class _AccessTokenRevocation:
    """What both session managers do for the access tokens of a session that they end (R-14-9).

    With a revocation store attached, ending a session also writes its ``sid`` key there, and every service refuses its
    access tokens. The record goes first: the key is short-lived, so a key without the deletion would only suspend the
    refresh token. A key that cannot be written raises ``IdentityBackendUnavailable``; the same call, repeated, writes it.
    """

    _blacklist: TokenBlacklist | None = None
    _revoked_for = timedelta()

    def attach_revocation_blacklist(self, blacklist: TokenBlacklist, *, access_token_ttl: timedelta) -> None:
        """Write the end of every session to ``blacklist`` from now on; ``access_token_ttl`` is the configured lifetime."""
        self._blacklist = blacklist
        # The extra minute covers an access token that a refresh under way mints just after the revocation.
        self._revoked_for = access_token_ttl + timedelta(seconds=60)

    async def _stop_access_tokens(self, session_ids: Iterable[UUID]) -> None:
        if self._blacklist is None:
            return
        until = datetime.now(timezone.utc) + self._revoked_for
        with identity_backend("session_revocation"):
            for session_id in session_ids:
                await self._blacklist.revoke_session(str(session_id), until)


def _caller_last(sessions: list[UserSession], caller: UUID | None) -> list[UUID]:
    return sorted((session.session_id for session in sessions), key=lambda session_id: session_id == caller)


class SessionManager(_AccessTokenRevocation):
    """
    Manages user sessions with support for multiple concurrent sessions.

    Responsibilities:
    - Session creation and tracking
    - Session validation and refresh
    - Session revocation
    - Concurrent session limiting

    Thread-safe using asyncio locks.
    """

    def __init__(self, config: SessionConfig | None = None) -> None:
        """
        Initialize session manager.

        Args:
            config: Session configuration
        """
        self._config = config or SessionConfig()
        self._sessions: dict[UUID, UserSession] = {}
        self._user_sessions: dict[UUID, list[UUID]] = {}
        self._lock = asyncio.Lock()
        self._stats = {
            "sessions_created": 0,
            "sessions_revoked": 0,
            "sessions_expired": 0,
        }

    def ends_at(self, session: UserSession) -> datetime:
        """When the session ends at the latest; nothing that keeps it usable may live longer."""
        return session.ends_at(self._config.session_max_age_days)

    def _is_expired(self, session: UserSession) -> bool:
        """Whether the session ended, was inactive for too long or reached its absolute limit."""
        return (
            session.is_expired(self._config.session_timeout_minutes)
            or datetime.now(timezone.utc) >= self.ends_at(session)
        )

    async def create_session(
        self,
        user: User,
        ip_address: str | None = None,
        user_agent: str | None = None,
        device_info: dict[str, str] | None = None,
        displaced: list[UUID] | None = None,
    ) -> UserSession:
        """
        Create a new session for user.

        Enforces maximum concurrent sessions by removing oldest
        session if limit is reached.

        Args:
            user: User entity
            ip_address: Client IP address
            user_agent: Client user agent
            device_info: Additional device information
            displaced: Receives the ids of the live sessions that were removed for the limit

        Returns:
            Created session
        """
        async with self._lock:
            # Check and enforce session limit. Only live sessions count: one that timed out must not push out one
            # that is older but still in use.
            user_session_ids = [
                sid for sid in self._user_sessions.get(user.user_id, [])
                if not self._is_expired(self._sessions[sid])
            ]
            self._user_sessions[user.user_id] = user_session_ids
            while len(user_session_ids) >= self._config.max_sessions_per_user:
                # Revoke oldest session
                oldest_session_id = user_session_ids[0]
                await self._revoke_session_internal(oldest_session_id)
                if displaced is not None:
                    displaced.append(oldest_session_id)
                user_session_ids = self._user_sessions.get(user.user_id, [])

            # Create new session
            session = UserSession(
                user_id=user.user_id,
                ip_address=ip_address,
                user_agent=user_agent,
                device_info=device_info or {},
            )

            # Store session
            self._sessions[session.session_id] = session
            self._user_sessions[user.user_id].append(session.session_id)

            self._stats["sessions_created"] += 1

            logger.info(
                "session_created",
                user_id=str(user.user_id),
                session_id=str(session.session_id),
                ip_address=ip_address,
            )

            return session

    async def get_session(self, session_id: UUID) -> UserSession | None:
        """
        Get session by ID.

        Args:
            session_id: Session identifier

        Returns:
            Session or None if not found/expired
        """
        session = self._sessions.get(session_id)
        if session and session.is_active:
            if self._is_expired(session):
                await self.revoke_session(session_id)
                return None
            return session
        return None

    async def validate_session(self, session_id: UUID) -> bool:
        """
        Validate session is active.

        Args:
            session_id: Session identifier

        Returns:
            True if session is valid and active
        """
        session = await self.get_session(session_id)
        return session is not None

    async def update_activity(self, session_id: UUID) -> bool:
        """
        Update session last activity timestamp.

        Args:
            session_id: Session identifier

        Returns:
            False if the session is not live (any more); it is then left as it is
        """
        session = await self.get_session(session_id)
        if session is None:
            return False
        session.update_activity()
        return True

    async def get_user_sessions(
        self,
        user_id: UUID,
        active_only: bool = True,
    ) -> list[UserSession]:
        """
        Get all sessions for a user.

        Args:
            user_id: User identifier
            active_only: Only return active sessions. Otherwise also those that ended: their last access
                token may still be alive.

        Returns:
            List of user sessions
        """
        if not active_only:
            return [session for session in self._sessions.values() if session.user_id == user_id]
        session_ids = self._user_sessions.get(user_id, [])
        sessions = []
        for sid in session_ids:
            session = self._sessions.get(sid)
            if session:
                if not session.is_active:
                    continue
                if self._is_expired(session):
                    continue
                sessions.append(session)
        return sessions

    async def revoke_session(self, session_id: UUID) -> bool:
        """
        Revoke a specific session.

        Its access tokens are stopped too, also when an earlier call has ended the session and then failed.

        Args:
            session_id: Session identifier

        Returns:
            True if session was revoked
        """
        async with self._lock:
            revoked = await self._revoke_session_internal(session_id)
        await self._stop_access_tokens([session_id])
        return revoked

    async def _revoke_session_internal(self, session_id: UUID) -> bool:
        """
        Internal session revocation (must be called with lock held).

        Args:
            session_id: Session identifier

        Returns:
            True if session was revoked
        """
        session = self._sessions.get(session_id)
        if not session:
            return False

        session.deactivate()

        # Remove from user sessions list
        user_sessions = self._user_sessions.get(session.user_id, [])
        if session_id in user_sessions:
            user_sessions.remove(session_id)

        self._stats["sessions_revoked"] += 1

        logger.info(
            "session_revoked",
            session_id=str(session_id),
            user_id=str(session.user_id),
        )

        return True

    async def revoke_all_user_sessions(self, user_id: UUID, *, caller: UUID | None = None) -> int:
        """
        Revoke all sessions for a user.

        The access tokens of sessions that ended before are stopped too: the last of them may still be alive.

        Args:
            user_id: User identifier
            caller: The session whose access tokens are stopped last

        Returns:
            Number of sessions revoked
        """
        async with self._lock:
            sessions = await self.get_user_sessions(user_id, active_only=False)
            session_ids = self._user_sessions.get(user_id, [])[:]
            revoked = 0
            for sid in session_ids:
                if await self._revoke_session_internal(sid):
                    revoked += 1

            logger.info(
                "all_user_sessions_revoked",
                user_id=str(user_id),
                count=revoked,
            )

        await self._stop_access_tokens(_caller_last(sessions, caller))
        return revoked

    async def cleanup_expired_sessions(self) -> int:
        """
        Remove expired sessions.

        Returns:
            Number of sessions cleaned up
        """
        async with self._lock:
            expired = []
            for session_id, session in self._sessions.items():
                if session.is_active and self._is_expired(session):
                    session.deactivate()
                    expired.append(session_id)

            self._stats["sessions_expired"] += len(expired)

            if expired:
                logger.info("expired_sessions_cleaned", count=len(expired))

            return len(expired)

    def get_statistics(self) -> dict[str, Any]:
        """Get session manager statistics."""
        active_count = sum(
            1 for s in self._sessions.values()
            if s.is_active and not self._is_expired(s)
        )
        return {
            "active_sessions": active_count,
            "total_sessions": len(self._sessions),
            **self._stats,
        }


class RedisSessionManager(_AccessTokenRevocation):
    """
    Redis-backed session manager for production use.

    Stores sessions in Redis with TTL-based expiration, supporting
    multi-instance deployments where in-memory session state would be lost.

    A session is live while its record ``session:<sid>`` exists. Its id stays listed until its last access token is
    dead, so that ending every session reaches that token too: in the sorted set ``user_sessions:<uid>`` (score:
    creation time), or, once it was revoked on its own, pushed out by the session limit, or found timed out at a later
    login, in ``ended_sessions:<uid>`` (score: that moment). Only live sessions count towards the limit.

    A record never outlives the absolute limit of its session. The two sets may: they belong to the user, not to one
    session, and they only help to end sessions.
    """

    def __init__(self, redis_client: Any, config: SessionConfig | None = None) -> None:
        self._redis = redis_client
        self._config = config or SessionConfig()
        self._prefix = "session:"
        self._user_prefix = "user_sessions:"
        self._ended_prefix = "ended_sessions:"
        self._record_ttl = self._config.session_timeout_minutes * 60
        # How long an access token can outlive its session; the minute covers a refresh that was under way.
        self._token_life = (self._config.access_token_expire_minutes + 1) * 60
        self._index_ttl = self._record_ttl + self._token_life
        self._stats = {
            "sessions_created": 0,
            "sessions_revoked": 0,
            "sessions_expired": 0,
        }

    def _session_key(self, session_id: UUID) -> str:
        return f"{self._prefix}{session_id}"

    def _user_key(self, user_id: UUID) -> str:
        return f"{self._user_prefix}{user_id}"

    def _ended_key(self, user_id: UUID) -> str:
        return f"{self._ended_prefix}{user_id}"

    def ends_at(self, session: UserSession) -> datetime:
        """When the session ends at the latest; nothing that keeps it usable may live longer."""
        return session.ends_at(self._config.session_max_age_days)

    def _seconds_left(self, session: UserSession) -> int:
        """The full life of the session's record from now on, cut at the absolute limit; 0 or less once it is over."""
        left = (self.ends_at(session) - datetime.now(timezone.utc)).total_seconds()
        return min(self._record_ttl, math.floor(left))

    async def create_session(
        self,
        user: Any,
        ip_address: str | None = None,
        user_agent: str | None = None,
        device_info: dict[str, str] | None = None,
        displaced: list[UUID] | None = None,
    ) -> UserSession:
        """See ``SessionManager``. If this fails, ``displaced`` holds the sessions that may have ended."""
        session = UserSession(
            user_id=user.user_id,
            ip_address=ip_address,
            user_agent=user_agent,
            device_info=device_info or {},
        )
        user_key = self._user_key(user.user_id)
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.set(self._session_key(session.session_id), session.model_dump_json(), ex=self._seconds_left(session))
            pipe.zadd(user_key, {str(session.session_id): session.created_at.timestamp()})
            pipe.expire(user_key, self._index_ttl)
            await pipe.execute()
        await self._enforce_session_limit(
            user.user_id, now=session.created_at.timestamp(), displaced=[] if displaced is None else displaced)
        self._stats["sessions_created"] += 1
        logger.info("session_created", session_id=str(session.session_id), user_id=str(user.user_id))
        return session

    async def _listed_sessions(self, key: str) -> list[tuple[UUID, float]]:
        """The sessions of a sorted set with their times, oldest first."""
        members = await self._redis.zrange(key, 0, -1, withscores=True)
        return [(UUID(sid.decode() if isinstance(sid, bytes) else sid), score) for sid, score in members]

    async def _enforce_session_limit(self, user_id: UUID, *, now: float, displaced: list[UUID]) -> None:
        """End every live session but the newest ``max_sessions_per_user``, and put their ids into ``displaced``."""
        listed = [sid for sid, _ in await self._listed_sessions(self._user_key(user_id))]
        records = await self._redis.mget([self._session_key(sid) for sid in listed])
        live = [sid for sid, record in zip(listed, records, strict=True) if record]
        kept = set(live[-self._config.max_sessions_per_user:])
        over = [sid for sid in listed if sid not in kept]
        if not over:
            return
        displaced += [sid for sid in live if sid not in kept]  # first: a reply that is lost leaves them ended
        async with self._redis.pipeline(transaction=True) as pipe:
            self._queue_end(pipe, user_id, over, now=now)
            results = await pipe.execute()
        # Without those that timed out, or that a parallel login ended.
        displaced[:] = [sid for sid, deleted in zip(over, results[:len(over)], strict=True) if deleted]
        for sid in displaced:
            logger.info("session_revoked", session_id=str(sid), user_id=str(user_id), reason="session_limit")

    def _queue_end(self, pipe: Any, user_id: UUID, session_ids: list[UUID], *, now: float) -> None:
        """Queue the end of sessions; the first results say, for each of them, whether its record was still there.

        The ids are moved, not dropped, so that ending every session still finds them. One that timed out earlier is
        listed from ``now`` too: a little longer than its last access token needs, never shorter.
        """
        ended_key = self._ended_key(user_id)
        for sid in session_ids:
            pipe.delete(self._session_key(sid))
        pipe.zrem(self._user_key(user_id), *(str(sid) for sid in session_ids))
        pipe.zadd(ended_key, {str(sid): now for sid in session_ids})
        pipe.zremrangebyscore(ended_key, "-inf", now - self._token_life)
        pipe.expire(ended_key, self._token_life)

    async def _read_record(self, session_id: UUID) -> UserSession | None:
        data = await self._redis.get(self._session_key(session_id))
        return UserSession.model_validate_json(data) if data else None

    async def get_session(self, session_id: UUID) -> UserSession | None:
        session = await self._read_record(session_id)
        if session is None or not session.is_active or self._seconds_left(session) <= 0:
            return None
        return session

    async def validate_session(self, session_id: UUID) -> bool:
        session = await self.get_session(session_id)
        return session is not None

    async def update_activity(self, session_id: UUID) -> bool:
        """Give a live session its full time again; False if it is not live (any more)."""
        session = await self.get_session(session_id)
        if session is None:
            return False
        session.update_activity()
        seconds_left = self._seconds_left(session)
        if seconds_left <= 0:
            return False
        user_key = self._user_key(session.user_id)
        async with self._redis.pipeline(transaction=True) as pipe:
            # xx: a session that was ended since the read must not come back.
            pipe.set(self._session_key(session_id), session.model_dump_json(), ex=seconds_left, xx=True)
            pipe.expire(user_key, self._index_ttl)
            updated, _ = await pipe.execute()
        return bool(updated)

    async def get_user_sessions(self, user_id: UUID, active_only: bool = True) -> list[UserSession]:
        """The user's live sessions; without ``active_only`` also those that ended while an access token may live."""
        sessions = []
        listed = await self._listed_sessions(self._user_key(user_id))
        if not active_only:
            # Read second: a session that is revoked between the two reads moves into this set.
            listed += await self._listed_sessions(self._ended_key(user_id))
        for session_id, listed_at in listed:
            session = await self.get_session(session_id)
            if session is None and not active_only:
                created_at = datetime.fromtimestamp(listed_at, tz=timezone.utc)
                session = UserSession(session_id=session_id, user_id=user_id, created_at=created_at,
                                      last_activity=created_at, is_active=False)
            if session is not None:
                sessions.append(session)
        return sessions

    async def revoke_session(self, session_id: UUID) -> bool:
        """End one session. Its access tokens are stopped too, also when its record is already gone."""
        session = await self._read_record(session_id)  # also one that is past its limit
        deleted = 0
        if session is not None:
            async with self._redis.pipeline(transaction=True) as pipe:
                self._queue_end(pipe, session.user_id, [session_id], now=datetime.now(timezone.utc).timestamp())
                deleted, *_ = await pipe.execute()
        if deleted:
            self._stats["sessions_revoked"] += 1
        await self._stop_access_tokens([session_id])
        return bool(deleted)

    async def revoke_all_user_sessions(self, user_id: UUID, *, caller: UUID | None = None) -> int:
        """End every session of the user; returns how many were still live. ``caller``: see ``SessionManager``."""
        sessions = await self.get_user_sessions(user_id, active_only=False)
        if not sessions:
            return 0
        # The index stays until it expires: if writing the revocations fails afterwards, a retry finds the ids there.
        revoked = await self._redis.delete(*(self._session_key(session.session_id) for session in sessions))
        self._stats["sessions_revoked"] += revoked
        logger.info("all_user_sessions_revoked", user_id=str(user_id), count=revoked)
        await self._stop_access_tokens(_caller_last(sessions, caller))
        return revoked

    async def cleanup_expired_sessions(self) -> int:
        # Redis TTL handles expiration automatically
        return 0

    def get_statistics(self) -> dict[str, Any]:
        return {**self._stats}


# --- Session Revocation ---


class SessionRevoker:
    """Ends sessions in this service and in every other one (MVP-212).

    Deleting the session record stops every refresh for good. The ``sid`` key in the shared revocation store stops the
    access tokens that are already out, in every service, until the last of them has expired. The session manager does
    both, so that whoever calls it directly ends the access tokens as well (R-14-9).

    Every method raises ``IdentityBackendUnavailable`` when a store fails; calling it again finishes the work.
    """

    def __init__(
        self,
        session_manager: SessionManager | RedisSessionManager,
        blacklist: TokenBlacklist,
        *,
        access_token_ttl: timedelta,
    ) -> None:
        self._session_manager = session_manager
        self._blacklist = blacklist
        session_manager.attach_revocation_blacklist(blacklist, access_token_ttl=access_token_ttl)

    async def revoke_session(self, session_id: UUID, *, reason: str) -> None:
        """End one session."""
        with identity_backend("session_revocation"):
            await self._session_manager.revoke_session(session_id)
        logger.info("session_tokens_revoked", session_id=str(session_id), reason=reason)

    async def revoke_all(self, user_id: UUID, *, reason: str, caller: UUID | None = None) -> int:
        """End every session of the user; returns how many were still live.

        ``caller`` is the session of the request. Its access token is stopped last, so that after a failure the same
        request is still let in and can finish the work.
        """
        with identity_backend("session_revocation"):
            count = await self._session_manager.revoke_all_user_sessions(user_id, caller=caller)
        logger.info("user_session_tokens_revoked", user_id=str(user_id), reason=reason, count=count)
        return count

    async def is_revoked(self, session_id: UUID) -> bool:
        """Whether the session was revoked in the last access-token lifetime."""
        with identity_backend("session_revocation_check"):
            return await self._blacklist.is_session_revoked(str(session_id))


# --- Token Issuance ---


# A login must not wait for the consents. Without an answer in time the token says that there is no consent.
CONSENT_READ_TIMEOUT_SECONDS = 1.0
_abandoned_reads: set[asyncio.Task[Any]] = set()  # the event loop alone would not keep them alive


def _forget_read(read: asyncio.Task[Any]) -> None:
    _abandoned_reads.discard(read)
    if not read.cancelled():
        read.exception()  # nobody else will look at it


async def consent_claim_for(user_service: UserService, user_id: UUID) -> dict[str, Any]:
    """The ``cns`` claim: whether the user gave every consent that chat needs (IF-08, D-23). Never raises.

    Read it once the session exists: a consent that is revoked after the read then ends that session. Without a clear
    answer in time the claim is ``ok: False``, ``version: "unknown"``: the login works, and chat stays closed until a
    refresh reads the consents again.
    """

    async def ask() -> dict[str, Any]:
        return await user_service.get_consent_claim(user_id)

    read = asyncio.create_task(ask())
    try:
        # Not asyncio.timeout: it waits until the cancelled read has ended, and a driver may need long for that.
        await asyncio.wait({read}, timeout=CONSENT_READ_TIMEOUT_SECONDS)
        if not read.done() or read.cancelled():
            raise TimeoutError
        claim = read.result()
        return {"ok": claim["ok"] is True, "version": str(claim["version"])}
    except Exception as e:
        logger.warning("consent_claim_unavailable", user_id=str(user_id), error_type=type(e).__name__)
        return {"ok": False, "version": "unknown"}
    finally:
        if not read.done():
            _abandoned_reads.add(read)
            read.add_done_callback(_forget_read)
            read.cancel()


def locale_claim_for(user: User) -> str:
    """The ``loc`` claim: which crisis resources the user is shown, without a lookup at that moment (D-29). Never raises.

    ``und`` for a stored value that is no locale: the resolver then serves the generic resources and guesses no country.
    """
    try:
        if user.locale is None or not user.locale.strip():
            return "en-US"
        return normalize_locale(user.locale)
    except Exception as e:
        logger.warning("token_locale_claim_invalid", error_type=type(e).__name__)
        return "und"


async def issue_token_pair(
    jwt_service: JWTService,
    user_service: UserService,
    user: User,
    *,
    session_id: UUID,
    not_after: datetime,
    amr: tuple[str, ...],
    mfa: bool = False,
    refresh_jti: str | None = None,
) -> TokenPair:
    """The tokens of a session. Every route that signs a user in or refreshes mints here, so none can forget a claim.

    Call it after the session was created or checked: see :func:`consent_claim_for`.
    """
    return jwt_service.generate_token_pair(
        user_id=user.user_id,
        email=user.email,
        role=user.role.value,
        session_id=session_id,
        amr=amr,
        mfa=mfa,
        refresh_jti=refresh_jti,
        not_after=not_after,
        cns=await consent_claim_for(user_service, user.user_id),
        loc=locale_claim_for(user),
    )


# --- Refresh Rotation ---


# A client that lost the answer to a refresh repeats it. For this long the same token gets the same child again.
REFRESH_GRACE_SECONDS = 30

# KEYS[1]: refresh_rot:<jti>. ARGV: child jti, TTL in seconds, grace in milliseconds. One script, so that of any number
# of parallel calls exactly one rotates; Redis TIME, so that all instances share one clock.
ROTATE_LUA = """
local t = redis.call('TIME')
local now_ms = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
local v = redis.call('GET', KEYS[1])
if not v then
  redis.call('SET', KEYS[1], ARGV[1] .. '|' .. now_ms, 'EX', tonumber(ARGV[2]))
  return {'rotate', ARGV[1]}
end
local sep = string.find(v, '|', 1, true)
local child, first_ms = string.sub(v, 1, sep - 1), tonumber(string.sub(v, sep + 1))
if now_ms - first_ms <= tonumber(ARGV[3]) then return {'grace', child} end
return {'reuse', child}
"""


@dataclass(frozen=True)
class RotationOutcome:
    """What the use of a refresh token is, and the id of the one refresh token that replaces it.

    ``rotate``: its first use. ``grace``: a repeat of that use; the same child is minted again, so the family never
    forks. ``reuse``: a use after the grace, so somebody else may hold the token.
    """

    kind: Literal["rotate", "grace", "reuse"]
    child_jti: str


class RefreshRotationStore(Protocol):
    """Remembers which refresh tokens were used, by token id only (MVP-224)."""

    async def consume(self, jti: str, *, expires_at: datetime, child_jti: str) -> RotationOutcome:
        """Use the token once, atomically. ``child_jti`` becomes its child if this is the first use.

        The use is remembered until ``expires_at``; a time that is past raises ``TokenExpiredError``.
        """
        ...


def _whole_seconds_until(expires_at: datetime) -> int:
    """Rounded up: an entry that ended before its token would let the token be used a second time."""
    seconds = math.ceil((expires_at - datetime.now(timezone.utc)).total_seconds())
    if seconds <= 0:
        raise TokenExpiredError("Token has expired")
    return seconds


class InMemoryRefreshRotationStore:
    """One process only: development and tests."""

    def __init__(self, *, grace_seconds: int = REFRESH_GRACE_SECONDS, clock: Callable[[], float] = time.monotonic) -> None:
        self._grace_seconds = grace_seconds
        self._clock = clock
        self._lock = asyncio.Lock()
        self._entries: dict[str, tuple[str, float, float]] = {}  # jti: child jti, first use, end

    async def consume(self, jti: str, *, expires_at: datetime, child_jti: str) -> RotationOutcome:
        kept_for = _whole_seconds_until(expires_at)
        async with self._lock:
            now = self._clock()
            self._entries = {key: entry for key, entry in self._entries.items() if entry[2] > now}
            if jti not in self._entries:
                self._entries[jti] = (child_jti, now, now + kept_for)
                return RotationOutcome("rotate", child_jti)
            child, first_use, _ = self._entries[jti]
            return RotationOutcome("grace" if now - first_use <= self._grace_seconds else "reuse", child)


class RedisRefreshRotationStore:
    """All instances: ``refresh_rot:<jti>`` holds ``<child jti>|<first use in ms>``.

    There is no fallback without Lua: a read followed by a write would let two parallel refreshes fork the family.
    """

    def __init__(
        self, redis_client: Any, *, grace_seconds: int = REFRESH_GRACE_SECONDS, key_prefix: str = "refresh_rot:",
    ) -> None:
        self._redis = redis_client
        self._grace_seconds = grace_seconds
        self._prefix = key_prefix

    async def consume(self, jti: str, *, expires_at: datetime, child_jti: str) -> RotationOutcome:
        answer = await self._redis.eval(
            ROTATE_LUA, 1, f"{self._prefix}{jti}", child_jti, _whole_seconds_until(expires_at), self._grace_seconds * 1000,
        )
        kind, child = (part.decode() if isinstance(part, bytes) else part for part in answer)
        if kind not in ("rotate", "grace", "reuse"):
            raise ValueError("Unknown answer of the rotation script")
        return RotationOutcome(kind, child)


# --- Step-Up Failures ---


class FailureCounter(Protocol):
    """Counts failures per key within a window that starts with the first one (MVP-229)."""

    async def incr(self, key: str, window_seconds: int) -> int:
        """Count one more, atomically; returns the count of the window."""
        ...

    async def clear(self, key: str) -> None:
        """Forget the key."""
        ...


class InMemoryFailureCounter:
    """One process only: development and tests."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._entries: dict[str, tuple[int, float]] = {}  # key: count, end of its window

    async def incr(self, key: str, window_seconds: int) -> int:
        now = self._clock()
        self._entries = {name: entry for name, entry in self._entries.items() if entry[1] > now}
        count, end = self._entries.get(key, (0, now + window_seconds))
        self._entries[key] = (count + 1, end)
        return count + 1

    async def clear(self, key: str) -> None:
        self._entries.pop(key, None)


class RedisFailureCounter:
    """All instances. The key itself holds the count and ends with its window."""

    def __init__(self, redis_client: Any) -> None:
        self._redis = redis_client

    async def incr(self, key: str, window_seconds: int) -> int:
        # EXPIRE goes with every INCR and acts only on a key without an end, so no count can stay for ever.
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.incr(key)
            pipe.expire(key, window_seconds, nx=True)
            count, _ = await pipe.execute()
        return int(count)

    async def clear(self, key: str) -> None:
        await self._redis.delete(key)


class StepUpGuard:
    """Ends a session in which the user's password was guessed wrong too often (MVP-229).

    It counts per session, not per account: whoever holds a stolen access token loses that session, and cannot lock the
    owner out. Every method raises ``IdentityBackendUnavailable`` when a store fails: with the operation
    ``session_revocation`` if the session may have ended half way.
    """

    def __init__(
        self, counter: FailureCounter, revoker: SessionRevoker, *, max_failures: int = 5, window_seconds: int = 900,
    ) -> None:
        self._counter = counter
        self._revoker = revoker
        self._max_failures = max_failures
        self._window_seconds = window_seconds

    @staticmethod
    def _key(session_id: UUID) -> str:
        return f"stepup_fail:{session_id}"

    async def record_failure(self, session_id: UUID) -> bool:
        """Count one failure. True once the session was revoked for it; if that fails, the next failure tries again."""
        with identity_backend("step_up_counter"):
            count = await self._counter.incr(self._key(session_id), self._window_seconds)
        if count < self._max_failures:
            return False
        await self._revoker.revoke_session(session_id, reason="stepup_failures")
        return True

    async def clear(self, session_id: UUID) -> None:
        """Forget the failures of a session, after the right password."""
        with identity_backend("step_up_counter"):
            await self._counter.clear(self._key(session_id))

    async def is_first_report(self, user_id: UUID, locked_until: datetime) -> bool:
        """True for the first call about this lock of the account, in all instances; for the audit trail."""
        seconds_left = (locked_until - datetime.now(locked_until.tzinfo)).total_seconds()
        with identity_backend("step_up_counter"):
            count = await self._counter.incr(
                f"lockout_seen:{user_id}:{locked_until.timestamp()}", max(1, math.ceil(seconds_left)) + 60)
        return count == 1


# --- Authentication Service ---


class AuthenticationService:
    """
    The sign-in path from before the second factor. Nothing in the service builds or calls it, and nothing may: it makes tokens
    from a password alone, without a second factor, an audit row or the refresh rotation. Its deletion, with that of
    :func:`create_authentication_service` and ``JWTService.refresh_access_token``, waits for the owner's word (WS-12.13).

    Integrates with:
    - JWTService for token operations
    - PasswordService for credential verification
    - SessionManager for session tracking
    - UserService for user operations
    """

    def __init__(
        self,
        session_manager: SessionManager,
        jwt_service: Any | None = None,
        password_service: Any | None = None,
    ) -> None:
        """
        Initialize authentication service.

        Args:
            session_manager: Session manager instance
            jwt_service: JWT service for token operations
            password_service: Password service for credential verification
        """
        self._session_manager = session_manager
        self._jwt_service = jwt_service
        self._password_service = password_service

    async def authenticate(
        self,
        user: User,
        password: str,
        ip_address: str | None = None,
        user_agent: str | None = None,
    ) -> AuthenticationResult:
        """
        Authenticate user with credentials.

        Args:
            user: User entity
            password: Plaintext password
            ip_address: Client IP
            user_agent: Client user agent

        Returns:
            AuthenticationResult with tokens and session
        """
        if not self._password_service:
            return AuthenticationResult(
                error="Password service not configured",
                error_code="SERVICE_UNAVAILABLE",
            )

        # Verify credentials
        verify_result = self._password_service.verify_password(
            password, user.password_hash
        )
        if not verify_result.is_valid:
            return AuthenticationResult(
                error="Invalid credentials",
                error_code="INVALID_CREDENTIALS",
            )

        # Check if user can login
        can_login, error = user.can_login()
        if not can_login:
            return AuthenticationResult(
                error=error or "Login not allowed",
                error_code="LOGIN_BLOCKED",
            )

        # Create session
        session = await self._session_manager.create_session(
            user=user,
            ip_address=ip_address,
            user_agent=user_agent,
        )

        # Generate tokens
        if self._jwt_service:
            token_pair = self._jwt_service.generate_token_pair(
                user_id=user.user_id,
                email=user.email,
                role=user.role.value,
                session_id=session.session_id,
                not_after=self._session_manager.ends_at(session),
            )
            access_token = token_pair.access_token
            refresh_token = token_pair.refresh_token
        else:
            access_token = None
            refresh_token = None

        logger.info(
            "user_authenticated",
            user_id=str(user.user_id),
            session_id=str(session.session_id),
        )

        return AuthenticationResult(
            success=True,
            user=user,
            session=session,
            access_token=access_token,
            refresh_token=refresh_token,
        )

    async def refresh_tokens(
        self,
        refresh_token: str,
    ) -> TokenRefreshResult:
        """
        Refresh access token using refresh token.

        Args:
            refresh_token: Valid refresh token

        Returns:
            TokenRefreshResult with new tokens
        """
        if not self._jwt_service:
            return TokenRefreshResult(
                error="JWT service not configured",
                error_code="SERVICE_UNAVAILABLE",
            )

        try:
            # Verify refresh token
            from .infrastructure.jwt_service import TokenType

            payload = await self._jwt_service.verify_token(
                refresh_token,
                expected_type=TokenType.REFRESH,
            )

            # Validate session if session_id present
            session = None
            if payload.session_id:
                session_valid = await self._session_manager.validate_session(
                    payload.session_id
                )
                # Updating the activity fails if the session ended since the check
                if session_valid and await self._session_manager.update_activity(payload.session_id):
                    session = await self._session_manager.get_session(payload.session_id)
                if session is None:
                    return TokenRefreshResult(
                        error="Session expired",
                        error_code="SESSION_EXPIRED",
                    )

            # Generate new tokens
            token_pair = self._jwt_service.generate_token_pair(
                user_id=payload.user_id,
                email=payload.email,
                role=payload.role,
                session_id=payload.session_id,
                amr=payload.amr,
                mfa=payload.mfa,
                not_after=self._session_manager.ends_at(session) if session else payload.expires_at,
            )

            logger.info(
                "tokens_refreshed",
                user_id=str(payload.user_id),
            )

            return TokenRefreshResult(
                success=True,
                access_token=token_pair.access_token,
                refresh_token=token_pair.refresh_token,
            )

        except Exception as e:
            logger.warning("token_refresh_failed", error_type=type(e).__name__)
            return TokenRefreshResult(
                error="Token refresh failed",
                error_code="REFRESH_FAILED",
            )

    async def validate_token(
        self,
        access_token: str,
    ) -> SessionValidationResult:
        """
        Validate access token and session.

        Args:
            access_token: Access token to validate

        Returns:
            SessionValidationResult with user info
        """
        if not self._jwt_service:
            return SessionValidationResult(
                error="JWT service not configured",
                error_code="SERVICE_UNAVAILABLE",
            )

        try:
            from .infrastructure.jwt_service import TokenType

            payload = await self._jwt_service.verify_token(
                access_token,
                expected_type=TokenType.ACCESS,
            )

            # Validate session if session_id present
            if payload.session_id:
                session_valid = await self._session_manager.validate_session(
                    payload.session_id
                )
                # Updating the activity fails if the session ended since the check
                if not session_valid or not await self._session_manager.update_activity(payload.session_id):
                    return SessionValidationResult(
                        error="Session expired",
                        error_code="SESSION_EXPIRED",
                    )

            return SessionValidationResult(
                valid=True,
                user_id=payload.user_id,
                session_id=payload.session_id,
                email=payload.email,
                role=payload.role,
            )

        except Exception as e:
            logger.warning("token_validation_failed", error_type=type(e).__name__)
            return SessionValidationResult(
                error="Token validation failed",
                error_code="VALIDATION_FAILED",
            )

    async def validate_token_for_user(
        self,
        access_token: str,
        expected_user_id: UUID,
    ) -> SessionValidationResult:
        """Validate access token and ensure it belongs to the expected user.

        Prevents token misuse where User A's token is presented for User B's resources.

        Args:
            access_token: Access token to validate
            expected_user_id: The user_id the token must belong to

        Returns:
            SessionValidationResult — valid only if token user_id matches expected_user_id
        """
        result = await self.validate_token(access_token)
        if not result.valid:
            return result
        if result.user_id != expected_user_id:
            logger.warning(
                "token_user_id_mismatch",
                token_user_id=str(result.user_id),
                expected_user_id=str(expected_user_id),
            )
            return SessionValidationResult(
                error="Token does not belong to the requested user",
                error_code="USER_ID_MISMATCH",
            )
        return result

    async def logout(
        self,
        session_id: UUID,
    ) -> bool:
        """
        Logout by revoking session.

        Args:
            session_id: Session to revoke

        Returns:
            True if session was revoked
        """
        result = await self._session_manager.revoke_session(session_id)
        if result:
            logger.info("user_logged_out", session_id=str(session_id))
        return result

    async def logout_all(
        self,
        user_id: UUID,
    ) -> int:
        """
        Logout all sessions for user.

        Args:
            user_id: User identifier

        Returns:
            Number of sessions revoked
        """
        count = await self._session_manager.revoke_all_user_sessions(user_id)
        logger.info("user_logged_out_all", user_id=str(user_id), count=count)
        return count


# --- Factory Functions ---


def create_session_manager(config: SessionConfig | None = None) -> SessionManager:
    """Create session manager instance."""
    return SessionManager(config)


def create_authentication_service(
    session_manager: SessionManager,
    jwt_service: Any | None = None,
    password_service: Any | None = None,
) -> AuthenticationService:
    """Create the old sign-in path; unused, like the class, and waits for WS-12.13."""
    return AuthenticationService(
        session_manager=session_manager,
        jwt_service=jwt_service,
        password_service=password_service,
    )
