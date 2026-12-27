"""
Solace-AI User Service - the forgotten password (MVP-099).

``POST /auth/password/forgot`` mails a link to the address of an account, and ``POST /auth/password/reset`` turns the token of
that link into a new password. The token works once, for 30 minutes, and only its sha256 is stored. A newer link ends the
older ones. The answer to ``forgot`` is the same for every address and is out before the account is looked up.

The link proves the inbox, so a reset verifies the address and lifts a lockout. It starts no session, ends every one there is
and leaves the second factor alone: whoever has the mailbox only still has to give a code.

``api_auth`` imports this module, so it imports that inside its functions.

Architecture Layer: Presentation, with the service on top of ``PasswordResetTokenStore``
"""
from __future__ import annotations

import asyncio
import hashlib
import secrets
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Literal, Protocol
from urllib.parse import urlencode
from uuid import UUID

import asyncpg
import httpx
import structlog
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field, field_validator

from solace_infrastructure.database import ConnectionPoolManager
from solace_security.audit import AuditEventType, AuditOutcome
from solace_security.audit_runtime import bounded
from solace_security.service_auth import service_auth_headers

from .api_deps import identity_backend_or_503
from .auth import (
    CANCELLED,
    SessionRevoker,
    audit_auth_event,
    audit_login_refused,
    audit_together,
    audit_unanswered,
)
from .domain.entities import User
from .domain.service import NEUTRAL_GREETING_NAME, ServiceIntegrationSettings
from .infrastructure.jwt_service import IdentityBackendUnavailable, identity_backend
from .infrastructure.password_service import PasswordService
from .infrastructure.repository import (
    AccountTokenRepository,
    EntityNotFoundError,
    RepositoryError,
    UserRepository,
)

logger = structlog.get_logger(__name__)

PASSWORD_RESET_TTL_MINUTES = 30

_RESET = "POST /api/v1/auth/password/reset"  # the ``action`` of the audit rows (MVP-347)
_BUDGET = "password-reset:"  # of the mails to one address; no address holds a colon


class InvalidResetToken(Exception):
    """The token is unknown, used or expired, or its account has ended. Nobody is told which."""


def hash_reset_token(token: str) -> str:
    """What is stored of a token."""
    return hashlib.sha256(token.encode()).hexdigest()


# --- Stores ---


class PasswordResetTokenStore(Protocol):
    """One-time reset tokens, by their hash. No method needs a user in the request context."""

    async def issue(self, user_id: UUID, token_hash: str, expires_at: datetime) -> None:
        """Store a token and mark the user's older unused ones used: only the newest link works.

        Raises:
            EntityNotFoundError: The account does not exist or has ended, as far as the store can tell
        """
        ...

    async def redeem(self, token_hash: str) -> UUID | None:
        """Use a token up, atomically; its user, or None if it is unknown, used or expired."""
        ...

    async def complete_reset(self, token_hash: str, new_hash: str, *, user_repository: UserRepository) -> UUID | None:
        """Use a token up and store the password it sets, both or neither; the user, or None if the token is refused.

        The account changes as in ``UserRepository.reset_password``. The user's other reset links and the unused set-password
        links of an operator end with it. After a failure the token still works.

        Raises:
            RepositoryError: The database refused a statement. The text quotes nothing.
        """
        ...

    async def revoke(self, user_id: UUID) -> int:
        """Mark the user's unused tokens used; how many there were."""
        ...

    async def delete_for_user(self, user_id: UUID) -> int:
        """Delete every token row of the user, used or not (GDPR erasure); the number of rows."""
        ...


@dataclass
class _Token:
    user_id: UUID
    expires_at: datetime
    used: bool = False


class InMemoryPasswordResetTokenStore:
    """One process only: development without Postgres, and tests. It has no accounts, so it cannot see one end."""

    def __init__(
        self, clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        *, account_tokens: AccountTokenRepository | None = None,
    ) -> None:
        """``account_tokens`` holds the set-password links that a reset ends."""
        self._clock = clock
        self._account_tokens = account_tokens
        self._tokens: dict[str, _Token] = {}
        self._lock = asyncio.Lock()

    def _live(self, token_hash: str) -> _Token | None:
        token = self._tokens.get(token_hash)
        return None if token is None or token.used or token.expires_at <= self._clock() else token

    def _end_all(self, user_id: UUID) -> int:
        unused = [token for token in self._tokens.values() if token.user_id == user_id and not token.used]
        for token in unused:
            token.used = True
        return len(unused)

    async def issue(self, user_id: UUID, token_hash: str, expires_at: datetime) -> None:
        """Store the token in place of the older ones."""
        async with self._lock:
            self._end_all(user_id)
            self._tokens[token_hash] = _Token(user_id, expires_at)

    async def redeem(self, token_hash: str) -> UUID | None:
        """Mark the token used under the lock."""
        async with self._lock:
            token = self._live(token_hash)
            if token is None:
                return None
            token.used = True
            return token.user_id

    async def complete_reset(self, token_hash: str, new_hash: str, *, user_repository: UserRepository) -> UUID | None:
        """Store the password under the lock, then use the tokens up."""
        async with self._lock:
            token = self._live(token_hash)
            if token is None or not await user_repository.reset_password(token.user_id, new_hash):
                return None
            self._end_all(token.user_id)
            if self._account_tokens is not None:
                await self._account_tokens.revoke(token.user_id, "account_setup")
            return token.user_id

    async def revoke(self, user_id: UUID) -> int:
        """Mark the user's unused tokens used."""
        async with self._lock:
            return self._end_all(user_id)

    async def delete_for_user(self, user_id: UUID) -> int:
        """Delete the user's tokens."""
        async with self._lock:
            mine = [token_hash for token_hash, token in self._tokens.items() if token.user_id == user_id]
            for token_hash in mine:
                del self._tokens[token_hash]
            return len(mine)


class PostgresPasswordResetTokenStore:
    """PostgreSQL implementation on the service's default pool.

    ``password_reset_tokens`` has no row level security (slot 013): a token is looked up before anyone is authenticated. So
    every statement names the user or the hash itself.
    """

    # An account that is ending is waited for, and then nothing is stored. Two links that are asked for at once wait for each
    # other, so the later one ends the earlier: FOR SHARE, which the other inserts of user rows take, would let both live.
    _LOCK_ACCOUNT_SQL = "SELECT id FROM public.users WHERE id = $1 AND deleted_at IS NULL FOR NO KEY UPDATE"
    _INSERT_SQL = "INSERT INTO public.password_reset_tokens (token_hash, user_id, expires_at) VALUES ($1, $2, $3)"
    _REDEEM_SQL = """
        UPDATE public.password_reset_tokens SET used_at = now()
        WHERE token_hash = $1 AND used_at IS NULL AND expires_at > now()
        RETURNING user_id
    """
    _REVOKE_SQL = "UPDATE public.password_reset_tokens SET used_at = now() WHERE user_id = $1 AND used_at IS NULL"
    # Locks the account before the token. A call that waited here sees the changed account, but still the unused token: only
    # ``_REDEEM_SQL`` decides who wins.
    _ACCOUNT_OF_TOKEN_SQL = """
        SELECT u.id FROM public.password_reset_tokens t JOIN public.users u ON u.id = t.user_id
        WHERE t.token_hash = $1 AND t.used_at IS NULL AND t.expires_at > now() AND u.deleted_at IS NULL
        FOR NO KEY UPDATE OF u
    """
    _END_SETUP_LINKS_SQL = """
        UPDATE public.account_tokens SET used_at = now()
        WHERE user_id = $1 AND purpose = 'account_setup' AND used_at IS NULL
    """

    def __init__(self, pool_name: str = "default") -> None:
        self._pool_name = pool_name

    @asynccontextmanager
    async def _transaction(self) -> AsyncIterator[asyncpg.Connection]:
        """A transaction on the pool; a database error becomes a ``RepositoryError`` without its text."""
        try:
            async with ConnectionPoolManager.transaction(self._pool_name) as conn:
                yield conn
        except (asyncpg.PostgresError, asyncpg.InterfaceError) as e:
            logger.error("password_reset_store_failed", error_type=type(e).__name__)
            # ``from None``: asyncpg's text can quote the whole row or a bind value.
            raise RepositoryError("The password reset could not be stored or read") from None

    async def issue(self, user_id: UUID, token_hash: str, expires_at: datetime) -> None:
        """Store the token and end the older ones in one transaction."""
        async with self._transaction() as conn:
            if await conn.fetchval(self._LOCK_ACCOUNT_SQL, user_id) is None:
                raise EntityNotFoundError("User", user_id)
            await conn.execute(self._REVOKE_SQL, user_id)
            await conn.execute(self._INSERT_SQL, token_hash, user_id, expires_at)

    async def redeem(self, token_hash: str) -> UUID | None:
        """One UPDATE, so only one caller can win."""
        async with self._transaction() as conn:
            return await conn.fetchval(self._REDEEM_SQL, token_hash)

    async def complete_reset(self, token_hash: str, new_hash: str, *, user_repository: UserRepository) -> UUID | None:
        """Use the token up, store the password and end the other links in one transaction."""
        async with self._transaction() as conn:
            user_id = await conn.fetchval(self._ACCOUNT_OF_TOKEN_SQL, token_hash)
            if user_id is None or await conn.fetchval(self._REDEEM_SQL, token_hash) is None:
                return None
            if not await user_repository.reset_password(user_id, new_hash, conn=conn):
                raise EntityNotFoundError("User", user_id)  # cannot happen under the lock; rolls the used token back
            await conn.execute(self._REVOKE_SQL, user_id)
            await conn.execute(self._END_SETUP_LINKS_SQL, user_id)
            return user_id

    async def revoke(self, user_id: UUID) -> int:
        """Mark the user's unused tokens used."""
        async with self._transaction() as conn:
            return _count(await conn.execute(self._REVOKE_SQL, user_id))

    async def delete_for_user(self, user_id: UUID) -> int:
        """Delete the user's rows."""
        async with self._transaction() as conn:
            return _count(await conn.execute("DELETE FROM public.password_reset_tokens WHERE user_id = $1", user_id))


def _count(command_status: str) -> int:
    return int(command_status.split()[-1])


# --- The mail ---


class PasswordResetMailer:
    """Sends the link through notification-service (IF-09, template ``password_reset``)."""

    def __init__(
        self, *, settings: ServiceIntegrationSettings,
        http_client_factory: Callable[[], AbstractAsyncContextManager[httpx.AsyncClient]],
    ) -> None:
        """``http_client_factory`` gives the client of one mail. It must not build one each time: that holds every other request
        up, and only for an address that has an account."""
        self._settings = settings
        self._http_client_factory = http_client_factory

    async def send(self, user: User, token: str, *, expiry_minutes: int) -> bool:
        """Whether the mail was accepted. Never raises, and logs neither the token nor the address.

        Anybody can ask for this mail, so it does not carry the stored name: see ``NEUTRAL_GREETING_NAME``.
        """
        payload = {
            "to_email": user.email,
            "template_type": "password_reset",
            "variables": {
                "display_name": NEUTRAL_GREETING_NAME,
                "reset_link": f"{self._settings.frontend_url.rstrip('/')}/reset-password?{urlencode({'token': token})}",
                "expiry_minutes": expiry_minutes,
            },
            "priority": "high",
        }
        try:
            headers = await service_auth_headers("notification-service")
            async with self._http_client_factory() as client:
                response = await client.post(
                    f"{self._settings.notification_service_url}/api/v1/notifications/email", json=payload, headers=headers)
        except Exception as e:
            logger.warning("password_reset_email_failed", error_type=type(e).__name__)
            return False
        if not response.is_success:
            logger.warning("password_reset_email_failed", status=response.status_code)
            return False
        return True


class ResetMailer(Protocol):
    """What the service needs of ``PasswordResetMailer``."""

    async def send(self, user: User, token: str, *, expiry_minutes: int) -> bool:
        """Whether the mail was accepted."""
        ...


# --- The service ---


class PasswordResetService:
    """Issues the links and sets the passwords."""

    def __init__(
        self, store: PasswordResetTokenStore, user_repository: UserRepository, password_service: PasswordService,
        session_revoker: SessionRevoker, mailer: ResetMailer,
    ) -> None:
        self._store = store
        self._users = user_repository
        self._passwords = password_service
        self._revoker = session_revoker
        self._mailer = mailer

    async def request_reset(self, email: str) -> None:
        """Mail a new link to the address, if it has an account. Never raises: the answer is out."""
        user = None
        try:
            user = await self._users.get_by_email(email)
            if user is None:
                logger.info("password_reset_unknown_address")
                return
            token = secrets.token_urlsafe(32)
            expires_at = datetime.now(timezone.utc) + timedelta(minutes=PASSWORD_RESET_TTL_MINUTES)
            await self._store.issue(user.user_id, hash_reset_token(token), expires_at)
            sent = await self._mailer.send(user, token, expiry_minutes=PASSWORD_RESET_TTL_MINUTES)
            logger.info("password_reset_requested", user_id=str(user.user_id), sent=sent)
        except Exception as e:
            logger.warning("password_reset_request_failed", user_id=None if user is None else str(user.user_id),
                           error_type=type(e).__name__)

    async def reset(self, token: str, new_password: str) -> UUID:
        """Set the password that the link allows and end every session; the user.

        The password is hashed before the token is touched, and stored together with the token's use, so after a failure of
        either the link still works. The sessions end once the password is stored: a login with the old one could start
        another before that.

        Raises:
            InvalidResetToken: The token is not good (any more)
            HTTPException: 503 when the password could not be stored, or when it was and some sessions may be left
        """
        begun = False
        try:
            with identity_backend_or_503("password_reset", message="Your password could not be reset, try again later"):
                with identity_backend("password_reset_store"):
                    new_hash = await self._passwords.hash_password_async(new_password)
                    begun = True
                    user_id = await self._store.complete_reset(
                        hash_reset_token(token), new_hash, user_repository=self._users)
        except HTTPException:  # the password may be reset all the same
            await bounded(audit_auth_event(AuditEventType.AUTH_PASSWORD_RESET, outcome=AuditOutcome.ERROR, action=_RESET,
                                           user_id=None, reason_code="password_reset_unavailable"))
            raise
        except asyncio.CancelledError:
            if begun:  # only the token names the account
                await audit_unanswered(
                    AuditEventType.AUTH_PASSWORD_RESET, action=_RESET, user_id=None, reason_code=CANCELLED)
            raise
        if user_id is None:
            raise InvalidResetToken
        try:
            with identity_backend_or_503(
                "password_reset", user_id=user_id,
                message="Your password was changed, but your devices could not be logged out. "
                        "Please ask for a new link later and reset it once more.",
            ):
                await self._revoker.revoke_all(user_id, reason="password_reset")
        finally:  # the password is changed, whatever became of the sessions
            await audit_together(audit_auth_event(
                AuditEventType.AUTH_PASSWORD_RESET, outcome=AuditOutcome.SUCCESS, action=_RESET, user_id=user_id))
        return user_id


# --- Routes ---


class ForgotPasswordRequest(BaseModel):
    """The address of the account. As at login any text is taken: a provisioned account can have an address that
    registration would refuse, and an answer of its own would tell nobody anything."""
    email: str = Field(..., min_length=1, max_length=255, description="User email")


class ForgotPasswordResponse(BaseModel):
    """The one answer: it must not tell whether the address has an account."""
    status: Literal["accepted"] = "accepted"


class ResetPasswordRequest(BaseModel):
    """The token of the emailed link and the new password, by the rules of register."""
    token: str = Field(..., min_length=1, max_length=512, description="Token of the emailed link")
    new_password: str = Field(..., min_length=8, max_length=128, description="New password")

    @field_validator("new_password")
    @classmethod
    def validate_new_password(cls, v: str) -> str:
        """Validate new password strength."""
        from .api_auth import validate_password_strength

        return validate_password_strength(v)


class ResetPasswordResponse(BaseModel):
    """The password is set. There is no session: log in next."""
    status: Literal["password_reset"] = "password_reset"


def get_password_reset_service(request: Request) -> PasswordResetService:
    """The wired service; without one nobody can reset a password, so that is an outage."""
    service = getattr(request.app.state.service, "password_reset", None)
    with identity_backend_or_503("password_reset"):
        if service is None:
            raise IdentityBackendUnavailable("password_reset", "NotConfigured")
    return service


def get_password_reset_store(request: Request) -> PasswordResetTokenStore:
    """The wired store, for a password change, which ends the links that are out."""
    store = getattr(request.app.state.service, "password_reset_store", None)
    with identity_backend_or_503("password_change"):
        if store is None:
            raise IdentityBackendUnavailable("password_reset_store", "NotConfigured")
    return store


password_reset_router = APIRouter()


@password_reset_router.post(
    "/auth/password/forgot",
    response_model=ForgotPasswordResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["Authentication"],
)
async def forgot_password(
    request_data: ForgotPasswordRequest,
    background_tasks: BackgroundTasks,
    service: PasswordResetService = Depends(get_password_reset_service),
) -> ForgotPasswordResponse:
    """Mail a link that sets a new password, at most 3 an hour to one address.

    The answer is always the same, and the account is looked up after it, so neither its text nor its time tells whether there
    is one. The work after it is not the same: an account gets a token and a mail, which costs the process a millisecond or two
    more. So nothing here may hold the event loop up for longer.
    """
    from .api_auth import _login_address, _resend_email_allowed

    address = _login_address(request_data.email)
    if _resend_email_allowed(_BUDGET + address):
        background_tasks.add_task(service.request_reset, address)
    else:
        logger.info("password_reset_throttled")
    return ForgotPasswordResponse()


@password_reset_router.post(
    "/auth/password/reset",
    response_model=ResetPasswordResponse,
    tags=["Authentication"],
)
async def reset_password(
    request_data: ResetPasswordRequest,
    request: Request,
    service: PasswordResetService = Depends(get_password_reset_service),
) -> ResetPasswordResponse:
    """Set a new password with the token of the emailed link, and end every session of the user.

    The next login asks for the second factor as before. After a 503 that says that the password was changed the link is used
    up: another reset ends the sessions that are left.
    """
    try:
        user_id = await service.reset(request_data.token, request_data.new_password)
    except InvalidResetToken:
        await audit_login_refused("password_reset_refused", action=_RESET, user_id=None)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "INVALID_RESET_TOKEN", "message": "This link is invalid, expired or already used"},
        ) from None
    request.app.state.service.increment_stat("password_changes")
    logger.info("password_reset_completed", user_id=str(user_id))
    return ResetPasswordResponse()
