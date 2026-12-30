"""
Solace-AI User Service - identity REST endpoints.

Registration, login, token refresh/logout/revocation, email verification, password change,
account deletion, the Google OAuth routes and the JWKS document. Split verbatim out of
``api.py`` and ``main.py`` (WS-14.3); handler names, paths, status codes, dependencies and
response models are unchanged.

``auth_router`` is the single export: it includes the inner identity router and the OAuth
router at ``/api/v1``, and the JWKS route at the root. ``main.ROUTERS`` mounts it at "".

Architecture Layer: Presentation
"""
from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Mapping
from datetime import datetime, timedelta, timezone
from typing import Annotated, Any, Literal, NoReturn
from uuid import UUID, uuid4

from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, Query, Request, status
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field, field_validator
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import JSONResponse, Response
import structlog

from solace_security import audit_runtime
from solace_security.audit import AuditEventType, AuditOutcome

from .domain.entities import User, normalize_email, normalize_locale
from .domain.service import NOT_ADMITTED, STILL_ON_CALL, UserService
from .domain.value_objects import clean_display_name
from .infrastructure.jwt_service import (
    REAUTH_TOKEN_TTL_SECONDS,
    IdentityBackendUnavailable,
    JWTService,
    ReauthPurposeMismatch,
    SessionRevokedError,
    TokenPayload,
    TokenType,
    TokenExpiredError,
    TokenInvalidError,
    TokenRevokedError,
    TokenTypeMismatch,
    identity_backend,
)
from .infrastructure.oauth_account_repository import OAuthAccountRepository
from .infrastructure.password_service import PasswordService
from .infrastructure.repository import UserRepository
from .auth import (
    CANCELLED,
    REFRESH_GRACE_SECONDS,
    RefreshRotationStore,
    SessionManager,
    SessionRevoker,
    StepUpGuard,
    audit_auth_event,
    audit_login_refused,
    audit_together,
    audit_unanswered,
    audit_wrong_password,
    audited_refresh,
    audited_sign_in,
    issue_token_pair,
    open_session,
)
from .api_deps import (
    TokenResponse,
    get_current_user,
    get_jwt_service,
    get_password_service,
    get_rotation_store,
    get_session_manager,
    get_session_revoker,
    get_step_up_guard,
    get_user_repository,
    get_user_service,
    identity_backend_or_503,
    in_strict_environment,
    no_store,
    request_ip,
    token_error_message,
)
from .mfa import (
    SignInResponse,
    audit_step,
    mfa_router,
    mfa_service_of,
    step_up,
    step_up_since,
    wrong_code,
)
from .oauth import oauth_router
from .password_reset import (
    PasswordResetTokenStore,
    get_oauth_account_repository,
    get_password_reset_store,
    password_reset_router,
    removed_links_details,
    removed_links_hint,
)

logger = structlog.get_logger(__name__)
router = APIRouter()

# The ``action`` of the audit rows (MVP-347).
_REGISTER = "POST /api/v1/auth/register"
_LOGIN = "POST /api/v1/auth/login"
_REFRESH = "POST /api/v1/auth/refresh"
_REAUTH = "POST /api/v1/auth/reauth"
_LOGOUT = "POST /api/v1/auth/logout"
_REVOKE_TOKEN = "POST /api/v1/auth/revoke-token"  # noqa: S105 - a route
_CHANGE_PASSWORD = "POST /api/v1/users/me/password"  # noqa: S105 - a route
_DELETE_ACCOUNT = "DELETE /api/v1/users/me"
_VERIFY_EMAIL = "POST /api/v1/auth/verify-email"


def _mask_email(email: str) -> str:
    """Mask email for logging: u***r@domain.com."""
    if "@" not in email:
        return "***"
    local, domain = email.rsplit("@", 1)
    if len(local) <= 1:
        masked = "***"
    elif len(local) == 2:
        masked = local[0] + "***"
    else:
        masked = local[0] + "***" + local[-1]
    return f"{masked}@{domain}"


# P2-11: constant-time login. On the user-not-found path we still run a password verify
# against a precomputed dummy hash so the request takes the same time as a wrong-password
# verify against a real account — closing the timing side channel that let an attacker
# enumerate which emails are registered. Computed once per process (lazily) from the
# injected PasswordService so it matches the real hashing cost.
_DUMMY_PASSWORD_HASH: str | None = None


async def _constant_time_dummy_verify(password_service: PasswordService, password: str) -> None:
    """Burn the same work a real password verify would, discarding the result."""
    global _DUMMY_PASSWORD_HASH
    try:
        if _DUMMY_PASSWORD_HASH is None:
            _DUMMY_PASSWORD_HASH = await password_service.hash_password_async(
                "timing-equalizer-not-a-real-password"
            )
        await password_service.verify_password_async(password, _DUMMY_PASSWORD_HASH)
    except Exception:  # never let the timing-equalizer surface an error
        pass


def _login_address(typed: str) -> str:
    """The spelling under which registration stored an address, so that its owner can log in as they registered.

    An address that registration would refuse is looked up as typed: a provisioned account can have one.
    """
    try:
        return normalize_email(typed)
    except ValueError:
        return typed.lower()


# The reason ``User.can_login`` and ``User.can_refresh`` give for an account that only lacks a verified address.
_VERIFICATION_REQUIRED = "Email verification required"


def _invalid_credentials() -> HTTPException:
    """The one answer to a refused login, whatever the reason: it must not tell the reasons apart."""
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail={"code": "INVALID_CREDENTIALS", "message": "Invalid email or password"},
    )


def _session_expired() -> HTTPException:
    """The answer to a refresh token whose session has ended: the client has to log in again."""
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail={"code": "SESSION_EXPIRED", "message": "Your session has ended. Please log in again."},
    )


def _invalid_token() -> HTTPException:
    """The answer to a refresh token that lacks a claim every token of today has."""
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail={"code": "INVALID_TOKEN", "message": "Invalid token"},
    )


def _account_unavailable() -> HTTPException:
    """The answer to a session of an account that is gone or stopped."""
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail={"code": "ACCOUNT_UNAVAILABLE", "message": "This account cannot be used at the moment"},
    )


def _reauth_required(message: str = "Confirm that it is you, then try again") -> HTTPException:
    """The answer to a request that needs a sign-in of just now."""
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED, detail={"code": "REAUTH_REQUIRED", "message": message},
    )


async def _end_session(
    session_revoker: SessionRevoker, session_id: UUID, user_id: UUID, *, reason: str, action: str,
) -> None:
    """End a session for ``reason`` and write that to the audit trail, also when it fails: it may have ended half way."""
    outcome = AuditOutcome.ERROR
    try:
        await session_revoker.revoke_session(session_id, reason=reason)
        outcome = AuditOutcome.SUCCESS
    finally:
        await audit_together(audit_auth_event(
            AuditEventType.AUTH_TOKEN_REVOKED, outcome=outcome, action=action, user_id=user_id, reason_code=reason,
            session_id=session_id))


async def _refuse_reused_token(session_revoker: SessionRevoker, session_id: UUID, user_id: UUID) -> HTTPException:
    """End the one session of a refresh token that was used up, its access tokens too, and return the answer.

    Somebody else may hold the token, or its child. If the session cannot be ended the answer is a 503, whose log line
    names the user, whose session, the thief's too, is still open. The same token, sent again, tries again.
    """
    with identity_backend_or_503("refresh", user_id=user_id, event="refresh_family_revoke_failed"):
        await _end_session(session_revoker, session_id, user_id, reason="refresh_reuse", action=_REFRESH)
    logger.warning("refresh_token_reuse_detected_family_revoked", user_id=str(user_id), session_id=str(session_id))
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail={"code": "REFRESH_REUSED", "message": "This session was ended for your safety. Please log in again."},
    )


async def _refuse_ended_session(session_revoker: SessionRevoker, session_id: UUID, user_id: UUID) -> HTTPException:
    """Stop the access tokens of a session that is no longer live, drop any record left, and return the answer.

    It may have ended half way: a revocation that failed after the record was deleted, or the absolute limit. The answer
    is a 503 until the access tokens are stopped, so that the client does not take an unfinished revocation for done.
    """
    logger.warning("token_refresh_denied_session_ended", user_id=str(user_id))
    with identity_backend_or_503("refresh", user_id=user_id, event="ended_session_revoke_failed"):
        await session_revoker.revoke_session(session_id, reason="session_ended")
    return _session_expired()


async def _changed_since_verified(user_repository: UserRepository, user_id: UUID, password_hash: str) -> bool:
    """Whether the account was locked, stopped or deleted, or got another password than ``password_hash``, since the
    login checked it; if the store fails, assume so."""
    try:
        user = await user_repository.get_by_id(user_id)
    except Exception as e:
        logger.error("login_recheck_failed", user_id=str(user_id), error_type=type(e).__name__)
        return True
    if user is None or user.password_hash != password_hash:
        return True
    can_login, error = user.can_login()
    return not can_login and error != _VERIFICATION_REQUIRED


async def _hash_of_password_now(
    user_repository: UserRepository, password_service: PasswordService, user_id: UUID, password: str, verified_hash: str,
) -> str | None:
    """The stored hash, once ``password`` is known to match it; None if the password was changed.

    The verify waits for a thread, so the hash can change under it. A parallel login that migrated the hash is no
    password change: the password is then verified against the new hash. If the account cannot be read, the hash
    already verified: the success record decides then, and refuses.
    """
    try:
        user = await user_repository.get_by_id(user_id)
    except Exception as e:
        logger.error("login_recheck_failed", user_id=str(user_id), error_type=type(e).__name__)
        return verified_hash
    if user is None or user.password_hash == verified_hash:
        return verified_hash
    result = await password_service.verify_password_async(password, user.password_hash)
    return user.password_hash if result.is_valid else None


async def _is_password_now(
    user_repository: UserRepository, password_service: PasswordService, user_id: UUID, password: str,
) -> bool:
    """Whether ``password`` is the account's password: an earlier, repeated change already stored it."""
    user = await user_repository.get_by_id(user_id)
    return user is not None and (await password_service.verify_password_async(password, user.password_hash)).is_valid


async def _is_account_gone(user_repository: UserRepository, user_id: UUID) -> bool | None:
    """Whether the account no longer exists; None if the store fails, so that nobody knows."""
    try:
        return await user_repository.get_by_id(user_id) is None
    except Exception as e:
        logger.error("deletion_recheck_failed", user_id=str(user_id), error_type=type(e).__name__)
        return None


# P2-4: per-account (per-email) anti-email-bomb throttle for /auth/resend-verification.
# The per-IP limit (solace_security.rate_limit, route auth-resend, 5 a minute) does NOT stop a
# distributed bomb aimed at ONE victim address — an attacker rotating source IPs can still
# flood a single inbox. This bounds how many verification emails a single ADDRESS can
# trigger within a rolling window, regardless of source IP. It is deliberately in-process
# (per-worker) and additive: the endpoint stays enumeration-safe (always 204) — over-limit
# requests simply skip the send instead of leaking a distinguishing response.
# The notice that /auth/register sends to the owner of a known address has a budget of its own here
# (MVP-217): it carries no link, so it must not use up the owner's verification emails.
_RESEND_THROTTLE_MAX = 3
_RESEND_THROTTLE_WINDOW_SECONDS = 3600
_resend_attempts: dict[str, list[float]] = {}
_ACCOUNT_EXISTS_BUDGET = "account-exists:"  # no address holds a colon


def _reset_resend_throttle() -> None:
    """Clear the per-account resend throttle state (used by tests)."""
    _resend_attempts.clear()


def _resend_emails_allowed(budgets: Mapping[str, int], *, now: float | None = None) -> bool:
    """Whether every budget, a name and its limit, has room for one more email. It is recorded in all of them or, if one is used
    up, in none: a request that sends nothing costs nothing (WS-08.F6). Enumeration-safe by construction: it neither reads
    account state nor branches on registration status — it only counts requests per normalized name."""
    now = time.monotonic() if now is None else now
    window_start = now - _RESEND_THROTTLE_WINDOW_SECONDS
    recent = {key: [t for t in _resend_attempts.get(key, []) if t >= window_start] for key in budgets}
    allowed = all(len(recent[key]) < limit for key, limit in budgets.items())
    for key, attempts in recent.items():
        if allowed:
            attempts.append(now)
        if attempts:
            _resend_attempts[key] = attempts
        else:
            _resend_attempts.pop(key, None)
    return allowed


def _resend_email_allowed(email: str, *, now: float | None = None) -> bool:
    """Record a resend attempt for ``email`` and report whether it is within the
    per-account budget."""
    return _resend_emails_allowed({(email or "").strip().lower(): _RESEND_THROTTLE_MAX}, now=now)


async def _audit_account_event(
    outcome: AuditOutcome, *, action: str, reason_code: str, user_id: UUID | None = None,
) -> None:
    """Write the row of a registration or of a verified address (WS-13.F5). Waits for it a second at most."""
    await audit_runtime.bounded(audit_auth_event(
        AuditEventType.SECURITY_EVENT, outcome=outcome, action=action, user_id=user_id, reason_code=reason_code))


async def _write_account_row(request: Request) -> None:
    """Write the row that the handler left in ``request.state.account_row``, once."""
    row = getattr(request.state, "account_row", None)
    if row is not None:
        request.state.account_row = None
        await _audit_account_event(**row)


async def _account_row_is_written(request: Request) -> AsyncIterator[None]:
    """Dependency: the background work of an answer writes the row, before the mail. When the answer cannot be sent, or the
    request is cancelled, there is no background work, and the row is written here: the change is stored."""
    try:
        yield
    finally:
        await _write_account_row(request)


async def _send_first_verification_email(user_service: UserService, user: User) -> None:
    """Background work of a registration. The answer is out, so nothing here may raise."""
    try:
        await user_service.send_verification_email(user)
    except Exception as e:
        logger.warning("registration_email_failed", user_id=str(user.user_id), error_type=type(e).__name__)


async def _notify_account_exists(user_service: UserService, email: str) -> None:
    """Background work of a registration with a known address: tell its owner. Best effort; nothing here may raise.

    The throttle keeps register from filling somebody's inbox. The log never names the address.
    """
    try:
        if not _resend_email_allowed(_ACCOUNT_EXISTS_BUDGET + email):
            logger.info("account_exists_notice_throttled")
            return
        user = await user_service.get_user_by_email(email)
        if user is not None and not await user_service.send_account_exists_email(user):  # None: deleted since
            logger.warning("account_exists_notice_failed", error_type="NotAccepted")
    except Exception as e:
        logger.warning("account_exists_notice_failed", error_type=type(e).__name__)


async def _send_new_verification_email(user_service: UserService, user: User) -> None:
    """Background work of a strict login with the right password of an unverified account: the answer does not say
    what is missing, so its owner gets a new link (MVP-217). It shares the budget of resend-verification.

    The answer is out, so nothing here may raise.
    """
    try:
        if not _resend_email_allowed(user.email):
            logger.info("login_verification_email_throttled", user_id=str(user.user_id))
            return
        await user_service.resend_verification_email(user.user_id)
    except Exception as e:
        logger.warning("login_verification_email_failed", user_id=str(user.user_id), error_type=type(e).__name__)


# --- Request/Response Models ---


def validate_password_strength(value: str) -> str:
    """The one rule for every password that a user chooses: at registration, at a change and at a reset.

    Raises:
        ValueError: if the password is too weak. The text does not quote it.
    """
    if len(value) < 8:
        raise ValueError("Password must be at least 8 characters")
    if not any(c.isupper() for c in value):
        raise ValueError("Password must contain at least one uppercase letter")
    if not any(c.islower() for c in value):
        raise ValueError("Password must contain at least one lowercase letter")
    if not any(c.isdigit() for c in value):
        raise ValueError("Password must contain at least one digit")
    return value


class RegisterRequest(BaseModel):
    """User registration request.

    It refuses whatever could not be stored. What failed only at the insert would answer with an error for a new
    address and with 202 for a known one (MVP-217).
    """
    email: str = Field(..., min_length=5, max_length=255, description="User email")
    password: str = Field(..., min_length=8, max_length=128, description="Password")
    display_name: str = Field(..., min_length=1, max_length=100, description="Display name")
    timezone: str = Field(default="UTC", min_length=1, max_length=50, description="User timezone")
    locale: str = Field(default="en-US", description="User locale")

    @field_validator("email")
    @classmethod
    def validate_email(cls, v: str) -> str:
        """Validate and normalize email."""
        return normalize_email(v)

    @field_validator("display_name")
    @classmethod
    def validate_display_name(cls, v: str) -> str:
        """Remove the space around the name, and refuse what is no name."""
        return clean_display_name(v)

    @field_validator("timezone")
    @classmethod
    def validate_timezone(cls, v: str) -> str:
        """Refuse characters that the database cannot store."""
        if not v.isprintable():
            raise ValueError("Invalid timezone format")
        return v

    @field_validator("locale")
    @classmethod
    def validate_locale(cls, v: str) -> str:
        """Validate and normalize locale."""
        return normalize_locale(v)

    @field_validator("password")
    @classmethod
    def validate_password(cls, v: str) -> str:
        """Validate password strength."""
        return validate_password_strength(v)


class RegisterResponse(BaseModel):
    """The one answer to a valid registration: it must not tell a new address from a known one."""
    status: Literal["accepted"] = "accepted"


class LoginRequest(BaseModel):
    """User login request.

    The lengths also refuse a lone surrogate, which the password hasher cannot take. It must fail here, before the
    account is looked up: later, only an account that exists would answer with an error.
    """
    email: str = Field(..., min_length=1, max_length=255, description="User email")
    password: str = Field(..., min_length=1, max_length=1024, description="Password")


class VerifyEmailRequest(BaseModel):
    """The token of the emailed link; the user ID is optional because the token already names its user."""
    token: str = Field(..., min_length=1, max_length=512, description="Verification token")
    user_id: UUID | None = Field(default=None, description="User ID, when the link carries it")


class ResendVerificationRequest(BaseModel):
    """Request a new verification email by address (unauthenticated, REV-31)."""
    email: str = Field(..., min_length=5, max_length=255, description="User email")

    @field_validator("email")
    @classmethod
    def validate_email(cls, v: str) -> str:
        """Validate and normalize email."""
        return normalize_email(v)


class RefreshRequest(BaseModel):
    """Token refresh request."""
    refresh_token: str = Field(..., description="Refresh token")


class ReauthRequest(BaseModel):
    """Re-authentication request. An account with a second factor takes only a code. Without one, a request without a
    password relies on a Google sign-in of the last minutes.

    The lengths also refuse a lone surrogate, which the password hasher cannot take.
    """
    password: str | None = Field(default=None, min_length=1, max_length=1024, description="Password")
    code: str | None = Field(default=None, min_length=1, max_length=64, description="Second-factor or recovery code")
    purpose: Literal["account_delete", "sensitive"] = Field(default="sensitive", description="What it is for")


class ReauthResponse(BaseModel):
    """The proof of a sign-in of just now, for one use in the same session."""
    reauth_token: str = Field(..., description="Value of the X-Reauth-Token header")
    expires_in: int = Field(..., description="Expiry in seconds")


class AccountDeletionResponse(BaseModel):
    """The receipt of a deletion; null outside staging and production when no other service could be told."""
    erasure_request_id: UUID | None = Field(..., description="ID of the erasure request")


class PasswordChangeRequest(BaseModel):
    """Password change request. The lengths also refuse a lone surrogate, which the password hasher cannot take."""
    current_password: str = Field(..., min_length=1, max_length=1024, description="Current password")
    new_password: str = Field(..., min_length=8, max_length=128, description="New password")

    @field_validator("new_password")
    @classmethod
    def validate_new_password(cls, v: str) -> str:
        """Validate new password strength."""
        return validate_password_strength(v)


class PasswordChangeResponse(BaseModel):
    """The password is changed, and Google sign-in, which opened the account before, has to be linked again (WS-08.F5)."""
    google_link_removed: Literal[True] = True


# --- Authentication Endpoints ---


@router.post(
    "/auth/register",
    response_model=RegisterResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(_account_row_is_written)],
    tags=["Authentication"],
)
async def register(
    request_data: RegisterRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    user_service: UserService = Depends(get_user_service),
    password_service: PasswordService = Depends(get_password_service),
) -> RegisterResponse:
    """
    Register a new user account.

    The answer is 202 ``{"status": "accepted"}`` for a new address and for a known one (MVP-217): only the mailbox
    tells which. A new account gets its verification link, the owner of a known address a notice. Both mails are sent
    after the response, so it does not wait for either; the audit row of each case is written there too, before the mail.
    The caller's password is stored for a new address only, so
    ``login`` must not tell the two cases apart either.

    With REGISTRATION_ADMISSION=list an address that no operator admitted gets the same answer after the same work, and
    no account and no mail (WS-14.F7).
    """
    # Hash password
    password_hash = await password_service.hash_password_async(request_data.password)

    # Create user via service
    result = await user_service.create_user(
        email=request_data.email,
        password_hash=password_hash,
        display_name=request_data.display_name,
        timezone=request_data.timezone,
        locale=request_data.locale,
        send_verification_email=False,
    )

    if result.error_code == "EMAIL_EXISTS":
        request.state.account_row = {
            "outcome": AuditOutcome.DENIED, "action": _REGISTER, "reason_code": "address_not_available"}
        background_tasks.add_task(_write_account_row, request)
        background_tasks.add_task(_notify_account_exists, user_service, request_data.email)
        return RegisterResponse()

    if result.error_code == NOT_ADMITTED:
        request.state.account_row = {
            "outcome": AuditOutcome.DENIED, "action": _REGISTER, "reason_code": "address_not_admitted"}
        background_tasks.add_task(_write_account_row, request)
        return RegisterResponse()

    if not result.success or not result.user:
        logger.error("registration_unavailable", error_code=result.error_code or "UNKNOWN_ERROR")
        # After CREATE_FAILED the result names an account that may be stored all the same (WS-14.F6).
        await _audit_account_event(
            AuditOutcome.ERROR, action=_REGISTER, reason_code="registration_unavailable", user_id=result.user_id)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "REGISTRATION_UNAVAILABLE", "message": "Registration is unavailable, try again later"},
        )

    request.state.account_row = {"outcome": AuditOutcome.SUCCESS, "action": _REGISTER, "reason_code": "account_created",
                                 "user_id": result.user.user_id}
    background_tasks.add_task(_write_account_row, request)
    background_tasks.add_task(_send_first_verification_email, user_service, result.user)

    # Increment stats
    request.app.state.service.increment_stat("registrations")

    logger.info("user_registered", user_id=str(result.user.user_id), email=_mask_email(result.user.email))

    return RegisterResponse()


@router.post(
    "/auth/login",
    response_model=SignInResponse,
    dependencies=[Depends(no_store)],
    tags=["Authentication"],
)
async def login(
    request_data: LoginRequest,
    request: Request,
    jwt_service: JWTService = Depends(get_jwt_service),
    password_service: PasswordService = Depends(get_password_service),
    user_repository: UserRepository = Depends(get_user_repository),
    user_service: UserService = Depends(get_user_service),
    session_manager: SessionManager = Depends(get_session_manager),
    background_tasks: BackgroundTasks = None,  # type: ignore[assignment]
) -> SignInResponse | Response:
    """
    Authenticate user and return JWT tokens.

    Verifies credentials and returns access/refresh token pair, or the step to a second factor (MVP-344): an account that
    has one gets a challenge, and a clinician or admin without one has to set it up. Neither has a session then.

    Order (MVP-213, MVP-219): unknown account, then an account blocked for any reason but verification, then the
    password, then, in staging and production, an unverified address: all 401 INVALID_CREDENTIALS. An answer of its own
    for the last case would tell whether an address was known (MVP-217): register the address, then log in with the
    same password. The owner of that account gets a new verification link by email instead.

    The password is verified in a worker thread, so the account can change under it. A login whose password was changed
    meanwhile is refused, and its session, if it already has one, is revoked.
    """
    # Find user by email
    user = await user_repository.get_by_email(_login_address(request_data.email))
    if not user:
        # P2-11: equalize timing with the wrong-password path (see helper) so a missing
        # account is indistinguishable from a wrong password by response latency.
        await _constant_time_dummy_verify(password_service, request_data.password)
        await audit_login_refused("unknown_account", action=_LOGIN, user_id=None, email_for_hash=request_data.email)
        raise _invalid_credentials()

    # Check if user can login
    can_login, error = user.can_login()
    if not can_login and error != _VERIFICATION_REQUIRED:
        # P2-11: a blocked account (suspended / locked / inactive) must not short-circuit
        # before the password hasher — otherwise its response is measurably faster than a
        # wrong-password attempt on an ACTIVE account, leaking account state by timing.
        # Burn an equalizing dummy verify before the 401.
        await _constant_time_dummy_verify(password_service, request_data.password)
        logger.warning("login_blocked", user_id=str(user.user_id), reason=error)
        await audit_login_refused("account_unavailable", action=_LOGIN, user_id=user.user_id)
        raise _invalid_credentials()

    # Verify password
    result = await password_service.verify_password_async(request_data.password, user.password_hash)
    if not result.is_valid:
        await user_service.record_login_attempt(user.user_id, success=False)
        await audit_wrong_password(
            user_repository, getattr(request.app.state.service, "step_up_guard", None), user.user_id, action=_LOGIN)
        raise _invalid_credentials()

    # Before anything is written: a refused login leaves no new hash, no reset counter and no session.
    if not can_login or not user.email_verified:
        if in_strict_environment():
            logger.warning("login_blocked", user_id=str(user.user_id), reason=_VERIFICATION_REQUIRED)
            background_tasks.add_task(_send_new_verification_email, user_service, user)
            await audit_login_refused("email_not_verified", action=_LOGIN, user_id=user.user_id)
            # FastAPI drops the background work of a raised error, so the app's own answer to it is returned instead.
            answer: Response = await request.app.exception_handlers[StarletteHTTPException](
                request, _invalid_credentials())
            return answer
        logger.warning("login_without_verification", user_id=str(user.user_id),
                       hint="Allowed outside staging and production only")

    # Update password hash if migration needed
    password_hash = user.password_hash
    if result.needs_rehash and result.new_hash:
        # Not written if the password or the account changed since the read; the next login migrates it.
        try:
            migrated = await user_repository.replace_password_hash(
                user.user_id, old_hash=password_hash, new_hash=result.new_hash,
            )
        except Exception as e:
            # Not a reason to refuse the right password. If the hash was stored after all, the re-read below sees it.
            logger.error("password_migration_failed", user_id=str(user.user_id), error_type=type(e).__name__)
            migrated = False
        if migrated:
            password_hash = result.new_hash
            logger.info("password_migrated", user_id=str(user.user_id), algorithm=result.algorithm_used.value)

    async with audited_sign_in(user.user_id, action=_LOGIN) as sign_in:
        # The password may have changed while the verify waited for its thread; then nothing more is written.
        password_hash = await _hash_of_password_now(
            user_repository, password_service, user.user_id, request_data.password, password_hash,
        )
        if password_hash is None:
            logger.warning("login_refused_account_changed", user_id=str(user.user_id))
            await audit_login_refused("bad_password", action=_LOGIN, user_id=user.user_id)
            raise _invalid_credentials()

        # Record successful login; refused if the account was locked, suspended or deleted since the check above, or if
        # the store failed. The answer is that of a wrong password: a 503 here would confirm the password.
        if not await user_service.record_login_attempt(user.user_id, success=True):
            await audit_login_refused("account_unavailable", action=_LOGIN, user_id=user.user_id)
            raise _invalid_credentials()

        # The token of the step names the hash that was just checked, so that it dies with the password.
        proven = user.model_copy(update={"password_hash": password_hash})
        step = await step_up(request.app.state.service, proven, amr=("pwd",), operation="login")
        if step is not None:
            await audit_step(step, AuditEventType.AUTH_LOGIN_FAILED, action=_LOGIN, user_id=user.user_id, amr=("pwd",))
            return step

        # Create session
        with identity_backend_or_503("login", user_id=user.user_id):
            sign_in.session_begun = True
            session = await open_session(
                session_manager, user,
                action=_LOGIN,
                ip_address=request_ip(request),
                user_agent=request.headers.get("user-agent"),
            )
        sign_in.session_id = session.session_id

        # A password change or a deletion stores itself first and then ends every session. One that did both before this
        # session existed is seen here; one that is stored after this read ends this session too.
        if await _changed_since_verified(user_repository, user.user_id, password_hash):
            logger.warning("login_refused_account_changed", user_id=str(user.user_id))
            try:
                await session_manager.revoke_session(session.session_id)
            except Exception as e:
                logger.error("login_session_revoke_failed", user_id=str(user.user_id), error_type=type(e).__name__)
            sign_in.row_begun = True
            await audit_login_refused("account_unavailable", action=_LOGIN, user_id=user.user_id)
            raise _invalid_credentials()

        # The same for a second factor: turning it on ends every session of before.
        step = await step_up_since(
            request.app.state.service, proven, session.session_id, amr=("pwd",), operation="login")
        if step is not None:
            sign_in.row_begun = True
            await audit_step(step, AuditEventType.AUTH_LOGIN_FAILED, action=_LOGIN, user_id=user.user_id, amr=("pwd",))
            return step

        # Generate tokens
        token_pair = await issue_token_pair(
            jwt_service, user_service, user,
            session_id=session.session_id,
            amr=("pwd",),
            not_after=session_manager.ends_at(session),
        )

    # Increment stats
    request.app.state.service.increment_stat("logins")

    logger.info("user_logged_in", user_id=str(user.user_id), email=_mask_email(user.email))
    await audit_auth_event(AuditEventType.AUTH_LOGIN_SUCCEEDED, outcome=AuditOutcome.SUCCESS, action=_LOGIN,
                           user_id=user.user_id, session_id=session.session_id, amr=("pwd",), mfa=False)

    return TokenResponse(
        access_token=token_pair.access_token,
        refresh_token=token_pair.refresh_token,
        token_type=token_pair.token_type,
        expires_in=token_pair.expires_in,
    )


@router.post(
    "/auth/refresh",
    response_model=TokenResponse,
    dependencies=[Depends(no_store)],
    tags=["Authentication"],
)
async def refresh_token(
    request_data: RefreshRequest,
    request: Request,
    jwt_service: JWTService = Depends(get_jwt_service),
    session_manager: SessionManager = Depends(get_session_manager),
    session_revoker: SessionRevoker = Depends(get_session_revoker),
    rotation_store: RefreshRotationStore = Depends(get_rotation_store),
    user_repository: UserRepository = Depends(get_user_repository),
    user_service: UserService = Depends(get_user_service),
) -> TokenResponse:
    """
    Refresh access token using refresh token.

    Returns new access token without requiring re-authentication.
    The token names its session, and only that session, still live and not revoked, lets it mint new tokens
    (MVP-212). The new pair keeps the session and the sign-in method.

    The account and its consents are read again, and the new pair carries the address, role, locale and consent claim of
    now. An account that is not usable any more loses the session (MVP-330). A successful refresh gives the session its
    full time again, but never past the absolute limit counted from the sign-in (MVP-214).

    A refresh token is used up last, once nothing else can refuse it (MVP-224). The same token again within
    ``REFRESH_GRACE_SECONDS`` is a client that lost the answer: it gets the same child again. Later it is a reuse, which
    ends this session, and only this one.
    """
    try:
        # Verify refresh token and get payload
        with identity_backend_or_503("refresh"):
            payload = await jwt_service.verify_token(
                request_data.refresh_token,
                expected_type=TokenType.REFRESH,
            )
    except TokenExpiredError as e:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=token_error_message(e))
    except SessionRevokedError:
        raise _session_expired() from None
    except TokenTypeMismatch:
        # Nothing is ended: an access token, revoked or not, is no sign of a stolen refresh token.
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"code": "INVALID_TOKEN_TYPE", "message": "A refresh token is required"},
        ) from None
    except TokenRevokedError as e:
        # The token itself was revoked, yet somebody still uses it: a reuse as well. verify_token raises this only after
        # the signature and the type, so the claims are genuine and nobody can end another user's session with it.
        claims = jwt_service.decode_token_unsafe(request_data.refresh_token) or {}
        if not claims.get("sid"):
            raise _invalid_token() from e
        raise await _refuse_reused_token(session_revoker, UUID(claims["sid"]), UUID(claims["user_id"])) from e
    except TokenInvalidError as e:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=token_error_message(e))

    session_id = payload.session_id
    if session_id is None or not payload.jti or payload.expires_at is None:
        # Without a session (minted before MVP-212) no logout could end what it would mint; without an id or an expiry
        # its use could not be remembered.
        logger.warning("token_refresh_denied_missing_claim", user_id=str(payload.user_id))
        raise _invalid_token()

    async with audited_refresh(payload.user_id, action=_REFRESH) as refresh:
        try:
            with identity_backend_or_503("refresh", user_id=payload.user_id):
                with identity_backend("session_check"):
                    session = await session_manager.get_session(session_id)
                if session is None:
                    raise await _refuse_ended_session(session_revoker, session_id, payload.user_id)

                # The token's own claims are no fallback: they can be as old as the refresh token's lifetime.
                with identity_backend("account_read"):
                    user = await user_repository.get_by_id(payload.user_id)
                can_refresh, reason = user.can_refresh() if user else (False, "Account not found")
                if not can_refresh and (reason != _VERIFICATION_REQUIRED or in_strict_environment()):
                    logger.warning(
                        "token_refresh_denied_account_unavailable", user_id=str(payload.user_id), reason=reason)
                    await _end_session(
                        session_revoker, session_id, payload.user_id, reason="account_unavailable", action=_REFRESH)
                    raise _account_unavailable()

                # A logout or a password change since the check above has ended the session; it must stay ended.
                refresh.extended = True
                with identity_backend("session_extend"):
                    extended = await session_manager.update_activity(session_id)
                if not extended:
                    refresh.extended = False
                    raise await _refuse_ended_session(session_revoker, session_id, payload.user_id)

                # This token can be the first of two copies: a retry mints the second up to one grace later. The use is
                # remembered until that one is dead too; the second grace covers a slow request. No copy outlives the
                # session.
                ends_at = session_manager.ends_at(session)
                refresh.token_used = True
                with identity_backend("refresh_rotation"):
                    outcome = await rotation_store.consume(
                        payload.jti,
                        expires_at=min(payload.expires_at + timedelta(seconds=2 * REFRESH_GRACE_SECONDS), ends_at),
                        child_jti=str(uuid4()),
                    )
        except TokenExpiredError as e:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=token_error_message(e))

        if outcome.kind == "reuse":
            refresh.extended = refresh.token_used = False  # the end of the session has its own row
            raise await _refuse_reused_token(session_revoker, session_id, payload.user_id)

        # Generate new token pair
        token_pair = await issue_token_pair(
            jwt_service, user_service, user,
            session_id=session_id,
            amr=payload.amr,
            mfa=payload.mfa,
            refresh_jti=outcome.child_jti,
            not_after=ends_at,
        )

    # Increment stats
    request.app.state.service.increment_stat("token_refreshes")

    logger.info("token_refreshed", user_id=str(payload.user_id), rotation=outcome.kind)
    await audit_auth_event(AuditEventType.AUTH_TOKEN_REFRESHED, outcome=AuditOutcome.SUCCESS, action=_REFRESH,
                           user_id=payload.user_id, session_id=session_id, amr=payload.amr, mfa=payload.mfa)

    return TokenResponse(
        access_token=token_pair.access_token,
        refresh_token=token_pair.refresh_token,
        token_type=token_pair.token_type,
        expires_in=token_pair.expires_in,
    )


@router.post(
    "/auth/reauth",
    response_model=ReauthResponse,
    dependencies=[Depends(no_store)],
    tags=["Authentication"],
)
async def reauth(
    request_data: ReauthRequest,
    request: Request,
    current_user: TokenPayload = Depends(get_current_user),
    jwt_service: JWTService = Depends(get_jwt_service),
    password_service: PasswordService = Depends(get_password_service),
    user_repository: UserRepository = Depends(get_user_repository),
    session_manager: SessionManager = Depends(get_session_manager),
    session_revoker: SessionRevoker = Depends(get_session_revoker),
    step_up_guard: StepUpGuard = Depends(get_step_up_guard),
) -> ReauthResponse:
    """
    Prove again who is asking, for one action that a stolen access token must not reach (MVP-229).

    The token holds for the caller's session and one purpose, for ``REAUTH_TOKEN_TTL_SECONDS``. Five wrong passwords
    within 15 minutes end the session. They do not count at the login: guessing here must not lock the owner out.

    An account that Google made has a password that nobody knows. There a Google sign-in of the last minutes counts as
    the proof; a refresh does not renew it. Neither that nor its refusal changes the count of wrong passwords.

    With a second factor only a code of it counts, or a recovery code (MVP-344): neither the password alone nor the Google
    sign-in alone would tell the owner from somebody who has the one and the stolen session. Wrong codes and wrong passwords
    share one count.
    """
    user_id, session_id = current_user.user_id, current_user.session_id
    if session_id is None:
        raise _invalid_token()

    with identity_backend_or_503("reauth", user_id=user_id):
        with identity_backend("account_read"):
            user = await user_repository.get_by_id(user_id)
        can_go_on, reason = user.can_refresh() if user else (False, "Account not found")
        if not can_go_on and (reason != _VERIFICATION_REQUIRED or in_strict_environment()):
            logger.warning("reauth_denied_account_unavailable", user_id=str(user_id), reason=reason)
            await _end_session(session_revoker, session_id, user_id, reason="account_unavailable", action=_REAUTH)
            raise _account_unavailable()

        service = mfa_service_of(request.app.state.service)
        if await service.has_confirmed_factor(user_id):
            if request_data.code is None:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail={"code": "MFA_CODE_REQUIRED", "message": "Enter a code of your authenticator app"},
                )
            if not await service.verify_any_code(user_id, request_data.code):
                await _refuse_wrong_proof(
                    step_up_guard, session_id, user_id, wrong_code(), action=_REAUTH, reason_code="reauth_failed")
            await step_up_guard.clear(session_id)
        elif request_data.code is not None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"code": "MFA_NOT_ENROLLED", "message": "This account has no second factor"},
            )

        elif request_data.password is None:
            if "google" not in current_user.amr:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail={"code": "PASSWORD_REQUIRED", "message": "Enter your password"},
                )
            with identity_backend("session_check"):
                session = await session_manager.get_session(session_id)
            fresh_for = timedelta(seconds=REAUTH_TOKEN_TTL_SECONDS)
            if session is None or datetime.now(timezone.utc) - session.created_at > fresh_for:
                await audit_login_refused("reauth_refused", action=_REAUTH, user_id=user_id, session_id=session_id)
                raise _reauth_required("Sign in with Google again, then try again")
        else:
            result = await password_service.verify_password_async(request_data.password, user.password_hash)
            if not result.is_valid:
                await _refuse_wrong_proof(step_up_guard, session_id, user_id, HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail={"code": "INVALID_CREDENTIALS", "message": "Wrong password"},
                ), action=_REAUTH, reason_code="reauth_failed")
            await step_up_guard.clear(session_id)

    logger.info("reauth_succeeded", user_id=str(user_id), session_id=str(session_id), purpose=request_data.purpose)
    return ReauthResponse(
        reauth_token=jwt_service.create_reauth_token(user_id, session_id, request_data.purpose),
        expires_in=REAUTH_TOKEN_TTL_SECONDS,
    )


async def _refuse_wrong_proof(
    step_up_guard: StepUpGuard, session_id: UUID, user_id: UUID, refusal: HTTPException, *, action: str, reason_code: str,
) -> NoReturn:
    """Count a wrong password or code of a reauth or a password change and raise ``refusal``, or the end of the session if it
    was the last one. ``action`` and ``reason_code`` are those of the audit row."""
    ended: AuditOutcome | None = None  # None: the session goes on
    try:
        if await step_up_guard.record_failure(session_id):
            ended = AuditOutcome.SUCCESS
    except IdentityBackendUnavailable as e:
        if e.operation == "session_revocation":  # it may have ended half way
            ended = AuditOutcome.ERROR
        raise
    finally:  # the proof was wrong, whatever became of the count
        rows = [audit_login_refused(reason_code, action=action, user_id=user_id, session_id=session_id)]
        if ended is not None:
            rows.append(audit_auth_event(
                AuditEventType.AUTH_TOKEN_REVOKED, outcome=ended, action=action, user_id=user_id,
                reason_code="stepup_failures", session_id=session_id))
        await audit_together(*rows)
    if ended is not None:
        logger.warning("reauth_session_ended", user_id=str(user_id), session_id=str(session_id), route=action)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"code": "SESSION_REVOKED",
                    "message": "Too many wrong attempts. This session was ended, please log in again."},
        )
    logger.warning("reauth_failed", user_id=str(user_id), session_id=str(session_id), route=action)
    raise refusal


@router.post(
    "/auth/logout",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["Authentication"],
)
async def logout(
    request: Request,
    current_user: TokenPayload = Depends(get_current_user),
    session_revoker: SessionRevoker = Depends(get_session_revoker),
    authorization: str | None = Header(None),
) -> None:
    """
    Logout: end the session of the presented access token AND blacklist that token.

    The user's other sessions go on. A token from before MVP-212 names no session, so it ends all of them.

    REV-08: revoking sessions alone left the bearer access token valid until its
    natural expiry (~15 min). Blacklisting its JTI makes it rejected immediately.
    """
    with identity_backend_or_503("logout", user_id=current_user.user_id):
        outcome = AuditOutcome.ERROR  # a revocation that fails may have ended the session half way
        try:
            if current_user.session_id is None:
                await session_revoker.revoke_all(current_user.user_id, reason="logout")
            else:
                await session_revoker.revoke_session(current_user.session_id, reason="logout")
            outcome = AuditOutcome.SUCCESS
            if authorization:
                try:
                    jwt_service = get_jwt_service(request)
                    token = jwt_service.extract_token_from_header(authorization)
                    await jwt_service.revoke_token(token)
                except IdentityBackendUnavailable:
                    raise
                except Exception as e:
                    logger.warning("logout_token_blacklist_failed", error_type=type(e).__name__)
        finally:  # after a failure the token may not be able to repeat the logout
            await audit_together(audit_auth_event(
                AuditEventType.AUTH_LOGOUT, outcome=outcome, action=_LOGOUT, user_id=current_user.user_id,
                session_id=current_user.session_id))
    logger.info("user_logged_out", user_id=str(current_user.user_id))
    return None


def _as_uuid(value: Any) -> UUID | None:
    """The id in a claim of a token, or None for what is none."""
    try:
        return UUID(value)
    except (TypeError, ValueError, AttributeError):
        return None


async def _audit_revoked_token(claims: dict[str, Any], outcome: AuditOutcome) -> None:
    """Write the row of a token that was revoked just now, or may have been. An expired one needed no revocation."""
    if claims.get("exp", 0) <= time.time():
        return

    await audit_auth_event(
        AuditEventType.AUTH_TOKEN_REVOKED, outcome=outcome, action=_REVOKE_TOKEN,
        user_id=_as_uuid(claims.get("sub")), reason_code="user_revoke", session_id=_as_uuid(claims.get("sid")))


@router.post(
    "/auth/revoke-token",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["Authentication"],
)
async def revoke_token(
    request: Request,
    authorization: str = Header(...),
) -> None:
    """
    Revoke the current access token.

    Adds the token's JTI to the blacklist so it will be rejected on subsequent
    requests even before natural expiry. Useful for forced logout or token compromise.
    """
    jwt_service = get_jwt_service(request)
    try:
        token = jwt_service.extract_token_from_header(authorization)
        with identity_backend_or_503("revoke_token"):
            try:
                await jwt_service.revoke_token(token)
            except IdentityBackendUnavailable:
                await _audit_revoked_token(jwt_service.decode_token_unsafe(token) or {}, AuditOutcome.ERROR)
                raise
            except asyncio.CancelledError:
                # revoke_token waits for nothing but the store, so the token was verified and may be revoked (WS-14.F6).
                claims = jwt_service.decode_token_unsafe(token) or {}
                await audit_unanswered(AuditEventType.AUTH_TOKEN_REVOKED, action=_REVOKE_TOKEN,
                                       user_id=_as_uuid(claims.get("sub")), reason_code=CANCELLED)
                raise
    except (TokenExpiredError, TokenInvalidError) as e:
        # W142-SEC-1: no app-level token-error handler exists (IF-01), so map it here.
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=token_error_message(e),
            headers={"WWW-Authenticate": "Bearer"},
        )
    logger.info("token_revoked_via_api")
    # revoke_token verifies the signature before it asks the store, so the claims are genuine, above too.
    await _audit_revoked_token(jwt_service.decode_token_unsafe(token) or {}, AuditOutcome.SUCCESS)


@router.post(
    "/users/me/password",
    status_code=status.HTTP_204_NO_CONTENT,
    response_model=None,
    responses={status.HTTP_200_OK: {"model": PasswordChangeResponse, "description": "Changed; Google has to be linked again"}},
    tags=["Users"],
)
async def change_password(
    request_data: PasswordChangeRequest,
    request: Request,
    current_user: TokenPayload = Depends(get_current_user),
    password_service: PasswordService = Depends(get_password_service),
    user_repository: UserRepository = Depends(get_user_repository),
    session_revoker: SessionRevoker = Depends(get_session_revoker),
    step_up_guard: StepUpGuard = Depends(get_step_up_guard),
    reset_store: PasswordResetTokenStore = Depends(get_password_reset_store),
    oauth_accounts: OAuthAccountRepository = Depends(get_oauth_account_repository),
) -> Response | None:
    """Change current user's password and end every session, this one included, and every link to a Google account.

    The links go in the transaction that stores the password: somebody else may have made one, and it signs in without the
    password (WS-08.F5). The answer is 204, or 200 with ``google_link_removed`` when there was one.

    The current password is checked before anything else is done with the new one. Five wrong ones within 15 minutes end the
    session, counted together with those of ``reauth`` (MVP-226). They do not lock the account: guessing with a stolen access
    token must not lock the owner out.

    After a 503 that says that the password was changed some sessions may be left. The same request, sent again, ends them.
    Its ``current_password`` is wrong by then and its ``new_password`` is the password, so a wrong ``current_password`` counts
    only if ``new_password`` is not the password either. Without that count ``new_password`` could be used for guessing.

    A reset link that is out ends first, so that it cannot undo the change. If the change is then refused, the user asks for a
    new link. The same call keeps what a link to a Google account proves for the second factor (WS-08.F6).
    """
    user_id, session_id = current_user.user_id, current_user.session_id
    if session_id is None:
        raise _invalid_token()  # nobody could count its guesses

    with identity_backend_or_503("password_change", user_id=user_id):
        with identity_backend("account_read"):
            user = await user_repository.get_by_id(user_id)
        if user is None:
            raise _password_not_changed()
        already_changed = False
        if not (await password_service.verify_password_async(request_data.current_password, user.password_hash)).is_valid:
            with identity_backend("account_read"):
                already_changed = await _is_password_now(
                    user_repository, password_service, user_id, request_data.new_password)
            if not already_changed:
                await _refuse_wrong_proof(step_up_guard, session_id, user_id, HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail={"code": "INVALID_PASSWORD", "message": "Current password is incorrect"},
                ), action=_CHANGE_PASSWORD, reason_code="bad_password")
        await step_up_guard.clear(session_id)
        if not already_changed:
            new_hash = await password_service.hash_password_async(request_data.new_password)
            with identity_backend("password_reset_store"):
                await reset_store.revoke(user_id)

    links: int | None = 0
    if not already_changed:
        unconfirmed = None
        try:
            links = await user_repository.change_password(
                user_id, old_hash=user.password_hash, new_hash=new_hash, oauth_account_repository=oauth_accounts)
        except asyncio.CancelledError:  # the same row as UserService.change_password (WS-13.F6)
            await UserService._audit_cancelled(
                AuditEventType.AUTH_PASSWORD_CHANGED, "change_password", user_id, stores="oauth_accounts")
            raise
        except Exception as e:
            logger.error("password_change_failed", user_id=str(user_id), error_type=type(e).__name__)
            links, unconfirmed = None, {"stores": "oauth_accounts"}  # no number: the links may be gone (WS-08.F4)
        if links is None:
            logger.warning("password_change_refused", user_id=str(user_id))
            # The store failed, and the password may be changed all the same; or the account was suspended, erased or got
            # another password since it was read. Whoever asked had a token of it and its password (WS-13.F5).
            await audit_runtime.bounded(audit_auth_event(
                AuditEventType.AUTH_PASSWORD_CHANGED, outcome=AuditOutcome.ERROR, action=_CHANGE_PASSWORD,
                user_id=user_id, reason_code="password_change_unavailable", session_id=session_id, extra=unconfirmed))
            raise _password_not_changed()

    # Revoke all sessions
    try:
        with identity_backend_or_503(
            "password_change", user_id=user_id,
            message="Your password was changed, but your devices could not be logged out. Please try again later."
                    f"{removed_links_hint(links)}",
        ):
            await session_revoker.revoke_all(user_id, reason="password_change", caller=session_id)
    finally:  # the password is changed, whatever became of the sessions
        await audit_together(audit_auth_event(
            AuditEventType.AUTH_PASSWORD_CHANGED, outcome=AuditOutcome.SUCCESS, action=_CHANGE_PASSWORD, user_id=user_id,
            reason_code="already_changed" if already_changed else None, session_id=session_id,
            extra=removed_links_details(links)))

    # Increment stats
    request.app.state.service.increment_stat("password_changes")

    logger.info("password_changed", user_id=str(user_id))
    return JSONResponse(PasswordChangeResponse().model_dump()) if links else None


def _password_not_changed() -> HTTPException:
    """The answer when the account or its password changed since it was read, or when the store failed."""
    return HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail={"code": "CHANGE_FAILED", "message": "Your password could not be changed"},
    )


@router.delete(
    "/users/me",
    response_model=AccountDeletionResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["Users"],
)
async def delete_current_user(
    request: Request,
    current_user: TokenPayload = Depends(get_current_user),
    jwt_service: JWTService = Depends(get_jwt_service),
    rotation_store: RefreshRotationStore = Depends(get_rotation_store),
    user_service: UserService = Depends(get_user_service),
    user_repository: UserRepository = Depends(get_user_repository),
    session_revoker: SessionRevoker = Depends(get_session_revoker),
    x_reauth_token: str | None = Header(None),
) -> AccountDeletionResponse:
    """Erase the current user's account at once and for good, and end every session.

    An access token alone is not enough (MVP-229): ``X-Reauth-Token`` must hold a token of ``reauth`` for this session and
    the purpose ``account_delete``. It is used up before anything is erased, so of parallel requests one goes on, and
    whoever wants to repeat a failed deletion signs in for it again. If its use cannot be recorded, nothing is erased.

    The sessions end once the account is gone, whatever the erasure answered: nobody could end them later. If that
    fails, the answer stays the same: the erasure cannot be repeated, and its id is the user's only receipt. A refresh
    of such a session is refused, because the account is read again there.

    Whoever is on call gets a 409 and stays: the crisis pages would go to nobody (WS-14.F7). An admin takes them off first.

    After a failed erasure the account is read again. If that fails too, the sessions end: an owner who still has the
    account can sign in again, also with Google, because the links to external accounts end only with the account.
    """
    user_id = current_user.user_id
    if not x_reauth_token or current_user.session_id is None:
        raise _reauth_required()
    try:
        with identity_backend_or_503("account_deletion", user_id=user_id):
            claim = await jwt_service.verify_reauth_token(
                x_reauth_token, user_id=user_id, session_id=current_user.session_id, purpose="account_delete",
            )
            with identity_backend("reauth_token_claim"):
                use = await rotation_store.consume(claim.jti, expires_at=claim.expires_at, child_jti=str(uuid4()))
    except ReauthPurposeMismatch:
        await audit_login_refused(
            "reauth_refused", action=_DELETE_ACCOUNT, user_id=user_id, session_id=current_user.session_id)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"code": "REAUTH_PURPOSE_MISMATCH", "message": "This confirmation was given for something else"},
        ) from None
    except (TokenExpiredError, TokenInvalidError) as e:
        logger.warning("account_deletion_refused", user_id=str(user_id), error_type=type(e).__name__)
        await audit_login_refused(
            "reauth_refused", action=_DELETE_ACCOUNT, user_id=user_id, session_id=current_user.session_id)
        raise _reauth_required() from None
    if use.kind != "rotate":
        logger.warning("account_deletion_refused", user_id=str(user_id), error_type="ReauthTokenUsed")
        await audit_login_refused(
            "reauth_refused", action=_DELETE_ACCOUNT, user_id=user_id, session_id=current_user.session_id)
        raise _reauth_required()

    result = await user_service.delete_user(user_id=user_id, reason="user_request")

    gone = result.success or await _is_account_gone(user_repository, user_id)
    if gone is not False:
        ended = AuditOutcome.SUCCESS
        try:
            await session_revoker.revoke_all(user_id, reason="account_deleted", caller=current_user.session_id)
        except IdentityBackendUnavailable as e:
            logger.error("erased_account_sessions_not_revoked", user_id=str(user_id), erased=result.success,
                         step=e.operation, error_type=e.error_type)
            ended = AuditOutcome.ERROR
        if not result.success or ended is AuditOutcome.ERROR:  # else the row of the deletion says it
            await audit_auth_event(AuditEventType.AUTH_TOKEN_REVOKED, outcome=ended, action=_DELETE_ACCOUNT,
                                   user_id=user_id, reason_code="account_deleted" if gone else "deletion_unconfirmed")

    if not result.success:
        if result.error_code == "ON_CALL":
            await audit_auth_event(
                AuditEventType.ACCOUNT_DELETED, outcome=AuditOutcome.DENIED, action=_DELETE_ACCOUNT, user_id=user_id,
                reason_code="on_call", session_id=current_user.session_id)
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={"code": "ON_CALL", "message": STILL_ON_CALL},
            )
        if result.error_code == "USER_NOT_FOUND":
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"code": "USER_NOT_FOUND", "message": "User not found"},
            )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "ERASURE_INCOMPLETE", "message": "Your account could not be deleted, try again later"},
        )

    logger.info("user_deleted_self", user_id=str(user_id))
    # ``UserService.delete_user`` writes a row of its own for every caller. Both have the id of the request.
    request_id = result.erasure_request_id
    await audit_auth_event(AuditEventType.ACCOUNT_DELETED, outcome=AuditOutcome.SUCCESS, action=_DELETE_ACCOUNT,
                           user_id=user_id, session_id=current_user.session_id,
                           extra=None if request_id is None else {"erasure_request_id": str(request_id)})
    return AccountDeletionResponse(erasure_request_id=result.erasure_request_id)


# --- Email Verification Endpoints ---


@router.post(
    "/auth/verify-email",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(_account_row_is_written)],
    tags=["Authentication"],
)
async def verify_email(
    request: Request,
    request_data: VerifyEmailRequest | None = None,
    user_id: UUID | None = None,
    token: Annotated[str | None, Query(min_length=1, max_length=512)] = None,
    user_service: UserService = Depends(get_user_service),
) -> None:
    """Verify user email address.

    Takes the token of the emailed link in a JSON body, or in the legacy ``?user_id=&token=`` query. The body wins.

    The audit row names the account only once its link was used: anybody can send a ``user_id``.
    """
    if request_data is not None:
        token = request_data.token
        user_id = request_data.user_id or user_id
    if token is None:
        raise RequestValidationError([{"type": "missing", "loc": ("body", "token"), "msg": "Field required"}])

    result = await user_service.verify_email(user_id, token)

    if not result.success:
        if result.error_code == "VERIFICATION_FAILED":
            # The store failed, so the link may still be good: calling it bad would lock the user out.
            await _audit_account_event(AuditOutcome.ERROR, action=_VERIFY_EMAIL, user_id=result.user_id,
                                       reason_code="email_verification_unavailable")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={"code": "VERIFICATION_UNAVAILABLE", "message": "Email verification is unavailable, try again later"},
            )
        await audit_runtime.bounded(
            audit_login_refused("email_verification_refused", action=_VERIFY_EMAIL, user_id=None))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "code": "INVALID_VERIFICATION_TOKEN",
                "message": "This verification link is invalid, expired or already used",
            },
        )

    # No mail follows, so the dependency alone writes the row, after the answer.
    request.state.account_row = {"outcome": AuditOutcome.SUCCESS, "action": _VERIFY_EMAIL, "reason_code": "email_verified",
                                 "user_id": result.user_id}
    logger.info("email_verified", user_id=str(user_id) if user_id else None)


@router.post(
    "/auth/resend-verification",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["Authentication"],
)
async def resend_verification(
    request_data: ResendVerificationRequest,
    user_service: UserService = Depends(get_user_service),
    background_tasks: BackgroundTasks = None,  # type: ignore[assignment]
) -> None:
    """Request a new verification email (UNAUTHENTICATED, enumeration-safe — REV-31).

    Always returns 204 regardless of whether the address is registered or already
    verified: no account-enumeration signal is leaked. This breaks the deadlock
    where an unverified production user (blocked from login until verified) could
    not reach the previously auth-gated resend path to obtain a fresh verification
    link if their initial email failed to send. Abuse (email bombing) is bounded by
    the API gateway rate limiter, not by requiring a login the user cannot perform.
    """
    # P2-4: per-account anti-email-bomb throttle. Over-budget requests for the same
    # address are dropped (no send) but STILL return 204 below — enumeration-safe. This
    # runs before the (branch-independent) work below, and itself does no account lookup,
    # so it does not reintroduce a timing oracle.
    send_allowed = _resend_email_allowed(request_data.email)

    # P2-5: run the lookup + email send OFF the synchronous request path so the
    # registered / unknown / already-verified branches all return with equal timing
    # (the branch-dependent DB read + notification call no longer happen before the
    # response). Falls back to inline await when no BackgroundTasks is injected (e.g.
    # direct unit-test invocation).
    if send_allowed:
        if background_tasks is not None:
            background_tasks.add_task(
                user_service.resend_verification_email_by_email, request_data.email
            )
        else:
            await user_service.resend_verification_email_by_email(request_data.email)
    # Enumeration-safe: log nothing that distinguishes registered/verified/unknown
    # addresses, and return 204 unconditionally. (The prior log referenced
    # current_user/token, removed when this endpoint became unauthenticated — it
    # raised NameError on every call, defeating the always-204 contract.)
    logger.info("resend_verification_requested")


# --- JWKS ---


jwks_router = APIRouter()


@jwks_router.get("/.well-known/jwks.json", tags=["Auth"], include_in_schema=False)
async def jwks(request: Request) -> dict[str, Any]:
    """Publish the RS256 public verification keyset (JWKS) for token validation (C.3).

    user-service is the token issuer, so it publishes its public keys here for external
    consumers (frontend, OAuth): those of the running token service, so the key that signs is
    always among them. Internal services load the same keyset from AUTH_PUBLIC_KEYS_JSON.
    Empty ({"keys": []}) while running in HS256 mode.
    """
    try:
        return request.app.state.service.jwt_service.jwks()
    except Exception as e:  # never let key config take down the endpoint
        logger.warning("jwks_unavailable", error_type=type(e).__name__)
        return {"keys": []}


# The single export. The OAuth router (REV-22) is always registered; its handlers config-gate
# themselves (404 when oauth_settings is None), so it is inert unless Google OAuth is set.
auth_router = APIRouter()
auth_router.include_router(router, prefix="/api/v1")
auth_router.include_router(oauth_router, prefix="/api/v1")
auth_router.include_router(mfa_router, prefix="/api/v1")
auth_router.include_router(password_reset_router, prefix="/api/v1")
auth_router.include_router(jwks_router)
