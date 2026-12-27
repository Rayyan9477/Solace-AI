"""
Solace-AI User Service - the second factor (MVP-344, D-08).

A TOTP code per RFC 6238: SHA-1, 30 seconds, 6 digits, one step either side. Ten recovery codes replace a lost phone.

A right password, or a Google sign-in, of an account with a confirmed factor gives no session: the answer is a challenge
with a short-lived ``mfa`` token, and ``POST /auth/mfa/verify`` turns that and a code into the session. A clinician or an
admin without a factor gets an ``mfa_enroll`` token instead. The factor is asked for on every way in (:func:`step_up`), and
a factor that cannot be looked up is an outage, never "no factor".

``POST /auth/mfa/recovery-codes`` replaces the recovery codes, for a session and a code. A factor that is lost for good is taken
off by an operator (``scripts/reset_mfa.py``); no route does that.

``api_auth`` and ``oauth`` import this module, so it imports them inside its handlers.

Architecture Layer: Presentation, with the service on top of ``MFARepository``
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import re
import secrets
import time
from collections.abc import AsyncIterator, Awaitable
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Annotated, Any, Literal, NoReturn
from uuid import UUID, uuid4

import pyotp
import structlog
from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from pydantic import BaseModel, Field, model_validator

from solace_security.audit import AuditEventType, AuditOutcome
from solace_security.auth import TokenBlacklist
from solace_security.phi_codec import get_phi_codec

from .api_deps import (
    TokenResponse,
    get_current_user,
    identity_backend_or_503,
    in_strict_environment,
    no_store,
)
from .auth import (
    CANCELLED,
    StepUpGuard,
    audit_auth_event,
    audit_login_refused,
    audit_together,
    audit_unanswered,
    audited_sign_in,
)
from .domain.entities import User
from .domain.value_objects import UserRole
from .infrastructure.jwt_service import (
    MFA_ENROLL_TOKEN_TTL_SECONDS,
    MFA_TOKEN_TTL_SECONDS,
    REAUTH_TOKEN_TTL_SECONDS,
    IdentityBackendUnavailable,
    JWTError,
    StepUpClaim,
    TokenExpiredError,
    TokenInvalidError,
    TokenPayload,
    TokenType,
    identity_backend,
    password_mark,
)
from .infrastructure.mfa_repository import CodeProof, MFARepository

logger = structlog.get_logger(__name__)

# D-08: these roles reach the data of other users, so they never sign in without a second factor.
MFA_ROLES = frozenset({UserRole.CLINICIAN, UserRole.ADMIN})

# Wrong codes for one token, and for one account whatever the token: whoever has the password gets a new token at each login.
MAX_TOKEN_ATTEMPTS = 5
MAX_ACCOUNT_ATTEMPTS = 10
ACCOUNT_WINDOW_SECONDS = 900

_SECRET_FIELD = "user_mfa_factors.secret"  # noqa: S105 - the codec's name of the column
_CODE = re.compile(r"[0-9]{6}")
_ISSUER = "Solace-AI"

RECOVERY_CODES = 10
_RECOVERY_ALPHABET = "abcdefghijkmnpqrstuvwxyz23456789"  # 5 bits each, without 0 1 l o, which look alike on paper

# The ``action`` of the audit rows (MVP-347).
_VERIFY = "POST /api/v1/auth/mfa/verify"
_START = "POST /api/v1/auth/mfa/enroll/start"
_CONFIRM = "POST /api/v1/auth/mfa/enroll/confirm"
_NEW_CODES = "POST /api/v1/auth/mfa/recovery-codes"

_FACTOR_CONFIRM = "mfa_factor_confirm"  # the write that turns a factor on
_CODES_REPLACE = "mfa_recovery_codes_replace"  # the write that ends the old recovery codes


class MFAAlreadyEnrolled(Exception):
    """The user has a confirmed factor. It is never replaced: whoever holds a session could take the account over."""


class MFAAccountEnded(LookupError):
    """The account ended before its factor was stored."""


class MFAFactorGone(Exception):
    """The factor was taken off while a sign-in with it was under way."""
    status_code = status.HTTP_401_UNAUTHORIZED  # for audited_sign_in: a refusal with its own row, and not an outage


class TOTPVerifier:
    """Checks a time-based code (RFC 6238) and says which time step it belongs to."""

    def __init__(self, *, period: int = 30, digits: int = 6, window: int = 1) -> None:
        self._period = period
        self._digits = digits
        self._window = window

    def matching_step(self, secret_b32: str, code: str, *, at: float | None = None) -> int | None:
        """The step whose code this is, of now and ``window`` steps either side; None for a wrong code.

        Every step is compared, so the time taken does not tell which one matched. The caller has to use the step up:
        without that a code works again for as long as it is in the window.
        """
        if _CODE.fullmatch(code) is None:
            return None
        now = int((time.time() if at is None else at) // self._period)
        totp = pyotp.TOTP(secret_b32, digits=self._digits, interval=self._period)
        found = None
        for step in range(now - self._window, now + self._window + 1):
            if hmac.compare_digest(totp.generate_otp(step), code):
                found = step
        return found


def hash_recovery_code(code: str) -> str:
    """What is stored of a recovery code. Capitals, spaces and the dash do not matter."""
    return hashlib.sha256(re.sub(r"[\s-]", "", code).lower().encode()).hexdigest()


def generate_recovery_codes(n: int = RECOVERY_CODES) -> list[str]:
    """New random codes of 50 bits, in the form ``xxxxx-xxxxx``."""
    drawn = ("".join(secrets.choice(_RECOVERY_ALPHABET) for _ in range(10)) for _ in range(n))
    return [f"{code[:5]}-{code[5:]}" for code in drawn]


@asynccontextmanager
async def _audited_if_cancelled(event_type: AuditEventType, *, action: str, user_id: UUID) -> AsyncIterator[None]:
    """Around the store call of a change of a factor, and nothing else: one that is cancelled may be stored, and the route,
    which writes every other row, cannot tell that it had begun (WS-13.F6)."""
    try:
        yield
    except asyncio.CancelledError:
        await audit_unanswered(event_type, action=action, user_id=user_id, reason_code=CANCELLED)
        raise


class MFAService:
    """The second factor of a user. A store that fails, or a secret that cannot be decrypted, raises
    ``IdentityBackendUnavailable``: neither may look like a wrong code or like an account without a factor."""

    def __init__(self, repository: MFARepository, *, codec: Any = None, verifier: TOTPVerifier | None = None) -> None:
        """``codec`` is the PHI codec; without one, that of the process is used when it is first needed."""
        self._repository = repository
        self._own_codec = codec
        self._verifier = verifier or TOTPVerifier()

    @property
    def _codec(self) -> Any:
        return self._own_codec or get_phi_codec()

    async def has_confirmed_factor(self, user_id: UUID) -> bool:
        """Whether the user has to give a code at sign-in."""
        with identity_backend("mfa_factor_read"):
            factor = await self._repository.get_factor(user_id)
        return factor is not None and factor.confirmed_at is not None

    async def verify_code(self, user_id: UUID, code: str) -> bool:
        """Check a code of the confirmed factor and use it up: of any number of requests with it, one gets True."""
        with identity_backend("mfa_factor_read"):
            factor = await self._repository.get_factor(user_id)
            if factor is None or factor.confirmed_at is None:
                return False
            secret = self._codec.decrypt(factor.secret_ciphertext, field=_SECRET_FIELD, owner_id=user_id)
        step = self._verifier.matching_step(secret, code)
        if step is None:
            return False
        with identity_backend("mfa_code_use"):
            return await self._repository.advance_last_used_step(user_id, step)

    async def consume_recovery_code(self, user_id: UUID, code: str) -> bool:
        """Use a recovery code up; True once for each code."""
        with identity_backend("mfa_recovery_code_use"):
            return await self._repository.consume_recovery_code(user_id, hash_recovery_code(code))

    async def verify_any_code(self, user_id: UUID, code: str) -> bool:
        """Use up whatever the user typed: six digits are a code of the app, anything else a recovery code."""
        if _CODE.fullmatch(code) is not None:
            return await self.verify_code(user_id, code)
        return await self.consume_recovery_code(user_id, code)

    async def begin_enrollment(self, user_id: UUID, account_label: str) -> tuple[str, str]:
        """Store a new pending factor. Returns its otpauth URI and its base32 secret, which are shown this once.

        Raises:
            MFAAlreadyEnrolled: There is a confirmed factor
            MFAAccountEnded: The account has ended
        """
        secret = pyotp.random_base32()
        with identity_backend("mfa_factor_store"):
            sealed = self._codec.encrypt(secret, field=_SECRET_FIELD, owner_id=user_id)
            stored = await self._repository.upsert_pending_factor(user_id, sealed, self._codec.active_key_id)
        if not stored:
            raise MFAAlreadyEnrolled if await self.has_confirmed_factor(user_id) else MFAAccountEnded
        return pyotp.TOTP(secret).provisioning_uri(name=account_label, issuer_name=_ISSUER), secret

    async def confirm_enrollment(self, user_id: UUID, code: str) -> list[str] | None:
        """Turn the pending factor on with a code of it. Returns the recovery codes, which are shown this once, or None
        when the code is wrong or no factor is pending.

        Raises:
            MFAAlreadyEnrolled: There is a confirmed factor
            IdentityBackendUnavailable: With the operation ``_FACTOR_CONFIRM`` the factor may be on all the same
        """
        with identity_backend("mfa_factor_read"):
            factor = await self._repository.get_factor(user_id)
        if factor is None:
            return None
        if factor.confirmed_at is not None:
            raise MFAAlreadyEnrolled
        with identity_backend("mfa_factor_read"):
            secret = self._codec.decrypt(factor.secret_ciphertext, field=_SECRET_FIELD, owner_id=user_id)
        step = self._verifier.matching_step(secret, code)
        if step is None:
            return None
        codes = generate_recovery_codes()
        async with _audited_if_cancelled(AuditEventType.AUTH_MFA_ENROLLED, action=_CONFIRM, user_id=user_id):
            with identity_backend(_FACTOR_CONFIRM):
                confirmed = await self._repository.confirm_factor(
                    user_id, step, [hash_recovery_code(one) for one in codes], secret_ciphertext=factor.secret_ciphertext)
        return codes if confirmed else None

    async def renew_recovery_codes(self, user_id: UUID, code: str) -> list[str] | None:
        """Replace every recovery code, with a code as in :meth:`verify_any_code`. Returns the new ones, which are shown this
        once, or None when the code is wrong or was used.

        The code is used up only together with the replacement: it can be the last recovery code of a user without a phone.

        Raises:
            IdentityBackendUnavailable: With the operation ``_CODES_REPLACE`` the old codes may be gone all the same
        """
        if _CODE.fullmatch(code) is None:
            proof = CodeProof(recovery_hash=hash_recovery_code(code))
        else:
            with identity_backend("mfa_factor_read"):
                factor = await self._repository.get_factor(user_id)
                if factor is None or factor.confirmed_at is None:
                    return None
                secret = self._codec.decrypt(factor.secret_ciphertext, field=_SECRET_FIELD, owner_id=user_id)
            step = self._verifier.matching_step(secret, code)
            if step is None:
                return None
            proof = CodeProof(step=step, secret_ciphertext=factor.secret_ciphertext)
        codes = generate_recovery_codes()
        async with _audited_if_cancelled(AuditEventType.SECURITY_EVENT, action=_NEW_CODES, user_id=user_id):
            with identity_backend(_CODES_REPLACE):
                replaced = await self._repository.replace_recovery_codes(
                    user_id, [hash_recovery_code(one) for one in codes], proof)
        return codes if replaced else None

    async def are_recovery_codes_current(self, user_id: UUID, codes: list[str]) -> bool:
        """Whether nobody has replaced these codes."""
        with identity_backend("mfa_recovery_code_read"):
            return await self._repository.has_recovery_code(user_id, hash_recovery_code(codes[0]))


# --- Request/Response Models ---


class MFAChallengeResponse(BaseModel):
    """The credential was right and the account has a second factor: ask for a code. There is no session yet."""
    mfa_required: Literal[True] = True
    mfa_token: str = Field(..., description="Goes to /auth/mfa/verify with the code")
    expires_in: int = Field(..., description="Expiry in seconds")


class MFAEnrollmentRequiredResponse(BaseModel):
    """The credential was right and the account may not sign in before it has a second factor. There is no session yet."""
    mfa_enrollment_required: Literal[True] = True
    enrollment_token: str = Field(..., description="Bearer token for /auth/mfa/enroll/start and /confirm")
    expires_in: int = Field(..., description="Expiry in seconds")


SignInResponse = TokenResponse | MFAChallengeResponse | MFAEnrollmentRequiredResponse


class MFAVerifyRequest(BaseModel):
    """The token of a challenge, with a code of the authenticator app or a recovery code."""
    mfa_token: str = Field(..., min_length=1, max_length=4096, description="The mfa_token of the login")
    code: str | None = Field(default=None, pattern=r"^[0-9]{6}$", description="Code of the authenticator app")
    recovery_code: str | None = Field(
        default=None, pattern=r"^[A-Za-z0-9 -]{1,32}$", description="One of the recovery codes")

    @model_validator(mode="after")
    def _exactly_one(self) -> MFAVerifyRequest:
        if (self.code is None) == (self.recovery_code is None):
            raise ValueError("Give a code or a recovery code")
        return self


class MFAEnrollmentStartResponse(BaseModel):
    """The new secret, for the authenticator app. It is shown this once."""
    otpauth_uri: str = Field(..., description="Show it as a QR code")
    secret: str = Field(..., description="The same secret in base32, to type in")


class MFAEnrollmentConfirmRequest(BaseModel):
    """The first code of the authenticator app."""
    code: str = Field(..., pattern=r"^[0-9]{6}$", description="Code of the authenticator app")


class MFAEnrollmentConfirmResponse(BaseModel):
    """The recovery codes, shown this once. With an enrollment token also the tokens of the new session, if it began."""
    recovery_codes: list[str] = Field(..., description="Each works once instead of a code")
    other_sessions_ended: Literal[False] | None = Field(
        default=None, description="false when the user's other sessions could not be ended, and otherwise not there")
    access_token: str | None = Field(default=None, description="JWT access token")
    refresh_token: str | None = Field(default=None, description="JWT refresh token")
    token_type: str | None = Field(default=None, description="Token type")
    expires_in: int | None = Field(default=None, description="Access token expiry in seconds")


class MFANewRecoveryCodesRequest(BaseModel):
    """The proof that the second factor is there. As at reauth, one field takes both kinds of code."""
    code: str = Field(..., min_length=1, max_length=64, description="Second-factor or recovery code")


class MFANewRecoveryCodesResponse(BaseModel):
    """The new recovery codes, shown this once. The old ones do not work any more."""
    recovery_codes: list[str] = Field(..., description="Each works once instead of a code")


# --- The step between the credential and the session ---


def mfa_service_of(svc: Any) -> MFAService:
    """The wired service; without one nobody can say who has a second factor, so that is an outage."""
    service = getattr(svc, "mfa_service", None)
    if service is None:
        raise IdentityBackendUnavailable("mfa_factor_read", "NotConfigured")
    return service


async def step_up(
    svc: Any, user: User, *, amr: tuple[str, ...], operation: str,
) -> MFAChallengeResponse | MFAEnrollmentRequiredResponse | None:
    """What a right credential gets instead of a session, or None when no second factor stands in the way.

    ``user`` holds the password hash that the credential was checked with: the token dies with it.

    Raises:
        HTTPException: 503 when nobody can say whether the account has a second factor
    """
    with identity_backend_or_503(operation, user_id=user.user_id):
        enrolled = await mfa_service_of(svc).has_confirmed_factor(user.user_id)
    if not enrolled and user.role not in MFA_ROLES:
        return None
    logger.info("second_factor_required", user_id=str(user.user_id), enrolled=enrolled)
    token_type = TokenType.MFA if enrolled else TokenType.MFA_ENROLL
    token = svc.jwt_service.create_step_up_token(user.user_id, token_type, amr, user.password_hash)
    if enrolled:
        return MFAChallengeResponse(mfa_token=token, expires_in=MFA_TOKEN_TTL_SECONDS)
    return MFAEnrollmentRequiredResponse(enrollment_token=token, expires_in=MFA_ENROLL_TOKEN_TTL_SECONDS)


async def step_up_since(
    svc: Any, user: User, session_id: UUID, *, amr: tuple[str, ...], operation: str,
) -> MFAChallengeResponse | MFAEnrollmentRequiredResponse | None:
    """Ask :func:`step_up` again once the session of a sign-in exists. A factor that was turned on since the first time
    has ended every session that it saw, and it may not have seen this one. A session that may not go on ends here.
    """
    goes_on = False
    try:
        step = await step_up(svc, user, amr=amr, operation=operation)
        goes_on = step is None
        return step
    finally:
        if not goes_on:
            try:
                await svc.session_manager.revoke_session(session_id)  # no token names it yet
            except Exception as e:
                logger.error("login_session_revoke_failed", user_id=str(user.user_id), error_type=type(e).__name__)


_STEP_UP_LIFE = {TokenType.MFA: MFA_TOKEN_TTL_SECONDS, TokenType.MFA_ENROLL: MFA_ENROLL_TOKEN_TTL_SECONDS}


def _issued_in(user_id: UUID, second: int) -> str:
    """The key in the revocation store of the user's step-up tokens that were issued in this second."""
    return f"mfa_step_up:{user_id}:{second}"


async def end_sign_ins_under_way(blacklist: TokenBlacklist, user_id: UUID) -> int:
    """Refuse every step-up token of the user that was issued up to now. For a reset of the factor: such a token needs no
    password any more, and could put a factor of somebody else on the account.

    A token carries whole seconds only, so one that is issued later in the current second is refused as well. The store
    knows keys but no times: there is one key for each second in which a token that still lives can have been issued.

    Returns:
        The current second, as a Unix time

    Raises:
        IdentityBackendUnavailable: The store failed; some tokens may still work
    """
    now, life = int(time.time()), max(_STEP_UP_LIFE.values())
    with identity_backend("step_up_token_revocation"):
        for second in range(now - life, now + 1):
            until = datetime.fromtimestamp(second + life + 1, tz=timezone.utc)
            await blacklist.add(_issued_in(user_id, second), until)
    return now


async def _was_ended(svc: Any, claim: StepUpClaim, token_type: TokenType) -> bool:
    """Whether :func:`end_sign_ins_under_way` has ended this token."""
    issued = int(claim.expires_at.timestamp()) - _STEP_UP_LIFE[token_type]
    with identity_backend("step_up_token_check"):
        return await svc.token_blacklist.is_blacklisted(_issued_in(claim.user_id, issued))


async def _require_factor_still_on(svc: Any, user_id: UUID, session_id: UUID | None, *, operation: str) -> None:
    """Look the factor up again once the session that it opened exists. A reset (``scripts/reset_mfa.py``) ends the sessions
    that it sees after the deletion, and it may not have seen this one. A session that may not go on ends here, as in
    :func:`step_up_since`.

    Raises:
        MFAFactorGone: There is no factor any more
        HTTPException: 503 when nobody can say
    """
    still_on = False
    try:
        with identity_backend_or_503(operation, user_id=user_id):
            still_on = await mfa_service_of(svc).has_confirmed_factor(user_id)
    finally:
        if not still_on:
            try:
                await svc.session_manager.revoke_session(session_id)  # nobody has its tokens yet
            except Exception as e:
                logger.error("login_session_revoke_failed", user_id=str(user_id), error_type=type(e).__name__)
    if not still_on:
        logger.warning("mfa_factor_gone_during_sign_in", user_id=str(user_id), operation=operation)
        raise MFAFactorGone


async def audit_step(
    step: MFAChallengeResponse | MFAEnrollmentRequiredResponse, event_type: AuditEventType, *, action: str, user_id: UUID,
    amr: tuple[str, ...],
) -> None:
    """Write the row of a right credential that got a step instead of a session. Its answer tells whoever tried it that
    it was right, and perhaps no other row follows."""
    await audit_auth_event(
        event_type, outcome=AuditOutcome.PARTIAL, action=action, user_id=user_id, amr=amr,
        reason_code="mfa_required" if isinstance(step, MFAChallengeResponse) else "mfa_enrollment_required")


def _token_refused() -> HTTPException:
    """The one answer to a step-up token that is not good (any more), whatever the reason."""
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail={"code": "MFA_TOKEN_INVALID", "message": "This sign-in has expired. Please log in again."},
    )


def wrong_code() -> HTTPException:
    """The answer to a code that does not fit, or does not fit any more."""
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail={"code": "MFA_INVALID", "message": "This code is wrong or was used already"},
    )


async def _audit_failure(
    reason_code: str, *, action: str, user_id: UUID | None, session_id: UUID | None = None, wrong: bool = False,
) -> None:
    """Write the one row of a second factor that was refused; ``wrong`` when a code was checked and did not fit."""
    await audit_auth_event(
        AuditEventType.AUTH_MFA_FAILED, outcome=AuditOutcome.FAILURE if wrong else AuditOutcome.DENIED, action=action,
        user_id=user_id, reason_code=reason_code, session_id=session_id)


async def _account_of_token(
    svc: Any, token: str, *, token_type: TokenType, operation: str, action: str,
) -> tuple[StepUpClaim, User]:
    """The claim of a step-up token and its account of now; 401 when either is not good any more."""
    from .oauth import _sign_in_allowed

    # Only for the row of an outage, and there is none before the signature and the type have been verified.
    named = (svc.jwt_service.decode_token_unsafe(token) or {}).get("sub")
    async with audited_sign_in(named, action=action):
        with identity_backend_or_503(operation):
            try:
                claim = await svc.jwt_service.verify_step_up_token(token, token_type=token_type)
            except TokenInvalidError:
                await _audit_failure("mfa_token_refused", action=action, user_id=None)
                raise _token_refused() from None
            ended = await _was_ended(svc, claim, token_type)
            with identity_backend("account_read"):
                user = await svc.user_repository.get_by_id(claim.user_id)
    if (ended or user is None or not _sign_in_allowed(user, claim.user_id)
            or not hmac.compare_digest(password_mark(user.password_hash), claim.password_mark)):
        await _audit_failure("mfa_token_refused", action=action, user_id=claim.user_id)
        raise _token_refused()
    return claim, user


async def _count_attempt(
    svc: Any, key: str, window_seconds: int, *, user_id: UUID, operation: str, action: str, session_id: UUID | None = None,
    account_too: bool = False,
) -> int:
    """Count an attempt before its code is looked at, so that parallel guesses cannot pass the limit.

    Returns its number, or 0 when the token or the session ``key`` has used its attempts up; the caller answers that.
    ``account_too`` counts it for the account as well: only where the password was right, or a stolen access token could
    lock the owner out.

    Raises:
        HTTPException: 429 MFA_LOCKED when the account has used up its own; 503 when nothing can be counted
    """
    counter = getattr(svc, "failure_counter", None)
    with identity_backend_or_503(operation, user_id=user_id), identity_backend("mfa_attempt_counter"):
        if counter is None:
            raise IdentityBackendUnavailable("mfa_attempt_counter", "NotConfigured")
        number = await counter.incr(key, window_seconds)
        spent = number > MAX_TOKEN_ATTEMPTS
        locked = (account_too and not spent
                  and await counter.incr(_account_key(user_id), ACCOUNT_WINDOW_SECONDS) > MAX_ACCOUNT_ATTEMPTS)
    if spent:
        await _audit_failure("mfa_attempts_used_up", action=action, user_id=user_id, session_id=session_id)
    if locked:
        logger.warning("second_factor_locked", user_id=str(user_id))
        await _audit_failure("mfa_locked", action=action, user_id=user_id, session_id=session_id)
        raise _locked()
    return 0 if spent else number


def _account_key(user_id: UUID) -> str:
    return f"mfa_fail:{user_id}"


def _locked() -> HTTPException:
    # The window ends at the latest by then: nothing counted in it makes it longer.
    return HTTPException(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        detail={"code": "MFA_LOCKED", "message": "Too many wrong codes. Please try again later."},
        headers={"Retry-After": str(ACCOUNT_WINDOW_SECONDS)},
    )


async def _consume(svc: Any, claim: StepUpClaim) -> bool:
    """Use the step-up token up; False when that was done before."""
    with identity_backend("mfa_token_claim"):
        try:
            use = await svc.rotation_store.consume(claim.jti, expires_at=claim.expires_at, child_jti=str(uuid4()))
        except TokenExpiredError:
            return False
    return use.kind == "rotate"


# --- Endpoints ---


mfa_router = APIRouter()


@mfa_router.post(
    "/auth/mfa/verify",
    response_model=TokenResponse,
    dependencies=[Depends(no_store)],
    tags=["Authentication"],
)
async def verify_second_factor(request_data: MFAVerifyRequest, request: Request) -> TokenResponse:
    """Answer the challenge of a sign-in with a code, and get the session and its tokens.

    The token allows ``MAX_TOKEN_ATTEMPTS`` attempts and works for one sign-in; the account allows
    ``MAX_ACCOUNT_ATTEMPTS`` in 15 minutes, whatever the token. A code works once, also for another token.
    """
    from .oauth import _sign_in

    svc = request.app.state.service
    claim, user = await _account_of_token(
        svc, request_data.mfa_token, token_type=TokenType.MFA, operation="mfa_verify", action=_VERIFY)
    user_id = user.user_id
    async with audited_sign_in(user_id, action=_VERIFY) as progress:
        if not await _count_attempt(
            svc, f"mfa_attempts:{claim.jti}", MFA_TOKEN_TTL_SECONDS, user_id=user_id, operation="mfa_verify",
            action=_VERIFY, account_too=True,
        ):
            raise _token_refused()

        with identity_backend_or_503("mfa_verify", user_id=user_id):
            if request_data.code is not None:
                right = await mfa_service_of(svc).verify_code(user_id, request_data.code)
            else:
                right = await mfa_service_of(svc).consume_recovery_code(user_id, request_data.recovery_code or "")
        if not right:
            logger.warning("second_factor_refused", user_id=str(user_id))
            await _audit_failure("bad_code" if request_data.code is not None else "bad_recovery_code",
                                 action=_VERIFY, user_id=user_id, wrong=True)
            raise wrong_code()

        with identity_backend_or_503("mfa_verify", user_id=user_id):
            with identity_backend("mfa_attempt_counter"):
                await svc.failure_counter.clear(_account_key(user_id))
            first_use = await _consume(svc, claim)
        if not first_use:
            await _audit_failure("mfa_token_refused", action=_VERIFY, user_id=user_id)
            raise _token_refused()
        answer = await _sign_in(
            svc, request, user, amr=(*claim.amr, "otp"), mfa=True, operation="mfa_verify", refused=_token_refused,
            action=_VERIFY, progress=progress, password_hash=user.password_hash,
            reason_code=None if request_data.code is not None else "recovery_code",
        )
        try:
            await _require_factor_still_on(svc, user_id, progress.session_id, operation="mfa_verify")
        except MFAFactorGone:
            await _audit_failure("mfa_token_refused", action=_VERIFY, user_id=user_id, session_id=progress.session_id)
            raise _token_refused() from None
    return answer


@dataclass(frozen=True)
class _Enrolling:
    """Who sets a factor up: with the enrollment token of a sign-in (``claim``), or in a session."""

    user: User
    claim: StepUpClaim | None = None
    session_id: UUID | None = None


async def _enrolling(
    request: Request, authorization: Annotated[str | None, Header()] = None,
) -> AsyncIterator[_Enrolling]:
    """Accept an enrollment token or an access token; 401 for anything else, also for one of an account that is gone,
    stopped or has another password now."""
    svc = request.app.state.service
    scheme, _, token = (authorization or "").partition(" ")
    # Only picks the check: each one verifies the token and its type itself.
    unverified = (svc.jwt_service.decode_token_unsafe(token.strip()) or {}) if scheme.lower() == "bearer" else {}
    if unverified.get("type") == TokenType.MFA_ENROLL.value:
        claim, user = await _account_of_token(
            svc, token.strip(), token_type=TokenType.MFA_ENROLL, operation="mfa_enroll",
            action=f"{request.method} {request.url.path}")
        yield _Enrolling(user, claim=claim)
        return

    from .api_auth import _account_unavailable

    async with asynccontextmanager(get_current_user)(request, authorization) as current:
        user = await _account_of_session(svc, current, operation="mfa_enroll")
        if user is None:
            raise _account_unavailable()
        yield _Enrolling(user, session_id=current.session_id)


async def _account_of_session(svc: Any, current: TokenPayload, *, operation: str) -> User | None:
    """The account of an access token, or None when it may not go on; 401 when the token names no session."""
    from .api_auth import _VERIFICATION_REQUIRED, _invalid_token

    if current.session_id is None:
        raise _invalid_token()
    with identity_backend_or_503(operation, user_id=current.user_id), identity_backend("account_read"):
        user = await svc.user_repository.get_by_id(current.user_id)
    can_go_on, reason = user.can_refresh() if user else (False, "Account not found")
    if not can_go_on and (reason != _VERIFICATION_REQUIRED or in_strict_environment()):
        logger.warning("mfa_denied_account_unavailable", user_id=str(current.user_id), operation=operation, reason=reason)
        return None
    return user


async def _require_fresh_proof(svc: Any, who: _Enrolling, reauth_token: str | None) -> None:
    """Refuse an access token alone, unless its session has just begun: whoever stole it could put a factor of their own
    on the account and shut the owner out. ``reauth_token`` is used up."""
    from .api_auth import _reauth_required

    user_id, session_id = who.user.user_id, who.session_id
    with identity_backend_or_503("mfa_enroll", user_id=user_id):
        with identity_backend("session_check"):
            session = await svc.session_manager.get_session(session_id)
        if session is None:
            raise _reauth_required()
        if datetime.now(timezone.utc) - session.created_at <= timedelta(seconds=REAUTH_TOKEN_TTL_SECONDS):
            return
        if not reauth_token:
            raise _reauth_required()
        try:
            proof = await svc.jwt_service.verify_reauth_token(
                reauth_token, user_id=user_id, session_id=session_id, purpose="sensitive")
            with identity_backend("reauth_token_claim"):
                use = await svc.rotation_store.consume(proof.jti, expires_at=proof.expires_at, child_jti=str(uuid4()))
            if use.kind == "rotate":
                return
        except IdentityBackendUnavailable:
            raise
        except JWTError as e:
            logger.warning("mfa_enrollment_refused", user_id=str(user_id), error_type=type(e).__name__)
    await audit_login_refused("reauth_refused", action=_START, user_id=user_id, session_id=session_id)
    raise _reauth_required()


def _outage_row(who: _Enrolling, *, action: str) -> Any:
    """With an enrollment token this is a step of a sign-in, so an outage in it leaves a row, as at ``/auth/mfa/verify``."""
    return nullcontext() if who.claim is None else audited_sign_in(who.user.user_id, action=action)


def _already_enrolled() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail={"code": "MFA_ALREADY_ENROLLED", "message": "This account has a second factor already"},
    )


@mfa_router.post(
    "/auth/mfa/enroll/start",
    response_model=MFAEnrollmentStartResponse,
    dependencies=[Depends(no_store)],
    tags=["Authentication"],
)
async def start_enrollment(
    request: Request, who: _Enrolling = Depends(_enrolling), x_reauth_token: str | None = Header(None),
) -> MFAEnrollmentStartResponse:
    """Make a new secret for the authenticator app. It does nothing until ``confirm``, and a new start replaces it.

    It takes the enrollment token of a sign-in, or an access token. An access token whose session is older than
    ``REAUTH_TOKEN_TTL_SECONDS`` also needs ``X-Reauth-Token`` of the purpose ``sensitive``.
    """
    from .api_auth import _account_unavailable

    svc, user = request.app.state.service, who.user
    if who.claim is None:
        await _require_fresh_proof(svc, who, x_reauth_token)
    async with _outage_row(who, action=_START):
        try:
            with identity_backend_or_503("mfa_enroll", user_id=user.user_id):
                uri, secret = await mfa_service_of(svc).begin_enrollment(user.user_id, user.email)
        except MFAAlreadyEnrolled:
            raise _already_enrolled() from None
        except MFAAccountEnded:
            raise _account_unavailable() from None
    logger.info("mfa_enrollment_started", user_id=str(user.user_id))
    return MFAEnrollmentStartResponse(otpauth_uri=uri, secret=secret)


@mfa_router.post(
    "/auth/mfa/enroll/confirm",
    response_model=MFAEnrollmentConfirmResponse,
    response_model_exclude_none=True,
    dependencies=[Depends(no_store)],
    tags=["Authentication"],
)
async def confirm_enrollment(
    request_data: MFAEnrollmentConfirmRequest, request: Request, who: _Enrolling = Depends(_enrolling),
) -> MFAEnrollmentConfirmResponse:
    """Turn the second factor on with a first code, and get the recovery codes. An enrollment token also starts the
    session that the sign-in was waiting for.

    Every other session of the user ends: it was opened with the first factor alone, perhaps by somebody else. An
    enrollment token, or a session, allows ``MAX_TOKEN_ATTEMPTS`` codes. When the store fails while it turns the factor on,
    nobody can say whether it is on: the other sessions end all the same, and the answer is 503.
    """
    svc, user, claim = request.app.state.service, who.user, who.claim
    user_id = user.user_id
    attempts_key = f"mfa_enroll_attempts:{claim.jti if claim else who.session_id}"
    async with _outage_row(who, action=_CONFIRM):
        try:
            with identity_backend_or_503("mfa_enroll", user_id=user_id):
                if await mfa_service_of(svc).has_confirmed_factor(user_id):
                    raise MFAAlreadyEnrolled  # there is no code to guess, so nothing is counted
            if not await _count_attempt(
                svc, attempts_key, MFA_ENROLL_TOKEN_TTL_SECONDS if claim else ACCOUNT_WINDOW_SECONDS, user_id=user_id,
                operation="mfa_enroll", action=_CONFIRM, session_id=who.session_id,
            ):
                raise _token_refused() if claim else _locked()
            with identity_backend_or_503("mfa_enroll", user_id=user_id):
                try:
                    codes = await mfa_service_of(svc).confirm_enrollment(user_id, request_data.code)
                except IdentityBackendUnavailable as e:
                    if e.operation == _FACTOR_CONFIRM:
                        # Now or never: if only the reply was lost, a second try ends at the 409 above.
                        await audit_together(audit_auth_event(
                            AuditEventType.AUTH_MFA_ENROLLED, outcome=AuditOutcome.ERROR, action=_CONFIRM, user_id=user_id,
                            session_id=who.session_id))
                        await _end_other_sessions(svc, user_id, keep=who.session_id)
                    raise
        except MFAAlreadyEnrolled:
            raise _already_enrolled() from None
    if codes is None:
        await _audit_failure("bad_code", action=_CONFIRM, user_id=user_id, session_id=who.session_id, wrong=True)
        raise wrong_code()

    logger.info("mfa_enrolled", user_id=str(user_id))
    await audit_auth_event(AuditEventType.AUTH_MFA_ENROLLED, outcome=AuditOutcome.SUCCESS, action=_CONFIRM,
                           user_id=user_id, session_id=who.session_id)
    # From here on nothing may fail the answer, unless the factor is gone: nobody can show these codes again.
    ended = await _end_other_sessions(svc, user_id, keep=who.session_id)
    tokens = None
    if claim is None:
        try:
            await svc.failure_counter.clear(attempts_key)  # it names the session, and would outlive the account
        except Exception as e:
            logger.warning("mfa_attempts_not_cleared", user_id=str(user_id), error_type=type(e).__name__)
    else:
        try:
            tokens = await _session_after_enrollment(svc, request, user, claim)
        except MFAFactorGone:
            raise _token_refused() from None
        except Exception as e:
            logger.error("mfa_enrolled_without_session", user_id=str(user_id), error_type=type(e).__name__)
    return MFAEnrollmentConfirmResponse(
        recovery_codes=codes, other_sessions_ended=None if ended else False, **(tokens.model_dump() if tokens else {}))


async def _end_other_sessions(svc: Any, user_id: UUID, *, keep: UUID | None) -> bool:
    """End the user's sessions but ``keep``, the one that turned the factor on. False if one may be left. Never raises."""
    def row(outcome: AuditOutcome) -> Awaitable[None]:
        return audit_auth_event(AuditEventType.AUTH_TOKEN_REVOKED, outcome=outcome, action=_CONFIRM, user_id=user_id,
                                reason_code="mfa_enrolled", extra={"count": live})

    failure, live = None, 0
    try:
        # Also those that ended just now, like SessionRevoker.revoke_all: their last access token may still be alive.
        sessions = [session for session in await svc.session_manager.get_user_sessions(user_id, active_only=False)
                    if session.session_id != keep]
        live = sum(session.is_active for session in sessions)
        # All at once, because the answer holds the recovery codes: a store that hangs is waited for only once.
        results = await asyncio.gather(
            *(svc.session_revoker.revoke_session(session.session_id, reason="mfa_enrolled") for session in sessions),
            return_exceptions=True)
        failure = next((result for result in results if isinstance(result, BaseException)), None)
    except asyncio.CancelledError:
        if live:  # some may have ended (WS-13.F6)
            await audit_together(row(AuditOutcome.ERROR))
        raise
    except Exception as e:
        failure = e
    if failure is not None:
        logger.error("mfa_enrolled_other_sessions_left", user_id=str(user_id), error_type=type(failure).__name__)
    if live or failure is not None:
        await row(AuditOutcome.SUCCESS if failure is None else AuditOutcome.ERROR)
    return failure is None


async def _session_after_enrollment(svc: Any, request: Request, user: User, claim: StepUpClaim) -> TokenResponse | None:
    """The tokens of the sign-in that the enrollment completed; None if its token was used before.

    Raises:
        MFAFactorGone: A reset took the new factor off again
    """
    from .oauth import _sign_in

    async with audited_sign_in(user.user_id, action=_CONFIRM) as progress:
        with identity_backend_or_503("mfa_enroll", user_id=user.user_id):
            if not await _consume(svc, claim):
                return None
        tokens = await _sign_in(
            svc, request, user, amr=(*claim.amr, "otp"), mfa=True, operation="mfa_enroll", refused=_token_refused,
            action=_CONFIRM, progress=progress, password_hash=user.password_hash,
        )
        try:
            await _require_factor_still_on(svc, user.user_id, progress.session_id, operation="mfa_enroll")
        except MFAFactorGone:
            await _audit_failure("mfa_token_refused", action=_CONFIRM, user_id=user.user_id, session_id=progress.session_id)
            raise
        return tokens


@mfa_router.post(
    "/auth/mfa/recovery-codes",
    response_model=MFANewRecoveryCodesResponse,
    dependencies=[Depends(no_store)],
    tags=["Authentication"],
)
async def renew_recovery_codes(
    request_data: MFANewRecoveryCodesRequest, request: Request, current: TokenPayload = Depends(get_current_user),
) -> MFANewRecoveryCodesResponse:
    """Replace the recovery codes: for a user whose codes are used, lost, or were never seen.

    It takes a session and a code of the app or a recovery code. The session alone is never enough: whoever stole it could
    make codes of their own and pass the second factor with them for good. The fifth wrong code within 15 minutes ends the
    session, counted together with the wrong codes and passwords of ``reauth``; the sign-in is not locked by them.
    """
    from .api_auth import _account_unavailable

    svc, user_id, session_id = request.app.state.service, current.user_id, current.session_id
    if await _account_of_session(svc, current, operation="mfa_recovery_codes") is None:
        await _audit_failure("account_unavailable", action=_NEW_CODES, user_id=user_id, session_id=session_id)
        raise _account_unavailable()
    with identity_backend_or_503("mfa_recovery_codes", user_id=user_id):
        enrolled = await mfa_service_of(svc).has_confirmed_factor(user_id)
    if not enrolled:  # there is no code to guess, so nothing is counted
        await _audit_failure("mfa_not_enrolled", action=_NEW_CODES, user_id=user_id, session_id=session_id)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "MFA_NOT_ENROLLED", "message": "This account has no second factor"},
        )

    attempts_key = StepUpGuard._key(session_id)  # one budget: with one for each route a stolen session could guess twice as often
    attempt = await _count_attempt(
        svc, attempts_key, ACCOUNT_WINDOW_SECONDS, user_id=user_id, operation="mfa_recovery_codes", action=_NEW_CODES,
        session_id=session_id)
    if not attempt:  # five others are being checked, could not be checked, or the session could not be ended
        raise _locked()
    with identity_backend_or_503("mfa_recovery_codes", user_id=user_id):
        try:
            codes = await mfa_service_of(svc).renew_recovery_codes(user_id, request_data.code)
        except IdentityBackendUnavailable as e:
            if e.operation == _CODES_REPLACE:
                await audit_together(_audit_new_codes(AuditOutcome.ERROR, user_id=user_id, session_id=session_id))
            raise
    if codes is None:
        logger.warning("recovery_codes_refused", user_id=str(user_id))
        await _audit_failure("bad_recovery_code" if _CODE.fullmatch(request_data.code) is None else "bad_code",
                             action=_NEW_CODES, user_id=user_id, session_id=session_id, wrong=True)
        if attempt >= MAX_TOKEN_ATTEMPTS:
            await _end_guessing_session(svc, user_id, session_id)
        raise wrong_code()

    logger.info("recovery_codes_replaced", user_id=str(user_id))
    await _audit_new_codes(AuditOutcome.SUCCESS, user_id=user_id, session_id=session_id)
    # From here on an outage may not fail the answer: the old codes are gone, and nobody can show these again.
    current_codes = True
    try:
        await svc.failure_counter.clear(attempts_key)
    except Exception as e:
        logger.warning("mfa_attempts_not_cleared", user_id=str(user_id), error_type=type(e).__name__)
    try:
        current_codes = await mfa_service_of(svc).are_recovery_codes_current(user_id, codes)  # last: see the 409
    except Exception as e:
        logger.warning("recovery_codes_not_checked", user_id=str(user_id), error_type=type(e).__name__)
    if not current_codes:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "RECOVERY_CODES_REPLACED", "message": "Newer recovery codes were made in the meantime"},
        )
    return MFANewRecoveryCodesResponse(recovery_codes=codes)


async def _end_guessing_session(svc: Any, user_id: UUID, session_id: UUID) -> NoReturn:
    """End the session as the fifth wrong code at ``reauth`` does. If it went on, whoever stole it could guess for as long as
    it lives: five codes in each window."""
    outcome = AuditOutcome.ERROR  # it may have ended half way
    try:
        with identity_backend_or_503("mfa_recovery_codes", user_id=user_id):
            await svc.session_revoker.revoke_session(session_id, reason="stepup_failures")
        outcome = AuditOutcome.SUCCESS
    finally:
        await audit_together(audit_auth_event(
            AuditEventType.AUTH_TOKEN_REVOKED, outcome=outcome, action=_NEW_CODES, user_id=user_id,
            reason_code="stepup_failures", session_id=session_id))
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail={"code": "SESSION_REVOKED",
                "message": "Too many wrong attempts. This session was ended, please log in again."},
    )


async def _audit_new_codes(outcome: AuditOutcome, *, user_id: UUID, session_id: UUID | None) -> None:
    # Not AUTH_MFA_ENROLLED: the factor stays the same one.
    await audit_auth_event(AuditEventType.SECURITY_EVENT, outcome=outcome, action=_NEW_CODES, user_id=user_id,
                           reason_code="recovery_codes_replaced", session_id=session_id)
