"""
Solace-AI User Service - REST API Endpoints.

Provides user profile, preferences, consent and clinician endpoints. The identity endpoints
live in ``api_auth`` and the shared dependencies and DTOs in ``api_deps`` (WS-14.3).
Uses repository pattern for data access.

Architecture Layer: Presentation
Principles: Clean API Design, Dependency Injection, DTOs
"""
from __future__ import annotations

import unicodedata
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import datetime
from functools import partial
from typing import Annotated, Literal, TypeVar
from urllib.parse import urlsplit
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, Field, field_validator
from starlette.responses import JSONResponse
import structlog

from solace_security import audit_runtime
from solace_security.audit import AuditEventType, AuditOutcome
from solace_security.authorization import SubjectAccessChecker
from solace_security.middleware import AuthenticatedUser, authorize_subject, require_mfa_for_roles, require_roles
from solace_security.middleware import get_current_user as get_principal

from .domain.entities import User, UserPreferences, normalize_locale
from .domain.value_objects import E164_NUMBER, ConsentType, PasswordPolicy, clean_display_name
from .domain.service import CLINICIAN_NOT_ACTIVE, PHONE_SET_BY_OPERATOR, UpdateUserResult, UserService
from .auth import SessionRevoker, audit_auth_event, audit_login_refused
from .infrastructure.jwt_service import TokenPayload
from .infrastructure.password_service import PasswordService
# Re-exported for importers of ``src.api`` (``oauth.py`` line 36 imports TokenResponse from here
# until WS-08 re-points it; tests import get_current_user).
from .api_deps import (  # noqa: F401
    TokenResponse,
    UserResponse,
    get_current_user,
    get_jwt_service,
    get_password_service,
    get_session_manager,
    get_session_revoker,
    get_user_repository,
    get_user_service,
    request_ip,
    request_user_agent,
    user_to_response,
)

logger = structlog.get_logger(__name__)
router = APIRouter()
R = TypeVar("R")

_ACCOUNT_SETUP = "POST /api/v1/users/account-setup"  # the ``action`` of its audit rows (MVP-347)
# D-08: next to ``require_roles("admin")`` on every admin route; it does not ask for the role itself.
_ADMIN_MFA = Depends(require_mfa_for_roles("admin"))


# --- Request/Response Models ---


class MyProfileResponse(UserResponse):
    """The profile for its owner. The phone number is in no other answer: a crisis page has it, with the person's consent."""
    phone_e164: str | None = Field(default=None, description="Phone number, E.164")


class UpdateProfileRequest(BaseModel):
    """Update profile request."""
    display_name: str | None = Field(default=None, max_length=100)
    timezone: str | None = Field(default=None)
    locale: str | None = Field(default=None)
    avatar_url: str | None = Field(default=None, max_length=500)
    bio: str | None = Field(default=None, max_length=500)
    phone_e164: str | None = Field(default=None, description="Phone number, E.164; an empty text removes it")

    @field_validator("phone_e164")
    @classmethod
    def _an_e164_number(cls, value: str | None) -> str | None:
        if value and not E164_NUMBER.fullmatch(value):
            raise ValueError("phone_e164 must be +, the country code and the number, digits only")
        return value

    # D-29: canonical ll or ll-CC, the form that chooses the crisis resources. None leaves the profile alone.
    @field_validator("locale")
    @classmethod
    def _canonical_locale(cls, value: str | None) -> str | None:
        return None if value is None else normalize_locale(value)

    @field_validator("display_name")
    @classmethod
    def _a_name(cls, value: str | None) -> str | None:
        return None if value is None else clean_display_name(value)

    # These rules, and the one for the name, are for new input only. The User entity is built from every stored row, so it must
    # not refuse a value that was stored before them. No message quotes the value.
    @field_validator("avatar_url")
    @classmethod
    def _plain_https_url(cls, value: str | None) -> str | None:
        # "" removes the picture: None means "leave unchanged".
        if value and not _is_plain_https_url(value):
            raise ValueError("avatar_url must be an absolute https URL without credentials, spaces or markup")
        return value

    @field_validator("bio")
    @classmethod
    def _plain_text_bio(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.replace("\r\n", "\n")
        if any(c in "<>" or (c not in "\n\t" and unicodedata.category(c) == "Cc") for c in value):
            raise ValueError("bio must be plain text without '<', '>' or control characters")
        return value


def _is_plain_https_url(value: str) -> bool:
    # Checked on the raw text first: urlsplit silently drops tabs, newlines and leading spaces.
    if any(c in '\\<>"' or c.isspace() or unicodedata.category(c) == "Cc" for c in value):
        return False
    try:
        parts = urlsplit(value)
        _ = parts.port  # raises for a port that is not a number in range
    except ValueError:
        return False
    return parts.scheme == "https" and bool(parts.hostname) and "@" not in parts.netloc


class PreferencesResponse(BaseModel):
    """User preferences response."""
    user_id: UUID = Field(..., description="User ID")
    notification_email: bool = Field(..., description="Email notifications")
    notification_sms: bool = Field(..., description="SMS notifications")
    notification_push: bool = Field(..., description="Push notifications")
    session_reminders: bool = Field(..., description="Session reminders")
    progress_updates: bool = Field(..., description="Progress updates")
    marketing_emails: bool = Field(..., description="Marketing emails")
    data_sharing_research: bool = Field(..., description="Research data sharing")
    data_sharing_improvement: bool = Field(..., description="Improvement data sharing")
    theme: str = Field(..., description="UI theme")
    language: str = Field(..., description="Language")
    accessibility_high_contrast: bool = Field(..., description="High contrast")
    accessibility_large_text: bool = Field(..., description="Large text")
    accessibility_screen_reader: bool = Field(..., description="Screen reader")


class UpdatePreferencesRequest(BaseModel):
    """Update preferences request."""
    notification_email: bool | None = None
    notification_sms: bool | None = None
    notification_push: bool | None = None
    session_reminders: bool | None = None
    progress_updates: bool | None = None
    marketing_emails: bool | None = None
    data_sharing_research: bool | None = None
    data_sharing_improvement: bool | None = None
    theme: str | None = None
    language: str | None = None
    accessibility_high_contrast: bool | None = None
    accessibility_large_text: bool | None = None
    accessibility_screen_reader: bool | None = None


class AccountSetupRequest(BaseModel):
    """Set the first password of a provisioned account."""
    token: str = Field(..., min_length=1, max_length=256, description="Token of the one-time set-password link")
    new_password: str = Field(..., max_length=128, description="New password")


class ConsentRequest(BaseModel):
    """Record consent request."""
    consent_type: str = Field(..., description="Type of consent")
    granted: bool = Field(..., description="Consent granted")
    version: str = Field(default="1.0", description="Consent version")


class ConsentResponse(BaseModel):
    """Consent record response."""
    consent_id: UUID = Field(..., description="Consent ID")
    user_id: UUID = Field(..., description="User ID")
    consent_type: str = Field(..., description="Consent type")
    granted: bool = Field(..., description="Consent granted")
    version: str = Field(..., description="Consent version")
    granted_at: datetime = Field(..., description="Grant timestamp")
    ip_address: str | None = Field(default=None, description="IP address")


class ServiceErasureResponse(BaseModel):
    """What one service reported about an erasure."""
    service_name: str = Field(..., description="Service name")
    status: Literal["complete", "pending"] = Field(..., description="Whether the service has reported")
    completed_at: datetime | None = Field(default=None, description="When the service finished")
    stores: dict[str, int] = Field(default_factory=dict, description="Erased rows per store")


class ErasureStatusResponse(BaseModel):
    """Status of an erasure request."""
    request_id: UUID = Field(..., description="Erasure request ID")
    user_id: UUID = Field(..., description="ID of the erased user")
    status: Literal["fanout", "complete"] = Field(..., description="complete once every service has reported")
    requested_at: datetime = Field(..., description="When the account was deleted")
    completed_at: datetime | None = Field(default=None, description="When the last service reported")
    services: list[ServiceErasureResponse] = Field(..., description="Every service that must report")


# --- Helper Functions ---

# Messages for the service error codes a client can act on; any other code gets the route's own fixed text.
_ERROR_MESSAGES = {
    "USER_NOT_FOUND": "User not found",
    "PHONE_SET_BY_OPERATOR": PHONE_SET_BY_OPERATOR,
    "INVALID_ROLE": "Only clinicians can be set on-call",
    "NOT_FOUND": "Clinician or patient not found",
    "CLINICIAN_NOT_ACTIVE": CLINICIAN_NOT_ACTIVE,
    "ASSIGNMENT_NOT_FOUND": "This patient is not assigned to this clinician",
    "INVALID_TOKEN": "This link is not valid, was already used or has expired",
}

# The rules of registration, which needs no special character.
_ACCOUNT_SETUP_PASSWORD_POLICY = PasswordPolicy(require_special=False)


def _error_detail(error_code: str | None, message: str) -> dict[str, str]:
    """The ``detail`` of a failed service result: its code and a fixed text, never ``result.error`` (MVP-327)."""
    return {
        "code": error_code or "UNKNOWN_ERROR",
        "message": _ERROR_MESSAGES.get(error_code or "", message),
    }


async def _audit_change(
    event_type: AuditEventType,
    action: str,
    *,
    actor_id: str,
    resource_type: str,
    resource_id: UUID | None,
    subject_user_id: UUID,
    details: dict[str, str | bool],
    unconfirmed: str | None = None,
) -> None:
    """Write the audit row of a stored change that a user made. A slow trail holds the answer back a second at most.

    ``unconfirmed`` is the reason code of a change that may be stored, although the store did not say so (WS-13.F6).
    """
    await audit_runtime.bounded(audit_runtime.audit(
        event_type, actor_id=actor_id, actor_type="user", action=action,
        outcome=AuditOutcome.SUCCESS if unconfirmed is None else AuditOutcome.ERROR,
        resource_type=resource_type, resource_id=None if resource_id is None else str(resource_id),
        subject_user_id=str(subject_user_id),
        details=details if unconfirmed is None else {**details, "reason_code": unconfirmed},
    ))


async def _or_audit(
    change: Awaitable[R], row: Callable[[], Awaitable[None]], *, unconfirmed: Callable[[R], bool] = lambda _result: False,
) -> R:
    """The result of ``change``. ``row`` is written first when the change may be stored without an answer: the call
    raised, the request was cancelled in it, or its result is ``unconfirmed``. Nothing later would tell (WS-13.F6)."""
    try:
        result = await change
    except BaseException:
        await row()
        raise
    if unconfirmed(result):
        await row()
    return result


def _on_call_unconfirmed(result: UpdateUserResult) -> bool:
    """Whether the store failed. The other errors say that nothing was changed."""
    return result.error_code == "UPDATE_FAILED"


async def _audit_refusal(
    request: Request, caller: AuthenticatedUser = Depends(get_principal),
) -> AsyncIterator[None]:
    """Dependency of an admin change: a 403 leaves a DENIED row, before the answer and for a second at most.

    It must come before ``_ADMIN_MFA``. The row names the actor as ``audit_phi_access`` does, and no patient: the caller may
    not touch their record. It is a write and not a change of the kind that ``_audit_change`` records.
    """
    try:
        yield
    except HTTPException as exc:
        if exc.status_code == status.HTTP_403_FORBIDDEN:
            route = request.scope["route"].path
            details: dict[str, str | int] = {"method": request.method, "route": route, "status_code": exc.status_code}
            via_service = (caller.via_service or caller.metadata.get("via_service")) if caller.is_service_token else None
            if via_service:
                details |= {"via_service": via_service, "on_behalf_of": caller.user_id}
            await audit_runtime.bounded(audit_runtime.audit(
                AuditEventType.PHI_WRITE, actor_id=via_service or caller.user_id,
                actor_type="service" if via_service else "user", action=f"{request.method} {route}",
                outcome=AuditOutcome.DENIED, resource_type="clinician",
                resource_id=audit_runtime.route_uuid(request.path_params.get("user_id")), subject_user_id=None,
                details=details))
        raise


# For a route whose handler writes the row of the change itself.
_ADMIN_CHANGE = [Depends(_audit_refusal), _ADMIN_MFA]


def _my_profile(user: User) -> MyProfileResponse:
    """The profile with what only its owner reads."""
    return MyProfileResponse(**user_to_response(user).model_dump(), phone_e164=user.phone_number)


def preferences_to_response(prefs: UserPreferences) -> PreferencesResponse:
    """Convert UserPreferences entity to PreferencesResponse DTO."""
    return PreferencesResponse(
        user_id=prefs.user_id,
        notification_email=prefs.notification_email,
        notification_sms=prefs.notification_sms,
        notification_push=prefs.notification_push,
        session_reminders=prefs.session_reminders,
        progress_updates=prefs.progress_updates,
        marketing_emails=prefs.marketing_emails,
        data_sharing_research=prefs.data_sharing_research,
        data_sharing_improvement=prefs.data_sharing_improvement,
        theme=prefs.theme,
        language=prefs.language,
        accessibility_high_contrast=prefs.accessibility_high_contrast,
        accessibility_large_text=prefs.accessibility_large_text,
        accessibility_screen_reader=prefs.accessibility_screen_reader,
    )


# --- User Profile Endpoints ---


@router.get(
    "/users/me",
    response_model=MyProfileResponse,
    tags=["Users"],
    dependencies=[Depends(audit_runtime.audit_phi_access("user_profile"))],
)
async def get_current_user_profile(
    current_user: TokenPayload = Depends(get_current_user),
    user_service: UserService = Depends(get_user_service),
) -> MyProfileResponse:
    """Get current user's profile."""
    user = await user_service.get_user(current_user.user_id)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found",
        )

    return _my_profile(user)


@router.put(
    "/users/me",
    response_model=MyProfileResponse,
    tags=["Users"],
    dependencies=[Depends(audit_runtime.audit_phi_access("user_profile"))],
)
async def update_current_user_profile(
    request_data: UpdateProfileRequest,
    current_user: TokenPayload = Depends(get_current_user),
    user_service: UserService = Depends(get_user_service),
) -> MyProfileResponse:
    """Update current user's profile."""
    updates = {k: v for k, v in request_data.model_dump().items() if v is not None}

    if "phone_e164" in updates:
        updates["phone_number"] = updates.pop("phone_e164")

    result = await user_service.update_user(current_user.user_id, **updates)

    if not result.success or not result.user:
        codes = {"USER_NOT_FOUND": status.HTTP_404_NOT_FOUND, "PHONE_SET_BY_OPERATOR": status.HTTP_403_FORBIDDEN}
        raise HTTPException(
            status_code=codes.get(result.error_code or "", status.HTTP_400_BAD_REQUEST),
            detail=_error_detail(result.error_code, "Profile update failed"),
        )

    logger.info("profile_updated", user_id=str(current_user.user_id), fields=list(updates.keys()))

    return _my_profile(result.user)


# --- Account Setup Endpoint ---


@router.post(
    "/users/account-setup",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["Users"],
)
async def complete_account_setup(
    request_data: AccountSetupRequest,
    user_service: UserService = Depends(get_user_service),
    password_service: PasswordService = Depends(get_password_service),
) -> None:
    """Set a provisioned account's password with its one-time link (no login: the token is the credential)."""
    # Checked first, so a refused password does not use the link up.
    acceptable, reason = _ACCOUNT_SETUP_PASSWORD_POLICY.validate_password(request_data.new_password)
    if not acceptable:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=_error_detail("WEAK_PASSWORD", reason or "Password is not acceptable"),
        )

    result = await user_service.complete_account_setup(
        request_data.token, await password_service.hash_password_async(request_data.new_password),
    )
    if result.success:
        row = audit_auth_event(AuditEventType.AUTH_PASSWORD_CHANGED, outcome=AuditOutcome.SUCCESS, action=_ACCOUNT_SETUP,
                               user_id=result.user_id, reason_code="account_setup")
    elif result.error_code == "INVALID_TOKEN":
        row = audit_login_refused("account_setup_refused", action=_ACCOUNT_SETUP, user_id=None)
    else:  # the password may be set all the same
        row = audit_auth_event(AuditEventType.AUTH_PASSWORD_CHANGED, outcome=AuditOutcome.ERROR, action=_ACCOUNT_SETUP,
                               user_id=None, reason_code="account_setup_unavailable")
    await audit_runtime.bounded(row)
    if not result.success:
        raise HTTPException(
            status_code=(status.HTTP_400_BAD_REQUEST if result.error_code == "INVALID_TOKEN"
                         else status.HTTP_500_INTERNAL_SERVER_ERROR),
            detail=_error_detail(result.error_code, "Account setup failed"),
        )


# --- Preferences Endpoints ---


@router.get(
    "/users/me/preferences",
    response_model=PreferencesResponse,
    tags=["Preferences"],
    dependencies=[Depends(audit_runtime.audit_phi_access("user_preferences"))],
)
async def get_preferences(
    current_user: TokenPayload = Depends(get_current_user),
    user_service: UserService = Depends(get_user_service),
) -> PreferencesResponse:
    """Get current user's preferences."""
    preferences = await user_service.get_preferences(current_user.user_id)
    if not preferences:
        # Create default preferences
        result = await user_service.update_preferences(current_user.user_id)
        preferences = result.preferences

    if not preferences:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Preferences not found",
        )

    return preferences_to_response(preferences)


@router.put(
    "/users/me/preferences",
    response_model=PreferencesResponse,
    tags=["Preferences"],
    dependencies=[Depends(audit_runtime.audit_phi_access("user_preferences"))],
)
async def update_preferences(
    request_data: UpdatePreferencesRequest,
    current_user: TokenPayload = Depends(get_current_user),
    user_service: UserService = Depends(get_user_service),
) -> PreferencesResponse:
    """Update current user's preferences."""
    updates = {k: v for k, v in request_data.model_dump().items() if v is not None}

    result = await user_service.update_preferences(current_user.user_id, **updates)

    if not result.success or not result.preferences:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=_error_detail(result.error_code, "Preferences update failed"),
        )

    logger.info("preferences_updated", user_id=str(current_user.user_id), fields=list(updates.keys()))

    return preferences_to_response(result.preferences)


# --- Consent Endpoints ---


@router.get(
    "/users/me/consent",
    response_model=list[ConsentResponse],
    tags=["Consent"],
    dependencies=[Depends(audit_runtime.audit_phi_access("consent_record"))],
)
async def get_consent_records(
    current_user: TokenPayload = Depends(get_current_user),
    user_service: UserService = Depends(get_user_service),
) -> list[ConsentResponse]:
    """Get current user's consent records."""
    records = await user_service.get_consent_records(current_user.user_id)
    return [
        ConsentResponse(
            consent_id=r.consent_id,
            user_id=r.user_id,
            consent_type=r.consent_type.value if hasattr(r.consent_type, 'value') else str(r.consent_type),
            granted=r.granted,
            version=r.version,
            granted_at=r.granted_at,
            ip_address=r.ip_address,
        )
        for r in records
    ]


@router.post(
    "/users/me/consent",
    response_model=ConsentResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Consent"],
)
async def record_consent(
    request_data: ConsentRequest,
    request: Request,
    current_user: TokenPayload = Depends(get_current_user),
    user_service: UserService = Depends(get_user_service),
    session_revoker: SessionRevoker = Depends(get_session_revoker),
) -> ConsentResponse:
    """Record a consent decision. Revoking a required consent ends every session of the user, this one too (MVP-100)."""
    # Parse and validate consent type
    try:
        consent_type = ConsentType(request_data.consent_type)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid consent type: {request_data.consent_type}. Valid types: {[t.value for t in ConsentType]}",
        )

    # Without the version, which is the caller's own text when a consent is revoked.
    unconfirmed = partial(
        _audit_change, AuditEventType.CONSENT_CHANGED, "POST /api/v1/users/me/consent",
        actor_id=str(current_user.user_id), resource_type="consent_record", resource_id=None,
        subject_user_id=current_user.user_id, unconfirmed="consent_unconfirmed",
        details={"consent_type": consent_type.value, "granted": request_data.granted})
    result = await _or_audit(user_service.record_consent(
        user_id=current_user.user_id,
        consent_type=consent_type,
        granted=request_data.granted,
        version=request_data.version,
        ip_address=request_ip(request),
        user_agent=request_user_agent(request),
    ), unconfirmed, unconfirmed=lambda result: result.unconfirmed)

    if not result.success or not result.consent:
        message = "Consent could not be recorded"
        if result.current_version:
            # In the message, because the error envelope of an edge service drops every other key.
            message = ("This is not the current version of the document. The current version is "
                       f"{result.current_version}. Read that version and accept it")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=_error_detail(result.error_code, message),
        )

    logger.info(
        "consent_recorded",
        user_id=str(current_user.user_id),
        consent_type=request_data.consent_type,
        granted=request_data.granted,
    )
    # Before the sessions are ended: the change is stored, also when that fails.
    await _audit_change(
        AuditEventType.CONSENT_CHANGED, "POST /api/v1/users/me/consent", actor_id=str(current_user.user_id),
        resource_type="consent_record", resource_id=result.consent.consent_id, subject_user_id=current_user.user_id,
        details={"consent_type": result.consent.consent_type.value, "granted": result.consent.granted,
                 "consent_version": result.consent.version},
    )

    if consent_type.is_required() and not result.consent.granted:
        try:
            await session_revoker.revoke_all(
                current_user.user_id, reason="consent_revoked", caller=current_user.session_id)
        except Exception as e:
            # A 201 would claim that chat is closed, while the tokens that are out still say otherwise.
            logger.error("consent_session_revocation_failed", user_id=str(current_user.user_id),
                         error_type=type(e).__name__)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=_error_detail(
                    "SESSION_REVOCATION_FAILED",
                    "Your choice was saved, but your sessions could not be ended. Send the same request again"),
            ) from None

    return ConsentResponse(
        consent_id=result.consent.consent_id,
        user_id=result.consent.user_id,
        consent_type=result.consent.consent_type.value,
        granted=result.consent.granted,
        version=result.consent.version,
        granted_at=result.consent.granted_at,
        ip_address=result.consent.ip_address,
    )


# --- User Lookup by ID (Protected) ---


def get_subject_checker(request: Request) -> SubjectAccessChecker | None:
    """The clinician access checker from app state; None means the shared PostgreSQL one."""
    return getattr(request.app.state.service, "subject_checker", None)


@router.get(
    # ':uuid' path convertor ensures this only matches real UUIDs, so static
    # sibling routes like /users/on-call-clinicians are not shadowed (REV-03).
    "/users/{user_id:uuid}",
    response_model=UserResponse,
    tags=["Users"],
    dependencies=[Depends(audit_runtime.audit_phi_access(
        "user_profile", subject=lambda request: str(request.path_params["user_id"])))],
)
async def get_user_by_id(
    user_id: UUID,
    principal: AuthenticatedUser = Depends(get_principal),
    checker: SubjectAccessChecker | None = Depends(get_subject_checker),
    user_service: UserService = Depends(get_user_service),
) -> UserResponse:
    """
    Get a user by ID: the user themself, or a clinician who is assigned to them or acknowledged a crisis
    episode of theirs in the last 72 hours (D-21, MVP-120). Everyone else gets 403, admins included, and
    the same 403 for an ID that does not exist.
    """
    await authorize_subject(principal, user_id, checker=checker)

    user = await user_service.get_user(user_id)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found",
        )

    return user_to_response(user)


# --- On-Call Clinician and Admin Endpoints ---


class OnCallClinicianResponse(BaseModel):
    """Response for on-call clinician lookup."""
    user_id: UUID
    display_name: str
    email: str
    phone_number: str | None = None
    backup: bool = Field(..., description="Paged after the primaries")


class OnCallListResponse(BaseModel):
    """Response containing list of on-call clinicians."""
    clinicians: list[OnCallClinicianResponse]
    count: int


class SetOnCallRequest(BaseModel):
    """Request to set on-call status."""
    is_on_call: bool = Field(..., description="Whether the clinician is on-call")


class SetClinicianOnCallRequest(BaseModel):
    """Admin request to set a clinician's on-call and backup flags."""
    on_call: bool = Field(..., description="Whether the clinician is on call")
    backup: bool = Field(..., description="Whether they are a backup, paged after the primaries")


class AssignmentRequest(BaseModel):
    """Admin request to assign a patient to a clinician."""
    clinician_id: UUID = Field(..., description="Clinician user ID")
    user_id: UUID = Field(..., description="Patient user ID")


class AssignmentResponse(BaseModel):
    """A clinician-patient assignment."""
    clinician_id: UUID
    user_id: UUID


class ListedAssignment(AssignmentResponse):
    """An assignment with its date."""
    assigned_at: datetime


class AssignmentListResponse(BaseModel):
    """One page of the assignments of a clinician or of a patient, the oldest first."""
    assignments: list[ListedAssignment]
    has_more: bool = Field(..., description="Whether there is a next page: ask for it with a higher offset")


# The warnings of an admin who changed the on-call list (WS-14.F7). The change itself is made.
_ON_CALL_WARNINGS = {
    "NO_PRIMARY_ON_CALL": "The change is made, and now no primary is on call: put somebody on call at once",
    "ON_CALL_COVER_UNKNOWN": "The change is made, but the on-call list could not be read: check that a primary is on call",
}


async def _primaries_on_call(user_service: UserService) -> int | None:
    """How many the pager would call first; None if the list cannot be read, which must not stop a change of it."""
    try:
        return await user_service.count_on_call_primaries()
    except Exception as e:
        logger.error("on_call_cover_unknown", error_type=type(e).__name__)
        return None


async def _on_call_warning(user_service: UserService, before: int | None) -> JSONResponse | None:
    """None for the usual 204, or a 200 with a warning when the change took the last active primary off."""
    after = await _primaries_on_call(user_service)
    if after or (after == 0 and before == 0):
        return None
    code = "ON_CALL_COVER_UNKNOWN" if after is None else "NO_PRIMARY_ON_CALL"
    logger.warning("on_call_change_warned", code=code)
    return JSONResponse({"warning": {"code": code, "message": _ON_CALL_WARNINGS[code]}})


def _raise_on_call_error(result: UpdateUserResult) -> None:
    """Raise the HTTP error of a failed on-call update; return if it succeeded."""
    if result.success:
        return
    codes = {
        "USER_NOT_FOUND": status.HTTP_404_NOT_FOUND,
        "INVALID_ROLE": status.HTTP_400_BAD_REQUEST,
        "CLINICIAN_NOT_ACTIVE": status.HTTP_400_BAD_REQUEST,
    }
    raise HTTPException(
        status_code=codes.get(result.error_code or "", status.HTTP_500_INTERNAL_SERVER_ERROR),
        detail=_error_detail(result.error_code, "On-call update failed"),
    )


@router.get(
    "/users/on-call-clinicians",
    response_model=OnCallListResponse,
    tags=["Clinicians"],
    dependencies=[_ADMIN_MFA],
)
async def get_on_call_clinicians(
    _admin: AuthenticatedUser = Depends(require_roles("admin")),
    user_service: UserService = Depends(get_user_service),
) -> OnCallListResponse:
    """
    Get the clinicians currently on call, with their contact details, primaries before backups (admin with MFA only, MVP-103).

    It is the list that pages: services read the same one from ``/api/v1/internal/clinicians/on-call`` (IF-08). A failed
    read raises, because an empty list must only ever mean that nobody is on call.
    """
    clinicians = await user_service.get_on_call_roster()

    return OnCallListResponse(
        clinicians=[
            OnCallClinicianResponse(
                user_id=c.user_id,
                display_name=c.display_name,
                email=c.email,
                phone_number=c.phone_e164,
                backup=c.is_backup,
            )
            for c in clinicians
        ],
        count=len(clinicians),
    )


@router.put(
    "/users/{user_id}/on-call",
    status_code=status.HTTP_204_NO_CONTENT,
    response_model=None,
    responses={200: {"description": "The change is made, and it took the last primary off call: a ``warning``"}},
    tags=["Clinicians"],
    dependencies=_ADMIN_CHANGE,
)
async def set_on_call_status(
    user_id: UUID,
    request: SetOnCallRequest,
    admin: AuthenticatedUser = Depends(require_roles("admin")),
    user_service: UserService = Depends(get_user_service),
) -> JSONResponse | None:
    """Set a clinician's on-call status as a primary (admin only; there is no self-service, D-13).

    The answer is a 204, or a 200 with a ``warning`` when it took the last primary off (WS-14.F7).
    """
    row = partial(
        _audit_change, AuditEventType.ADMIN_ONCALL_CHANGED, "PUT /api/v1/users/{user_id}/on-call", actor_id=admin.user_id,
        resource_type="clinician", resource_id=user_id, subject_user_id=user_id,
        details={"on_call": request.is_on_call, "backup": False})
    before = await _primaries_on_call(user_service)
    _raise_on_call_error(await _or_audit(
        user_service.set_on_call_status(user_id, request.is_on_call),
        partial(row, unconfirmed="on_call_unconfirmed"), unconfirmed=_on_call_unconfirmed))
    logger.info(
        "on_call_status_updated",
        user_id=str(user_id),
        is_on_call=request.is_on_call,
        admin_id=admin.user_id,
    )
    await row()
    return await _on_call_warning(user_service, before)


@router.put(
    "/admin/clinicians/{user_id}/on-call",
    status_code=status.HTTP_204_NO_CONTENT,
    response_model=None,
    responses={200: {"description": "The change is made, and it took the last primary off call: a ``warning``"}},
    tags=["Admin"],
    dependencies=_ADMIN_CHANGE,
)
async def set_clinician_on_call(
    user_id: UUID,
    request: SetClinicianOnCallRequest,
    admin: AuthenticatedUser = Depends(require_roles("admin")),
    user_service: UserService = Depends(get_user_service),
) -> JSONResponse | None:
    """Set a clinician's on-call and backup flags (admin only, MVP-105). Going off call clears the backup flag.

    The answer is a 204, or a 200 with a ``warning`` when it took the last primary off (WS-14.F7).
    """
    row = partial(
        _audit_change, AuditEventType.ADMIN_ONCALL_CHANGED, "PUT /api/v1/admin/clinicians/{user_id}/on-call",
        actor_id=admin.user_id, resource_type="clinician", resource_id=user_id, subject_user_id=user_id,
        details={"on_call": request.on_call, "backup": request.on_call and request.backup})
    before = await _primaries_on_call(user_service)
    _raise_on_call_error(await _or_audit(
        user_service.set_on_call_status(user_id, request.on_call, backup=request.backup),
        partial(row, unconfirmed="on_call_unconfirmed"), unconfirmed=_on_call_unconfirmed))
    logger.info(
        "on_call_status_updated",
        user_id=str(user_id),
        is_on_call=request.on_call,
        backup=request.on_call and request.backup,
        admin_id=admin.user_id,
    )
    await row()
    return await _on_call_warning(user_service, before)


@router.post(
    "/admin/assignments",
    response_model=AssignmentResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Admin"],
    dependencies=_ADMIN_CHANGE,
)
async def create_assignment(
    request: AssignmentRequest,
    admin: AuthenticatedUser = Depends(require_roles("admin")),
    user_service: UserService = Depends(get_user_service),
) -> AssignmentResponse:
    """Assign a patient to a clinician (admin only, MVP-105)."""
    row = partial(
        _audit_change, AuditEventType.ADMIN_ASSIGNMENT_CHANGED, "POST /api/v1/admin/assignments", actor_id=admin.user_id,
        resource_type="clinician", resource_id=request.clinician_id, subject_user_id=request.user_id,
        details={"role": "clinician"})
    result = await _or_audit(user_service.assign_patient(
        request.clinician_id, request.user_id, requesting_user_id=UUID(admin.user_id), requesting_role="admin",
    ), partial(row, unconfirmed="assignment_unconfirmed"))
    if not result.success:
        codes = {"NOT_FOUND": status.HTTP_404_NOT_FOUND, "CLINICIAN_NOT_ACTIVE": status.HTTP_400_BAD_REQUEST}
        raise HTTPException(
            status_code=codes.get(result.error_code or "", status.HTTP_500_INTERNAL_SERVER_ERROR),
            detail=_error_detail(result.error_code, "Assignment failed"),
        )
    await row()
    return AssignmentResponse(clinician_id=request.clinician_id, user_id=request.user_id)


@router.delete(
    "/admin/assignments",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["Admin"],
    dependencies=_ADMIN_CHANGE,
)
async def end_assignment(
    clinician_id: UUID,
    user_id: UUID,
    admin: AuthenticatedUser = Depends(require_roles("admin")),
    user_service: UserService = Depends(get_user_service),
) -> None:
    """End the assignment of a patient (``user_id``) to a clinician (admin only, WS-14.F7).

    It counts at once: the clinician's next request for the patient's data is refused, and the next crisis page goes to the
    other clinicians of the patient, or to those on call.
    """
    row = partial(
        _audit_change, AuditEventType.ADMIN_ASSIGNMENT_CHANGED, "DELETE /api/v1/admin/assignments", actor_id=admin.user_id,
        resource_type="clinician", resource_id=clinician_id, subject_user_id=user_id,
        details={"role": "clinician", "granted": False})
    result = await _or_audit(user_service.unassign_patient(
        clinician_id, user_id, requesting_user_id=UUID(admin.user_id), requesting_role="admin",
    ), partial(row, unconfirmed="assignment_unconfirmed"))
    if not result.success:
        raise HTTPException(
            status_code=(status.HTTP_404_NOT_FOUND if result.error_code == "ASSIGNMENT_NOT_FOUND"
                         else status.HTTP_500_INTERNAL_SERVER_ERROR),
            detail=_error_detail(result.error_code, "The assignment could not be ended"),
        )
    await row()


@router.get(
    "/admin/assignments",
    response_model=AssignmentListResponse,
    tags=["Admin"],
    dependencies=[Depends(audit_runtime.audit_phi_access(
        "clinician_assignment", subject=lambda request: request.query_params.get("user_id"),
        resource_id=lambda request: request.query_params.get("clinician_id"))), _ADMIN_MFA],
)
async def list_assignments(
    clinician_id: UUID | None = None,
    user_id: UUID | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0, le=1_000_000)] = 0,
    _admin: AuthenticatedUser = Depends(require_roles("admin")),
    user_service: UserService = Depends(get_user_service),
) -> AssignmentListResponse:
    """The patients of a clinician, or the clinicians of a patient (``user_id``): ids and dates (admin only, WS-14.F7)."""
    if (clinician_id is None) == (user_id is None):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=_error_detail("ONE_PERSON_REQUIRED", "Give either clinician_id or user_id"),
        )
    found = await user_service.list_assignments(
        clinician_id=clinician_id, patient_id=user_id, limit=limit + 1, offset=offset)
    return AssignmentListResponse(
        assignments=[ListedAssignment(clinician_id=one.clinician_id, user_id=one.patient_id, assigned_at=one.assigned_at)
                     for one in found[:limit]],
        has_more=len(found) > limit)


@router.get(
    "/admin/erasure-requests/{request_id}",
    response_model=ErasureStatusResponse,
    tags=["Admin"],
    # The patient is known once the handler has read the request; a refusal names nobody.
    dependencies=[Depends(audit_runtime.audit_phi_access(
        "erasure_request", subject=lambda request: getattr(request.state, "erased_user_id", None))), _ADMIN_MFA],
)
async def get_erasure_request(
    request_id: UUID,
    request: Request,
    _admin: AuthenticatedUser = Depends(require_roles("admin")),
    user_service: UserService = Depends(get_user_service),
) -> ErasureStatusResponse:
    """Which services have erased a deleted user's data, and which have not yet (admin only, MVP-029)."""
    erasure = await user_service.get_erasure_status(request_id)
    if erasure is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=_error_detail("ERASURE_REQUEST_NOT_FOUND", "Erasure request not found"),
        )
    request.state.erased_user_id = str(erasure.user_id)
    return ErasureStatusResponse(
        request_id=erasure.request_id,
        user_id=erasure.user_id,
        status=erasure.status,
        requested_at=erasure.requested_at,
        completed_at=erasure.completed_at,
        services=[
            ServiceErasureResponse(service_name=name, status="pending")
            if done is None
            else ServiceErasureResponse(
                service_name=name, status="complete", completed_at=done.completed_at, stores=done.stores)
            for name, done in erasure.services.items()
        ],
    )
