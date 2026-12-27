"""
Solace-AI User Service - shared REST API dependencies and DTOs.

The app-state dependency getters, the JWT ``get_current_user`` dependency and the DTOs that more
than one router uses (``UserResponse``, ``user_to_response``, ``TokenResponse``). Split verbatim
out of ``api.py`` (WS-14.3) so the identity routers (``api_auth``, and WS-08's OAuth and MFA
modules) import them without importing each other.

Architecture Layer: Presentation
"""
from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from typing import Annotated
from uuid import UUID

from fastapi import Header, HTTPException, Request, Response, status
from pydantic import BaseModel, Field
import structlog

from solace_infrastructure.runtime import is_strict_environment
from solace_security.rate_limit import client_ip

from .domain.entities import User
from .domain.service import UserService
from .infrastructure.jwt_service import (
    IdentityBackendUnavailable,
    JWTError,
    JWTService,
    TokenPayload,
    TokenType,
    TokenExpiredError,
    TokenInvalidError,
)
from .infrastructure.password_service import PasswordService
from .infrastructure.repository import UserRepository
from .auth import RefreshRotationStore, SessionManager, SessionRevoker, StepUpGuard

logger = structlog.get_logger(__name__)


class TokenResponse(BaseModel):
    """JWT token response."""
    access_token: str = Field(..., description="JWT access token")
    refresh_token: str = Field(..., description="JWT refresh token")
    token_type: str = Field(default="Bearer", description="Token type")
    expires_in: int = Field(..., description="Access token expiry in seconds")


class UserResponse(BaseModel):
    """User profile response."""
    user_id: UUID = Field(..., description="User ID")
    email: str = Field(..., description="Email")
    display_name: str = Field(..., description="Display name")
    role: str = Field(..., description="User role")
    status: str = Field(..., description="Account status")
    timezone: str = Field(..., description="Timezone")
    locale: str = Field(..., description="Locale")
    avatar_url: str | None = Field(default=None, description="Avatar URL")
    bio: str | None = Field(default=None, description="Bio")
    email_verified: bool = Field(..., description="Email verified")
    created_at: datetime = Field(..., description="Created timestamp")
    last_login: datetime | None = Field(default=None, description="Last login")


def in_strict_environment() -> bool:
    """Strict when the service's own ``USER_SERVICE_ENV`` OR the bare ``ENVIRONMENT`` is staging or production (D-14)."""
    return is_strict_environment(os.environ.get("USER_SERVICE_ENV") or "") or is_strict_environment()


# The width of the ``ip_address`` columns: the longest text of an IPv6 address.
_MAX_IP_LENGTH = 45
_MAX_USER_AGENT_LENGTH = 500  # of ConsentRecord.user_agent


def request_ip(request: Request) -> str | None:
    """The caller's address for a session or a consent record, or None when it is not known (MVP-326).

    Behind Caddy it is the address that Caddy saw (``TRUSTED_PROXY_HOPS``), not Caddy's own. A record must not hold a
    word that looks like an address, and an address too long to be one must not refuse a consent.
    """
    address = client_ip(request)
    return None if address == "unknown" or len(address) > _MAX_IP_LENGTH else address


def no_store(response: Response) -> None:
    """Route dependency for an answer that carries a token: no cache may keep it."""
    response.headers["Cache-Control"] = "no-store"


def request_user_agent(request: Request) -> str | None:
    """The caller's browser for a consent record: the start of the header, which can have any length (WS-14.F5)."""
    agent = request.headers.get("user-agent")
    return None if agent is None else agent[:_MAX_USER_AGENT_LENGTH]


def token_error_message(error: JWTError) -> str:
    """What a caller may read about a refused token. The error's own text can quote the token's header."""
    return "Token has expired" if isinstance(error, TokenExpiredError) else "Invalid token"


@contextmanager
def identity_backend_or_503(
    operation: str, *, message: str = "Sign-in service is unavailable, try again later", user_id: UUID | None = None,
    event: str = "identity_backend_unavailable",
) -> Iterator[None]:
    """Answer a failed revocation or session store with 503 IDENTITY_BACKEND_UNAVAILABLE (D-26: fail closed).

    ``event`` names the ERROR line, for a failure that needs its own.
    """
    try:
        yield
    except IdentityBackendUnavailable as e:
        logger.error(event, operation=operation, step=e.operation, error_type=e.error_type,
                     user_id=str(user_id) if user_id else None)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "IDENTITY_BACKEND_UNAVAILABLE", "message": message},
        ) from None


# --- Dependencies ---


def get_jwt_service(request: Request) -> JWTService:
    """Get JWT service from app state."""
    state = request.app.state.service
    if not state.jwt_service:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="JWT service not available",
        )
    return state.jwt_service


def get_password_service(request: Request) -> PasswordService:
    """Get password service from app state."""
    state = request.app.state.service
    if not state.password_service:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Password service not available",
        )
    return state.password_service


def get_user_service(request: Request) -> UserService:
    """Get user service from app state."""
    state = request.app.state.service
    if not state.user_service:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="User service not available",
        )
    return state.user_service


def get_user_repository(request: Request) -> UserRepository:
    """Get user repository from app state."""
    state = request.app.state.service
    if not state.user_repository:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="User repository not available",
        )
    return state.user_repository


def get_session_manager(request: Request) -> SessionManager:
    """Get session manager from app state."""
    state = request.app.state.service
    if not state.session_manager:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Session manager not available",
        )
    return state.session_manager


def get_session_revoker(request: Request) -> SessionRevoker:
    """Get session revoker from app state."""
    state = request.app.state.service
    if not state.session_revoker:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Session revoker not available",
        )
    return state.session_revoker


def get_rotation_store(request: Request) -> RefreshRotationStore:
    """Get refresh rotation store from app state. Without one no refresh token may be used: it could be a used one."""
    state = request.app.state.service
    if not state.rotation_store:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Refresh rotation store not available",
        )
    return state.rotation_store


def get_step_up_guard(request: Request) -> StepUpGuard:
    """Get step-up guard from app state. Without one nobody would count the wrong passwords."""
    state = request.app.state.service
    if not state.step_up_guard:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "IDENTITY_BACKEND_UNAVAILABLE", "message": "Sign-in service is unavailable, try again later"},
        )
    return state.step_up_guard


async def get_current_user(
    request: Request,
    authorization: Annotated[str | None, Header()] = None,
) -> TokenPayload:
    """
    Extract and validate current user from JWT token.

    Args:
        request: FastAPI request
        authorization: Authorization header

    Returns:
        TokenPayload with user information

    Raises:
        HTTPException: 401 if the token is missing, invalid or revoked; 503 if that cannot be checked
    """
    if not authorization:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing authorization header",
            headers={"WWW-Authenticate": "Bearer"},
        )

    jwt_service = get_jwt_service(request)

    try:
        token = jwt_service.extract_token_from_header(authorization)
        with identity_backend_or_503("authenticate"):
            payload = await jwt_service.verify_token(token, expected_type=TokenType.ACCESS)
    except (TokenExpiredError, TokenInvalidError) as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=token_error_message(e),
            headers={"WWW-Authenticate": "Bearer"},
        )

    # P1-3 (C.2 RLS): publish the authenticated user id into the request context so the
    # DB layer sets the Postgres app.current_user_id GUC that RLS on consent/preferences
    # (migration 006) enforces. Without this the user-service's own RLS-protected reads
    # return no rows on real Postgres. Reset per-request in the finally so the contextvar
    # never leaks into an unrelated request handled on the same worker.
    from solace_common.request_context import set_current_user_id, reset_current_user_id

    ctx_token = set_current_user_id(str(payload.user_id))
    try:
        yield payload
    finally:
        reset_current_user_id(ctx_token)


# --- Helper Functions ---


def user_to_response(user: User) -> UserResponse:
    """Convert User entity to UserResponse DTO."""
    return UserResponse(
        user_id=user.user_id,
        email=user.email,
        display_name=user.display_name,
        role=user.role.value,
        status=user.status.value,
        timezone=user.timezone,
        locale=user.locale,
        avatar_url=user.avatar_url,
        bio=user.bio,
        email_verified=user.email_verified,
        created_at=user.created_at,
        last_login=user.last_login,
    )
