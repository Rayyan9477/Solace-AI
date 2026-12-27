"""
Solace-AI Authentication Middleware - Shared FastAPI dependencies for service authentication.

Provides reusable authentication dependencies that can be imported and used by any service
to secure their endpoints with JWT token validation.

Usage:
    from solace_security.middleware import get_current_user, require_permissions

    @router.get("/protected")
    async def protected_endpoint(user: AuthenticatedUser = Depends(get_current_user)):
        return {"user_id": user.user_id}

    @router.post("/admin-only")
    async def admin_endpoint(
        user: AuthenticatedUser = Depends(require_permissions(["admin:write"]))
    ):
        return {"admin": True}
"""
from __future__ import annotations

import os
from collections.abc import Awaitable, Callable, Iterator
from contextvars import Token
from functools import lru_cache
from typing import Any, NoReturn
from uuid import UUID

import jwt
import structlog
from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.dependencies.models import Dependant
from fastapi.routing import APIRoute, APIWebSocketRoute
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field, StrictBool
from starlette.routing import Mount

from .auth import (
    AuthenticationResult,
    AuthSettings,
    InMemoryTokenBlacklist,
    JWTManager,
    RedisTokenBlacklist,
    TokenBlacklist,
    TokenPayload,
    TokenType,
)
from .authorization import (
    CLINICIAN_ACK_ACCESS_HOURS,
    ROLE_PERMISSIONS,
    PostgresSubjectAccessChecker,
    Role,
    SubjectAccessChecker,
)
from .production_guards import is_strict_environment
from .service_auth import OBO_TOKEN_TTL_SECONDS, ServicePermission, resolve_service_permissions

logger = structlog.get_logger(__name__)

# HTTP Bearer token scheme
_bearer_scheme = HTTPBearer(auto_error=False)


class AuthenticatedUser(BaseModel):
    """Represents an authenticated user from a validated JWT token."""

    user_id: str = Field(..., description="User ID from token subject")
    token_type: TokenType = Field(..., description="Type of token used")
    roles: list[str] = Field(default_factory=list, description="User roles")
    permissions: list[str] = Field(default_factory=list, description="User permissions")
    session_id: str | None = Field(default=None, description="Session ID if present")
    amr: list[str] = Field(default_factory=list, description="Authentication methods")
    mfa: StrictBool = Field(default=False, description="MFA completed")
    cns: dict | None = Field(default=None, description="Consent claim")
    locale: str | None = Field(
        default=None,
        description="The loc claim unchanged; solace_clinical.resolve_locale validates and defaults it",
    )
    via_service: str | None = Field(default=None, description="Calling service on behalf of the user")
    metadata: dict = Field(default_factory=dict, description="Additional token metadata")

    @classmethod
    def from_payload(cls, payload: TokenPayload) -> AuthenticatedUser:
        """Create AuthenticatedUser from token payload."""
        return cls(
            user_id=payload.sub,
            token_type=payload.type,
            roles=payload.roles,
            permissions=payload.permissions,
            session_id=payload.session_id,
            amr=payload.amr,
            mfa=payload.mfa,
            cns=payload.cns,
            locale=payload.loc,
            metadata=payload.metadata,
        )

    def has_role(self, role: str) -> bool:
        """Check if user has a specific role."""
        return role in self.roles

    def _get_resolved_permissions(self) -> set[str]:
        """Resolve all permissions from both direct grants and role hierarchy."""
        all_perms: set[str] = set(self.permissions)
        for role_name in self.roles:
            try:
                role = Role(role_name)
                role_perms = ROLE_PERMISSIONS.get(role, set())
                all_perms |= {p.value for p in role_perms}
            except ValueError:
                continue
        return all_perms

    def has_permission(self, permission: str) -> bool:
        """Check if user has a specific permission (direct or via role)."""
        return permission in self._get_resolved_permissions()

    def has_any_role(self, roles: list[str]) -> bool:
        """Check if user has any of the specified roles."""
        return bool(set(self.roles) & set(roles))

    def has_role_with_mfa(self, *roles: str) -> bool:
        """Check if user has any of the specified roles and signed in with a second factor (D-08)."""
        return self.mfa is True and self.has_any_role(list(roles))

    def has_all_permissions(self, permissions: list[str]) -> bool:
        """Check if user has all specified permissions (direct or via role)."""
        return set(permissions).issubset(self._get_resolved_permissions())

    @property
    def is_service_token(self) -> bool:
        """Check if this is a service-to-service token."""
        return self.token_type == TokenType.SERVICE


class AuthenticatedService(BaseModel):
    """Represents an authenticated service from a service token."""

    service_name: str = Field(..., description="Name of the authenticated service")
    permissions: list[str] = Field(default_factory=list, description="Service permissions")
    on_behalf_of: str | None = Field(default=None, description="User the service acts for (obo token)")

    @classmethod
    def from_payload(cls, payload: TokenPayload) -> AuthenticatedService:
        """Create AuthenticatedService from token payload."""
        service_name = payload.metadata.get("service_name", payload.sub)
        if service_name.startswith("service:"):
            service_name = service_name[8:]
        return cls(
            service_name=service_name,
            permissions=payload.permissions,
        )


_REDIS_REQUIRED = "REDIS_URL is required for token revocation in strict environments"


def build_token_blacklist(
    redis_client: Any | None = None, *, strict: bool | None = None
) -> TokenBlacklist:
    """Build the token revocation store that every service shares (IF-04).

    Uses ``redis_client`` when one is given (the runtime passes ``runtime.redis``), else a client
    built from ``REDIS_URL`` that connects on first use. ``strict`` defaults to
    ``is_strict_environment()``, which reads the bare ``ENVIRONMENT`` only: a caller whose service
    may be strict through its own variable must pass ``strict``.

    Outside strict, ``AUTH_BLACKLIST_BACKEND=memory``, a missing ``REDIS_URL`` or a client that
    cannot be built gives a per-process ``InMemoryTokenBlacklist``: a revocation then reaches
    neither the other workers nor the other services. The Redis URL is never logged.

    Raises:
        RuntimeError: in strict, instead of each of those fallbacks.
    """
    if strict is None:
        strict = is_strict_environment()

    if os.environ.get("AUTH_BLACKLIST_BACKEND", "").strip().lower() == "memory":
        if strict:
            raise RuntimeError(f"{_REDIS_REQUIRED}; AUTH_BLACKLIST_BACKEND=memory is refused")
        logger.info("token_blacklist_initialized", backend="memory", reason="explicit_override")
        return InMemoryTokenBlacklist()

    if redis_client is None:
        redis_url = os.environ.get("REDIS_URL", "").strip()
        if not redis_url:
            if strict:
                raise RuntimeError(_REDIS_REQUIRED)
            logger.warning(
                "token_blacklist_initialized",
                backend="memory",
                reason="no_redis_url",
                hint="Set REDIS_URL for multi-worker-safe token revocation.",
            )
            return InMemoryTokenBlacklist()
        try:
            import redis.asyncio as aioredis

            redis_client = aioredis.from_url(
                redis_url,
                decode_responses=True,
                socket_timeout=float(os.environ.get("REDIS_TIMEOUT") or 1.0),
            )
        except Exception as err:  # the class name only: the text can quote a part of the URL
            error_type = type(err).__name__
            if strict:
                raise RuntimeError(
                    f"{_REDIS_REQUIRED}; no client could be built from REDIS_URL ({error_type})"
                ) from None
            logger.warning(
                "redis_blacklist_unavailable",
                error_type=error_type,
                hint="Falling back to in-memory blacklist; token revocation will NOT propagate across workers.",
            )
            return InMemoryTokenBlacklist()

    logger.info("token_blacklist_initialized", backend="redis")
    return RedisTokenBlacklist(redis_client)


# The process's revocation store, set at start-up by the service runtime.
_configured_blacklist: TokenBlacklist | None = None


def configure_token_blacklist(blacklist: TokenBlacklist | None) -> None:
    """Set the revocation store of this process, or clear it with None.

    The next authentication uses it. Without one, ``build_token_blacklist()`` is called on first use.
    """
    global _configured_blacklist
    _configured_blacklist = blacklist
    _get_jwt_manager.cache_clear()


@lru_cache
def _get_jwt_manager() -> JWTManager:
    """Get cached JWT manager instance (singleton per process).

    Uses @lru_cache() (unbounded, no maxsize) to create exactly one JWTManager
    per worker process. This is intentional: AuthSettings are read once from env
    vars, and ``configure_token_blacklist`` clears the cache when the revocation
    store changes. In multi-worker deployments (uvicorn --workers N), each worker
    gets its own cached instance, but they share the same Redis-backed
    blacklist (when REDIS_URL is set) so revocation propagates across workers.
    """
    try:
        settings = AuthSettings()
        blacklist = _configured_blacklist
        if blacklist is None:
            blacklist = build_token_blacklist()
        return JWTManager(settings, token_blacklist=blacklist)
    except Exception as e:  # the class name only: a settings error quotes the rejected key
        logger.error("jwt_manager_initialization_failed", error_type=type(e).__name__)
        raise


def _extract_token(credentials: HTTPAuthorizationCredentials | None) -> str:
    """Extract and validate the bearer token from credentials."""
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing authentication credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication scheme. Use Bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return credentials.credentials


def _handle_auth_failure(result: AuthenticationResult) -> None:
    """Convert authentication failure to HTTP exception."""
    error_map = {
        "TOKEN_EXPIRED": (status.HTTP_401_UNAUTHORIZED, "Token has expired"),
        "INVALID_TOKEN": (status.HTTP_401_UNAUTHORIZED, "Invalid token"),
        "INVALID_TOKEN_TYPE": (status.HTTP_401_UNAUTHORIZED, "Invalid token type"),
        "DECODE_ERROR": (status.HTTP_401_UNAUTHORIZED, "Failed to decode token"),
        "INVALID_ISSUER": (status.HTTP_401_UNAUTHORIZED, "Invalid token issuer"),
        "INVALID_AUDIENCE": (status.HTTP_401_UNAUTHORIZED, "Invalid token audience"),
    }

    status_code, default_detail = error_map.get(
        result.error_code or "",
        (status.HTTP_401_UNAUTHORIZED, "Authentication failed")
    )

    raise HTTPException(
        status_code=status_code,
        detail=result.error_message or default_detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


_SERVICE_SUBJECT_PREFIX = "service:"


def _reject(error_code: str = "INVALID_TOKEN", message: str = "Invalid token") -> NoReturn:
    """Raise the standard 401 through ``_handle_auth_failure`` with a fixed message, so a
    rejection body never carries exception text or a claim value."""
    _handle_auth_failure(AuthenticationResult.fail(error_code, message))
    raise RuntimeError("_handle_auth_failure did not raise")  # pragma: no cover - fail closed


def _verified_service_name(payload: TokenPayload) -> str:
    """The calling service named by ``sub`` (``service:<name>``), else 401.

    ``metadata.service_name`` must equal the name in ``sub``; a missing claim counts as a
    disagreement (same rule as ``ServiceTokenManager.validate_service_token``).
    """
    if not payload.sub.startswith(_SERVICE_SUBJECT_PREFIX):
        _reject()
    service_name = payload.sub[len(_SERVICE_SUBJECT_PREFIX):]
    if not service_name or payload.metadata.get("service_name") != service_name:
        logger.warning("service_token_rejected", reason="service_identity_claims_disagree")
        _reject()
    return service_name


def _granted_service_permissions(service_name: str) -> list[str]:
    """The permissions the matrix grants ``service_name`` (IF-04), never the token's claim.
    An unknown service identity is 401."""
    try:
        return resolve_service_permissions(service_name)
    except ValueError:
        logger.warning("service_token_rejected", reason="unknown_service_identity")
        _reject()


def _verified_obo_subject(
    payload: TokenPayload, service_name: str, granted: list[str], jwt_manager: JWTManager
) -> str:
    """The canonical user UUID an on-behalf-of token acts for, else 401 (IF-04, D-03).

    Accepted only when the calling service is granted ``service:act_for_user`` (resolved
    receiver-side), ``metadata.obo_sub`` parses as a UUID, and the token's lifetime
    ``exp - iat`` is at most ``OBO_TOKEN_TTL_SECONDS`` plus the configured clock skew.
    """
    if ServicePermission.ACT_FOR_USER.value not in granted:
        logger.warning("obo_token_rejected", service_name=service_name, reason="no_act_for_user_grant")
        _reject()
    raw_subject = payload.metadata.get("obo_sub")
    try:
        if not isinstance(raw_subject, str):
            raise ValueError("obo_sub is not a string")
        subject = str(UUID(raw_subject))
    except ValueError:
        # The rejected value is not logged or echoed: it may be an email or other PII.
        logger.warning("obo_token_rejected", service_name=service_name, reason="obo_sub_not_a_uuid")
        _reject()
    # PyJWT already rejects an iat beyond the clock skew, and a token without iat decodes
    # with iat=now, so this bound also caps how long the token stays usable from now.
    max_lifetime = OBO_TOKEN_TTL_SECONDS + jwt_manager._settings.clock_skew_seconds
    if payload.exp - payload.iat > max_lifetime:
        logger.warning("obo_token_rejected", service_name=service_name, reason="lifetime_exceeds_obo_ttl")
        _reject()
    return subject


def _obo_user(payload: TokenPayload, jwt_manager: JWTManager) -> AuthenticatedUser:
    """The user principal for an obo SERVICE token: the user in ``metadata.obo_sub`` with
    ``roles=['user']`` and no direct permissions (D-03). A SERVICE token without an obo
    subject, or one that fails any obo check, is 401."""
    service_name = _verified_service_name(payload)
    if "obo_sub" not in payload.metadata:
        logger.warning("service_token_rejected", service_name=service_name, reason="no_obo_subject_for_user_route")
        _reject("INVALID_TOKEN_TYPE", "Invalid token type")
    granted = _granted_service_permissions(service_name)
    subject = _verified_obo_subject(payload, service_name, granted, jwt_manager)
    return AuthenticatedUser(
        user_id=subject,
        token_type=TokenType.SERVICE,
        roles=["user"],
        permissions=[],
        metadata={"via_service": service_name},
        via_service=service_name,
    )


def _mfa_claim_is_true(verified_token: str) -> bool:
    """Whether the ``mfa`` claim is the JSON value ``true``, as the user service reads it (D-08).

    ``TokenPayload.mfa`` is a lax boolean: a signed ``1`` or ``"true"`` is already ``True`` there. Only
    for a token that ``JWTManager`` has just accepted: the signature is not checked a second time.
    """
    claims = jwt.decode(verified_token, options={"verify_signature": False})
    return claims.get("mfa") is True


async def get_current_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> AuthenticatedUser:
    """
    FastAPI dependency to get the current authenticated user.

    Accepts a user ACCESS token, or an on-behalf-of SERVICE token (IF-04, D-03) from a
    service granted ``service:act_for_user``: the principal is then the user named by
    ``metadata.obo_sub`` with ``roles=['user']``, no direct permissions and
    ``via_service`` set to the calling service. Every other token type, and every failed
    check, is 401. The RLS user is set to the resolved ``user_id``.

    Raises:
        HTTPException: 401 if token is missing, invalid, or expired

    Example:
        @router.get("/me")
        async def get_me(user: AuthenticatedUser = Depends(get_current_user)):
            return {"user_id": user.user_id}
    """
    token = _extract_token(credentials)
    jwt_manager = _get_jwt_manager()

    # REV-06: use the async validation path so revocation is checked against the
    # (async) Redis blacklist. The sync path's best-effort check silently returns
    # False for Redis-backed blacklists, letting revoked tokens through. Decoded once
    # with no expected type so an obo SERVICE token can be told from a user ACCESS token.
    result = await jwt_manager.decode_token_async(token)
    if not result.success or not result.payload:
        _handle_auth_failure(result)
    payload = result.payload

    if payload.type == TokenType.ACCESS:
        user = AuthenticatedUser.from_payload(payload)
        if user.mfa and not _mfa_claim_is_true(token):
            user = user.model_copy(update={"mfa": False})
    elif payload.type == TokenType.SERVICE:
        user = _obo_user(payload, jwt_manager)
    else:
        _reject("INVALID_TOKEN_TYPE", "Invalid token type")

    # Log successful authentication (without sensitive data)
    logger.debug(
        "user_authenticated",
        user_id=user.user_id,
        token_type=payload.type.value,
        via_service=user.via_service,
        path=request.url.path,
    )

    # C.2 RLS: publish the authenticated user into the request context so the DB layer
    # sets the app.current_user_id GUC for row-level-security enforcement.
    from solace_common.request_context import set_current_user_id

    set_current_user_id(user.user_id)

    return user


async def get_current_user_optional(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> AuthenticatedUser | None:
    """
    FastAPI dependency to optionally get the current user.

    Returns None if no token is provided, but validates if one is present.
    Useful for endpoints that work differently for authenticated vs anonymous users.

    Example:
        @router.get("/content")
        async def get_content(user: AuthenticatedUser | None = Depends(get_current_user_optional)):
            if user:
                return {"personalized": True}
            return {"personalized": False}
    """
    if credentials is None:
        return None

    return await get_current_user(request, credentials)


async def get_current_service(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> AuthenticatedService:
    """
    FastAPI dependency for service-to-service authentication.

    Validates that the token is a service token and returns service information. The
    service name comes from ``sub`` (``metadata.service_name`` must agree) and its
    permissions are resolved receiver-side from the matrix (IF-04); the token's
    ``permissions`` claim is ignored and an unknown service identity is 401. For an obo
    token, ``on_behalf_of`` is the user it acts for and the RLS user is set to it; an
    obo claim that fails any obo check is 401.

    Raises:
        HTTPException: 401 if not a valid service token

    Example:
        @router.post("/internal/sync")
        async def internal_sync(service: AuthenticatedService = Depends(get_current_service)):
            return {"service": service.service_name}
    """
    token = _extract_token(credentials)
    jwt_manager = _get_jwt_manager()

    # P2-3: use the ASYNC (Redis-aware) path so a revoked service token is actually
    # rejected. The sync decode_token path's best-effort revocation check returns False
    # against a RedisTokenBlacklist, so a blacklisted service token would still be
    # accepted — mirror get_current_user and route through the async revocation check.
    result = await jwt_manager.decode_token_async(token, expected_type=TokenType.SERVICE)
    if not result.success or not result.payload:
        _handle_auth_failure(result)
    payload = result.payload

    service_name = _verified_service_name(payload)
    permissions = _granted_service_permissions(service_name)
    on_behalf_of: str | None = None
    if "obo_sub" in payload.metadata:
        on_behalf_of = _verified_obo_subject(payload, service_name, permissions, jwt_manager)
        # C.2 RLS: an obo call acts for one user, so the DB layer sets that user's GUC.
        from solace_common.request_context import set_current_user_id

        set_current_user_id(on_behalf_of)

    logger.debug(
        "service_authenticated",
        service=service_name,
        on_behalf_of_user=on_behalf_of is not None,
        path=request.url.path,
    )

    return AuthenticatedService(service_name=service_name, permissions=permissions, on_behalf_of=on_behalf_of)


def require_roles(*roles: str) -> Callable:
    """
    Create a dependency that requires the user to have specific roles.

    Args:
        *roles: Role names that the user must have (at least one)

    Returns:
        FastAPI dependency function. It carries ``__solace_roles__``, so that a check of the routes
        can find a staff route without ``require_mfa_for_roles``.

    Example:
        @router.delete("/users/{user_id}")
        async def delete_user(
            user_id: str,
            admin: AuthenticatedUser = Depends(require_roles("admin", "superadmin"))
        ):
            ...
    """
    async def _check_roles(
        user: AuthenticatedUser = Depends(get_current_user),
    ) -> AuthenticatedUser:
        if not user.has_any_role(list(roles)):
            logger.warning(
                "authorization_failed",
                user_id=user.user_id,
                required_roles=roles,
                user_roles=user.roles,
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Insufficient privileges. Required roles: {', '.join(roles)}",
            )
        return user

    _check_roles.__solace_roles__ = roles  # type: ignore[attr-defined]
    return _check_roles


def require_mfa_for_roles(*roles: str) -> Callable[..., Awaitable[AuthenticatedUser]]:
    """
    Create a dependency that refuses a user with any of the roles who has no second factor (D-08).

    It requires no role: a principal that holds none of ``roles`` passes, an on-behalf-of one
    included. Take it next to ``require_roles``. It carries ``__solace_mfa_roles__``.

    Args:
        *roles: Role names that need ``mfa=true`` in the token (at least one)

    Returns:
        FastAPI dependency function; it raises 403 with code ``MFA_REQUIRED``

    Raises:
        ValueError: no role was named; a guard that checks nothing is refused.

    Example:
        @router.get("/admin/roster", dependencies=[Depends(require_mfa_for_roles("admin"))])
        async def roster(admin: AuthenticatedUser = Depends(require_roles("admin"))):
            ...
    """
    if not roles:
        raise ValueError("require_mfa_for_roles needs at least one role")

    async def _check_mfa(
        user: AuthenticatedUser = Depends(get_current_user),
    ) -> AuthenticatedUser:
        if user.has_any_role(list(roles)) and not user.has_role_with_mfa(*roles):
            logger.warning("mfa_required", user_id=user.user_id, mfa_roles=roles)
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={"code": "MFA_REQUIRED",
                        "message": "Multi-factor authentication is required for this account"},
            )
        return user

    _check_mfa.__solace_mfa_roles__ = roles  # type: ignore[attr-defined]
    return _check_mfa


def require_permissions(*permissions: str) -> Callable:
    """
    Create a dependency that requires the user to have specific permissions.

    Args:
        *permissions: Permission names that the user must have (all required)

    Returns:
        FastAPI dependency function

    Example:
        @router.post("/assessments")
        async def create_assessment(
            user: AuthenticatedUser = Depends(require_permissions("assessment:create"))
        ):
            ...
    """
    async def _check_permissions(
        user: AuthenticatedUser = Depends(get_current_user),
    ) -> AuthenticatedUser:
        if not user.has_all_permissions(list(permissions)):
            logger.warning(
                "authorization_failed",
                user_id=user.user_id,
                required_permissions=permissions,
                user_permissions=user.permissions,
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Insufficient privileges. Required permissions: {', '.join(permissions)}",
            )
        return user

    return _check_permissions


def require_service_permission(*permissions: str) -> Callable:
    """
    Create a dependency that requires a service token with specific permissions.

    The service comes from ``Depends(get_current_service)``, so its permissions are the
    receiver-side grants (IF-04) and a test override of ``get_current_service`` flows
    through. The returned dependency carries ``__solace_service_permissions__`` so
    ``find_unguarded_service_routes`` can tell a guarded route from an unguarded one.

    Args:
        *permissions: Permission names that the service must have (at least one)

    Returns:
        FastAPI dependency function

    Raises:
        ValueError: no permission was named; a guard that checks nothing is refused.

    Example:
        @router.post("/internal/process")
        async def internal_process(
            service: AuthenticatedService = Depends(require_service_permission("internal:process"))
        ):
            ...
    """
    if not permissions:
        raise ValueError("require_service_permission needs at least one permission")

    async def _check_service_permissions(
        service: AuthenticatedService = Depends(get_current_service),
    ) -> AuthenticatedService:
        missing = sorted(set(permissions) - set(service.permissions))
        if missing:
            logger.warning(
                "service_authorization_failed",
                service_name=service.service_name,
                required_permissions=permissions,
                missing_permissions=missing,
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Service lacks required permissions: {', '.join(missing)}",
            )
        return service

    _check_service_permissions.__solace_service_permissions__ = permissions  # type: ignore[attr-defined]
    return _check_service_permissions


def _canonical_uuid(value: str | UUID) -> str | None:
    """The canonical lower-case UUID string, or None when ``value`` is not a UUID."""
    if not isinstance(value, str | UUID):
        return None  # str() of an int would be re-read as hex and silently become another identity
    try:
        return str(UUID(str(value)))
    except ValueError:
        return None


async def can_access_subject(
    principal: AuthenticatedUser,
    subject_user_id: str | UUID,
    *,
    checker: SubjectAccessChecker | None = None,
) -> bool:
    """Whether ``principal`` may reach the PHI of ``subject_user_id`` (IF-04, D-21).

    True for the user themself, also through an on-behalf-of token, without a lookup. True for a
    clinician with their own access token and a second factor (D-08) when the user is assigned to them,
    or when they acknowledged a crisis episode of that user in the last ``CLINICIAN_ACK_ACCESS_HOURS``.
    False for every other role, admins included, and when either id is not a UUID. ``checker`` defaults to
    ``PostgresSubjectAccessChecker()``; a failed lookup raises and is never an answer.

    The answer does not depend on the verb: an assigned clinician passes for every one. A route that
    deletes a user's data must not use this check.
    """
    caller = _canonical_uuid(principal.user_id)
    subject = _canonical_uuid(subject_user_id)

    if caller is None or subject is None:
        reason = "not_a_uuid"
    elif caller == subject:
        return True
    elif (
        Role.CLINICIAN.value not in principal.roles
        or principal.token_type is not TokenType.ACCESS
        or principal.via_service is not None
    ):
        reason = "role"
    elif principal.mfa is not True:
        reason = "mfa"
    else:
        if checker is None:
            checker = PostgresSubjectAccessChecker()
        if await checker.is_assigned(caller, subject):
            return True
        if await checker.acknowledged_recent_episode(caller, subject, within_hours=CLINICIAN_ACK_ACCESS_HOURS):
            return True
        reason = "unassigned"

    # Canonical ids only: a rejected value may be an e-mail address or other PII.
    logger.warning("subject_access_denied", user_id=caller, subject_user_id=subject, reason=reason)
    return False


def set_subject_context(subject_user_id: str | UUID) -> Token:
    """Set the RLS user to the data owner; call it only after ``can_access_subject`` said True.

    Returns the token for ``reset_current_user_id``.

    Raises:
        ValueError: the value is not a UUID; nothing is set and the value is not echoed.
    """
    subject = _canonical_uuid(subject_user_id)
    if subject is None:
        raise ValueError("set_subject_context requires a UUID user id")
    from solace_common.request_context import set_current_user_id

    return set_current_user_id(subject)


async def authorize_subject(
    principal: AuthenticatedUser,
    subject_user_id: str | UUID,
    *,
    checker: SubjectAccessChecker | None = None,
) -> None:
    """Let ``principal`` act on the data of ``subject_user_id``, or raise 403 (IF-04, D-21).

    After success the RLS user is the data owner for the rest of the request; after a refusal or a
    failed lookup it is unchanged. Await it in an ``async def`` handler or an async dependency: a sync
    one runs on a copy of the context, so the RLS user would be lost. Never use it to guard the
    deletion of a user's data (see ``can_access_subject``).

    Raises:
        HTTPException: 403 with code ``SUBJECT_FORBIDDEN``.
    """
    if not await can_access_subject(principal, subject_user_id, checker=checker):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"code": "SUBJECT_FORBIDDEN", "message": "Not permitted for this user"},
        )
    set_subject_context(subject_user_id)


def _iter_dependency_calls(dependant: Dependant) -> Iterator[Any]:
    """Every dependency callable in ``dependant``'s tree, depth first."""
    for sub_dependant in dependant.dependencies:
        yield sub_dependant.call
        yield from _iter_dependency_calls(sub_dependant)


def _unguarded_service_routes(routes: list[Any], prefix: str = "") -> Iterator[str]:
    for route in routes:
        if isinstance(route, Mount):
            yield from _unguarded_service_routes(list(route.routes), prefix + route.path)
            continue
        if isinstance(route, APIRoute):
            label = ",".join(sorted(route.methods or ()))
        elif isinstance(route, APIWebSocketRoute):
            label = "WEBSOCKET"
        else:
            continue
        calls = list(_iter_dependency_calls(route.dependant))
        uses_service_auth = any(call is get_current_service for call in calls)
        guarded = any(hasattr(call, "__solace_service_permissions__") for call in calls)
        if uses_service_auth and not guarded:
            yield f"{label} {prefix}{route.path}"


def find_unguarded_service_routes(app: FastAPI) -> list[str]:
    """Routes that authenticate a service but check no service permission (IF-04).

    Returns sorted ``"<METHODS> <path>"`` strings (methods comma-joined; ``WEBSOCKET`` for
    a WebSocket route) for every HTTP or WebSocket route whose dependency tree contains
    ``get_current_service`` but no dependency made by ``require_service_permission``.
    Routes in mounted sub-applications are included with the mount prefix.
    """
    return sorted(_unguarded_service_routes(list(app.routes)))


# Convenience aliases
CurrentUser = AuthenticatedUser
CurrentService = AuthenticatedService
