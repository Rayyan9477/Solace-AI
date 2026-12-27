"""
Solace-AI Service-to-Service Authentication.
Provides service identity verification and token management for inter-service communication.
"""
from __future__ import annotations

import re
import threading
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import Enum
from typing import TYPE_CHECKING, Any
from uuid import UUID

import httpx
import structlog
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from solace_common.peer_http import peer_limits
from solace_common.request_context import get_correlation_headers

from .auth import AuthSettings, InMemoryTokenBlacklist, JWTManager, TokenType
from .keys import TokenKeyConfigError, token_key_config_reason

if TYPE_CHECKING:
    from starlette.requests import Request

logger = structlog.get_logger(__name__)

# On-behalf-of tokens (IF-04, D-03) are short-lived: at most five minutes.
OBO_TOKEN_TTL_SECONDS = 300

# Outbound correlation ids must be header-safe. Same shape the IF-01 ingress middleware
# accepts (solace_infrastructure.runtime.http.ID_PATTERN); anything else is dropped, so a
# client-supplied id bound into the log context can never inject or break a header.
_CORRELATION_ID_PATTERN = re.compile(r"[A-Za-z0-9._:-]{1,128}")
_CORRELATION_FIELDS: tuple[tuple[str, str], ...] = (
    ("request_id", "X-Request-ID"),
    ("correlation_id", "X-Correlation-ID"),
    ("turn_id", "X-Turn-ID"),
)


class ServiceIdentity(str, Enum):
    """Known service identities in the Solace-AI platform."""
    ORCHESTRATOR = "orchestrator-service"
    SAFETY = "safety-service"
    THERAPY = "therapy-service"
    DIAGNOSIS = "diagnosis-service"
    PERSONALITY = "personality-service"
    MEMORY = "memory-service"
    USER = "user-service"
    NOTIFICATION = "notification-service"
    ANALYTICS = "analytics-service"


class ServicePermission(str, Enum):
    """Permissions for inter-service operations."""
    # Read operations
    READ_USER = "service:read:user"
    READ_SAFETY = "service:read:safety"
    READ_THERAPY = "service:read:therapy"
    READ_DIAGNOSIS = "service:read:diagnosis"
    READ_PERSONALITY = "service:read:personality"
    READ_MEMORY = "service:read:memory"
    READ_NOTIFICATION = "service:read:notification"
    # Write operations
    WRITE_USER = "service:write:user"
    WRITE_SAFETY = "service:write:safety"
    WRITE_THERAPY = "service:write:therapy"
    WRITE_DIAGNOSIS = "service:write:diagnosis"
    WRITE_PERSONALITY = "service:write:personality"
    WRITE_MEMORY = "service:write:memory"
    WRITE_NOTIFICATION = "service:write:notification"
    WRITE_ANALYTICS = "service:write:analytics"
    # Critical operations
    TRIGGER_ESCALATION = "service:escalate"
    SEND_CRISIS_ALERT = "service:crisis_alert"
    DELETE_USER_DATA = "service:delete_user_data"
    # Acting for a user (on-behalf-of tokens) and the clinician on-call roster
    ACT_FOR_USER = "service:act_for_user"
    READ_ONCALL_ROSTER = "service:read:oncall"


# Service permission matrix - defines what each service can access. Receivers resolve a
# caller's permissions from here (``resolve_service_permissions``), never from token claims.
SERVICE_PERMISSIONS: dict[ServiceIdentity, list[ServicePermission]] = {
    ServiceIdentity.ORCHESTRATOR: [
        # Orchestrator needs access to all services
        ServicePermission.READ_USER,
        ServicePermission.READ_SAFETY,
        ServicePermission.READ_THERAPY,
        ServicePermission.READ_DIAGNOSIS,
        ServicePermission.READ_PERSONALITY,
        ServicePermission.READ_MEMORY,
        ServicePermission.WRITE_THERAPY,
        ServicePermission.WRITE_MEMORY,
        ServicePermission.WRITE_PERSONALITY,
        # The only service that may act for a user (obo tokens, D-03)
        ServicePermission.ACT_FOR_USER,
    ],
    ServiceIdentity.SAFETY: [
        # No WRITE_NOTIFICATION: notification-service is the only pager (D-28)
        ServicePermission.READ_USER,
        ServicePermission.TRIGGER_ESCALATION,
        ServicePermission.SEND_CRISIS_ALERT,
    ],
    ServiceIdentity.THERAPY: [
        # It calls memory-service only: the orchestrator hands it the diagnosis and the style
        ServicePermission.READ_USER,
        ServicePermission.READ_MEMORY,
        ServicePermission.WRITE_MEMORY,
    ],
    ServiceIdentity.DIAGNOSIS: [
        ServicePermission.READ_USER,
        ServicePermission.WRITE_MEMORY,
    ],
    ServiceIdentity.PERSONALITY: [
        ServicePermission.READ_USER,
    ],
    ServiceIdentity.MEMORY: [
        ServicePermission.READ_USER,
    ],
    # User service is the source of truth for users; it only sends notifications
    ServiceIdentity.USER: [
        ServicePermission.WRITE_NOTIFICATION,
    ],
    ServiceIdentity.NOTIFICATION: [
        ServicePermission.READ_USER,
        ServicePermission.READ_ONCALL_ROSTER,
    ],
    ServiceIdentity.ANALYTICS: [],
}


def resolve_service_permissions(service_name: str) -> list[str]:
    """Return the permission values the matrix grants ``service_name`` (IF-04).

    Raises:
        ValueError: ``service_name`` is not a known ServiceIdentity. Unknown services get
            nothing, never a default.
    """
    try:
        identity = ServiceIdentity(service_name)
    except ValueError:
        raise ValueError(f"Unknown service identity: {service_name!r}") from None
    return [p.value for p in SERVICE_PERMISSIONS.get(identity, [])]


def _canonical_obo_subject(on_behalf_of: object) -> str:
    """The canonical lower-case UUID string for an obo subject, else ``ValueError``."""
    if not isinstance(on_behalf_of, str | UUID):
        raise ValueError("on_behalf_of must be a user UUID")
    try:
        return str(UUID(str(on_behalf_of)))
    except ValueError:
        # The rejected value is not echoed: it may be an email or other PII.
        raise ValueError("on_behalf_of must be a user UUID") from None


class ServiceAuthSettings(BaseSettings):
    """Service authentication configuration."""
    service_name: str = Field(..., description="Name of this service")
    service_token_expire_minutes: int = Field(default=60, ge=5, le=1440)
    token_refresh_threshold_seconds: int = Field(default=300)
    enable_token_caching: bool = Field(default=True)
    cache_ttl_seconds: int = Field(default=300)
    require_service_auth: bool = Field(default=True)
    allowed_services: list[str] = Field(
        default_factory=lambda: [s.value for s in ServiceIdentity],
        description="List of allowed service names that can call this service",
    )
    model_config = SettingsConfigDict(
        env_prefix="SERVICE_AUTH_",
        env_file=".env",
        extra="ignore"
    )


@dataclass
class ServiceCredentials:
    """Service credentials for authentication."""
    service_name: str
    token: str
    expires_at: datetime
    permissions: list[str] = field(default_factory=list)
    refresh_threshold_seconds: int = 300
    issued_at: datetime | None = None

    @property
    def is_expired(self) -> bool:
        return datetime.now(UTC) >= self.expires_at

    @property
    def should_refresh(self) -> bool:
        """Check if token should be refreshed based on threshold.

        A token that was issued in the future is refreshed too: the clock was set back since, and every peer refuses it.
        """
        now = datetime.now(UTC)
        if self.issued_at is not None and now < self.issued_at:
            return True
        return (self.expires_at - now).total_seconds() < self.refresh_threshold_seconds


@dataclass
class ServiceAuthResult:
    """Result of service authentication."""
    authenticated: bool
    service_name: str | None = None
    permissions: list[str] = field(default_factory=list)
    error: str | None = None

    @classmethod
    def success(cls, service_name: str, permissions: list[str]) -> ServiceAuthResult:
        return cls(authenticated=True, service_name=service_name, permissions=permissions)

    @classmethod
    def failure(cls, error: str) -> ServiceAuthResult:
        return cls(authenticated=False, error=error)


class ServiceTokenManager:
    """
    Manages service tokens for inter-service authentication.

    Handles token creation, validation, caching, and automatic refresh. With service keys
    (``SERVICE_TOKEN_*``, MVP-209) it signs only as its own ``service_name``.
    """

    def __init__(
        self,
        auth_settings: AuthSettings | None = None,
        service_settings: ServiceAuthSettings | None = None,
    ) -> None:
        self._auth_settings = auth_settings
        self._service_settings = service_settings
        self._jwt_manager = self._build_jwt_manager() if auth_settings else None
        self._token_cache: dict[str, ServiceCredentials] = {}

    @property
    def service_name(self) -> str | None:
        """This process's own service identity (``ServiceAuthSettings.service_name``)."""
        return self._service_settings.service_name if self._service_settings else None

    @property
    def signs_with_service_key(self) -> bool:
        """Whether this process signs its tokens with a key of its own (RS256), not with the shared secret."""
        return self._get_jwt_manager().signs_with_service_key

    def _build_jwt_manager(self) -> JWTManager:
        return JWTManager(
            self._auth_settings, token_blacklist=InMemoryTokenBlacklist(), service_name=self.service_name
        )

    def _require_own_identity(self, service_name: str) -> None:
        """Raise ValueError when service keys are configured and ``service_name`` is not this process's own."""
        if self._get_jwt_manager().has_service_keys and service_name != self.service_name:
            logger.error("service_token_refused", service_name=self.service_name, reason="not_its_own_identity")
            raise ValueError(f"{self.service_name or 'A process without a service name'} may sign only its own service tokens")

    def _get_jwt_manager(self) -> JWTManager:
        """Get or create JWT manager."""
        if self._jwt_manager is None:
            try:
                self._jwt_manager = self._build_jwt_manager()
            except Exception as e:
                reason = token_key_config_reason(e)
                if reason is not None:
                    raise TokenKeyConfigError(reason) from None
                logger.error("jwt_manager_creation_failed", error=str(e))
                raise ValueError(
                    "JWT manager not configured. Set AUTH_SECRET_KEY environment variable."
                ) from e
        return self._jwt_manager

    def create_service_token(
        self,
        service_name: str,
        target_service: str | None = None,
        additional_permissions: list[str] | None = None,
        expire_minutes: int | None = None,
        *,
        on_behalf_of: str | None = None,
    ) -> ServiceCredentials:
        """
        Create a service token for inter-service communication.

        Args:
            service_name: Name of the calling service
            target_service: Optional target service for scoped permissions
            additional_permissions: Additional permissions to include
            expire_minutes: Custom expiration time
            on_behalf_of: User UUID to act for (obo token, IF-04). The token carries
                ``metadata.obo_sub``, lives at most ``OBO_TOKEN_TTL_SECONDS`` and is never
                cached. Only a service granted ``service:act_for_user`` may mint one.

        Returns:
            ServiceCredentials with the token and metadata

        Raises:
            ValueError: unknown service, ``on_behalf_of`` not a UUID, an obo token
                requested by a service that may not act for a user, or, with service keys,
                a service that is not this process's own.
        """
        # Validate the obo subject before anything else: nothing is minted for a bad value.
        obo_sub = _canonical_obo_subject(on_behalf_of) if on_behalf_of is not None else None

        self._require_own_identity(service_name)
        jwt_manager = self._get_jwt_manager()

        # Get base permissions for the service
        service_identity = self._get_service_identity(service_name)
        base_permissions = [
            p.value for p in SERVICE_PERMISSIONS.get(service_identity, [])
        ]
        if obo_sub is not None and ServicePermission.ACT_FOR_USER.value not in base_permissions:
            logger.error("obo_token_refused", service_name=service_name, reason="no_act_for_user_grant")
            raise ValueError(f"Service {service_name!r} may not act for a user")

        # Add additional permissions if provided (validated against known permissions)
        valid_permission_values = {p.value for p in ServicePermission}
        validated_additional = [
            p for p in (additional_permissions or [])
            if p in valid_permission_values
        ]
        if additional_permissions and len(validated_additional) != len(additional_permissions):
            rejected = set(additional_permissions) - valid_permission_values
            logger.warning("rejected_unknown_permissions", rejected=list(rejected), service=service_name)
        all_permissions = list(set(base_permissions + validated_additional))

        # Create expiration
        expire_mins = expire_minutes or (
            self._service_settings.service_token_expire_minutes
            if self._service_settings
            else 60
        )
        if obo_sub is not None:
            # An obo token never outlives OBO_TOKEN_TTL_SECONDS, whatever was asked for.
            obo_max_minutes = OBO_TOKEN_TTL_SECONDS // 60
            expire_mins = min(expire_minutes or obo_max_minutes, obo_max_minutes)
        issued_at = datetime.now(UTC)
        expires_at = issued_at + timedelta(minutes=expire_mins)

        # Create the token
        token = jwt_manager.create_service_token(
            service_name=service_name,
            permissions=all_permissions,
            expire_minutes=expire_mins,
            extra_metadata={"obo_sub": obo_sub} if obo_sub is not None else None,
        )

        refresh_threshold = (
            self._service_settings.token_refresh_threshold_seconds
            if self._service_settings
            else 300
        )
        credentials = ServiceCredentials(
            service_name=service_name,
            token=token,
            expires_at=expires_at,
            permissions=all_permissions,
            refresh_threshold_seconds=refresh_threshold,
            issued_at=issued_at,
        )

        if obo_sub is not None:
            # obo tokens name one user: minted per call, never written to the cache.
            logger.debug(
                "service_obo_token_created",
                service_name=service_name,
                target_service=target_service,
                expires_at=expires_at.isoformat(),
            )
            return credentials

        # Cache the token if enabled
        if self._service_settings and self._service_settings.enable_token_caching:
            cache_key = f"{service_name}:{target_service or 'all'}"
            self._token_cache[cache_key] = credentials

        logger.debug(
            "service_token_created",
            service_name=service_name,
            target_service=target_service,
            expires_at=expires_at.isoformat(),
        )

        return credentials

    def get_cached_token(
        self,
        service_name: str,
        target_service: str | None = None,
    ) -> ServiceCredentials | None:
        """Get cached token if valid, or None if expired/missing."""
        cache_key = f"{service_name}:{target_service or 'all'}"
        credentials = self._token_cache.get(cache_key)

        if credentials is None:
            return None

        # Check if expired or should refresh
        if credentials.is_expired or credentials.should_refresh:
            del self._token_cache[cache_key]
            return None

        return credentials

    def get_or_create_token(
        self,
        service_name: str,
        target_service: str | None = None,
    ) -> ServiceCredentials:
        """Get cached token or create a new one. Raises as ``create_service_token`` does."""
        cached = self.get_cached_token(service_name, target_service)
        if cached:
            return cached
        return self.create_service_token(service_name, target_service)

    def validate_service_token(
        self,
        token: str,
        required_permissions: list[str] | None = None,
    ) -> ServiceAuthResult:
        """
        Validate a service token.

        The caller's permissions are resolved receiver-side from SERVICE_PERMISSIONS for
        the verified service name (IF-04); the token's ``permissions`` claim is ignored.

        Args:
            token: The JWT token to validate
            required_permissions: Permissions required for the operation

        Returns:
            ServiceAuthResult indicating success or failure
        """
        jwt_manager = self._get_jwt_manager()

        # Decode and validate the token
        result = jwt_manager.decode_token(token, TokenType.SERVICE)

        if not result.success or not result.payload:
            return ServiceAuthResult.failure(
                result.error_message or "Invalid service token"
            )

        payload = result.payload

        # Verify service identity
        if not payload.sub.startswith("service:"):
            return ServiceAuthResult.failure("Not a service token")

        service_name = payload.sub.removeprefix("service:")
        if payload.metadata.get("service_name") != service_name:
            return ServiceAuthResult.failure("Service identity claims disagree")

        # Check if service is allowed
        if self._service_settings:
            if service_name not in self._service_settings.allowed_services:
                return ServiceAuthResult.failure(
                    f"Service {service_name} not allowed"
                )

        # Resolve the grants from the matrix; an unknown identity gets nothing.
        try:
            granted = resolve_service_permissions(service_name)
        except ValueError:
            return ServiceAuthResult.failure("Unknown service identity")

        # Check required permissions
        if required_permissions:
            missing = set(required_permissions) - set(granted)
            if missing:
                return ServiceAuthResult.failure(
                    f"Missing required permissions: {missing}"
                )

        return ServiceAuthResult.success(service_name, granted)

    def clear_cache(self, service_name: str | None = None) -> None:
        """Clear token cache."""
        if service_name:
            keys_to_remove = [
                k for k in self._token_cache if k.startswith(f"{service_name}:")
            ]
            for key in keys_to_remove:
                del self._token_cache[key]
        else:
            self._token_cache.clear()

    def _get_service_identity(self, service_name: str) -> ServiceIdentity:
        """Get ServiceIdentity enum from service name.

        Raises:
            ValueError: If service_name doesn't match any known ServiceIdentity.
                Unknown services must NOT be granted default permissions.
        """
        try:
            return ServiceIdentity(service_name)
        except ValueError:
            logger.error(
                "unknown_service_identity_rejected",
                service_name=service_name,
                known_services=[s.value for s in ServiceIdentity],
            )
            raise ValueError(
                f"Unknown service identity: '{service_name}'. "
                f"Known services: {[s.value for s in ServiceIdentity]}"
            ) from None


class ServiceAuthenticatedClient:
    """
    HTTP client wrapper that automatically adds service authentication.

    Wraps httpx.AsyncClient with automatic service token injection.
    """

    def __init__(
        self,
        service_name: str,
        token_manager: ServiceTokenManager,
        base_url: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        self._service_name = service_name
        self._token_manager = token_manager
        self._base_url = base_url
        self._timeout = timeout
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client."""
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                timeout=httpx.Timeout(self._timeout),
                limits=peer_limits(),
            )
        return self._client

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client:
            await self._client.aclose()
            self._client = None

    def _get_auth_headers(self, target_service: str | None = None) -> dict[str, str]:
        """Get authentication headers with service token."""
        credentials = self._token_manager.get_or_create_token(
            self._service_name, target_service
        )
        return {
            "Authorization": f"Bearer {credentials.token}",
            "X-Service-Name": self._service_name,
        }

    async def request(
        self,
        method: str,
        url: str,
        target_service: str | None = None,
        **kwargs: Any,
    ) -> httpx.Response:
        """Make authenticated HTTP request."""
        client = await self._get_client()
        headers = kwargs.pop("headers", {})
        headers.update(self._get_auth_headers(target_service))
        return await client.request(method, url, headers=headers, **kwargs)

    async def get(
        self,
        url: str,
        target_service: str | None = None,
        **kwargs: Any,
    ) -> httpx.Response:
        """Make authenticated GET request."""
        return await self.request("GET", url, target_service, **kwargs)

    async def post(
        self,
        url: str,
        target_service: str | None = None,
        **kwargs: Any,
    ) -> httpx.Response:
        """Make authenticated POST request."""
        return await self.request("POST", url, target_service, **kwargs)

    async def put(
        self,
        url: str,
        target_service: str | None = None,
        **kwargs: Any,
    ) -> httpx.Response:
        """Make authenticated PUT request."""
        return await self.request("PUT", url, target_service, **kwargs)

    async def delete(
        self,
        url: str,
        target_service: str | None = None,
        **kwargs: Any,
    ) -> httpx.Response:
        """Make authenticated DELETE request."""
        return await self.request("DELETE", url, target_service, **kwargs)


# FastAPI dependency for service authentication
def get_service_auth_dependency(
    token_manager: ServiceTokenManager,
    required_permissions: list[str] | None = None,
) -> Callable[..., Awaitable[ServiceAuthResult]]:
    """
    Create a FastAPI dependency for service authentication.

    This is a *factory* — it synchronously returns an awaitable dependency that
    FastAPI can inject. Do NOT mark the factory async; FastAPI calls it during
    route setup (not per-request) and expects an immediate callable.

    The inner ``_verify_service`` dependency uses ``Header(None)`` so FastAPI
    extracts the ``Authorization`` request header. Without ``Header()``, the
    parameter would be treated as a body field and no header value would ever
    reach the dependency, causing every request to fail with
    "Missing Authorization header" even with a valid token (NEW-05).

    Usage:
        from fastapi import Depends

        verify_service = get_service_auth_dependency(
            token_manager, ["service:read:memory"]
        )

        @app.get("/internal/endpoint")
        async def internal_endpoint(
            service_auth: ServiceAuthResult = Depends(verify_service),
        ):
            if not service_auth.authenticated:
                raise HTTPException(status_code=401, detail=service_auth.error)
            ...
    """
    from fastapi import Header

    async def _verify_service(
        authorization: str | None = Header(default=None, alias="Authorization"),
    ) -> ServiceAuthResult:
        if not authorization:
            return ServiceAuthResult.failure("Missing Authorization header")

        if not authorization.startswith("Bearer "):
            return ServiceAuthResult.failure("Invalid Authorization format")

        token = authorization[7:]  # Remove "Bearer " prefix
        return token_manager.validate_service_token(token, required_permissions)

    return _verify_service


# Module-level singleton
_service_token_manager: ServiceTokenManager | None = None
_service_token_manager_lock = threading.Lock()


def get_service_token_manager() -> ServiceTokenManager:
    """Get or create the global service token manager (thread-safe)."""
    global _service_token_manager
    if _service_token_manager is None:
        with _service_token_manager_lock:
            if _service_token_manager is None:
                _service_token_manager = ServiceTokenManager()
    return _service_token_manager


def initialize_service_auth(
    auth_settings: AuthSettings | None = None,
    service_settings: ServiceAuthSettings | None = None,
) -> ServiceTokenManager:
    """Initialize the service authentication system."""
    global _service_token_manager
    _service_token_manager = ServiceTokenManager(auth_settings, service_settings)
    return _service_token_manager


# ---------------------------------------------------------------------------
# Outbound header helpers (IF-04)
# ---------------------------------------------------------------------------


def correlation_headers() -> dict[str, str]:
    """The X-Request-ID / X-Correlation-ID / X-Turn-ID headers for an outbound hop.

    Starts from the request context (``get_correlation_headers()``) and is overridden, key by
    key, by the structlog contextvars ``request_id``, ``correlation_id`` and ``turn_id`` when
    bound: the more specific binding wins, so a WebSocket frame's turn id is the one sent.
    A value that is not header-safe is dropped (falling back to the request-context value)
    and only the header name is logged, never the value.
    """
    from_request = get_correlation_headers()
    bound = structlog.contextvars.get_contextvars()
    headers: dict[str, str] = {}
    for key, header in _CORRELATION_FIELDS:
        for candidate in (bound.get(key), from_request.get(header)):
            if candidate is None or candidate == "":
                continue
            value = str(candidate)
            if _CORRELATION_ID_PATTERN.fullmatch(value):
                headers[header] = value
                break
            logger.warning("outbound_correlation_id_dropped", header=header)
    return headers


async def service_auth_headers(
    target_service: str,
    *,
    on_behalf_of: str | None = None,
) -> dict[str, str]:
    """``Authorization: Bearer <service token>`` for this process plus ``correlation_headers()``.

    Plain tokens come from the cache (``get_or_create_token``); an obo token is minted per
    call and never cached. Token-minting errors (for example a non-UUID ``on_behalf_of``)
    propagate to the caller.

    Raises:
        RuntimeError: ``initialize_service_auth()`` has not run with a ``service_name``.
    """
    manager = _service_token_manager
    service_name = manager.service_name if manager is not None else None
    if manager is None or not service_name:
        raise RuntimeError(
            "service auth is not initialized: call initialize_service_auth() with "
            "ServiceAuthSettings(service_name=...) at startup"
        )
    if on_behalf_of is None:
        credentials = manager.get_or_create_token(service_name, target_service)
    else:
        credentials = manager.create_service_token(
            service_name, target_service, on_behalf_of=on_behalf_of
        )
    return {**correlation_headers(), "Authorization": f"Bearer {credentials.token}"}


def forwarded_auth_headers(request: Request) -> dict[str, str]:
    """The inbound ``Authorization`` header unchanged plus ``correlation_headers()``.

    For same-user hops (therapy to memory, WS-15): the service handling an obo request
    forwards that credential and never mints its own obo token. A request without an
    ``Authorization`` header yields only the correlation headers.
    """
    headers = correlation_headers()
    authorization = request.headers.get("authorization")
    if authorization:
        headers["Authorization"] = authorization
    return headers
