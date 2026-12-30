"""
Solace-AI User Service - FastAPI Application Entry Point.

Provides user authentication, profile management, preferences, and consent tracking.
Implements JWT-based authentication with Argon2 password hashing.

The app is built by the shared IF-01 runtime (``create_service_app``) and the lifespan is
bracketed by ``service_runtime``. The runtime owns logging, the start-up guards, the Postgres
pool, the one Redis client, the health/metrics routes, CORS and the exception handlers; this
module composes the service from ``runtime.redis`` / ``runtime.pg_pool`` and registers every
service-owned stop with ``runtime.register_shutdown`` (MVP-107, MVP-328).

Architecture: Clean Architecture with DDD
- Domain: Entities, Value Objects, Domain Services
- Application: Use Cases, DTOs
- Infrastructure: Repositories, External Services
- Presentation: REST API
"""
from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, nullcontext
from datetime import datetime, timezone
from functools import partial
from typing import Any

from fastapi import APIRouter, FastAPI
import httpx
import structlog

from solace_common.peer_http import peer_limits
from solace_events.service_plane import erase_user_events
from solace_infrastructure.gdpr.consumer import watch_late_consumer
from solace_infrastructure.runtime import (
    ServiceRuntimeSpec,
    StartupDependencyError,
    create_service_app,
    service_runtime,
)
from solace_security import audit_runtime

from .config import RegistrationConfig, ServiceConfig, UserServiceSettings, allow_special_use_tlds
from .api import router as api_router
from .api_auth import auth_router
from .internal_api import internal_router
from .identity_wiring import _is_strict, start_identity, stop_identity
from .infrastructure.jwt_service import JWTService, TokenBlacklist
from .infrastructure.password_service import PasswordService
from .infrastructure.token_service import TokenService, create_token_service
from .password_reset import PasswordResetMailer, PasswordResetService, PasswordResetTokenStore
from .infrastructure.postgres_repository import PostgresAccountTokenRepository, PostgresErasureRequestRepository
from .infrastructure.repository import (
    RepositoryFactory,
    RepositoryConfig,
    UserRepository,
    UserPreferencesRepository,
    ConsentRepository,
    reset_repositories,
)
from .domain.consent import ConsentPolicySettings
from .domain.erasure import ERASURE_REPEAT_TASK, ERASURE_TRACKER_GROUP, repeat_erasures_forever
from .domain.on_call_cover import ON_CALL_COVER_TASK, watch_on_call_cover
from .domain.service import ServiceIntegrationSettings, UserService
from .auth import FailureCounter, RefreshRotationStore, SessionManager, SessionRevoker, StepUpGuard

logger = structlog.get_logger(__name__)

_SERVICE_CONFIG = ServiceConfig()

SPEC = ServiceRuntimeSpec(
    service_name="user-service",
    environment=_SERVICE_CONFIG.env,
    log_level=_SERVICE_CONFIG.log_level,
    uses_postgres=True,
    uses_redis=True,
    event_plane="publish_consume",
    handles_phi=True,
    audited=True,
    rate_limited=True,
    edge=True,
    max_request_body_bytes=65_536,  # the longest field is 4 KB; a stranger could fill the memory with larger bodies (WS-13.F11)
)


# The readiness check that reports a user event bridge that failed to start (outside strict).
EVENT_BRIDGE_CHECK = "event_bridge"


async def _event_bridge_unavailable() -> tuple[bool, str]:
    """Readiness check for a user event bridge that did not start: never ready."""
    return False, "unavailable"


class ServiceState:
    """Container for service dependencies following Clean Architecture."""

    def __init__(self) -> None:
        # Configuration
        self.settings: UserServiceSettings | None = None

        # Infrastructure Layer
        self.jwt_service: JWTService | None = None
        self.token_blacklist: TokenBlacklist | None = None
        self.password_service: PasswordService | None = None
        self.token_service: TokenService | None = None

        # Repository Layer
        self.repository_factory: RepositoryFactory | None = None
        self.user_repository: UserRepository | None = None
        self.preferences_repository: UserPreferencesRepository | None = None
        self.consent_repository: ConsentRepository | None = None

        # Domain Services
        self.user_service: UserService | None = None

        # Application Services
        self.session_manager: SessionManager | None = None
        self.session_revoker: SessionRevoker | None = None
        self.rotation_store: RefreshRotationStore | None = None
        self.step_up_guard: StepUpGuard | None = None
        self.failure_counter: FailureCounter | None = None

        # OAuth (REV-22) — inert unless Google OAuth is configured. When
        # oauth_settings is None the /auth/oauth/google/* routes return 404.
        self.oauth_settings: Any = None
        self.oauth_state_store: Any = None
        self.oauth_code_store: Any = None
        self.oauth_allowed_origins: Any = None
        self.oauth_http_client_factory: Any = None
        self.oauth_id_token_verifier: Any = None
        self.oauth_jwks_cache: Any = None
        self.oauth_account_repository: Any = None  # set with Google off too: the links are erased with the account

        # The second factor (MVP-344). Without the service no sign-in succeeds: nobody could say who has one.
        self.mfa_repository: Any = None
        self.mfa_service: Any = None

        # The forgotten password (MVP-099). Without the service both routes answer with an outage.
        self.password_reset_store: PasswordResetTokenStore | None = None
        self.password_reset: PasswordResetService | None = None

        # State tracking
        self.initialized: bool = False
        self.start_time: datetime = datetime.now(timezone.utc)
        self._stats: dict[str, int] = {
            "registrations": 0,
            "logins": 0,
            "token_refreshes": 0,
            "password_changes": 0,
        }

    @property
    def stats(self) -> dict[str, Any]:
        """Get service statistics."""
        user_service_stats = {}
        if self.user_service:
            user_service_stats = self.user_service.get_statistics()
        session_stats = {}
        if self.session_manager:
            session_stats = self.session_manager.get_statistics()
        return {
            **self._stats,
            **user_service_stats,
            **session_stats,
            # The routes count a change and a reset here, and the service counts the set-password links.
            "password_changes": self._stats["password_changes"] + user_service_stats.get("password_changes", 0),
            "uptime_seconds": (datetime.now(timezone.utc) - self.start_time).total_seconds(),
        }

    def increment_stat(self, stat: str) -> None:
        """Increment a statistic counter."""
        if stat in self._stats:
            self._stats[stat] += 1

    def reset(self) -> None:
        """Reset service state for testing."""
        # Reset repositories
        if self.repository_factory:
            self.repository_factory.reset()

        # Reset global repository state
        reset_repositories()

        # Clear statistics
        self._stats = {
            "registrations": 0,
            "logins": 0,
            "token_refreshes": 0,
            "password_changes": 0,
        }


# Module-level state for test access
_state: ServiceState | None = None


async def build_user_service_state(runtime: Any, app: FastAPI) -> ServiceState:
    """Compose the user service from the runtime's datastores and store it on ``app.state.service``.

    The identity half (JWT, password, sessions, auth, OAuth state) is composed by
    ``identity_wiring.start_identity`` on the runtime's one Redis client. Without it (no
    ``REDIS_URL``), a strict environment refuses to start; dev and test log one
    ``identity_redis_unavailable`` warning and use in-memory stores.

    Raises:
        StartupDependencyError: in a strict environment when ``runtime.redis`` is None or
            ``USER_SERVICE_FRONTEND_URL`` is a local address or not https, and with ``REGISTRATION_ADMISSION=open``.
        ValueError: when ``USER_EMAIL_ALLOW_SPECIAL_USE_TLDS`` names a non-special-use TLD.
        RuntimeError: when ``FERNET_TOKEN_KEY`` is unset.
    """
    global _state

    # --- 1. Configuration ---
    settings = UserServiceSettings()

    # Test-only (WS-05.4): USER_EMAIL_ALLOW_SPECIAL_USE_TLDS lets email addresses use the listed
    # special-use TLDs (the e2e harness registers at @test.invalid). Empty by default; a name that is not
    # a special-use name fails startup here, before any I/O.
    allow_special_use_tlds(settings.email_validation.allow_special_use_tlds)

    # Who may register (WS-14.F7): everybody, or whom an operator admitted. Checked before any I/O as well.
    registration = RegistrationConfig()
    try:
        registration.validate_for_environment(SPEC.environment)
    except ValueError as exc:
        raise StartupDependencyError("registration_admission", str(exc)) from None

    # MVP-107: the identity stores (blacklist, sessions, OAuth state) and the JWT, password, session
    # and auth services are composed by identity_wiring (WS-14.3) on the runtime's Redis client;
    # a strict boot without Redis raises StartupDependencyError there.
    state = ServiceState()
    state.settings = settings
    app.state.service = state
    await start_identity(runtime, app)
    password_service = state.password_service

    # MVP-035: a verification email needs a link its reader can open and a service token. The runtime
    # has already minted one (start_service_tokens), or refused a strict start.
    integration_settings = ServiceIntegrationSettings()
    try:
        integration_settings.validate_for_environment(SPEC.environment)
    except ValueError as exc:
        raise StartupDependencyError("verification_links", str(exc)) from None

    # --- 2. Infrastructure Layer ---

    # The token service's Fernet key MUST be set: it is persistent across restarts. User PII does not use it:
    # the repositories encrypt it with the PHI codec, which the runtime has already loaded (handles_phi, MVP-218).
    token_encryption_key = os.environ.get("FERNET_TOKEN_KEY")
    if not token_encryption_key:
        raise RuntimeError(
            "FERNET_TOKEN_KEY environment variable must be set. "
            "Generate with: python -c 'from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())'"
        )

    token_service = create_token_service(
        encryption_key=token_encryption_key.encode(),
        email_verification_expire_hours=settings.verification_token_expiry_hours,
    )

    # --- 3. Repository Layer ---
    # The repositories share the service's one "default" pool (ConnectionPoolManager, built from
    # POSTGRES_* as solace_app; R-02.8). There is no private per-service database client.
    repository_factory = RepositoryFactory(RepositoryConfig(use_postgres=True))

    user_repository = repository_factory.get_user_repository()
    preferences_repository = repository_factory.get_preferences_repository()
    consent_repository = repository_factory.get_consent_repository()

    # One client for every mail, built before the first request. Building one makes a TLS context, which holds all other requests
    # up for some 10 ms. Only an address with an account gets a mail, so that would tell a stranger which one has (MVP-099).
    mail_client = httpx.AsyncClient(timeout=integration_settings.request_timeout, limits=peer_limits())
    runtime.register_shutdown("mail_client", mail_client.aclose)

    def shared_mail_client() -> nullcontext[httpx.AsyncClient]:
        return nullcontext(mail_client)  # a mail must not close it

    # --- 4. Domain Layer ---
    user_service = UserService(
        user_repository=user_repository,
        preferences_repository=preferences_repository,
        consent_repository=consent_repository,
        password_service=password_service,
        integration_settings=integration_settings,
        max_login_attempts=settings.security.max_login_attempts,
        lockout_duration_minutes=settings.security.lockout_duration_minutes,
        verification_token_expiry_hours=settings.service.email_verification_expiry_hours,
        account_token_repository=PostgresAccountTokenRepository(),
        http_client_factory=shared_mail_client,
        erasure_request_repository=PostgresErasureRequestRepository(),
        event_plane=runtime.event_plane,
        erase_events=erase_user_events if runtime.event_plane is not None else None,
        oauth_account_repository=state.oauth_account_repository,  # set by identity (WS-08.12)
        mfa_repository=state.mfa_repository,  # likewise (WS-08.17)
        password_reset_store=state.password_reset_store,  # likewise (WS-08.18)
        strict=_is_strict(SPEC.environment),
        consent_policy=ConsentPolicySettings(),  # an invalid document version refuses the start
        admitted_only=registration.admission == "list",
    )

    # --- Store in App State ---
    state.token_service = token_service
    state.repository_factory = repository_factory
    state.user_repository = user_repository
    state.preferences_repository = preferences_repository
    state.consent_repository = consent_repository
    state.user_service = user_service
    state.password_reset = PasswordResetService(
        state.password_reset_store, user_repository, password_service, state.session_revoker,
        PasswordResetMailer(settings=integration_settings, http_client_factory=shared_mail_client),
        oauth_account_repository=state.oauth_account_repository, mfa_repository=state.mfa_repository,
    )

    state.initialized = True
    app.state.service = state
    _state = state

    logger.info(
        "user_service_initialized",
        identity_store_backend="redis" if runtime.redis is not None else "memory",
        jwt_algorithm=state.jwt_service.config.algorithm,
        access_token_minutes=settings.access_token_expire_minutes,
        refresh_token_days=settings.refresh_token_expire_days,
        session_timeout_minutes=settings.service.session_timeout_minutes,
    )
    return state


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Compose the user service inside the IF-01 runtime bracket."""
    async with service_runtime(app, SPEC) as runtime:
        state = await build_user_service_state(runtime, app)

        async def _release_state() -> None:
            global _state
            logger.info("user_service_shutting_down", stats=state.stats)
            state.initialized = False
            _state = None

        # Registered first so it runs last (closers run in reverse registration order).
        runtime.register_shutdown("user_service_state", _release_state)
        runtime.register_shutdown("identity", stop_identity)

        # Kafka event bridge for cross-service publishing, on the runtime's pool (durable outbox).
        # Strict: a start failure stops the service (user lifecycle and consent events, incl.
        # erasure, must reach their consumers). Dev/test: the service still boots without a
        # broker, and a critical readiness check keeps /ready at 503 until it is fixed.
        from .infrastructure.event_bridge import initialize_event_bridge

        bridge = None
        if _is_strict(SPEC.environment):
            bridge = await initialize_event_bridge(postgres_pool=runtime.pg_pool)
        else:
            try:
                bridge = await initialize_event_bridge(postgres_pool=runtime.pg_pool)
            except Exception as exc:
                # The exception text can carry a broker or database URL: class name only.
                logger.warning("user_event_bridge_unavailable", error_type=type(exc).__name__)
                runtime.register_readiness_check(EVENT_BRIDGE_CHECK, _event_bridge_unavailable, critical=True)
        if bridge is not None:
            state.event_bridge = bridge
            runtime.register_shutdown("user_event_bridge", bridge.stop)

        # Every service that holds a user's data reports its erasure on this subscription (MVP-029).
        if runtime.event_plane is not None:
            runtime.event_plane.subscribe(
                "solace.users", ["user.erasure.completed"], state.user_service.handle_erasure_completed,
                group_id=ERASURE_TRACKER_GROUP)
            # Before the repeats: this registers a stop of the whole event plane, and closers run in reverse order.
            watch_late_consumer(runtime, ERASURE_TRACKER_GROUP)
            # Erases what was stored after an erasure (WS-14.F3). It needs no graceful stop: a repeat cut off is made later.
            repeats = state.settings.erasure_repeat
            runtime.register_background_task(ERASURE_REPEAT_TASK, asyncio.create_task(repeat_erasures_forever(
                partial(state.user_service.repeat_due_erasures, repeats.delays),
                interval_seconds=repeats.check_seconds), name=ERASURE_REPEAT_TASK))
        elif _is_strict(SPEC.environment):
            raise StartupDependencyError("event_plane", "account erasure needs a running event plane")

        # How many primaries are on call, for the alert at zero (WS-14.F7). It only reads.
        runtime.register_background_task(ON_CALL_COVER_TASK, asyncio.create_task(
            watch_on_call_cover(state.user_service.count_on_call_primaries), name=ON_CALL_COVER_TASK))

        # The one service that checks the audit chain, which all services share. Without a configured trail
        # (outside strict, already a failed readiness check) it would report a broken chain.
        if audit_runtime._runtime is not None:
            stop_verifier = asyncio.Event()

            async def _stop_audit_chain_verifier() -> None:
                stop_verifier.set()

            runtime.register_background_task("audit_chain_verifier", asyncio.create_task(
                audit_runtime.audit_chain_verifier(stop_event=stop_verifier)))
            runtime.register_shutdown("audit_chain_verifier_stop", _stop_audit_chain_verifier)
        yield


# Identity (auth, OAuth, JWKS) is one router built by api_auth (WS-14.3); WS-08 extends it in place.
ROUTERS: list[tuple[APIRouter, str]] = [
    (auth_router, ""),
    (api_router, "/api/v1"),
    (internal_router, "/api/v1/internal"),
]


def create_app() -> FastAPI:
    """Build a fresh user-service app on the shared IF-01 runtime."""
    return create_service_app(SPEC, lifespan=lifespan, routers=ROUTERS, title="Solace-AI User Service")


# Create application instance
app = create_app()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8007,
        reload=True,
        log_level="info",
    )
