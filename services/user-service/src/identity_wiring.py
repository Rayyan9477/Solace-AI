"""
Solace-AI User Service - identity composition.

Builds the identity half of the user service on the IF-01 runtime: the JWT key manager and
token blacklist, the password service, the session manager, the refresh rotation store, the
step-up guard, the authentication service, the links to external accounts, the second factors and the password reset tokens (on the
runtime's Postgres pool), the Google OAuth state and code stores and the cache of Google's signing keys. Every Redis-backed store uses the runtime's one Redis client
(``runtime.redis``). Split verbatim out of ``main.build_user_service_state`` (WS-14.3).

``start_identity`` fills ``app.state.service`` (the ``ServiceState`` that ``main`` created) and
``stop_identity`` is registered with ``runtime.register_shutdown("identity", ...)``.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
import functools
from typing import Any
from urllib.parse import urlsplit

from fastapi import FastAPI
import structlog

from solace_infrastructure.runtime import StartupDependencyError, is_strict_environment
from solace_security.auth import AuthSettings, require_strict_token_settings
from solace_security.keys import KeyManager, token_key_config_reason
from solace_security.middleware import build_token_blacklist

from .infrastructure.jwt_service import (
    IdentityConfigError,
    InMemoryTokenBlacklist,
    JWTConfig,
    JWTService,
    TokenBlacklist,
)
from .infrastructure.mfa_repository import InMemoryMFARepository, PostgresMFARepository
from .infrastructure.oauth_account_repository import InMemoryOAuthAccountRepository, PostgresOAuthAccountRepository
from .infrastructure.password_service import PasswordService, PasswordConfig
from .auth import (
    AuthenticationService,
    FailureCounter,
    InMemoryFailureCounter,
    InMemoryRefreshRotationStore,
    RedisFailureCounter,
    RedisRefreshRotationStore,
    RedisSessionManager,
    RefreshRotationStore,
    SessionConfig,
    SessionManager,
    SessionRevoker,
    StepUpGuard,
)
from .mfa import MFAService
from .password_reset import InMemoryPasswordResetTokenStore, PostgresPasswordResetTokenStore

logger = structlog.get_logger(__name__)


def _is_strict(environment: str | None) -> bool:
    """Strict when the service's own environment OR the bare ``ENVIRONMENT`` is staging/production."""
    return is_strict_environment(environment or "") or is_strict_environment()


@dataclass(frozen=True)
class SessionSecurity:
    """The stores that decide whether a token is still good, the revoker that ends sessions in both, the count of wrong
    passwords and codes, and the guard that ends a session after too many of them."""

    blacklist: TokenBlacklist
    session_manager: SessionManager | RedisSessionManager
    session_revoker: SessionRevoker
    rotation_store: RefreshRotationStore
    failure_counter: FailureCounter
    step_up_guard: StepUpGuard


def build_session_security(
    *,
    redis_client: Any | None,
    strict: bool,
    access_token_ttl: timedelta,
    session_config: SessionConfig,
) -> SessionSecurity:
    """Build the revocation store, the session manager, the revoker, the refresh rotation and the step-up guard on one
    Redis client.

    MVP-107: these never silently fall back to process memory in strict: a revoked token, a session, a used refresh
    token or a wrong password must count across every instance. Without a client, dev and test log one
    ``identity_redis_unavailable`` warning and use in-memory stores.

    Raises:
        StartupDependencyError: in strict without a client.
        RuntimeError: in strict when ``AUTH_BLACKLIST_BACKEND=memory`` asks for a per-process revocation store.
    """
    blacklist: TokenBlacklist
    session_manager: SessionManager | RedisSessionManager
    rotation_store: RefreshRotationStore
    failure_counter: FailureCounter
    if redis_client is not None:
        blacklist = build_token_blacklist(redis_client, strict=strict)
        session_manager = RedisSessionManager(redis_client, session_config)
        rotation_store = RedisRefreshRotationStore(redis_client)
        failure_counter = RedisFailureCounter(redis_client)
    elif strict:
        raise StartupDependencyError("redis", "user-service identity stores require REDIS_URL")
    else:
        logger.warning(
            "identity_redis_unavailable",
            hint="Using in-memory token blacklist, sessions, refresh rotation, step-up failures and OAuth state and codes (dev/test only)",
        )
        blacklist = InMemoryTokenBlacklist()
        session_manager = SessionManager(session_config)
        rotation_store = InMemoryRefreshRotationStore()
        failure_counter = InMemoryFailureCounter()
    session_revoker = SessionRevoker(session_manager, blacklist, access_token_ttl=access_token_ttl)
    return SessionSecurity(
        blacklist=blacklist,
        session_manager=session_manager,
        session_revoker=session_revoker,
        rotation_store=rotation_store,
        failure_counter=failure_counter,
        step_up_guard=StepUpGuard(failure_counter, session_revoker),
    )


def build_jwt_service(
    *,
    secret_key: str,
    access_token_expire_minutes: int,
    refresh_token_expire_days: int,
    blacklist: TokenBlacklist,
    strict: bool,
) -> JWTService:
    """Build the issuer of user tokens from the shared ``AUTH_*`` settings (D-03, MVP-209).

    With ``AUTH_ALGORITHM=RS256`` it signs with ``AUTH_PRIVATE_KEY_PEM``, which only this service holds, so no other
    container can forge a user token with the shared secret. ``AUTH_PUBLIC_KEYS_JSON`` may hold earlier keys too: their
    tokens still verify. Outside strict it signs HS256 without those settings, and with a warning when they are wrong.

    Raises:
        IdentityConfigError: in strict, unless RS256 and all of its keys are there and fit together. It names the
            variable to fix, never a value.
    """
    key_manager: KeyManager | None = None
    accept_legacy_hs256 = False
    try:
        auth_settings = AuthSettings()
        if strict:  # also when only the service's own environment variable says so
            require_strict_token_settings(auth_settings)
        if auth_settings.algorithm == "RS256":
            keys = KeyManager.from_settings(auth_settings)
            keys.require_signing_key()
            key_manager, accept_legacy_hs256 = keys, auth_settings.accept_legacy_hs256
    except Exception as exc:
        reason = token_key_config_reason(exc) or "the AUTH_* token settings cannot be read; check AUTH_SECRET_KEY"
        if strict:
            raise IdentityConfigError(reason) from None
        logger.warning(
            "jwt_issuer_rs256_unavailable",
            error_type=type(exc).__name__,
            reason=reason,
            hint="Falling back to HS256 issuer signing (set AUTH_ALGORITHM=RS256 + keys to enable).",
        )
    if key_manager is not None:
        logger.info(
            "jwt_issuer_rs256_enabled",
            active_kid=key_manager.active_kid,
            accept_legacy_hs256=accept_legacy_hs256,
        )
    config = JWTConfig(
        secret_key=secret_key,
        algorithm="HS256" if key_manager is None else "RS256",
        access_token_expire_minutes=access_token_expire_minutes,
        refresh_token_expire_days=refresh_token_expire_days,
        active_kid=key_manager.active_kid if key_manager else None,
        public_keys=key_manager.public_keys() if key_manager else None,
        accept_legacy_hs256=accept_legacy_hs256,
    )
    return JWTService(config, blacklist=blacklist, key_manager=key_manager)


async def start_identity(runtime: Any, app: FastAPI) -> None:
    """Compose the identity stores and services onto ``app.state.service``.

    The token blacklist, the session manager, the refresh rotation, the step-up failures and the OAuth state and code
    stores all share the runtime's one Redis client. Without it (no ``REDIS_URL``), a strict environment refuses to
    start; dev and test log one ``identity_redis_unavailable`` warning and use in-memory stores.

    Raises:
        StartupDependencyError: in a strict environment when ``runtime.redis`` or ``runtime.pg_pool`` is None, or the
            RS256 keys of user tokens are missing or wrong; when
            Google sign-in is on and its redirect settings are wrong, or missing in a strict environment.
    """
    state = app.state.service
    settings = state.settings

    # --- Sessions and revocation ---
    redis_client = runtime.redis
    security = build_session_security(
        redis_client=redis_client,
        strict=_is_strict(runtime.spec.environment),
        access_token_ttl=timedelta(minutes=settings.access_token_expire_minutes),
        session_config=SessionConfig(
            secret_key=settings.jwt_secret_key,
            access_token_expire_minutes=settings.access_token_expire_minutes,
            refresh_token_expire_days=settings.refresh_token_expire_days,
            session_timeout_minutes=settings.service.session_timeout_minutes,
            session_max_age_days=settings.service.session_max_age_days,
        ),
    )

    # --- JWT and password services ---

    try:
        jwt_service = build_jwt_service(
            secret_key=settings.jwt_secret_key,
            access_token_expire_minutes=settings.access_token_expire_minutes,
            refresh_token_expire_days=settings.refresh_token_expire_days,
            blacklist=security.blacklist,
            strict=_is_strict(runtime.spec.environment),
        )
    except IdentityConfigError as exc:
        raise StartupDependencyError("token_signing_keys", str(exc)) from None

    # Password Service
    password_config = PasswordConfig(
        argon2_time_cost=settings.argon2_time_cost,
        argon2_memory_cost=settings.argon2_memory_cost,
    )
    password_service = PasswordService(password_config)

    auth_service = AuthenticationService(
        session_manager=security.session_manager,
        jwt_service=jwt_service,
        password_service=password_service,
    )

    state.jwt_service = jwt_service
    state.password_service = password_service
    state.token_blacklist = security.blacklist
    state.session_manager = security.session_manager
    state.session_revoker = security.session_revoker
    state.rotation_store = security.rotation_store
    state.failure_counter = security.failure_counter
    state.step_up_guard = security.step_up_guard
    state.auth_service = auth_service

    # Which account a Google identity signs in to (MVP-102). Also with Google sign-in off: the links that an earlier
    # configuration stored are erased with their account. And the second factors (MVP-344) and the password reset tokens
    # (MVP-099), whose service ``main`` builds: it needs the user repository.
    strict = _is_strict(runtime.spec.environment)
    if runtime.pg_pool is not None:
        state.oauth_account_repository = PostgresOAuthAccountRepository()
        state.mfa_repository = PostgresMFARepository()
        state.password_reset_store = PostgresPasswordResetTokenStore()
    elif strict:
        raise StartupDependencyError(
            "postgres", "user-service account links, second factors and password reset tokens require the Postgres pool")
    else:
        logger.warning("oauth_account_store_in_memory", hint="Links to Google accounts are lost on restart (dev/test only)")
        state.oauth_account_repository = InMemoryOAuthAccountRepository()
        logger.warning("mfa_store_in_memory", hint="Second factors are lost on restart (dev/test only)")
        state.mfa_repository = InMemoryMFARepository()
        logger.warning("password_reset_store_in_memory", hint="Password reset links are lost on restart (dev/test only)")
        state.password_reset_store = InMemoryPasswordResetTokenStore()
    state.mfa_service = MFAService(state.mfa_repository)

    # OAuth (REV-22, config-gated). Feature is OFF unless GOOGLE_OAUTH_CLIENT_ID +
    # GOOGLE_OAUTH_CLIENT_SECRET are set — otherwise oauth_settings stays None and the
    # /auth/oauth/google/* routes 404. The state and code stores use the runtime's Redis client
    # (multi-instance callbacks land on any worker); in-memory only outside strict, where a missing
    # client has already stopped the start (build_session_security).
    from .oauth import (
        allowed_redirect_origins_from_env,
        google_oauth_settings_from_env,
        default_httpx_client_factory,
        InMemoryOAuthStateStore,
        InMemoryOneTimeCodeStore,
        OAuthConfigError,
        RedisOAuthStateStore,
        RedisOneTimeCodeStore,
    )
    from .infrastructure.oauth_google import JWKSCache, verify_id_token_async

    try:
        state.oauth_settings = google_oauth_settings_from_env(strict=strict)
        if state.oauth_settings is not None:
            state.oauth_allowed_origins = allowed_redirect_origins_from_env()
    except OAuthConfigError as exc:
        raise StartupDependencyError("google_oauth", str(exc)) from None
    if state.oauth_settings is not None:
        state.oauth_state_store = (
            RedisOAuthStateStore(redis_client) if redis_client is not None else InMemoryOAuthStateStore()
        )
        state.oauth_code_store = (
            RedisOneTimeCodeStore(redis_client) if redis_client is not None else InMemoryOneTimeCodeStore()
        )
        state.oauth_http_client_factory = default_httpx_client_factory
        # One key cache per process; a caller passes (id_token, settings, expected_nonce=...).
        state.oauth_jwks_cache = JWKSCache(
            state.oauth_settings.jwks_url, client_factory=default_httpx_client_factory
        )
        state.oauth_id_token_verifier = functools.partial(verify_id_token_async, jwks=state.oauth_jwks_cache)
        # Said, not refused: the strict E2E stack signs in at a stub IdP over plain http (MVP-039).
        not_https = [
            name
            for name, url in (
                ("GOOGLE_OAUTH_AUTHORIZE_URL", state.oauth_settings.authorize_url),
                ("GOOGLE_OAUTH_TOKEN_URL", state.oauth_settings.token_url),
                ("GOOGLE_OAUTH_JWKS_URL", state.oauth_settings.jwks_url),
                ("GOOGLE_OAUTH_REDIRECT_URI", state.oauth_settings.redirect_uri),  # the state cookie is then not Secure
            )
            if urlsplit(url).scheme != "https"
        ]
        if any(scheme != "https" for scheme, _ in state.oauth_allowed_origins):
            not_https.append("OAUTH_ALLOWED_REDIRECT_ORIGINS")
        if not_https and strict:
            logger.warning("google_oauth_endpoint_not_https", settings=not_https)
        logger.info("google_oauth_enabled")


async def stop_identity() -> None:
    """Stop the identity composition.

    The identity stores hold no connection of their own: the Redis client they share is the
    runtime's and the runtime closes it. Registered so every identity stop has one named slot.
    """
    logger.info("identity_stopped")
