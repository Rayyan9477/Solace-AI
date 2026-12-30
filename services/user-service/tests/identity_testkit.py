"""WS-08 identity test kit: the user-service identity stack in process (helper module, holds no tests)."""
from __future__ import annotations

import asyncio
import base64
from collections.abc import AsyncIterator, Awaitable, Sequence
from contextlib import asynccontextmanager
from datetime import timedelta
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx
import jwt
import pyotp
from fastapi import FastAPI
from fixtures import (
    InMemoryAccountTokenRepository,
    InMemoryConsentRepository,
    InMemoryUserPreferencesRepository,
    InMemoryUserRepository,
)

from solace_infrastructure.runtime import ServiceRuntimeSpec, create_service_app
from solace_security.phi_codec import PHIDecryptError
from src.api import router as api_router  # noqa: F401 - for tests/realinfra, which take service names from here
from src.api_auth import auth_router
from src.auth import (
    InMemoryFailureCounter,
    InMemoryRefreshRotationStore,
    RedisFailureCounter,  # noqa: F401 - for tests/realinfra, which take service names from here
    RedisRefreshRotationStore,  # noqa: F401
    RedisSessionManager,
    SessionConfig,
    SessionManager,
    SessionRevoker,
    StepUpGuard,
)
from src.domain.entities import User
from src.domain.service import UserService
from src.domain.value_objects import AccountStatus, UserRole
from src.infrastructure.jwt_service import InMemoryTokenBlacklist, JWTConfig, JWTService
from src.infrastructure.mfa_repository import (
    CodeProof,  # noqa: F401 - for tests/realinfra
    InMemoryMFARepository,
    PostgresMFARepository,  # noqa: F401 - for tests/realinfra, like those below
)
from src.infrastructure.oauth_account_repository import (
    InMemoryOAuthAccountRepository,
    OAuthSubjectAlreadyLinked,  # noqa: F401 - for tests/realinfra, like the Postgres repositories below
    PostgresOAuthAccountRepository,  # noqa: F401
)
from src.infrastructure.oauth_google import GoogleIdentity, GoogleOAuthSettings
from src.infrastructure.password_service import PasswordConfig, PasswordService
from src.infrastructure.postgres_repository import (  # noqa: F401
    PostgresAccountTokenRepository,
    PostgresErasureRequestRepository,
    PostgresUserPreferencesRepository,
    PostgresUserRepository,
)
from src.infrastructure.repository import EntityNotFoundError, RepositoryError  # noqa: F401
from src.mfa import (
    MFAAlreadyEnrolled,  # noqa: F401 - for tests/realinfra
    MFAService,
    TOTPVerifier,  # noqa: F401
    hash_recovery_code,
)
from src.oauth import InMemoryOAuthStateStore, InMemoryOneTimeCodeStore, parse_allowed_origins
from src.password_reset import (
    InMemoryPasswordResetTokenStore,
    PasswordResetService,
    PostgresPasswordResetTokenStore,  # noqa: F401 - for tests/realinfra
)

SECRET = "test_secret_key_for_pytest_only_not_for_production_use_minimum_32_chars"  # noqa: S105 - synthetic
PASSWORD = "Correct-Horse-9"  # noqa: S105 - synthetic
FAST_PASSWORDS = PasswordConfig(argon2_time_cost=1, argon2_memory_cost=8192)
BASE_URL = "https://auth.example"


class IdentityTestState(SimpleNamespace):
    def increment_stat(self, name: str) -> None:
        self.stats[name] = self.stats.get(name, 0) + 1


class RotationClock:
    """The clock of an ``InMemoryRefreshRotationStore``; move ``now`` past the grace to replay a refresh token."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class AuditSpy:
    """Stands in for ``audit_runtime.audit`` and keeps every call."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def __call__(self, event_type: Any, **kwargs: Any) -> None:
        self.calls.append({"event_type": event_type, **kwargs})

    def types(self) -> list[Any]:
        return [call["event_type"] for call in self.calls]


def install_audit_spy(monkeypatch: Any) -> AuditSpy:
    from solace_security import audit_runtime

    spy = AuditSpy()
    monkeypatch.setattr(audit_runtime, "audit", spy)
    return spy


def fake_codec(monkeypatch: Any) -> None:
    import src.auth as auth_module

    monkeypatch.setattr(auth_module, "get_phi_codec",
                        lambda: SimpleNamespace(search_hash=lambda value, *, purpose: "h" * 64))


class RecordingResetMailer:
    """Keeps every mail that ``PasswordResetMailer`` would send: the address, the raw token and the minutes it works."""

    def __init__(self) -> None:
        self.sent: list[tuple[str, str, int]] = []

    async def send(self, user: User, token: str, *, expiry_minutes: int) -> bool:
        self.sent.append((user.email, token, expiry_minutes))
        return True


class PlainCodec:
    """A reversible stand-in for the PHI codec: a stored secret never appears as it is."""

    active_key_id = "k-test"

    def encrypt(self, value: str, *, field: str, owner_id: Any) -> str:
        return "enc:test:" + base64.urlsafe_b64encode(value.encode()).decode()

    def decrypt(self, value: str, *, field: str, owner_id: Any) -> str:
        if not value.startswith("enc:test:"):
            raise PHIDecryptError(f"malformed ciphertext for field {field}")
        return base64.urlsafe_b64decode(value.removeprefix("enc:test:")).decode()


def redis_sessions(client: Any) -> RedisSessionManager:
    return RedisSessionManager(client, SessionConfig(secret_key=SECRET))


def build_identity_state(**overrides: Any) -> IdentityTestState:
    blacklist = overrides.pop("token_blacklist", None) or InMemoryTokenBlacklist()
    passwords = overrides.pop("password_service", None) or PasswordService(FAST_PASSWORDS)
    users, prefs, consents = InMemoryUserRepository(), InMemoryUserPreferencesRepository(), InMemoryConsentRepository()
    account_tokens, oauth_accounts = InMemoryAccountTokenRepository(), InMemoryOAuthAccountRepository()
    sessions = overrides.pop("session_manager", None) or SessionManager(SessionConfig(secret_key=SECRET))
    revoker = SessionRevoker(sessions, blacklist, access_token_ttl=timedelta(minutes=15))
    failure_counter = overrides.pop("failure_counter", None) or InMemoryFailureCounter()
    factors = InMemoryMFARepository()
    reset_store = overrides.pop("reset_store", None) or InMemoryPasswordResetTokenStore(
        account_tokens=account_tokens, oauth_accounts=overrides.get("oauth_account_repository") or oauth_accounts)
    reset_mailer = overrides.pop("reset_mailer", None) or RecordingResetMailer()
    state = IdentityTestState(
        stats={}, initialized=True, settings=None, token_blacklist=blacklist, password_service=passwords,
        jwt_service=JWTService(JWTConfig(secret_key=SECRET), blacklist=blacklist),
        user_repository=users, preferences_repository=prefs, consent_repository=consents,
        account_token_repository=account_tokens,
        user_service=UserService(user_repository=users, preferences_repository=prefs,
                                 consent_repository=consents, password_service=passwords,
                                 account_token_repository=account_tokens, oauth_account_repository=oauth_accounts,
                                 mfa_repository=factors, password_reset_store=reset_store),
        session_manager=sessions,
        session_revoker=revoker,
        rotation_store=InMemoryRefreshRotationStore(),
        failure_counter=failure_counter, step_up_guard=StepUpGuard(failure_counter, revoker),
        oauth_settings=None, oauth_state_store=None, oauth_http_client_factory=None, oauth_id_token_verifier=None,
        oauth_jwks_cache=None, oauth_code_store=None, oauth_allowed_origins=None,
        oauth_account_repository=oauth_accounts,
        mfa_repository=factors, mfa_service=MFAService(factors, codec=PlainCodec()),
        password_reset_store=reset_store, reset_mailer=reset_mailer,
        password_reset=PasswordResetService(
            reset_store, overrides.get("user_repository") or users, passwords, revoker, reset_mailer,
            oauth_account_repository=overrides.get("oauth_account_repository") or oauth_accounts,
            mfa_repository=overrides.get("mfa_repository") or factors),
    )
    for name, value in overrides.items():
        setattr(state, name, value)
    return state


def build_identity_app(state: IdentityTestState | None = None, **overrides: Any) -> tuple[FastAPI, IdentityTestState]:
    """The identity routes behind the edge runtime app. A strict ``ENVIRONMENT`` also needs ``CORS_ALLOWED_ORIGINS``."""
    state = state or build_identity_state(**overrides)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        yield

    spec = ServiceRuntimeSpec(service_name="user-service", environment="test", edge=True)
    # auth_router carries /api/v1 and the OAuth routes itself; main.ROUTERS mounts it the same way.
    app = create_service_app(spec, lifespan=lifespan, routers=[(auth_router, "")], title="identity-test")
    app.state.service = state
    return app, state


def client_for(app: FastAPI, *, base_url: str = BASE_URL) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=base_url)


async def seed_user(state: IdentityTestState, *, email: str = "alice@example.com", password: str = PASSWORD,
                    role: UserRole = UserRole.USER, status: AccountStatus = AccountStatus.ACTIVE,
                    verified: bool = True, **fields: Any) -> User:
    """Store a user and return a copy: the store changes its own row in place, so that row always equals itself."""
    user = User(email=email, password_hash=state.password_service.hash_password(password), display_name="Test User",
                role=role, status=status, email_verified=verified, **fields)
    return (await state.user_repository.save(user)).model_copy()


async def seed_totp(state: IdentityTestState, user: User, *, recovery_codes: Sequence[str] = (),
                    confirmed: bool = True) -> str:
    """Give the user a second factor and return its base32 secret. No code of it counts as used."""
    secret, codec = pyotp.random_base32(), PlainCodec()
    stored = codec.encrypt(secret, field="user_mfa_factors.secret", owner_id=user.user_id)
    assert await state.mfa_repository.upsert_pending_factor(user.user_id, stored, codec.active_key_id)
    if confirmed:
        assert await state.mfa_repository.confirm_factor(
            user.user_id, 0, [hash_recovery_code(code) for code in recovery_codes], secret_ciphertext=stored)
    return secret


async def login(client: httpx.AsyncClient, *, email: str = "alice@example.com", password: str = PASSWORD,
                headers: dict[str, str] | None = None) -> dict[str, Any]:
    response = await client.post("/api/v1/auth/login", json={"email": email, "password": password}, headers=headers)
    assert response.status_code == 200, response.text
    return response.json()


async def reauth_headers(client: httpx.AsyncClient, tokens: dict[str, Any], *, password: str = PASSWORD,
                         purpose: str = "account_delete") -> dict[str, str]:
    """Re-authenticate with the password; returns the headers of a request that needs it."""
    headers = bearer(tokens["access_token"])
    response = await client.post("/api/v1/auth/reauth", json={"password": password, "purpose": purpose}, headers=headers)
    assert response.status_code == 200, response.text
    return {**headers, "X-Reauth-Token": response.json()["reauth_token"]}


def claims(token: str) -> dict[str, Any]:
    return jwt.decode(token, options={"verify_signature": False})


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


class _FakeGoogleHttpClient:
    """Stands in for ``httpx.AsyncClient`` at Google's token endpoint."""

    async def post(self, url: str, **kwargs: Any) -> httpx.Response:
        return httpx.Response(200, json={"id_token": "synthetic.id.token"})


def enable_google_oauth(state: IdentityTestState, *, identity: GoogleIdentity,
                        settings: GoogleOAuthSettings | None = None,
                        allowed_origins: tuple[str, ...] = ("https://app.example",)) -> None:
    """Turn Google sign-in on; every id_token verifies as ``identity``."""
    state.oauth_settings = settings or GoogleOAuthSettings(
        client_id="test-google-client-id", client_secret="test-google-client-secret",  # noqa: S106 - synthetic
        redirect_uri=f"{BASE_URL}/api/v1/auth/oauth/google/callback",
    )
    state.oauth_state_store = InMemoryOAuthStateStore()
    state.oauth_code_store = InMemoryOneTimeCodeStore()
    state.oauth_allowed_origins = parse_allowed_origins(",".join(allowed_origins))
    state.oauth_http_client_factory = _FakeGoogleHttpClient
    state.oauth_id_token_verifier = lambda id_token, oauth_settings, *, expected_nonce: identity


async def google_round_trip(client: httpx.AsyncClient, *,
                            redirect_uri: str = "https://app.example/auth/done") -> httpx.Response:
    """From /start to the callback's answer: a redirect to the app with a one-time code or an error."""
    start = await client.get("/api/v1/auth/oauth/google/start", params={"redirect_uri": redirect_uri})
    assert start.status_code == 302, start.text
    state = parse_qs(urlparse(start.headers["location"]).query)["state"][0]
    return await client.get("/api/v1/auth/oauth/google/callback", params={"code": "synthetic-code", "state": state})


async def google_sign_in(client: httpx.AsyncClient) -> httpx.Response:
    """The round trip and the exchange of its code; the answer holds the tokens."""
    callback = await google_round_trip(client)
    assert callback.status_code == 302, callback.text
    code = parse_qs(urlparse(callback.headers["location"]).query)["code"][0]
    return await client.post("/api/v1/auth/oauth/google/exchange", json={"code": code})


async def ticks_during(awaitable: Awaitable[Any]) -> tuple[Any, int]:
    """Run `awaitable` while a 20 ms ticker counts how often the event loop was free."""
    ticks = 0
    done = asyncio.Event()

    async def ticker() -> None:
        nonlocal ticks
        while not done.is_set():
            await asyncio.sleep(0.02)
            ticks += 1

    task = asyncio.create_task(ticker())
    try:
        result = await awaitable
    finally:
        done.set()
        await task
    return result, ticks
