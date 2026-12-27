"""MVP-107 (closure): user-service has exactly one rate limiter, the runtime's; no private Redis client at import."""
from __future__ import annotations

import dataclasses
import json
import pathlib
import re
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import redis.asyncio as redis_asyncio
from cryptography.fernet import Fernet
from fastapi import FastAPI
from fastapi.testclient import TestClient
from fixtures import (
    InMemoryConsentRepository,
    InMemoryUserPreferencesRepository,
    InMemoryUserRepository,
)
from runtime_fakes import fake_runtime
from starlette.middleware.cors import CORSMiddleware

import src.main as main
from solace_infrastructure.runtime import StartupDependencyError
from solace_security import rate_limit
from solace_testing import e2e
from src.auth import SessionConfig, SessionManager
from src.domain.service import UserService
from src.infrastructure.jwt_service import InMemoryTokenBlacklist, JWTConfig, JWTService
from src.infrastructure.mfa_repository import InMemoryMFARepository
from src.infrastructure.password_service import PasswordConfig, PasswordService
from src.infrastructure.token_service import create_token_service
from src.mfa import MFAService

LOGIN = "/api/v1/auth/login"
RESEND = "/api/v1/auth/resend-verification"
ORIGIN = "https://app.example.test"
EMAIL, PASSWORD = "login@example.com", "SecurePass123!"
SECRET = "test_secret_key_for_pytest_only_not_for_production_use_minimum_32_chars"
OVERLAY = pathlib.Path(__file__).resolve().parents[3] / "docker-compose.test.yml"


def test_mvp_107_no_private_limiter_code_remains() -> None:
    text = pathlib.Path(main.__file__).read_text(encoding="utf-8")
    assert not hasattr(main, "_register_rate_limiting") and not hasattr(main, "_rate_limiting_disabled")
    assert "create_solace_rate_limiter" not in text and "RateLimitMiddleware" not in text


def test_mvp_107_development_app_has_exactly_one_limiter(monkeypatch) -> None:
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("USER_SERVICE_ENV", "development")

    limiters = [m for m in main.create_app().user_middleware if m.cls.__name__ == "RateLimitMiddleware"]
    assert len(limiters) == 1


# --- Beyond the brief's block: what the one limiter must still do, the hand-offs and the E2E overlay ---


class _RedisServer:
    """The two commands the limiter sends. Every client in a test shares it, as they share one Redis."""

    def __init__(self) -> None:
        self.counts: dict[str, int] = {}
        self.down = False

    async def eval(self, _script: str, _numkeys: int, key: str, _window: int) -> int:
        if self.down:
            raise ConnectionError("redis down")
        self.counts[key] = self.counts.get(key, 0) + 1
        return self.counts[key]

    async def ttl(self, _key: str) -> int:
        return 42


class _Recorder:
    def __init__(self) -> None:
        self.records: list[tuple[str, dict[str, Any]]] = []

    def __getattr__(self, _level: str) -> Any:
        return lambda event, **fields: self.records.append((event, fields))

    def named(self, event: str) -> list[dict[str, Any]]:
        return [fields for name, fields in self.records if name == event]


@pytest.fixture
def server() -> _RedisServer:
    return _RedisServer()


@pytest.fixture
def opened(monkeypatch, server) -> list[str]:
    """The Redis clients opened besides ``runtime.redis``: a private client would talk to the same server."""
    clients: list[str] = []
    monkeypatch.setattr(redis_asyncio, "from_url", lambda url, **_: clients.append(url) or server)
    return clients


@pytest.fixture
def build(monkeypatch, server, opened):
    """Build the real app outside a test environment, on a runtime whose Redis is ``server``."""
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("REDIS_URL", "redis://:synthetic@redis:6379/0")
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", ORIGIN)
    monkeypatch.delenv("RATE_LIMIT_OVERRIDES_JSON", raising=False)
    monkeypatch.delenv("TRUSTED_PROXY_HOPS", raising=False)

    def _build(environment: str = "development") -> FastAPI:
        monkeypatch.setattr(main, "SPEC", dataclasses.replace(main.SPEC, environment=environment))
        app = main.create_app()
        app.state.runtime = fake_runtime(redis=server, environment=environment)
        app.state.service = _in_memory_state()
        return app

    return _build


def _in_memory_state() -> main.ServiceState:
    state = main.ServiceState()
    state.jwt_service = JWTService(JWTConfig(secret_key=SECRET), blacklist=InMemoryTokenBlacklist())
    state.password_service = PasswordService(PasswordConfig())
    state.token_service = create_token_service(encryption_key=Fernet.generate_key())
    state.user_repository = InMemoryUserRepository()
    state.preferences_repository = InMemoryUserPreferencesRepository()
    state.consent_repository = InMemoryConsentRepository()
    state.user_service = UserService(
        user_repository=state.user_repository,
        preferences_repository=state.preferences_repository,
        consent_repository=state.consent_repository,
        password_service=state.password_service,
    )
    state.session_manager = SessionManager(SessionConfig(secret_key=SECRET))
    state.mfa_service = MFAService(InMemoryMFARepository())
    state.initialized = True
    return state


def _login(client: TestClient, **kwargs: Any) -> httpx.Response:
    return client.post(LOGIN, json={"email": "nobody@example.com", "password": PASSWORD}, **kwargs)


@pytest.mark.parametrize("environment", ["development", "staging", "production"])
def test_mvp_107_the_one_limiter_sits_inside_cors(build, environment) -> None:
    """W142-SPE-1: the private limiter was outside CORS, so a browser could not read its 429."""
    order = [entry.cls for entry in build(environment).user_middleware]
    assert order.count(rate_limit.RateLimitMiddleware) == 1
    assert order[0] is CORSMiddleware


@pytest.mark.parametrize("own, bare", [("production", "development"), ("development", "staging")])
def test_mvp_107_strict_without_a_shared_store_refuses_to_start(build, monkeypatch, own, bare) -> None:
    monkeypatch.setenv("ENVIRONMENT", bare)
    monkeypatch.delenv("REDIS_URL")
    with pytest.raises(StartupDependencyError, match="REDIS_URL"):
        build(own)


def test_mvp_107_a_login_is_counted_once_on_the_runtime_redis(build, server, opened) -> None:
    """W142-SPE-2: the limiter had a Redis client of its own that nothing closed."""
    assert _login(TestClient(build())).status_code == 401
    assert set(server.counts.values()) == {1}
    assert opened == []


@pytest.mark.parametrize("path, body, limit", [
    (LOGIN, {"email": "nobody@example.com", "password": PASSWORD}, 20),
    (RESEND, {"email": "nobody@example.com"}, 5),
])
def test_mvp_107_login_and_resend_keep_their_limits(build, path, body, limit) -> None:
    client = TestClient(build())
    assert 429 not in [client.post(path, json=body).status_code for _ in range(limit)]
    denied = client.post(path, json=body, headers={"Origin": ORIGIN})
    assert denied.status_code == 429 and denied.headers["Retry-After"] == "42"
    assert denied.headers["access-control-allow-origin"] == ORIGIN
    assert denied.headers["X-Request-ID"]


@pytest.mark.parametrize("path", [LOGIN, RESEND])
def test_mvp_107_a_redis_outage_refuses_the_auth_routes(build, server, path) -> None:
    """D-26: without the count there is no limit on password guessing, so the auth routes fail closed."""
    server.down = True
    client = TestClient(build())
    denied = client.post(path, json={"email": "nobody@example.com", "password": PASSWORD})
    assert denied.status_code == 503 and denied.json()["error"]["code"] == "RATE_LIMIT_UNAVAILABLE"
    assert client.get("/api/v1/users/me").status_code == 401  # served: only the auth routes fail closed


class _HarnessStack:
    """The auth site of an E2E stack, answered by the real app in this process."""

    def __init__(self, client: TestClient) -> None:
        self._client = client

    def _edge_sync(self, method: str, path: str, *, site: str, json: Any) -> httpx.Response:
        assert site == "auth"
        return self._client.request(method, path, json=json)


@pytest.fixture
def harness(build, monkeypatch):
    """The E2E harness's login against the app under a login limit; returns its log and the pauses it took."""
    log, service_log, pauses = _Recorder(), _Recorder(), []
    monkeypatch.setattr(e2e, "_log", log)
    monkeypatch.setattr(e2e, "time", SimpleNamespace(sleep=pauses.append))
    monkeypatch.setattr(rate_limit, "logger", service_log)

    def _run(overrides: str, logins: int) -> SimpleNamespace:
        monkeypatch.setenv("RATE_LIMIT_OVERRIDES_JSON", overrides)
        client = TestClient(build())
        registered = client.post("/api/v1/auth/register",
                                 json={"email": EMAIL, "password": PASSWORD, "display_name": "E2E User"})
        assert registered.status_code == 202
        done = 0
        try:
            for _ in range(logins):
                assert e2e._login(_HarnessStack(client), EMAIL, PASSWORD)
                done += 1
        except AssertionError as refused:
            assert "login: HTTP 429" in str(refused)
        return SimpleNamespace(done=done, pauses=pauses, waits=log.named("e2e_login_rate_limited"),
                               refusals=service_log.named("rate_limit_exceeded"))

    return _run


def _overlay_overrides() -> str:
    [raw] = re.findall(r"^\s+RATE_LIMIT_OVERRIDES_JSON: '(.+)'$", OVERLAY.read_text(encoding="utf-8"), re.MULTILINE)
    assert json.loads(raw)["auth-login"] > rate_limit.AUTH_ROUTE_LIMITS["auth-login"]
    return raw


def test_mvp_039_a_test_run_under_the_overlay_limits_never_waits_for_a_login(harness) -> None:
    """20 logins a minute is a normal test run and the unraised limit. Every client of an E2E stack shares one
    bucket, so this sends three runs in one window; the private limiter ignored the overlay and refused the 21st."""
    run = harness(_overlay_overrides(), logins=60)
    assert (run.done, run.waits, run.pauses, run.refusals) == (60, [], [], [])


def test_mvp_039_a_login_limit_that_is_too_tight_is_visible(harness) -> None:
    """The harness waits a 429 out, so the limit would only show as slow tests: both logs must name it."""
    run = harness('{"auth-login": 2}', logins=3)
    assert run.done == 2 and run.pauses == [42.0, 42.0]
    assert [wait["attempt"] for wait in run.waits] == [1, 2]
    assert [(r["service"], r["route"]) for r in run.refusals] == [("user-service", "auth-login")] * 3
