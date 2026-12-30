"""MVP-101 / MVP-185: limiter keyed on the real client behind Caddy, Redis-backed, D-26 failure policy."""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY
from starlette.requests import Request

from infrastructure.api_gateway import rate_limiting
from infrastructure.api_gateway.rate_limiting import create_solace_rate_limiter
from solace_clinical import RESOURCES_VERSION, crisis_resources, resources_version
from solace_security import rate_limit
from solace_security.auth import AuthSettings, InMemoryTokenBlacklist, JWTManager
from solace_security.rate_limit import (
    AUTH_ROUTE_LIMITS,
    RateLimitMiddleware,
    build_rate_limiter,
    classify_route,
    client_ip,
    install_rate_limiting,
    resolve_trusted_proxy_hops,
)

LOGIN = "/api/v1/auth/login"
PASSWORD = "/api/v1/users/me/password"
CHAT = "/api/v1/orchestrator/chat"
BATCH = "/api/v1/orchestrator/batch"


def _spec(env: str = "development"):
    return SimpleNamespace(service_name="user-service", environment=env, rate_limited=True, edge=True)


def _routes(app: FastAPI) -> FastAPI:
    @app.post(LOGIN)
    async def login():
        return {"ok": False}

    @app.get("/api/v1/users/me")
    async def me():
        return {"ok": True}

    @app.get("/live")
    async def live():
        return {"status": "alive"}

    return app


def _app(spec, **kwargs) -> FastAPI:
    app = _routes(FastAPI())
    install_rate_limiting(app, spec, force=True, **kwargs)
    return app


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("REDIS_URL", raising=False)
    monkeypatch.delenv("RATE_LIMIT_OVERRIDES_JSON", raising=False)
    monkeypatch.setenv("TRUSTED_PROXY_HOPS", "1")


def _backend_errors() -> float:
    labels = {"service": "user-service"}
    return REGISTRY.get_sample_value("solace_rate_limit_backend_errors_total", labels) or 0.0


# --- keying on the real client ------------------------------------------------


def test_login_bucket_is_per_real_client_not_per_proxy():
    with TestClient(_app(_spec())) as client:
        attacker = {"x-forwarded-for": "198.51.100.7"}
        assert [client.post(LOGIN, headers=attacker).status_code for _ in range(20)] == [200] * 20
        assert client.post(LOGIN, headers=attacker).status_code == 429
        assert client.post(LOGIN, headers={"x-forwarded-for": "203.0.113.9"}).status_code == 200


def test_spoofed_forwarded_for_beyond_the_trusted_hop_is_ignored():
    """C-2: only the entry the trusted proxy appended counts, however the client pads the header."""
    with TestClient(_app(_spec())) as client:
        codes = [
            client.post(LOGIN, headers={"x-forwarded-for": f"10.9.8.{i}, 198.51.100.7"}).status_code
            for i in range(21)
        ]
        assert codes == [200] * 20 + [429]
        # The same client, with the proxy's entry on a second header line.
        split = [("x-forwarded-for", "192.0.2.200"), ("x-forwarded-for", "198.51.100.7")]
        assert client.post(LOGIN, headers=split).status_code == 429


@pytest.mark.parametrize("environ,expected", [
    ({"ENVIRONMENT": "production"}, 1), ({"ENVIRONMENT": "staging"}, 1),
    ({"ENVIRONMENT": "development"}, 0), ({"ENVIRONMENT": "development", "TRUSTED_PROXY_HOPS": "2"}, 2),
    ({}, 0), ({"ENVIRONMENT": "production", "TRUSTED_PROXY_HOPS": "0"}, 0),
    ({"ENVIRONMENT": "production", "TRUSTED_PROXY_HOPS": " "}, 1)])
def test_trusted_proxy_hops_resolution(environ, expected):
    assert resolve_trusted_proxy_hops(environ) == expected


@pytest.mark.parametrize("value", ["-1", "one", "1.5"])
def test_invalid_trusted_proxy_hops_is_refused_at_install(monkeypatch, value):
    monkeypatch.setenv("TRUSTED_PROXY_HOPS", value)
    with pytest.raises(ValueError, match="TRUSTED_PROXY_HOPS"):
        _app(_spec())


def _request(xff: bytes, peer: str = "172.18.0.5") -> Request:
    return Request({"type": "http", "headers": [(b"x-forwarded-for", xff)], "client": (peer, 5000)})


def test_client_ip_reads_trusted_proxy_hops_by_default(monkeypatch):
    """C-2: user-service calls ``client_ip(request)``; compose's TRUSTED_PROXY_HOPS now reaches it."""
    request = _request(b"10.0.0.1, 198.51.100.7")
    assert client_ip(request) == "198.51.100.7"
    assert client_ip(request, 0) == "172.18.0.5"
    monkeypatch.setenv("TRUSTED_PROXY_HOPS", "0")
    assert client_ip(request) == "172.18.0.5"


def test_strict_service_environment_alone_trusts_one_hop(monkeypatch):
    """A service is strict by its own environment too, so the hop default follows the spec."""
    monkeypatch.delenv("TRUSTED_PROXY_HOPS")
    monkeypatch.setenv("ENVIRONMENT", "development")
    app = _app(_spec("production"), redis_client=_CountingRedis())
    with TestClient(app) as client:
        for _ in range(20):
            client.post(LOGIN, headers={"x-forwarded-for": "198.51.100.7"})
        assert client.post(LOGIN, headers={"x-forwarded-for": "198.51.100.7"}).status_code == 429
        assert client.post(LOGIN, headers={"x-forwarded-for": "203.0.113.9"}).status_code == 200


class _Jwt:
    """``good-<user>`` is a signature-valid access token of that user, ``good-<user>/<locale>`` one with the claim
    ``loc``; anything else is not."""

    def read_access_token_claims(self, token):
        if token == "explode":
            raise RuntimeError("no keys")
        ok = token.startswith("good-")
        user, _, loc = token.removeprefix("good-").partition("/")
        claims = SimpleNamespace(payload=SimpleNamespace(loc=loc)) if loc else SimpleNamespace()
        return SimpleNamespace(success=ok, user_id=user if ok else None, **vars(claims))


@pytest.fixture
def tokens(monkeypatch):
    monkeypatch.setattr("solace_security.middleware._get_jwt_manager", lambda: _Jwt())


def _post_as(client: TestClient, path: str, token: str, ip: str) -> int:
    headers = {"authorization": f"Bearer {token}", "x-forwarded-for": ip}
    return client.post(path, headers=headers).status_code


@pytest.mark.parametrize("path,route", [
    (PASSWORD, "auth-password-change"),
    ("/api/v1/auth/reauth", "auth-reauth"),
    ("/api/v1/auth/logout", "auth-session"),
    ("/api/v1/auth/revoke-token", "auth-session"),
    ("/api/v1/auth/mfa/enroll/start", "auth-mfa"),
    ("/api/v1/orchestrator/chat", "chat-message"),
])
def test_signature_valid_bearer_is_keyed_on_the_user_and_a_bad_one_on_the_ip(monkeypatch, tokens, path, route):
    monkeypatch.setenv("RATE_LIMIT_OVERRIDES_JSON", f'{{"{route}": 1}}')
    with TestClient(_app(_spec())) as client:
        assert _post_as(client, path, "good-u1", "192.0.2.1") != 429
        assert _post_as(client, path, "good-u1", "192.0.2.2") == 429  # same user, other address
        assert _post_as(client, path, "good-u2", "192.0.2.1") != 429
        assert _post_as(client, path, "forged", "192.0.2.3") != 429
        assert _post_as(client, path, "explode", "192.0.2.3") == 429  # both fell back to the address


@pytest.mark.parametrize("path,route", [
    (LOGIN, "auth-login"),
    ("/api/v1/auth/register", "auth-register"),
    ("/api/v1/auth/refresh", "auth-refresh"),
    ("/api/v1/auth/resend-verification", "auth-resend"),
    ("/api/v1/auth/verify-email", "auth-verify"),
    ("/api/v1/auth/password/forgot", "auth-forgot"),
    ("/api/v1/auth/password/reset", "auth-reset"),
    ("/api/v1/users/account-setup", "auth-reset"),
    ("/api/v1/auth/mfa/verify", "auth-mfa"),
    ("/api/v1/auth/oauth/google/exchange", "auth-oauth"),
    ("/api/v1/auth/oauth/google/link", "auth-oauth"),
    (LOGIN + "/", "auth-login"),
])
def test_a_bearer_does_not_buy_a_new_bucket_on_an_auth_route_that_ignores_it(monkeypatch, tokens, path, route):
    """These routes never read the bearer, so the caller would pick the bucket by picking a token."""
    monkeypatch.setenv("RATE_LIMIT_OVERRIDES_JSON", f'{{"{route}": 1}}')
    with TestClient(_app(_spec()), follow_redirects=False) as client:
        assert _post_as(client, path, "good-u1", "198.51.100.7") != 429
        assert _post_as(client, path, "good-u2", "198.51.100.7") == 429
        assert client.post(path, headers={"x-forwarded-for": "198.51.100.7"}).status_code == 429
        assert _post_as(client, path, "good-u1", "203.0.113.9") != 429  # another address, same token


def test_an_auth_route_nobody_has_named_yet_is_keyed_on_the_address(tokens):
    redis = _CountingRedis()
    with TestClient(_app(_spec(), redis_client=redis)) as client:
        _post_as(client, "/api/v1/auth/something-new", "good-u1", "198.51.100.7")
        _post_as(client, "/api/v1/auth/something-new", "good-u2", "198.51.100.7")
    assert list(redis.counts.values()) == [2]


def test_login_limit_holds_against_a_pool_of_real_access_tokens(monkeypatch):
    manager = JWTManager(AuthSettings(secret_key="synthetic-" * 8), token_blacklist=InMemoryTokenBlacklist())
    monkeypatch.setattr("solace_security.middleware._get_jwt_manager", lambda: manager)
    pool = [manager.create_access_token(str(uuid4()), ["user"], []) for _ in range(5)]
    with TestClient(_app(_spec())) as client:
        codes = [_post_as(client, LOGIN, pool[i % 5], "198.51.100.7") for i in range(40)]
    assert codes == [200] * 20 + [429] * 20


# --- route classes and limits ---------------------------------------------------


@pytest.mark.parametrize("path,expected", [
    (LOGIN, ("auth-login", True)),
    ("/api/v1/auth/register", ("auth-register", True)),
    ("/api/v1/auth/refresh", ("auth-refresh", True)),
    ("/api/v1/auth/resend-verification", ("auth-resend", True)),
    ("/api/v1/auth/verify-email", ("auth-verify", True)),
    ("/api/v1/auth/password/forgot", ("auth-forgot", True)),
    ("/api/v1/auth/password/reset", ("auth-reset", True)),
    ("/api/v1/users/account-setup", ("auth-reset", True)),
    ("/api/v1/auth/reauth", ("auth-reauth", True)),
    ("/api/v1/auth/mfa/verify", ("auth-mfa", True)),
    ("/api/v1/auth/mfa/enroll/start", ("auth-mfa", True)),
    ("/api/v1/auth/oauth/google/exchange", ("auth-oauth", True)),
    ("/api/v1/auth/logout", ("auth-session", True)),
    ("/api/v1/auth/revoke-token", ("auth-session", True)),
    ("/api/v1/users/me/password", ("auth-password-change", True)),
    ("/api/v1/auth/login/", ("auth-login", True)),
    ("/api/v1/auth/something-new", (None, True)),
    ("/api/v1/orchestrator/chat", ("chat-message", False)),
    ("/api/v1/users/me", (None, False)),
    ("/api/v1/authority", (None, False)),
])
def test_auth_routes_are_classified(path, expected):
    assert classify_route(path) == expected


def test_ws_11_f6_a_route_can_count_each_message_of_its_body(monkeypatch):
    """A batch of ten is ten messages for the limit of the chat, and one request for that of the service."""
    monkeypatch.setenv("RATE_LIMIT_OVERRIDES_JSON", '{"chat-message": 12}')
    app = FastAPI()

    @app.post(BATCH)
    async def batch(request: Request, messages: int):
        return await rate_limit.count_chat_messages(request, messages)

    @app.post(CHAT)
    async def chat():
        return True

    install_rate_limiting(app, SimpleNamespace(service_name="orchestrator-service", environment="development"), force=True)
    with TestClient(app) as client:
        assert [client.post(BATCH, params={"messages": n}).json() for n in (10, 1, 3)] == [10, 1, 1]
        assert client.post(CHAT).status_code == 429
        assert client.post(CHAT, headers={"x-forwarded-for": "203.0.113.9"}).status_code == 200


def test_ws_11_f6_without_a_limiter_every_message_counts_as_allowed():
    request = Request({"type": "http", "headers": []})
    assert asyncio.run(rate_limit.count_chat_messages(request, 10)) == 10


def test_every_named_auth_route_has_exactly_one_policy_with_its_limit():
    limiter = build_rate_limiter("user-service", redis_client=None)
    assert AUTH_ROUTE_LIMITS == {
        "auth-login": 20, "auth-register": 10, "auth-refresh": 30, "auth-resend": 5, "auth-verify": 20,
        "auth-forgot": 5, "auth-reset": 10, "auth-reauth": 10, "auth-mfa": 10, "auth-oauth": 30,
        "auth-session": 30, "auth-password-change": 5,
    }
    for route, limit in AUTH_ROUTE_LIMITS.items():
        policies = limiter._route_policies[route]
        assert len(policies) == 1, route  # two policies on one key would count each request twice
        assert limiter.get_policy(policies[0]).limit == limit


def test_named_limits_can_be_overridden(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_OVERRIDES_JSON", '{"auth-login": 2}')
    with TestClient(_app(_spec())) as client:
        headers = {"x-forwarded-for": "192.0.2.1"}
        assert [client.post(LOGIN, headers=headers).status_code for _ in range(3)] == [200, 200, 429]


def test_an_override_can_raise_a_built_in_limit(monkeypatch):
    """The e2e stack raises auth-login to 500; the shipped 20/min policy must not still apply."""
    monkeypatch.setenv("RATE_LIMIT_OVERRIDES_JSON", '{"auth-login": 500, "chat-message": 40}')
    limiter = build_rate_limiter("user-service", redis_client=None)
    assert limiter.get_policy(limiter._route_policies["chat-message"][0]).limit == 40
    with TestClient(_app(_spec())) as client:
        headers = {"x-forwarded-for": "192.0.2.1"}
        assert {client.post(LOGIN, headers=headers).status_code for _ in range(30)} == {200}


@pytest.mark.parametrize("raw", ["not json", "[1]", '{"auth-login": 0}', '{"auth-login": true}',
                                 '{"auth-login": "9"}', '{"auth-logn": 5}'])
def test_invalid_overrides_are_refused(monkeypatch, raw):
    monkeypatch.setenv("RATE_LIMIT_OVERRIDES_JSON", raw)
    with pytest.raises(ValueError, match="RATE_LIMIT_OVERRIDES_JSON"):
        build_rate_limiter("user-service", redis_client=None)


def test_liveness_probe_is_exempt():
    with TestClient(_app(_spec())) as client:
        assert all(client.get("/live").status_code == 200 for _ in range(50))


# --- D-26: the backend is down ----------------------------------------------------


class _DownRedis:
    async def eval(self, *args, **kwargs):
        raise ConnectionError("redis down")

    async def ttl(self, *args, **kwargs):
        raise ConnectionError("redis down")


class _HungRedis:
    async def eval(self, *args, **kwargs):
        await asyncio.sleep(30)

    async def ttl(self, *args, **kwargs):
        await asyncio.sleep(30)


class _CountingRedis:
    def __init__(self) -> None:
        self.counts: dict[str, int] = {}
        self.closed = 0

    async def eval(self, script, numkeys, key, window):
        self.counts[key] = self.counts.get(key, 0) + 1
        return self.counts[key]

    async def ttl(self, key):
        return 42

    async def aclose(self):
        self.closed += 1


class _Recorder:
    def __init__(self) -> None:
        self.records: list[tuple[str, dict]] = []

    def __getattr__(self, level):
        return lambda event, **fields: self.records.append((event, fields))


def test_backend_failure_fails_closed_on_auth_routes_and_open_elsewhere():
    before = _backend_errors()
    with TestClient(_app(_spec(), redis_client=_DownRedis())) as client:
        denied = client.post(LOGIN)
        assert denied.status_code == 503
        assert denied.json() == {"error": {
            "code": "RATE_LIMIT_UNAVAILABLE",
            "message": "Authentication is temporarily unavailable. Please retry shortly."}}
        assert denied.headers["Retry-After"] == "5"
        assert client.get("/api/v1/users/me").status_code == 200
    assert _backend_errors() == before + 2


def test_backend_failure_fails_closed_on_an_auth_route_without_a_named_limit():
    with TestClient(_app(_spec(), redis_client=_DownRedis())) as client:
        assert client.post("/api/v1/auth/something-new").status_code == 503


def test_backend_failure_fails_closed_on_the_password_change_outside_the_auth_prefix():
    app = _app(_spec(), redis_client=_DownRedis())

    @app.post(PASSWORD)
    async def change_password():
        return {"changed": True}

    with TestClient(app) as client:
        denied = client.post(PASSWORD)
    assert denied.status_code == 503
    assert denied.json()["error"]["code"] == "RATE_LIMIT_UNAVAILABLE"


def test_backend_failure_log_names_no_caller(monkeypatch):
    recorder = _Recorder()
    monkeypatch.setattr(rate_limit, "logger", recorder)
    with TestClient(_app(_spec(), redis_client=_DownRedis())) as client:
        client.post(LOGIN, headers={"x-forwarded-for": "198.51.100.7"})
    records = [fields for event, fields in recorder.records if event == "rate_limit_backend_unavailable"]
    assert records == [{"service": "user-service", "error_type": "ConnectionError", "auth_route": True}]


def test_a_hung_backend_costs_a_request_a_bounded_wait():
    """runtime.redis has a 5 s socket timeout; the limiter must not hold a chat turn that long."""
    with TestClient(_app(_spec(), redis_client=_HungRedis())) as client:
        started = time.monotonic()
        assert client.get("/api/v1/users/me").status_code == 200
        assert client.post(LOGIN).status_code == 503
        assert time.monotonic() - started < 3


# --- over the limit -----------------------------------------------------------------


@pytest.mark.parametrize("path", [CHAT, CHAT + "/", BATCH])
def test_a_refused_chat_message_still_gets_the_crisis_resources(tokens, path):
    """crisis-review F3: nobody has read the refused message, so it may be a crisis message."""
    spec = SimpleNamespace(service_name="orchestrator-service", environment="development")
    app = FastAPI()
    install_rate_limiting(app, spec, force=True)
    with TestClient(app) as client:
        def send():
            return client.post(path, headers={"authorization": "Bearer good-u1"}, json={"message": "hello"})

        limit = 60 if path == BATCH else 30
        assert 429 not in [send().status_code for _ in range(limit)]
        denied = send()
    assert denied.status_code == 429
    assert denied.json()["error"]["code"] == "RATE_LIMIT_EXCEEDED"
    assert denied.json()["crisis_resources"] == crisis_resources()
    assert denied.json()["resources_version"] == RESOURCES_VERSION
    assert int(denied.headers["Retry-After"]) > 0


@pytest.mark.parametrize("token, served", [
    ("good-u1/en-US", "en-US"), ("good-u1/fr-FR", "fr-FR"), ("good-u1/und", "und"), ("good-u1/<script>", "und"),
    ("good-u1", None), ("forged/fr-FR", None), ("explode", None), (None, None)])
def test_d29_a_refused_chat_message_gets_the_resources_of_the_locale_in_the_token(monkeypatch, tokens, token, served):
    """Only a token that the limiter has verified counts. Without one it is the default, as for a missing claim."""
    monkeypatch.setenv("RATE_LIMIT_OVERRIDES_JSON", '{"chat-message": 1}')
    spec = SimpleNamespace(service_name="orchestrator-service", environment="development")
    app = FastAPI()
    install_rate_limiting(app, spec, force=True)
    headers = {"authorization": f"Bearer {token}"} if token else {}
    with TestClient(app) as client:
        client.post(CHAT, headers=headers, json={"message": "hello"})
        denied = client.post(CHAT, headers=headers, json={"message": "hello"})
    assert denied.status_code == 429
    assert denied.json()["crisis_resources"] == crisis_resources(served)
    assert denied.json()["resources_version"] == resources_version(served)


def test_d29_one_users_locale_never_reaches_the_next_refused_request(monkeypatch, tokens):
    monkeypatch.setenv("RATE_LIMIT_OVERRIDES_JSON", '{"chat-message": 1}')
    spec = SimpleNamespace(service_name="orchestrator-service", environment="development")
    app = FastAPI()
    install_rate_limiting(app, spec, force=True)
    with TestClient(app) as client:
        def refused(headers):
            client.post(CHAT, headers=headers, json={"message": "hello"})
            return client.post(CHAT, headers=headers, json={"message": "hello"}).json()["crisis_resources"]

        assert refused({"authorization": "Bearer good-u1/fr-FR"}) == crisis_resources("fr-FR")
        assert refused({"authorization": "Bearer good-u2"}) == refused({}) == crisis_resources("en-US")


def test_a_hand_mounted_limiter_gives_the_crisis_resources_too():
    """The orchestrator mounts the middleware itself, without a route resolver, until WS-11.3."""
    app = FastAPI()
    app.add_middleware(RateLimitMiddleware, limiter=_DenyAll(), service_name="orchestrator-service")
    with TestClient(app) as client:
        assert client.post(CHAT, json={"message": "hello"}).json()["crisis_resources"] == crisis_resources()


def test_a_refusal_that_carries_no_message_keeps_the_plain_body():
    app = FastAPI()
    app.add_middleware(RateLimitMiddleware, limiter=_DenyAll(), service_name="user-service")
    with TestClient(app) as client:
        assert set(client.post(LOGIN).json()) == {"error"}


class _DenyAll:
    def check_request(self, service_name, route_name, identifier):
        return SimpleNamespace(allowed=False, policy_name="global-standard", to_headers=lambda: {"Retry-After": "7"})


@pytest.mark.parametrize("identifier,kind", [
    ("ip:2001:db8:1:2:3:4:5:6", "ip"), ("user:5f0c1f0e-6f1e-4b7e-9c55-0a5b8f1f2d3c", "user"),
    ("5f0c1f0e-6f1e-4b7e-9c55-0a5b8f1f2d3c", "other"), ("svc-7:x", "other")])
def test_over_limit_log_names_no_caller(monkeypatch, identifier, kind):
    """Neither the key nor the path (it can hold a user or session id) goes to the log."""
    recorder = _Recorder()
    monkeypatch.setattr(rate_limit, "logger", recorder)
    app = FastAPI()
    app.add_middleware(
        RateLimitMiddleware, limiter=_DenyAll(), service_name="user-service",
        principal_resolver=lambda request: identifier,
        route_resolver=lambda request: classify_route(request.url.path)[0],
    )
    with TestClient(app) as client:
        assert client.get("/api/v1/users/5f0c1f0e-6f1e-4b7e-9c55-0a5b8f1f2d3c").status_code == 429
        assert client.post(LOGIN).status_code == 429
    common = {"service": "user-service", "policy": "global-standard", "principal": kind}
    assert recorder.records == [
        ("rate_limit_exceeded", {**common, "route": None, "method": "GET"}),
        ("rate_limit_exceeded", {**common, "route": "auth-login", "method": "POST"}),
    ]


def test_resetting_a_bucket_does_not_log_its_owner(monkeypatch):
    recorder = _Recorder()
    limiter = create_solace_rate_limiter()
    monkeypatch.setattr(rate_limiting, "logger", recorder)
    assert limiter.reset_usage("auth-per-ip", "ip:2001:db8::7")
    assert recorder.records == [("rate_limit_reset", {"policy": "auth-per-ip"})]


# --- which Redis -------------------------------------------------------------------


@pytest.mark.parametrize("env", ["staging", "production"])
def test_strict_environment_requires_redis(env):
    with pytest.raises(RuntimeError, match="REDIS_URL"):
        _app(_spec(env))


def test_bare_strict_environment_requires_redis(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "staging")
    with pytest.raises(RuntimeError, match="REDIS_URL is required for rate limiting in strict environments"):
        _app(_spec("test"))


@pytest.mark.parametrize("env", ["staging", "production", " Staging "])
def test_shared_factory_requires_redis_in_every_strict_environment(monkeypatch, env):
    monkeypatch.setenv("ENVIRONMENT", env)
    with pytest.raises(RuntimeError, match="[Rr]edis"):
        create_solace_rate_limiter()


def test_development_without_redis_warns_and_uses_memory(monkeypatch):
    recorder = _Recorder()
    monkeypatch.setattr(rate_limit, "logger", recorder)
    _app(_spec())
    assert "rate_limit_in_memory_store" in [event for event, _ in recorder.records]


def _forbid_from_url(monkeypatch):
    import redis.asyncio as redis_asyncio

    def fail(url, **kwargs):
        raise AssertionError("a second Redis client was opened")

    monkeypatch.setattr(redis_asyncio, "from_url", fail)


def test_the_runtime_redis_client_is_used_when_there_is_one(monkeypatch):
    """W142-SPE-2: no second Redis client next to ``runtime.redis``."""
    monkeypatch.setenv("REDIS_URL", "redis://:synthetic@redis.invalid:6379/0")
    _forbid_from_url(monkeypatch)
    app = _app(_spec())
    shared = _CountingRedis()
    app.state.runtime = SimpleNamespace(redis=shared, register_shutdown=None)  # as the lifespan publishes it
    with TestClient(app) as client:
        assert client.post(LOGIN).status_code == 200
    assert shared.counts


def test_without_a_runtime_client_one_lazy_client_is_opened_and_closed_by_the_runtime(monkeypatch):
    import redis.asyncio as redis_asyncio

    opened: list[tuple[str, dict]] = []
    own = _CountingRedis()

    def from_url(url, **kwargs):
        opened.append((url, kwargs))
        return own

    monkeypatch.setattr(redis_asyncio, "from_url", from_url)
    url = "redis://:synthetic@redis.invalid:6379/0"
    monkeypatch.setenv("REDIS_URL", url)
    app = _app(_spec("production"))
    closers: list = []
    app.state.runtime = SimpleNamespace(
        redis=None, register_shutdown=lambda name, closer: closers.append((name, closer)))
    assert opened == []  # lazy: nothing at install
    with TestClient(app) as client:
        assert [client.post(LOGIN).status_code for _ in range(2)] == [200, 200]
    assert len(opened) == 1
    assert opened[0][0] == url
    assert opened[0][1]["socket_timeout"] == opened[0][1]["socket_connect_timeout"] == 0.5
    assert [name for name, _ in closers] == ["rate_limit_redis"]
    asyncio.run(closers[0][1]())
    assert own.closed == 1


# --- mounting ------------------------------------------------------------------------


def _mounted(app: FastAPI) -> bool:
    return any(entry.cls is RateLimitMiddleware for entry in app.user_middleware)


@pytest.mark.parametrize("bare,service,mounted", [
    ("test", "development", False), ("testing", "development", False), ("development", "test", False),
    ("development", "development", True), ("test", "production", True), ("staging", "test", True)])
def test_mounted_everywhere_except_a_non_strict_test_environment(monkeypatch, bare, service, mounted):
    monkeypatch.setenv("ENVIRONMENT", bare)
    app = FastAPI()
    install_rate_limiting(app, _spec(service), redis_client=_CountingRedis())
    assert _mounted(app) is mounted


@pytest.mark.parametrize("cors_first", [False, True])
def test_the_limiter_sits_inside_cors_whatever_the_call_order(monkeypatch, cors_first):
    """W142-SPE-1: 429 and 503 carry the CORS headers and a preflight never spends a bucket."""
    monkeypatch.setenv("RATE_LIMIT_OVERRIDES_JSON", '{"auth-login": 1}')
    app = _routes(FastAPI())
    cors = {"allow_origins": ["http://app.example"], "allow_methods": ["*"], "allow_headers": ["*"]}
    if cors_first:
        app.add_middleware(CORSMiddleware, **cors)
    install_rate_limiting(app, _spec(), force=True)
    if not cors_first:
        app.add_middleware(CORSMiddleware, **cors)
    with TestClient(app) as client:
        origin = {"origin": "http://app.example"}
        for _ in range(3):
            assert client.options(LOGIN, headers={**origin, "access-control-request-method": "POST"}).status_code == 200
        assert client.post(LOGIN, headers=origin).status_code == 200
        denied = client.post(LOGIN, headers=origin)
        assert denied.status_code == 429
        assert denied.headers["access-control-allow-origin"] == "http://app.example"
