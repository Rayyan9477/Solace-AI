"""MVP-222: one cached JWKS per process, fetched asynchronously; endpoints and issuer come from settings."""
from __future__ import annotations

import asyncio
import functools
import inspect
import json
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx
import jwt
import pytest
import structlog
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import FastAPI
from identity_testkit import build_identity_app, client_for, ticks_during
from runtime_fakes import fake_runtime, strict_token_env

from src import identity_wiring
from src import oauth as oauth_routes
from src.config import UserServiceSettings
from src.infrastructure.oauth_google import (
    GOOGLE_AUTH_URL,
    GOOGLE_ISSUER,
    GOOGLE_JWKS_URL,
    GOOGLE_TOKEN_URL,
    EmailNotVerified,
    GoogleOAuthSettings,
    JWKSCache,
    build_authorization_url,
    exchange_code_for_tokens,
    verify_id_token_async,
)
from src.main import ServiceState
from src.oauth import (
    InMemoryOAuthStateStore,
    InMemoryOneTimeCodeStore,
    google_oauth_settings_from_env,
    parse_allowed_origins,
)

ISSUER = "https://idp.test"
CALLBACK = "/api/v1/auth/oauth/google/callback"
START = "/api/v1/auth/oauth/google/start?redirect_uri=https://app.example/done"
SETTINGS = GoogleOAuthSettings(client_id="client-1", client_secret="s",
                               redirect_uri="https://auth.example/cb",
                               issuer=ISSUER, jwks_url=f"{ISSUER}/jwks", token_url=f"{ISSUER}/token",
                               authorize_url=f"{ISSUER}/authorize")
KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
KEY_2 = rsa.generate_private_key(public_exponent=65537, key_size=2048)


ABSENT = object()  # as an override: leave the name out, which is not the same as a null


def _without_absent(document: dict[str, Any]) -> dict[str, Any]:
    return {name: value for name, value in document.items() if value is not ABSENT}


def _jwk(key: rsa.RSAPrivateKey = KEY, **over: Any) -> dict[str, Any]:
    return _without_absent({**json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key())), "kid": "k1",
                            "alg": "RS256", "use": "sig", **over})


JWK = _jwk()
JWK_2 = _jwk(KEY_2, kid="k2")


def _id_token(kid: str | None = "k1", iss: str = ISSUER, nonce: str | None = None, key: Any = KEY,
              algorithm: str = "RS256", **over: Any) -> str:
    now = int(time.time())
    body = {"iss": iss, "aud": "client-1", "sub": "g-sub-1", "email": "user@example.com", "email_verified": True,
            "iat": now, "exp": now + 300, **over}
    if nonce is not None:
        body["nonce"] = nonce
    return jwt.encode(_without_absent(body), key, algorithm=algorithm, headers={"kid": kid} if kid else None)


def _cache(counter: dict, delay: float = 0.0, **kw: Any) -> JWKSCache:
    async def handler(request: httpx.Request) -> httpx.Response:
        counter["n"] += 1
        await asyncio.sleep(delay)
        return httpx.Response(200, json={"keys": [JWK]}, headers={"Cache-Control": "public, max-age=3600"})

    return _cache_on(handler, **kw)


def _cache_on(handler: Callable[[httpx.Request], Any], **kw: Any) -> JWKSCache:
    return JWKSCache(SETTINGS.jwks_url,
                     client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)), **kw)


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class _KeyEndpoint:
    """The IdP's key endpoint: `answer` is what it says now (an exception is raised), `calls` how often it was asked."""

    def __init__(self, answer: Any = None, *, cache_control: str | None = "public, max-age=3600") -> None:
        self.answer = [JWK] if answer is None else answer
        self.cache_control = cache_control
        self.calls: list[str] = []

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(str(request.url))
        await asyncio.sleep(0)
        if isinstance(self.answer, Exception):
            raise self.answer
        if isinstance(self.answer, httpx.Response):
            return self.answer
        headers = {"Cache-Control": self.cache_control} if self.cache_control else {}
        return httpx.Response(200, json={"keys": self.answer}, headers=headers)


# --- The cache ---


async def test_mvp_222_jwks_is_fetched_once_for_repeated_sign_ins():
    counter = {"n": 0}
    cache = _cache(counter)
    for _ in range(3):
        identity = await verify_id_token_async(_id_token(), SETTINGS, jwks=cache)
    assert counter["n"] == 1 and identity.provider_user_id == "g-sub-1"


async def test_mvp_222_slow_jwks_does_not_block_the_event_loop():
    _identity, ticks = await ticks_during(
        verify_id_token_async(_id_token(), SETTINGS, jwks=_cache({"n": 0}, delay=0.3)))
    assert ticks >= 8


async def test_mvp_222_unknown_kid_refetches_at_most_once_per_interval():
    counter = {"n": 0}
    cache = _cache(counter)
    await verify_id_token_async(_id_token(), SETTINGS, jwks=cache)
    with pytest.raises(ValueError):
        await verify_id_token_async(_id_token(kid="k2"), SETTINGS, jwks=cache)
    assert counter["n"] == 1


async def test_mvp_222_a_rotated_key_is_found_once_the_interval_has_passed():
    clock, endpoint = _Clock(), _KeyEndpoint()
    cache = _cache_on(endpoint, clock=clock)
    await cache.get_signing_key("k1")
    endpoint.answer = [JWK_2]
    clock.now += 59
    with pytest.raises(ValueError):
        await cache.get_signing_key("k2")
    assert len(endpoint.calls) == 1
    clock.now += 2
    assert (await verify_id_token_async(_id_token("k2", key=KEY_2), SETTINGS, jwks=cache)).email == "user@example.com"
    assert len(endpoint.calls) == 2
    with pytest.raises(ValueError):  # the IdP withdrew it
        await cache.get_signing_key("k1")


async def test_mvp_222_a_failed_refetch_for_an_unknown_kid_keeps_the_known_keys_and_the_interval():
    clock, endpoint = _Clock(), _KeyEndpoint()
    cache = _cache_on(endpoint, clock=clock)
    known = await cache.get_signing_key("k1")
    endpoint.answer = httpx.Response(500)
    clock.now += 61
    for _ in range(2):
        with pytest.raises(ValueError):
            await cache.get_signing_key("k2")
    assert len(endpoint.calls) == 2
    assert await cache.get_signing_key("k1") is known


async def test_mvp_222_a_known_key_does_not_wait_for_the_refetch_of_an_unknown_one():
    clock, counter = _Clock(), {"n": 0}
    cache = _cache(counter, delay=0.3, clock=clock)
    await cache.get_signing_key("k1")
    clock.now += 61
    refetch = asyncio.create_task(cache.get_signing_key("k2"))
    await asyncio.sleep(0.02)
    assert counter["n"] == 2  # under way
    await cache.get_signing_key("k1")
    assert not refetch.done()
    with pytest.raises(ValueError):
        await refetch


@pytest.mark.parametrize("interval", [60.0, 0.0])
async def test_mvp_222_parallel_first_sign_ins_fetch_once(interval):
    counter = {"n": 0}
    cache = _cache(counter, delay=0.05, min_refresh_interval_seconds=interval)
    await asyncio.gather(*(verify_id_token_async(_id_token(), SETTINGS, jwks=cache) for _ in range(5)))
    assert counter["n"] == 1


@pytest.mark.parametrize("failure", [
    httpx.Response(500, json={"keys": [JWK]}), httpx.Response(302, headers={"Location": "https://elsewhere.test/jwks"}),
    httpx.Response(200, text="not json"), httpx.Response(200, json=[]), httpx.Response(200, json={"keys": None}),
    httpx.ConnectError("synthetic"), [], [{"kty": "RSA", "kid": "k1"}], [_jwk(kid=None)],
], ids=["500", "redirect", "not-json", "a-list", "null-keys", "no-connection", "no-keys", "no-usable-key", "no-kid"])
async def test_mvp_222_a_failed_fetch_is_not_remembered(failure):
    endpoint = _KeyEndpoint(failure)
    cache = _cache_on(endpoint)
    with pytest.raises(ValueError):
        await verify_id_token_async(_id_token(), SETTINGS, jwks=cache)
    endpoint.answer = [JWK]
    assert (await verify_id_token_async(_id_token(), SETTINGS, jwks=cache)).provider_user_id == "g-sub-1"
    assert endpoint.calls == [SETTINGS.jwks_url] * 2


async def test_mvp_222_sign_ins_that_wait_for_one_failing_fetch_share_its_failure():
    """Each of them waiting out its own time limit, one after the other, would hang the last one for minutes."""
    counter = {"n": 0}

    async def hangs(request: httpx.Request) -> httpx.Response:
        counter["n"] += 1
        await asyncio.sleep(30)
        return httpx.Response(200, json={"keys": [JWK]})

    cache = _cache_on(hangs, timeout_seconds=0.1)
    async with asyncio.timeout(5):
        results = await asyncio.gather(*(cache.get_signing_key("k1") for _ in range(5)), return_exceptions=True)
    assert [type(r) for r in results] == [ValueError] * 5 and counter["n"] == 1


async def test_mvp_222_a_cancelled_fetch_does_not_fail_the_sign_in_that_waits_behind_it():
    counter = {"n": 0}
    cache = _cache(counter, delay=0.05)
    first, second = (asyncio.create_task(cache.get_signing_key("k1")) for _ in range(2))
    await asyncio.sleep(0.02)
    first.cancel()
    assert await second is not None and counter["n"] == 2


@pytest.mark.parametrize(("cache_control", "lifetime"), [
    ("public, max-age=600, must-revalidate", 600), ("Max-Age=600", 600), ("max-age=0", 60),
    ("max-age=99999999999", 24 * 3600), ("s-maxage=600", 1800), ("max-age=soon", 1800), (None, 1800),
])
async def test_mvp_222_the_answer_decides_how_long_keys_live(cache_control, lifetime):
    clock, endpoint = _Clock(), _KeyEndpoint(cache_control=cache_control)
    cache = _cache_on(endpoint, clock=clock, ttl_seconds=1800)
    await cache.get_signing_key("k1")
    clock.now += lifetime - 1
    await cache.get_signing_key("k1")
    assert len(endpoint.calls) == 1
    clock.now += 1
    await cache.get_signing_key("k1")
    assert len(endpoint.calls) == 2


async def test_mvp_222_without_a_max_age_keys_live_for_an_hour_by_default():
    clock, endpoint = _Clock(), _KeyEndpoint(cache_control=None)
    cache = _cache_on(endpoint, clock=clock)
    for elapsed, fetches in ((0, 1), (3599, 1), (3600, 2)):
        clock.now = 1000.0 + elapsed
        await cache.get_signing_key("k1")
        assert len(endpoint.calls) == fetches


async def test_mvp_222_an_expired_key_is_not_used_while_the_key_endpoint_is_down():
    clock, endpoint = _Clock(), _KeyEndpoint(cache_control="max-age=600")
    cache = _cache_on(endpoint, clock=clock)
    await cache.get_signing_key("k1")
    endpoint.answer = httpx.Response(503)
    clock.now += 600
    for _ in range(2):  # an expired cache asks again every time
        with pytest.raises(ValueError):
            await verify_id_token_async(_id_token(), SETTINGS, jwks=cache)
    assert len(endpoint.calls) == 3


@pytest.mark.parametrize("entry", [
    "not an object", {"kty": "RSA", "kid": "bad"}, _jwk(n=5), _jwk(KEY_2, kid=None), _jwk(KEY_2, kid=7),
    _jwk(KEY_2, kid=ABSENT),
    _jwk(KEY_2, use="enc"), _jwk(KEY_2, alg="RS512"), {"kty": "oct", "kid": "k1", "k": "c3ludGhldGlj"},
])
async def test_mvp_222_an_unusable_entry_is_left_out_and_does_not_lose_the_others(entry):
    cache = _cache_on(_KeyEndpoint([JWK, entry]))
    assert (await verify_id_token_async(_id_token(), SETTINGS, jwks=cache)).provider_user_id == "g-sub-1"


async def test_mvp_222_an_entry_without_use_and_alg_is_a_signing_key():
    assert await _cache_on(_KeyEndpoint([_jwk(use=ABSENT, alg=ABSENT)])).get_signing_key("k1") is not None


# --- The verifier ---


async def test_mvp_222_issuer_and_nonce_are_enforced():
    cache = _cache({"n": 0})
    with pytest.raises(ValueError):
        await verify_id_token_async(_id_token(iss="https://evil.test"), SETTINGS, jwks=cache)
    with pytest.raises(ValueError):
        await verify_id_token_async(_id_token(nonce="n-1"), SETTINGS, jwks=cache, expected_nonce="n-2")


@pytest.mark.parametrize(("claims", "expected"), [
    ({}, "n-1"), ({"nonce": 1}, "1"), ({"nonce": ""}, ""), ({"nonce": "ü"}, "n-1"),
])
async def test_mvp_222_a_missing_or_odd_nonce_is_refused(claims, expected):
    with pytest.raises(ValueError):
        await verify_id_token_async(_id_token(**claims), SETTINGS, jwks=_cache({"n": 0}), expected_nonce=expected)


async def test_mvp_222_the_expected_nonce_is_accepted():
    identity = await verify_id_token_async(_id_token(nonce="n-1"), SETTINGS, jwks=_cache({"n": 0}),
                                           expected_nonce="n-1")
    assert identity.provider_user_id == "g-sub-1"


async def test_mvp_222_googles_issuers_are_refused_for_another_issuer_and_never_repeated():
    for issuer in (GOOGLE_ISSUER, "accounts.google.com"):
        with pytest.raises(ValueError) as refused:
            await verify_id_token_async(_id_token(iss=issuer), SETTINGS, jwks=_cache({"n": 0}))
        assert issuer not in str(refused.value)


@pytest.mark.parametrize("value", [False, "false", "True", "", 1, None, ABSENT])
async def test_mvp_222_an_unverified_email_is_refused_by_name(value):
    with pytest.raises(EmailNotVerified) as refused:
        await verify_id_token_async(_id_token(email_verified=value), SETTINGS, jwks=_cache({"n": 0}))
    assert isinstance(refused.value, ValueError)


async def test_mvp_222_an_email_verified_as_text_is_accepted():
    identity = await verify_id_token_async(_id_token(email_verified="true"), SETTINGS, jwks=_cache({"n": 0}))
    assert identity.email_verified is True


async def test_mvp_222_a_forged_token_is_never_called_unverified():
    """`EmailNotVerified` says that the token itself is good: every other check comes first."""
    for token in (_id_token(key=KEY_2, email_verified=False), _id_token(iss="https://evil.test", email_verified=False),
                  _id_token(nonce="n-1", email_verified=False)):
        with pytest.raises((ValueError, jwt.InvalidTokenError)) as refused:
            await verify_id_token_async(token, SETTINGS, jwks=_cache({"n": 0}), expected_nonce="n-2")
        assert not isinstance(refused.value, EmailNotVerified)


@pytest.mark.parametrize(("token", "error"), [
    ({"key": "synthetic-shared-secret-of-32-bytes!", "algorithm": "HS256"}, jwt.InvalidAlgorithmError),
    ({"key": None, "algorithm": "none"}, jwt.InvalidAlgorithmError),
    ({"algorithm": "RS512"}, jwt.InvalidAlgorithmError),
    ({"aud": ["client-1", "another-client"]}, jwt.InvalidAudienceError),
], ids=["hs256", "none", "rs512", "two-audiences"])
async def test_mvp_222_a_token_that_breaks_a_rule_is_refused(token, error):
    with pytest.raises(error):
        await verify_id_token_async(_id_token(**token), SETTINGS, jwks=_cache({"n": 0}))


@pytest.mark.parametrize(("claim", "value"), [
    *((claim, ABSENT) for claim in ("exp", "iat", "sub", "aud", "iss")),
    *((claim, None) for claim in ("exp", "iat", "sub", "aud")),  # PyJWT does not sign a null `iss`
], ids=lambda part: part if isinstance(part, str) else "null" if part is None else "absent")
async def test_mvp_222_a_token_without_a_required_claim_is_refused(claim, value):
    """Without `exp` a token would never expire, and PyJWT checks a time claim only when the token has it."""
    token = _id_token(**{claim: value})
    assert (claim in jwt.decode(token, options={"verify_signature": False})) is (value is None)
    with pytest.raises(jwt.MissingRequiredClaimError) as refused:
        await verify_id_token_async(token, SETTINGS, jwks=_cache({"n": 0}))
    assert refused.value.claim == claim


async def test_mvp_222_a_token_may_be_a_little_late_but_not_31_seconds():
    now = int(time.time())
    identity = await verify_id_token_async(_id_token(exp=now - 15), SETTINGS, jwks=_cache({"n": 0}))
    assert identity.provider_user_id == "g-sub-1"
    with pytest.raises(jwt.ExpiredSignatureError):
        await verify_id_token_async(_id_token(exp=now - 31), SETTINGS, jwks=_cache({"n": 0}))


@pytest.mark.parametrize("token", ["", "not-a-jwt", "a.b.c", _id_token(kid=None)], ids=["empty", "text", "junk", "no-kid"])
async def test_mvp_222_a_token_that_names_no_key_costs_no_fetch(token):
    counter = {"n": 0}
    with pytest.raises(ValueError):
        await verify_id_token_async(token, SETTINGS, jwks=_cache(counter))
    assert counter["n"] == 0


# --- Settings ---


def test_mvp_222_the_defaults_are_the_agreed_values():
    """Nothing in the wiring sets these, so a changed default is a changed service."""
    def defaults(function: Callable[..., Any]) -> dict[str, Any]:
        parameters = inspect.signature(function).parameters.values()
        return {p.name: p.default for p in parameters if p.default is not inspect.Parameter.empty}

    assert defaults(JWKSCache) == {"ttl_seconds": 3600, "timeout_seconds": 5.0, "min_refresh_interval_seconds": 60.0,
                                   "clock": time.monotonic}
    assert defaults(verify_id_token_async) == {"expected_nonce": None, "leeway_seconds": 30}
    assert defaults(GoogleOAuthSettings) == {
        "scope": "openid email profile", "issuer": "https://accounts.google.com",
        "authorize_url": "https://accounts.google.com/o/oauth2/v2/auth",
        "token_url": "https://oauth2.googleapis.com/token", "jwks_url": "https://www.googleapis.com/oauth2/v3/certs"}


ENDPOINT_ENV = {"GOOGLE_OAUTH_ISSUER": ISSUER, "GOOGLE_OAUTH_AUTHORIZE_URL": f"{ISSUER}/authorize",
                "GOOGLE_OAUTH_TOKEN_URL": f"{ISSUER}/token", "GOOGLE_OAUTH_JWKS_URL": f"{ISSUER}/jwks"}


def _set_env(monkeypatch, **endpoints: str) -> None:
    for name in ENDPOINT_ENV:
        monkeypatch.delenv(name, raising=False)
    for name, value in {"GOOGLE_OAUTH_CLIENT_ID": "client-1", "GOOGLE_OAUTH_CLIENT_SECRET": "s",
                        "GOOGLE_OAUTH_REDIRECT_URI": f"https://auth.example{CALLBACK}",
                        "OAUTH_ALLOWED_REDIRECT_ORIGINS": "https://app.example", **endpoints}.items():
        monkeypatch.setenv(name, value)


def _endpoints(settings: GoogleOAuthSettings) -> tuple[str, ...]:
    return settings.issuer, settings.authorize_url, settings.token_url, settings.jwks_url


def test_mvp_222_endpoints_and_issuer_come_from_env(monkeypatch):
    _set_env(monkeypatch, **ENDPOINT_ENV)
    assert _endpoints(google_oauth_settings_from_env()) == (
        ISSUER, f"{ISSUER}/authorize", f"{ISSUER}/token", f"{ISSUER}/jwks")


@pytest.mark.parametrize("endpoints", [{}, dict.fromkeys(ENDPOINT_ENV, "  ")], ids=["unset", "blank"])
def test_mvp_222_without_a_value_the_endpoints_are_googles(monkeypatch, endpoints):
    _set_env(monkeypatch, **endpoints)
    assert _endpoints(google_oauth_settings_from_env()) == (
        GOOGLE_ISSUER, GOOGLE_AUTH_URL, GOOGLE_TOKEN_URL, GOOGLE_JWKS_URL)


def test_mvp_222_the_consent_url_uses_the_configured_endpoint_and_sends_a_nonce_when_given():
    plain, with_nonce = build_authorization_url(SETTINGS), build_authorization_url(SETTINGS, nonce="n-1")
    assert plain.url.startswith(f"{ISSUER}/authorize?") and "nonce" not in parse_qs(urlsplit(plain.url).query)
    assert parse_qs(urlsplit(with_nonce.url).query)["nonce"] == ["n-1"]


async def test_mvp_222_the_code_is_exchanged_at_the_configured_endpoint():
    asked: list[str] = []

    async def handler(request):
        asked.append(str(request.url))
        return httpx.Response(200, json={"id_token": "t"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        await exchange_code_for_tokens(SETTINGS, code="c", code_verifier="v", http_client=client)
    assert asked == [SETTINGS.token_url]


async def test_token_exchange_failure_never_logs_the_response_body():
    async def handler(request):
        return httpx.Response(400, text='{"error":"invalid_grant","id_token":"synthetic-secret-xyz"}')

    with structlog.testing.capture_logs() as logs, pytest.raises(RuntimeError):
        await exchange_code_for_tokens(SETTINGS, code="c", code_verifier="v",
                                       http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    assert "synthetic-secret-xyz" not in repr(logs)
    assert [e["status"] for e in logs if e["event"] == "google_token_exchange_failed"] == [400]


# --- The routes and the wiring ---


class _StubIdP:
    """Token and key endpoint of an IdP behind one transport. ``nonce`` is that of the last /start."""

    def __init__(self, id_token: Callable[..., str] = _id_token) -> None:
        self.id_token = id_token
        self.nonce = ""
        self.asked: list[str] = []

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        self.asked.append(str(request.url))
        if request.url.path == "/token":
            return httpx.Response(200, json={"id_token": self.id_token(nonce=self.nonce)})
        return httpx.Response(200, json={"keys": [JWK]}, headers={"Cache-Control": "max-age=3600"})

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self))


async def _start(*, environment: str = "test", redis: Any = None) -> ServiceState:
    app = FastAPI()
    app.state.service = ServiceState()
    assert app.state.service.oauth_jwks_cache is None
    app.state.service.settings = UserServiceSettings()
    await identity_wiring.start_identity(fake_runtime(redis=redis, pg_pool=object(), environment=environment), app)
    return app.state.service


async def _sign_in(client: httpx.AsyncClient, idp: _StubIdP) -> httpx.Response:
    start = await client.get(START)
    query = parse_qs(urlsplit(start.headers["location"]).query)
    idp.nonce = query["nonce"][0]
    return await client.get(CALLBACK, params={"code": "synthetic-code", "state": query["state"][0]})


def _answer(callback: httpx.Response) -> str:
    """``code``, or the error, of the callback's redirect to the app."""
    assert callback.status_code == 302, callback.text
    [(name, [value])] = parse_qs(urlsplit(callback.headers["location"]).query).items()
    return value if name == "error" else name


async def test_mvp_222_the_wired_service_signs_in_at_the_configured_idp_and_fetches_its_keys_once(monkeypatch):
    idp = _StubIdP()
    _set_env(monkeypatch, **ENDPOINT_ENV)
    monkeypatch.setattr(oauth_routes, "default_httpx_client_factory", idp.client)
    wired = await _start()
    assert isinstance(wired.oauth_jwks_cache, JWKSCache)
    assert wired.oauth_id_token_verifier.keywords["jwks"] is wired.oauth_jwks_cache  # one cache in the process

    app, _state = build_identity_app(**{name: getattr(wired, name) for name in (
        "oauth_settings", "oauth_state_store", "oauth_http_client_factory", "oauth_id_token_verifier",
        "oauth_jwks_cache", "oauth_code_store", "oauth_allowed_origins")})
    async with client_for(app) as client:
        start = await client.get(START)
        assert start.headers["location"].startswith(f"{ISSUER}/authorize?")
        for _ in range(2):
            assert _answer(await _sign_in(client, idp)) == "code"
    assert idp.asked == [SETTINGS.token_url, SETTINGS.jwks_url, SETTINGS.token_url]

    with pytest.raises(ValueError):  # the wired verifier takes the nonce from its caller
        await wired.oauth_id_token_verifier(_id_token(nonce="n-1"), wired.oauth_settings, expected_nonce="n-2")


async def test_mvp_222_without_google_sign_in_there_is_no_key_cache(monkeypatch):
    monkeypatch.setenv("GOOGLE_OAUTH_CLIENT_ID", "")
    assert (await _start()).oauth_jwks_cache is None


def _oauth_app(idp: _StubIdP, **overrides: Any) -> FastAPI:
    app, _state = build_identity_app(**{
        "oauth_settings": SETTINGS, "oauth_state_store": InMemoryOAuthStateStore(),
        "oauth_http_client_factory": idp.client, "oauth_code_store": InMemoryOneTimeCodeStore(),
        "oauth_allowed_origins": parse_allowed_origins("https://app.example"),
        "oauth_jwks_cache": JWKSCache(SETTINGS.jwks_url, client_factory=idp.client), **overrides})
    return app


async def test_mvp_222_the_callback_verifies_with_the_states_cache_when_no_verifier_is_set():
    idp = _StubIdP()
    async with client_for(_oauth_app(idp)) as client:
        assert _answer(await _sign_in(client, idp)) == "code"
        idp.id_token = functools.partial(_id_token, key=KEY_2)
        assert _answer(await _sign_in(client, idp)) == "oauth_failed"


async def test_mvp_222_without_a_cache_the_callback_answers_503_and_keeps_the_state():
    idp, store = _StubIdP(), InMemoryOAuthStateStore()
    async with client_for(_oauth_app(idp, oauth_jwks_cache=None, oauth_state_store=store)) as client:
        response = await _sign_in(client, idp)
    assert response.status_code == 503 and "IDENTITY_BACKEND_UNAVAILABLE" in response.text
    assert idp.asked == [] and len(store) == 1


@pytest.mark.parametrize(("failing", "error_type", "event"), [
    ("oauth_http_client_factory", "ConnectError", "google_oauth_token_exchange_failed"),
    ("oauth_id_token_verifier", "ValueError", "google_oauth_id_token_invalid"),
])
async def test_mvp_222_a_refused_sign_in_logs_the_error_type_only(failing, error_type, event):
    class _Client:
        async def post(self, url: str, **kwargs: Any) -> httpx.Response:
            raise httpx.ConnectError("synthetic-secret-xyz")

    async def verifier(id_token: str, settings: GoogleOAuthSettings, *, expected_nonce: str) -> None:
        raise ValueError("synthetic-secret-xyz")

    replacement = {"oauth_http_client_factory": _Client, "oauth_id_token_verifier": verifier}[failing]
    idp = _StubIdP()
    async with client_for(_oauth_app(idp, **{failing: replacement})) as client:
        with structlog.testing.capture_logs() as logs:
            response = await _sign_in(client, idp)
    assert _answer(response) == "oauth_failed" and "synthetic-secret-xyz" not in repr(logs) + response.text
    (entry,) = (e for e in logs if e["event"] == event)
    assert entry["error_type"] == error_type


@pytest.mark.parametrize(("environment", "url", "warned"), [
    ("staging", "http://stub-oidc:8090/token", True), ("production", "http://stub-oidc:8090/token", True),
    ("staging", "HTTPS://idp.test/token", False), ("test", "http://stub-oidc:8090/token", False),
])
async def test_mvp_222_strict_warns_once_about_an_endpoint_that_is_not_https(monkeypatch, environment, url, warned):
    import fakeredis

    _set_env(monkeypatch, **{**ENDPOINT_ENV, "GOOGLE_OAUTH_TOKEN_URL": url})
    if environment != "test":
        strict_token_env(monkeypatch)
    with structlog.testing.capture_logs() as logs:
        state = await _start(environment=environment, redis=fakeredis.aioredis.FakeRedis(decode_responses=True))
    warnings = [e for e in logs if e["event"] == "google_oauth_endpoint_not_https"]
    assert len(warnings) == warned and state.oauth_settings.token_url == url
    if warned:
        assert warnings[0]["log_level"] == "warning" and warnings[0]["settings"] == ["GOOGLE_OAUTH_TOKEN_URL"]
        assert "stub-oidc" not in repr(warnings)
