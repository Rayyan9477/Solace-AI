"""MVP-104 / MVP-223: allow-listed 302 handoff with a one-time code; the callback must come from the same browser."""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import fakeredis.aioredis
import httpx
import pytest
from fastapi import FastAPI
from identity_testkit import (
    bearer,
    build_identity_app,
    claims,
    client_for,
    enable_google_oauth,
    seed_user,
)
from runtime_fakes import fake_runtime, strict_token_env
from structlog.testing import capture_logs

from solace_infrastructure.runtime import StartupDependencyError
from src import identity_wiring
from src import oauth as oauth_routes
from src.config import UserServiceSettings
from src.domain.value_objects import AccountStatus
from src.infrastructure.oauth_google import GoogleIdentity, GoogleOAuthSettings
from src.main import ServiceState

START = "/api/v1/auth/oauth/google/start"
CALLBACK = "/api/v1/auth/oauth/google/callback"
EXCHANGE = "/api/v1/auth/oauth/google/exchange"
APP = "https://app.example/auth/done"
COOKIE = "solace_oauth_state"
IDENTITY = GoogleIdentity(provider_user_id="g-1", email="new@example.com", email_verified=True)
DOC = Path(__file__).resolve().parents[3] / "docs" / "api" / "auth.md"


class _Clock:
    now = 0.0

    def __call__(self) -> float:
        return self.now


def _q(url: str) -> dict[str, list[str]]:
    return parse_qs(urlsplit(url).query, keep_blank_values=True)


def _error(response: httpx.Response) -> tuple[int, str]:
    return response.status_code, response.json()["error"]["code"]


def _google_app(**overrides: Any):
    app, state = build_identity_app(**overrides)
    enable_google_oauth(state, identity=IDENTITY)
    return app, state


async def _linked_user(state, **fields: Any):
    """An account that ``IDENTITY`` signs in to."""
    user = await seed_user(state, email=IDENTITY.email, **fields)
    await state.oauth_account_repository.link(user.user_id, "google", IDENTITY.provider_user_id)
    return user


async def _start(client: httpx.AsyncClient, redirect_uri: str = APP) -> httpx.Response:
    return await client.get(START, params={"redirect_uri": redirect_uri})


async def _state(client: httpx.AsyncClient, redirect_uri: str = APP) -> str:
    start = await _start(client, redirect_uri)
    assert start.status_code == 302, start.text
    return _q(start.headers["location"])["state"][0]


async def _round_trip(client: httpx.AsyncClient, redirect_uri: str = APP, **params: str) -> httpx.Response:
    return await client.get(CALLBACK, params={"code": "g-code", "state": await _state(client, redirect_uri), **params})


async def _code(client: httpx.AsyncClient) -> str:
    return _q((await _round_trip(client)).headers["location"])["code"][0]


def _refused(callback: httpx.Response) -> str:
    """The ``error`` value of a redirect that carries nothing else, back at the app."""
    assert callback.status_code == 302, callback.text
    query = _q(callback.headers["location"])
    assert callback.headers["location"].startswith(APP + "?") and set(query) == {"error"}
    return query["error"][0]


async def _down(*args: Any, **kwargs: Any) -> Any:
    raise ConnectionError("synthetic-secret")


class _TakingTurns:
    """A Redis client that lets the other tasks run after every command, as a real connection does (fakeredis does not)."""

    def __init__(self, client: Any) -> None:
        self._client = client

    def __getattr__(self, name: str) -> Any:
        async def command(*args: Any, **kwargs: Any) -> Any:
            answer = await getattr(self._client, name)(*args, **kwargs)
            await asyncio.sleep(0)
            return answer

        return command


class _DownStore:
    put = pop = take = staticmethod(_down)


# --- The handoff ---


async def test_mvp_104_callback_redirects_with_a_one_time_code_not_tokens():
    app, state = _google_app()
    async with client_for(app) as c:
        start = await _start(c)
        assert start.status_code == 302
        cb = await c.get(CALLBACK, params={"code": "g-code", "state": _q(start.headers["location"])["state"][0]})
        assert cb.status_code == 302
        loc = urlsplit(cb.headers["location"])
        assert f"{loc.scheme}://{loc.netloc}{loc.path}" == APP and set(_q(cb.headers["location"])) == {"code"}
        assert "access_token" not in cb.text and "refresh_token" not in cb.text
        code = _q(cb.headers["location"])["code"][0]
        user = await state.user_repository.get_by_email("new@example.com")
        assert await state.session_manager.get_user_sessions(user.user_id) == [] and "logins" not in state.stats
        first = await c.post(EXCHANGE, json={"code": code})
        second = await c.post(EXCHANGE, json={"code": code})
    assert first.status_code == 200 and first.json()["access_token"]
    assert _error(second) == (400, "INVALID_CODE")
    access = claims(first.json()["access_token"])
    assert (access["sub"], access["amr"]) == (str(user.user_id), ["google"])
    assert len(await state.session_manager.get_user_sessions(user.user_id)) == 1 and state.stats["logins"] == 1


@pytest.mark.parametrize(("seconds", "status"), [(59, 200), (60, 400), (61, 400)])
async def test_mvp_104_code_expires_after_60_seconds(seconds, status):
    clock = _Clock()
    app, state = _google_app()
    state.oauth_code_store = oauth_routes.InMemoryOneTimeCodeStore(clock=clock)
    async with client_for(app) as c:
        code = await _code(c)
        clock.now += seconds
        r = await c.post(EXCHANGE, json={"code": code})
    assert r.status_code == status


async def test_mvp_104_two_parallel_exchanges_of_one_code_give_one_session():
    app, state = _google_app()
    state.oauth_code_store = oauth_routes.RedisOneTimeCodeStore(
        _TakingTurns(fakeredis.aioredis.FakeRedis(decode_responses=True)))
    async with client_for(app) as c:
        code = await _code(c)
        answers = await asyncio.gather(*(c.post(EXCHANGE, json={"code": code}) for _ in range(5)))
    assert sorted(r.status_code for r in answers) == [200, 400, 400, 400, 400]


@pytest.mark.parametrize("code", ["", "never-issued", "\ud800", "x" * 5000], ids=["empty", "unknown", "surrogate", "long"])
async def test_mvp_104_a_code_that_was_never_issued_is_refused(code):
    app, _ = _google_app()
    async with client_for(app) as c:
        r = await c.post(EXCHANGE, content=json.dumps({"code": code}), headers={"Content-Type": "application/json"})
    assert _error(r) == (400, "INVALID_CODE")


@pytest.mark.parametrize("flow", ["link", None])
async def test_mvp_104_a_code_of_another_flow_gives_no_tokens(flow):
    """WS-08.12's link code names a password account whose password was not proved yet."""
    app, state = _google_app()
    user = await seed_user(state)
    payload = {"user_id": str(user.user_id), "amr": ["google"], "flow": flow}
    await state.oauth_code_store.put("link-code", {k: v for k, v in payload.items() if v is not None})
    async with client_for(app) as c:
        assert _error(await c.post(EXCHANGE, json={"code": "link-code"})) == (400, "INVALID_CODE")
    assert await state.session_manager.get_user_sessions(user.user_id) == []


async def test_mvp_104_the_code_payload_holds_no_address_and_no_token():
    app, state = _google_app()
    async with client_for(app) as c:
        payload = await state.oauth_code_store.take(await _code(c))
    user = await state.user_repository.get_by_email("new@example.com")
    # the subject is Google's id of its own account: /exchange asks whether that one is still linked (WS-08.F4)
    [(_provider, subject)] = state.oauth_account_repository._links
    assert payload == {"user_id": str(user.user_id), "subject": subject, "amr": ["google"], "flow": "login"}


async def test_mvp_104_the_callers_own_query_is_kept_and_the_answers_names_are_dropped():
    app, _ = _google_app()
    own = APP + "?tab=a%26b&x=&code=planted&error=planted&link_code=planted&%63ode=planted&codec=1"
    async with client_for(app) as c:
        good = _q((await _round_trip(c, own)).headers["location"])
        cancelled = _q((await _round_trip(c, own, error="access_denied")).headers["location"])
    assert "planted" not in repr(good) + repr(cancelled)
    assert set(good) == {"tab", "x", "codec", "code"} and good["tab"] == ["a&b"] and len(good["code"]) == 1
    assert cancelled == {"tab": ["a&b"], "x": [""], "codec": ["1"], "error": ["oauth_failed"]}


# --- Where the browser may be sent ---


BAD_REDIRECTS = [
    "", "https://evil.example/x", "http://app.example/x", "https://app.example:8443/x", "https://app.example:0/x",
    "https://app.example.evil.example/x", "https://sub.app.example/x", "https://app.example./x",
    "https://app.example@evil.example/x", "https://user@app.example/x", "https://@app.example/x",
    "javascript:alert(1)", "javascript://app.example/%0aalert(1)", "data:text/html,x", "file://app.example/x",
    "myapp://app.example/x", "//app.example/x", "/auth/done", "https:app.example/x", "https:///app.example/x",
    "https://evil.example\\@app.example/x", "https://app.example\\x", "https://app.example/x#frag", "https://app.example/x#",
    " https://app.example/x", "https://app.example/x\r\nSet-Cookie: a=b", "https://app.exa\tmple/x", "https://app.example/a b",
    "https://app.example/x\x00", "https://app.example/x\x7f", "https://app.example/a\\b", "https://app.example/*",
    "https://*.example/x", "https://app.example:99999/x", "https://app.example:x/x",
    "https://[::1/x",
]


@pytest.mark.parametrize("redirect", BAD_REDIRECTS)
async def test_mvp_104_start_rejects_unlisted_redirects(redirect):
    app, state = _google_app()
    async with client_for(app) as c:
        r = await _start(c, redirect)
    assert _error(r) == (400, "REDIRECT_URI_NOT_ALLOWED")
    assert "location" not in r.headers and "set-cookie" not in r.headers and len(state.oauth_state_store) == 0


async def test_mvp_104_start_without_a_redirect_uri_is_a_400_too():
    app, _ = _google_app()
    async with client_for(app) as c:
        assert _error(await c.get(START)) == (400, "REDIRECT_URI_NOT_ALLOWED")


@pytest.mark.parametrize("redirect", [
    "https://app.example", "https://app.example/", "https://APP.example/x", "HTTPS://app.example:443/x",
    "https://app.example/x?next=https://evil.example/@y", "http://localhost:3000/auth/done", "https://[::1]:8443/x",
])
def test_mvp_104_a_redirect_to_a_listed_origin_is_allowed_whatever_its_path(redirect):
    allowed = oauth_routes.parse_allowed_origins("https://app.example,http://localhost:3000,https://[::1]:8443")
    assert oauth_routes.redirect_allowed(redirect, allowed) is True


def test_mvp_104_with_no_listed_origin_nothing_is_allowed():
    assert oauth_routes.redirect_allowed(APP, frozenset()) is False


def test_mvp_104_origins_are_compared_in_lower_case_and_without_a_default_port():
    raw = " HTTPS://App.Example:443/ , http://localhost:3000,,http://plain.example:80,https://app.example "
    assert oauth_routes.parse_allowed_origins(raw) == frozenset({
        ("https", "app.example"), ("http", "localhost:3000"), ("http", "plain.example")})
    assert oauth_routes.parse_allowed_origins(" , ") == frozenset()


@pytest.mark.parametrize("entry", [
    "*", "https://*.example", "app.example", "myapp://done", "javascript:alert(1)", "https://user@app.example",
    "https://app.example/auth", "https://app.example?x=1", "https://app.example#f", "https://app.example:x", "null",
    "https://app.example https://other.example",
])
def test_mvp_104_an_entry_that_is_no_origin_stops_the_start_and_is_not_repeated(entry):
    with pytest.raises(oauth_routes.OAuthConfigError, match="OAUTH_ALLOWED_REDIRECT_ORIGINS") as refused:
        oauth_routes.parse_allowed_origins(f"https://good.example,{entry}")
    assert entry not in str(refused.value).replace("OAUTH_ALLOWED_REDIRECT_ORIGINS", "")


# --- The settings ---


def _set_env(monkeypatch, **changes: str | None) -> None:
    monkeypatch.delenv("USER_SERVICE_ENV", raising=False)
    for name, value in ({"GOOGLE_OAUTH_CLIENT_ID": "c", "GOOGLE_OAUTH_CLIENT_SECRET": "s",
                         "GOOGLE_OAUTH_REDIRECT_URI": "https://auth.example/cb",
                         "OAUTH_ALLOWED_REDIRECT_ORIGINS": "https://app.example"} | changes).items():
        monkeypatch.delenv(name, raising=False) if value is None else monkeypatch.setenv(name, value)


@pytest.mark.parametrize("value", [None, "  "], ids=["unset", "blank"])
@pytest.mark.parametrize("strict", [{"ENVIRONMENT": "production"}, {"ENVIRONMENT": "staging"},
                                    {"USER_SERVICE_ENV": "production"}], ids=repr)
@pytest.mark.parametrize("missing", ["GOOGLE_OAUTH_REDIRECT_URI", "OAUTH_ALLOWED_REDIRECT_ORIGINS"])
def test_mvp_104_strict_env_requires_explicit_redirect_settings(monkeypatch, missing, strict, value):
    _set_env(monkeypatch, **strict)
    assert oauth_routes.google_oauth_settings_from_env() is not None
    _set_env(monkeypatch, **strict, **{missing: value})
    with pytest.raises(oauth_routes.OAuthConfigError, match=missing):
        oauth_routes.google_oauth_settings_from_env()


def test_mvp_104_an_origin_list_without_an_entry_is_missing_in_strict(monkeypatch):
    _set_env(monkeypatch, ENVIRONMENT="production", OAUTH_ALLOWED_REDIRECT_ORIGINS=" , ")
    with pytest.raises(oauth_routes.OAuthConfigError, match="OAUTH_ALLOWED_REDIRECT_ORIGINS"):
        oauth_routes.google_oauth_settings_from_env()


def test_mvp_104_both_missing_settings_are_named_at_once(monkeypatch):
    _set_env(monkeypatch, ENVIRONMENT="production", GOOGLE_OAUTH_REDIRECT_URI=None, OAUTH_ALLOWED_REDIRECT_ORIGINS=None)
    with pytest.raises(oauth_routes.OAuthConfigError, match="GOOGLE_OAUTH_REDIRECT_URI.*OAUTH_ALLOWED_REDIRECT_ORIGINS"):
        oauth_routes.google_oauth_settings_from_env()


@pytest.mark.parametrize("off", ["GOOGLE_OAUTH_CLIENT_ID", "GOOGLE_OAUTH_CLIENT_SECRET"])
def test_mvp_104_with_google_off_strict_asks_for_no_redirect_settings(monkeypatch, off):
    _set_env(monkeypatch, ENVIRONMENT="production", GOOGLE_OAUTH_REDIRECT_URI=None,
             OAUTH_ALLOWED_REDIRECT_ORIGINS=None, **{off: ""})
    assert oauth_routes.google_oauth_settings_from_env() is None


@pytest.mark.parametrize("value", [None, ""], ids=["unset", "blank"])
def test_mvp_104_the_localhost_defaults_hold_in_development(monkeypatch, value):
    _set_env(monkeypatch, ENVIRONMENT="development", GOOGLE_OAUTH_REDIRECT_URI=value, OAUTH_ALLOWED_REDIRECT_ORIGINS=value)
    settings = oauth_routes.google_oauth_settings_from_env()
    assert settings.redirect_uri == f"http://localhost:8001{CALLBACK}"
    assert oauth_routes.allowed_redirect_origins_from_env() == frozenset({("http", "localhost:3000")})


# --- The callback belongs to the browser that started ---


async def test_mvp_223_callback_from_another_browser_is_refused():
    app, state = _google_app()
    async with client_for(app) as attacker, client_for(app) as victim:
        params = {"code": "g", "state": await _state(attacker)}
        cb = await victim.get(CALLBACK, params=params)
        assert _error(cb) == (400, "OAUTH_STATE_MISMATCH") and "location" not in cb.headers
        # The mismatch used the state up: not even the browser that started gets on with it.
        assert _error(await attacker.get(CALLBACK, params=params)) == (400, "OAUTH_STATE_MISMATCH")
    assert await state.user_repository.get_by_email("new@example.com") is None


async def test_mvp_223_a_victim_with_a_sign_in_of_their_own_is_refused_too_and_keeps_it():
    app, _ = _google_app()
    async with client_for(app) as attacker, client_for(app) as victim:
        own = await _state(victim)
        cb = await victim.get(CALLBACK, params={"code": "g", "state": await _state(attacker)})
        assert _error(cb) == (400, "OAUTH_STATE_MISMATCH") and "set-cookie" not in cb.headers
        assert "code" in _q((await victim.get(CALLBACK, params={"code": "g", "state": own})).headers["location"])


async def test_mvp_223_of_two_tabs_the_last_one_finishes():
    app, _ = _google_app()
    async with client_for(app) as c:
        first, last = await _state(c), await _state(c)
        assert _error(await c.get(CALLBACK, params={"code": "g", "state": first})) == (400, "OAUTH_STATE_MISMATCH")
        assert "code" in _q((await c.get(CALLBACK, params={"code": "g", "state": last})).headers["location"])


@pytest.mark.parametrize("params", [{}, {"state": ""}, {"state": "never-issued"}, {"code": "g"}, {"error": "access_denied"},
                                    {"state": "never-issued", "error": "access_denied"}], ids=repr)
async def test_mvp_223_an_unknown_state_is_answered_here_and_never_redirected(params):
    app, _ = _google_app()
    async with client_for(app) as c:
        await _start(c)
        cb = await c.get(CALLBACK, params=params)
    assert _error(cb) == (400, "OAUTH_STATE_MISMATCH") and "location" not in cb.headers


async def test_mvp_223_a_state_works_once_and_for_ten_minutes():
    clock = _Clock()
    app, state = _google_app()
    state.oauth_state_store = oauth_routes.InMemoryOAuthStateStore(clock=clock)
    async with client_for(app) as c:
        params = {"code": "g", "state": await _state(c)}
        cookie = {"Cookie": f"{COOKIE}={c.cookies[COOKIE]}"}  # the answer clears it in the jar
        clock.now += 599
        assert (await c.get(CALLBACK, params=params)).status_code == 302
        assert _error(await c.get(CALLBACK, params=params, headers=cookie)) == (400, "OAUTH_STATE_MISMATCH")
        params = {"code": "g", "state": await _state(c)}
        clock.now += 601
        assert _error(await c.get(CALLBACK, params=params)) == (400, "OAUTH_STATE_MISMATCH")


async def test_mvp_223_state_cookie_is_httponly_lax_secure_and_scoped_and_nonce_is_bound():
    app, state = _google_app()
    seen: dict[str, Any] = {}

    async def verifier(id_token: str, settings: GoogleOAuthSettings, **kw: Any) -> GoogleIdentity:
        seen.update(kw)
        return IDENTITY

    state.oauth_id_token_verifier = verifier
    async with client_for(app) as c:
        start = await _start(c)
        cookie = start.headers["set-cookie"].lower()
        binding = c.cookies[COOKIE]
        [(pending, _)] = state.oauth_state_store._entries.values()
        cb = await c.get(CALLBACK, params={"code": "g", "state": _q(start.headers["location"])["state"][0]})
        assert COOKIE not in c.cookies
    parts = {part.strip() for part in cookie.split(";")}
    assert {"httponly", "samesite=lax", "secure", "path=/api/v1/auth/oauth/google", "max-age=600"} <= parts
    assert not any(part.startswith("domain") for part in parts)
    assert seen["expected_nonce"] == _q(start.headers["location"])["nonce"][0] == pending.nonce
    # Only its hash is kept: whoever reads the store cannot make the cookie.
    assert len(binding) >= 43 and binding not in repr(pending)
    assert pending.binding_hash == hashlib.sha256(binding.encode()).hexdigest()
    cleared = cb.headers["set-cookie"].lower()
    assert "max-age=0" in cleared and "path=/api/v1/auth/oauth/google" in cleared and "secure" in cleared


async def test_mvp_223_the_cookie_is_not_secure_when_the_callback_is_plain_http():
    """A browser would never send it back; development and the E2E stack have no TLS."""
    app, state = build_identity_app()
    enable_google_oauth(state, identity=IDENTITY, settings=GoogleOAuthSettings(
        client_id="c", client_secret="s", redirect_uri=f"http://localhost:8001{CALLBACK}"))
    async with client_for(app, base_url="http://localhost:8001") as c:
        assert "secure" not in (await _start(c)).headers["set-cookie"].lower()
        assert "code" in _q((await _round_trip(c)).headers["location"])


async def test_mvp_223_every_sign_in_has_its_own_state_nonce_and_cookie():
    app, _ = _google_app()
    async with client_for(app) as c:
        starts = [await _start(c) for _ in range(2)]
    queries = [_q(s.headers["location"]) for s in starts]
    assert all(queries[0][name] != queries[1][name] for name in ("state", "nonce", "code_challenge"))
    assert starts[0].headers["set-cookie"] != starts[1].headers["set-cookie"]


# --- What did not work comes back as ?error= ---


@pytest.mark.parametrize("params", [{"error": "access_denied"}, {"error": "access_denied", "code": ""}, {"code": ""}], ids=repr)
async def test_mvp_104_a_cancelled_sign_in_goes_back_to_the_app(params):
    app, state = _google_app()
    state.oauth_http_client_factory = lambda: pytest.fail("there is no code to exchange")
    async with client_for(app) as c:
        cb = await _round_trip(c, **params)
        assert _refused(cb) == "oauth_failed" and COOKIE not in c.cookies
    assert cb.headers["cache-control"] == "no-store"


async def test_mvp_104_the_idps_error_text_is_neither_logged_nor_passed_on():
    app, _ = _google_app()
    async with client_for(app) as c:
        with capture_logs() as logs:
            cb = await _round_trip(c, error="synthetic-secret", error_description="synthetic-secret")
    assert "synthetic-secret" not in repr(logs) + cb.headers["location"] + cb.text


class _TokenEndpoint:
    def __init__(self, answer: Any) -> None:
        self.answer = answer

    async def post(self, url: str, **kwargs: Any) -> httpx.Response:
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def _idp_down(state) -> None:
    state.oauth_http_client_factory = lambda: _TokenEndpoint(httpx.ConnectError("synthetic-secret"))


def _idp_refuses(state) -> None:
    state.oauth_http_client_factory = lambda: _TokenEndpoint(httpx.Response(400, text="synthetic-secret"))


def _no_id_token(state) -> None:
    state.oauth_http_client_factory = lambda: _TokenEndpoint(httpx.Response(200, json={"access_token": "synthetic-secret"}))


def _no_object(state) -> None:
    state.oauth_http_client_factory = lambda: _TokenEndpoint(httpx.Response(200, json=["synthetic-secret"]))


def _bad_id_token(state) -> None:
    def verifier(*args: Any, **kwargs: Any) -> GoogleIdentity:
        raise ValueError("synthetic-secret")

    state.oauth_id_token_verifier = verifier


def _keys_down(state) -> None:
    state.oauth_id_token_verifier = _down


def _database_down(state) -> None:
    state.user_repository.get_by_email = _down


def _no_account(state) -> None:
    async def refused(**kwargs: Any) -> Any:
        return type("Result", (), {"success": False, "user": None, "error": "synthetic-secret"})()

    state.user_service.create_user = refused


def _code_store_down(state) -> None:
    state.oauth_code_store = _DownStore()


@pytest.mark.parametrize("fault", [_idp_down, _idp_refuses, _no_id_token, _no_object, _bad_id_token, _keys_down,
                                   _database_down, _no_account, _code_store_down])
async def test_mvp_104_a_sign_in_that_fails_goes_back_to_the_app(fault):
    app, state = _google_app()
    fault(state)
    async with client_for(app) as c:
        with capture_logs() as logs:
            cb = await _round_trip(c)
        assert _refused(cb) == "oauth_failed" and COOKIE not in c.cookies
    assert "synthetic-secret" not in repr(logs) + cb.headers["location"] + cb.text
    assert [e for e in logs if e["log_level"] in ("warning", "error")], "the operator must see it"


@pytest.mark.parametrize("change", [
    {"status": AccountStatus.SUSPENDED}, {"status": AccountStatus.INACTIVE},
    {"locked_until": datetime.now(UTC) + timedelta(minutes=30)},
], ids=["suspended", "inactive", "locked"])
async def test_mvp_104_an_account_that_may_not_sign_in_gets_no_code(change):
    app, state = _google_app()
    user = await _linked_user(state)
    await state.user_repository.overwrite(user.model_copy(update=change))
    async with client_for(app) as c:
        assert _refused(await _round_trip(c)) == "account_unavailable"


async def test_mvp_104_an_account_deleted_during_the_callback_gets_no_code(monkeypatch):
    from src.infrastructure.repository import EntityNotFoundError

    async def gone(user_id):
        raise EntityNotFoundError("User", user_id)

    app, state = _google_app()
    await _linked_user(state, verified=False, status=AccountStatus.PENDING_VERIFICATION)
    monkeypatch.setattr(state.user_repository, "mark_email_verified", gone)
    async with client_for(app) as c:
        assert _refused(await _round_trip(c)) == "account_unavailable"


# --- The account is read again at the exchange ---


async def _suspend(state, user) -> None:
    await state.user_repository.overwrite(user.model_copy(update={"status": AccountStatus.SUSPENDED}))


async def _delete(state, user) -> None:
    assert (await state.user_service.delete_user(user.user_id)).success


@pytest.mark.parametrize("meanwhile", [_suspend, _delete])
async def test_mvp_104_an_account_that_ended_after_the_callback_gets_no_tokens(meanwhile):
    app, state = _google_app()
    user = await _linked_user(state)
    async with client_for(app) as c:
        code = await _code(c)
        await meanwhile(state, user)
        r = await c.post(EXCHANGE, json={"code": code})
        assert _error(r) == (401, "ACCOUNT_UNAVAILABLE")
        assert _error(await c.post(EXCHANGE, json={"code": code})) == (400, "INVALID_CODE")
    assert await state.session_manager.get_user_sessions(user.user_id) == [] and "logins" not in state.stats


# --- A store that fails or is missing ---


async def test_mvp_104_a_failing_state_store_is_503_and_no_redirect():
    app, state = _google_app()
    async with client_for(app) as c:
        params = {"code": "g", "state": await _state(c)}
        state.oauth_state_store = _DownStore()
        with capture_logs() as logs:
            answers = [await _start(c), await c.get(CALLBACK, params=params)]
    assert [_error(r) for r in answers] == [(503, "IDENTITY_BACKEND_UNAVAILABLE")] * 2
    assert not any("location" in r.headers or "set-cookie" in r.headers for r in answers)
    assert "synthetic-secret" not in repr(logs) + "".join(r.text for r in answers)


@pytest.mark.parametrize("fault", [_code_store_down, lambda state: setattr(state.user_repository, "get_by_id", _down),
                                   lambda state: setattr(state.session_manager, "create_session", _down)],
                         ids=["codes", "accounts", "sessions"])
async def test_mvp_104_a_failing_store_at_the_exchange_is_503(fault):
    app, state = _google_app()
    async with client_for(app) as c:
        code = await _code(c)
        fault(state)
        with capture_logs() as logs:
            r = await c.post(EXCHANGE, json={"code": code})
    assert _error(r) == (503, "IDENTITY_BACKEND_UNAVAILABLE") and "synthetic-secret" not in repr(logs) + r.text


@pytest.mark.parametrize("missing", ["oauth_code_store", "oauth_state_store"])
async def test_mvp_104_a_missing_store_is_503_and_uses_nothing_up(missing):
    app, state = _google_app()
    async with client_for(app) as c:
        pending = await _state(c)
        store = getattr(state, missing)
        setattr(state, missing, None)
        assert _error(await c.get(CALLBACK, params={"code": "g", "state": pending})) == (503, "IDENTITY_BACKEND_UNAVAILABLE")
        if missing == "oauth_state_store":
            assert _error(await _start(c)) == (503, "IDENTITY_BACKEND_UNAVAILABLE")
        else:
            assert _error(await c.post(EXCHANGE, json={"code": "x"})) == (503, "IDENTITY_BACKEND_UNAVAILABLE")
        setattr(state, missing, store)
        assert (await c.get(CALLBACK, params={"code": "g", "state": pending})).status_code == 302


async def test_mvp_104_a_missing_allow_list_allows_nothing():
    app, state = _google_app()
    state.oauth_allowed_origins = None
    async with client_for(app) as c:
        assert _error(await _start(c)) == (400, "REDIRECT_URI_NOT_ALLOWED")


async def test_mvp_104_with_google_off_every_route_is_404_before_it_reads_anything():
    app, _ = build_identity_app()
    async with client_for(app) as c:
        answers = [await c.get(START), await c.get(CALLBACK), await c.post(EXCHANGE, json={"code": "x"})]
    assert [r.status_code for r in answers] == [404] * 3


# --- Nothing secret in a cache or a log line ---


async def test_mvp_104_answers_that_carry_a_token_or_a_code_are_not_stored():
    app, state = _google_app()
    await seed_user(state)
    async with client_for(app) as c:
        start = await _start(c)
        cb = await c.get(CALLBACK, params={"code": "g", "state": _q(start.headers["location"])["state"][0]})
        exchange = await c.post(EXCHANGE, json={"code": _q(cb.headers["location"])["code"][0]})
        signed_in = await c.post("/api/v1/auth/login", json={"email": "alice@example.com", "password": "Correct-Horse-9"})
        refresh = await c.post("/api/v1/auth/refresh", json={"refresh_token": signed_in.json()["refresh_token"]})
        reauth = await c.post("/api/v1/auth/reauth", json={"password": "Correct-Horse-9"},
                              headers=bearer(refresh.json()["access_token"]))
    answers = {"start": start, "callback": cb, "exchange": exchange, "login": signed_in, "refresh": refresh, "reauth": reauth}
    assert [r.status_code for r in answers.values()] == [302, 302, 200, 200, 200, 200]
    assert [name for name, r in answers.items() if r.headers.get("cache-control") != "no-store"] == []


async def test_mvp_104_no_log_line_holds_a_token_a_code_or_the_cookie():
    app, state = _google_app()
    async with client_for(app) as c:
        with capture_logs() as logs:
            start = await _start(c, APP + "?own=synthetic-marker")
            binding, query = c.cookies[COOKIE], _q(start.headers["location"])
            cb = await c.get(CALLBACK, params={"code": "g-code-1", "state": query["state"][0]})
            code = _q(cb.headers["location"])["code"][0]
            tokens = (await c.post(EXCHANGE, json={"code": code})).json()
            await c.post(EXCHANGE, json={"code": code})
    events = {entry["event"] for entry in logs}
    assert {"google_oauth_start", "google_oauth_callback_succeeded", "google_oauth_login_succeeded"} <= events
    secrets = [binding, query["state"][0], query["nonce"][0], "g-code-1", "synthetic.id.token", code,
               tokens["access_token"], tokens["refresh_token"], "new@example.com", "synthetic-marker"]
    assert [secret for secret in secrets if secret in repr(logs)] == []


# --- The Redis stores ---


def _pending(**changes: Any):
    return oauth_routes.PendingAuthorization(**{"code_verifier": "v", "redirect_uri": APP + "?a=ü", "nonce": "n",
                                                "binding_hash": "0" * 64} | changes)


@pytest.fixture(params=[True, False], ids=["text", "bytes"])
def redis(request):
    return fakeredis.aioredis.FakeRedis(decode_responses=request.param)


async def test_mvp_104_redis_keeps_a_pending_authorization_for_one_use(redis):
    store = oauth_routes.RedisOAuthStateStore(_TakingTurns(redis))
    await store.put("st", _pending(), ttl_seconds=600)
    [key] = await redis.keys("*")
    assert 590 < await redis.ttl(key) <= 600
    popped = await asyncio.gather(*(store.pop("st") for _ in range(5)))
    assert [p for p in popped if p is not None] == [_pending()] and await redis.keys("*") == []


async def test_mvp_104_redis_keeps_a_code_hashed_for_one_use_and_60_seconds(redis):
    store = oauth_routes.RedisOneTimeCodeStore(_TakingTurns(redis))
    payload = {"user_id": "u", "amr": ["google"], "flow": "login"}
    await store.put("raw-code", payload)
    [key] = await redis.keys("*")
    key_text = key if isinstance(key, str) else key.decode()
    assert key_text == "oauth:google:code:" + hashlib.sha256(b"raw-code").hexdigest()
    assert "raw-code" not in repr(await redis.get(key)) and 55 < await redis.ttl(key) <= 60
    taken = await asyncio.gather(*(store.take("raw-code") for _ in range(5)))
    assert [p for p in taken if p is not None] == [payload] and await store.take("raw-code") is None
    await store.put("longer", payload, ttl_seconds=300)
    assert 290 < await redis.ttl("oauth:google:code:" + hashlib.sha256(b"longer").hexdigest()) <= 300


@pytest.mark.parametrize("stored", ["a-bare-verifier-of-the-last-release", "123", "[]", '{"code_verifier": "v"}', "null"])
async def test_mvp_104_an_entry_that_cannot_be_read_counts_as_unknown(redis, stored):
    await redis.set("oauth:google:state:st", stored)
    assert await oauth_routes.RedisOAuthStateStore(redis).pop("st") is None


async def test_mvp_104_an_in_memory_store_forgets_expired_codes():
    clock = _Clock()
    store = oauth_routes.InMemoryOneTimeCodeStore(clock=clock)
    await store.put("first", {"flow": "login"})
    clock.now += 60
    await store.put("second", {"flow": "login"})
    assert len(store._entries) == 1 and "second" not in repr(store._entries)
    assert await store.take("first") is None and await store.take("second") == {"flow": "login"}


# --- The wiring ---


async def _wire(monkeypatch, *, environment: str = "test", redis: Any = None, **env: str | None) -> ServiceState:
    _set_env(monkeypatch, **env)
    if environment in ("staging", "production"):
        strict_token_env(monkeypatch)
    app = FastAPI()
    app.state.service = ServiceState()
    assert app.state.service.oauth_code_store is None and app.state.service.oauth_allowed_origins is None
    app.state.service.settings = UserServiceSettings()
    await identity_wiring.start_identity(fake_runtime(redis=redis, pg_pool=object(), environment=environment), app)
    return app.state.service


async def test_mvp_104_the_wired_stores_share_the_runtimes_redis(monkeypatch):
    client = fakeredis.aioredis.FakeRedis(decode_responses=True)
    wired = await _wire(monkeypatch, environment="production", redis=client,
                        OAUTH_ALLOWED_REDIRECT_ORIGINS="https://app.example,https://www.example")
    assert isinstance(wired.oauth_code_store, oauth_routes.RedisOneTimeCodeStore)
    assert isinstance(wired.oauth_state_store, oauth_routes.RedisOAuthStateStore)
    assert wired.oauth_code_store._redis is client and wired.oauth_state_store._redis is client
    assert wired.oauth_allowed_origins == frozenset({("https", "app.example"), ("https", "www.example")})

    app, state = build_identity_app(**{name: getattr(wired, name) for name in (
        "oauth_settings", "oauth_state_store", "oauth_code_store", "oauth_allowed_origins")})
    _, kit = _google_app()
    state.oauth_http_client_factory, state.oauth_id_token_verifier = kit.oauth_http_client_factory, kit.oauth_id_token_verifier
    async with client_for(app) as c:
        assert (await c.post(EXCHANGE, json={"code": await _code(c)})).status_code == 200


async def test_mvp_104_without_redis_only_a_development_service_keeps_them_in_memory(monkeypatch):
    wired = await _wire(monkeypatch, environment="development")
    assert isinstance(wired.oauth_code_store, oauth_routes.InMemoryOneTimeCodeStore)
    assert isinstance(wired.oauth_state_store, oauth_routes.InMemoryOAuthStateStore)
    with pytest.raises(StartupDependencyError):
        await _wire(monkeypatch, environment="production")


async def test_mvp_104_with_google_off_nothing_is_wired(monkeypatch):
    wired = await _wire(monkeypatch, GOOGLE_OAUTH_CLIENT_ID="", OAUTH_ALLOWED_REDIRECT_ORIGINS="not an origin")
    assert (wired.oauth_code_store, wired.oauth_allowed_origins, wired.oauth_settings) == (None, None, None)


@pytest.mark.parametrize(("environment", "env"), [
    ("production", {"OAUTH_ALLOWED_REDIRECT_ORIGINS": None}), ("staging", {"GOOGLE_OAUTH_REDIRECT_URI": ""}),
    ("test", {"OAUTH_ALLOWED_REDIRECT_ORIGINS": "https://synthetic-host.example/path"}),
])
async def test_mvp_104_wrong_redirect_settings_stop_the_start(monkeypatch, environment, env):
    """``environment`` is the spec's alone: ``ENVIRONMENT`` says test."""
    with pytest.raises(StartupDependencyError) as refused:
        await _wire(monkeypatch, environment=environment, redis=fakeredis.aioredis.FakeRedis(), **env)
    [name] = env
    assert refused.value.component == "google_oauth" and name in refused.value.reason
    assert "synthetic-host" not in str(refused.value) and refused.value.__cause__ is None


@pytest.mark.parametrize(("environment", "named"), [
    ("production", ["GOOGLE_OAUTH_REDIRECT_URI", "OAUTH_ALLOWED_REDIRECT_ORIGINS"]), ("test", None)])
async def test_mvp_104_strict_warns_about_a_plain_http_callback_or_origin(monkeypatch, environment, named):
    with capture_logs() as logs:
        await _wire(monkeypatch, environment=environment, redis=fakeredis.aioredis.FakeRedis(),
                    GOOGLE_OAUTH_REDIRECT_URI="http://auth.e2e.invalid/cb",
                    OAUTH_ALLOWED_REDIRECT_ORIGINS="https://app.example,http://app.e2e.invalid")
    warnings = [e for e in logs if e["event"] == "google_oauth_endpoint_not_https"]
    assert [w["settings"] for w in warnings] == ([named] if named else []) and "e2e.invalid" not in repr(logs)


# --- The contract page ---


def test_mvp_104_the_page_names_every_code_error_value_and_variable():
    text = DOC.read_text(encoding="utf-8")
    section = text[text.index("## Google sign-in"):]
    source = Path(oauth_routes.__file__).read_text(encoding="utf-8")
    codes = set(re.findall(r'"([A-Z]+(?:_[A-Z]+)+)"', source)) - set(re.findall(r'"((?:GOOGLE_)?OAUTH_[A-Z_]+)"', source))
    codes |= {"OAUTH_STATE_MISMATCH"}
    assert {"REDIRECT_URI_NOT_ALLOWED", "INVALID_CODE", "ACCOUNT_UNAVAILABLE", "IDENTITY_BACKEND_UNAVAILABLE"} <= codes
    names = codes | {"account_unavailable", "oauth_failed", COOKIE, "OAUTH_ALLOWED_REDIRECT_ORIGINS"} | {
        f"GOOGLE_OAUTH_{name}" for name in ("CLIENT_ID", "CLIENT_SECRET", "REDIRECT_URI", "ISSUER", "AUTHORIZE_URL",
                                            "TOKEN_URL", "JWKS_URL")}
    assert sorted(name for name in names if f"`{name}`" not in section) == []
