"""MVP-212: refresh tokens are bound to their session; logout and password change kill that session everywhere."""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import UUID, uuid4

import fakeredis.aioredis
import jwt
import pytest
from fastapi import FastAPI
from identity_testkit import (
    PASSWORD,
    SECRET,
    RotationClock,
    bearer,
    build_identity_app,
    build_identity_state,
    claims,
    client_for,
    enable_google_oauth,
    google_sign_in,
    login,
    reauth_headers,
    seed_user,
)
from runtime_fakes import fake_runtime
from structlog.testing import capture_logs

from solace_infrastructure.runtime import StartupDependencyError
from solace_security import auth as shared_auth
from src import auth, identity_wiring
from src.auth import RedisSessionManager, SessionConfig, SessionManager
from src.config import UserServiceSettings
from src.domain.value_objects import AccountStatus
from src.infrastructure import jwt_service as local_jwt
from src.infrastructure.oauth_google import GoogleIdentity
from src.main import ServiceState

REFRESH = "/api/v1/auth/refresh"
LOGOUT = "/api/v1/auth/logout"
REVOKE = "/api/v1/auth/revoke-token"
ME = "/api/v1/users/me"
PASSWORD_CHANGE = "/api/v1/users/me/password"
NEW_PASSWORD = "Another-Horse-7"
CHANGE = {"current_password": PASSWORD, "new_password": NEW_PASSWORD}
QUARTER = timedelta(minutes=15)
LATER_DEVICES = 2
STORES = pytest.mark.parametrize("make_manager", [
    SessionManager,
    lambda config: RedisSessionManager(fakeredis.aioredis.FakeRedis(decode_responses=True), config),
], ids=["memory", "redis"])


async def _change_headers(client, tokens, method) -> dict[str, str]:
    """A deletion also needs a re-authentication (MVP-229)."""
    return await reauth_headers(client, tokens) if method == "DELETE" else bearer(tokens["access_token"])


def _error(response) -> tuple[int, str]:
    return response.status_code, response.json()["error"]["code"]


async def test_mvp_212_stolen_refresh_token_dies_with_its_session():
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        stolen = await login(c)
        changed = await c.post(PASSWORD_CHANGE, headers=bearer(stolen["access_token"]), json=CHANGE)
        assert changed.status_code == 204
        fresh = await login(c, password=NEW_PASSWORD)
        replay = await c.post(REFRESH, json={"refresh_token": stolen["refresh_token"]})
        assert replay.status_code == 401
        assert (await c.post(REFRESH, json={"refresh_token": fresh["refresh_token"]})).status_code == 200


async def test_mvp_212_logout_ends_only_the_calling_session():
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        a, b = await login(c), await login(c)
        assert (await c.post(LOGOUT, headers=bearer(a["access_token"]))).status_code == 204
        assert (await c.post(REFRESH, json={"refresh_token": a["refresh_token"]})).status_code == 401
        assert (await c.post(LOGOUT, headers=bearer(a["access_token"]))).status_code == 401
        assert (await c.post(REFRESH, json={"refresh_token": b["refresh_token"]})).status_code == 200


async def test_mvp_212_tokens_carry_the_session_and_method():
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
    access, refresh = claims(tokens["access_token"]), claims(tokens["refresh_token"])
    assert access["sid"] == refresh["sid"] and UUID(access["sid"])
    assert (access["amr"], access["mfa"], access["type"]) == (["pwd"], False, "access")


async def test_mvp_212_logout_writes_the_shared_session_revocation():
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        await c.post(LOGOUT, headers=bearer(tokens["access_token"]))
    assert await state.token_blacklist.is_session_revoked(claims(tokens["access_token"])["sid"]) is True


def test_mvp_212_user_service_uses_the_shared_blacklist_classes():
    assert local_jwt.TokenBlacklist is shared_auth.TokenBlacklist
    assert local_jwt.InMemoryTokenBlacklist is shared_auth.InMemoryTokenBlacklist
    assert local_jwt.RedisTokenBlacklist is shared_auth.RedisTokenBlacklist


class _DownBlacklist(shared_auth.InMemoryTokenBlacklist):
    async def is_blacklisted(self, jti):
        raise ConnectionError("redis down")

    async def revoke_session(self, session_id, until):
        raise ConnectionError("redis down")


def _revocations_go_to(state, store) -> None:
    """The session manager writes them for the revoker too (WS-08.13)."""
    state.session_revoker._blacklist = store
    state.session_manager.attach_revocation_blacklist(store, access_token_ttl=QUARTER)


async def test_mvp_212_revocation_backend_errors_fail_closed():
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        state.jwt_service._blacklist = _DownBlacklist()
        _revocations_go_to(state, state.jwt_service._blacklist)
        r = await c.post(LOGOUT, headers=bearer(tokens["access_token"]))
    assert r.status_code == 503 and r.json()["error"]["code"] == "IDENTITY_BACKEND_UNAVAILABLE"


@pytest.mark.parametrize("env", ["staging", "production"])
def test_mvp_212_strict_identity_requires_redis(monkeypatch, env):
    from src.identity_wiring import build_session_security

    monkeypatch.setenv("ENVIRONMENT", env)
    monkeypatch.delenv("REDIS_URL", raising=False)
    with pytest.raises(RuntimeError, match="REDIS_URL"):
        build_session_security(redis_client=None, strict=True, access_token_ttl=timedelta(minutes=15),
                               session_config=SessionConfig(secret_key="s" * 40))


# --- Refresh: which tokens still mint, and what the refusal says ---


async def test_mvp_212_refresh_keeps_the_session_and_the_method():
    """Without these claims a refresh would drop a completed MFA, or mint a token no revocation can reach."""
    app, state = build_identity_app()
    user = await seed_user(state)
    session = await state.session_manager.create_session(user)
    pair = state.jwt_service.generate_token_pair(user.user_id, user.email, user.role.value,
                                                 session_id=session.session_id, amr=("pwd", "otp"), mfa=True)
    assert pair.session_id == session.session_id
    async with client_for(app) as c:
        r = await c.post(REFRESH, json={"refresh_token": pair.refresh_token})
    assert r.status_code == 200, r.text
    minted = [claims(r.json()[name]) for name in ("access_token", "refresh_token")]
    assert [(m["sid"], m["amr"], m["mfa"]) for m in minted] == [(str(session.session_id), ["pwd", "otp"], True)] * 2
    single = claims(await state.jwt_service.refresh_access_token(r.json()["refresh_token"]))
    assert (single["sid"], single["amr"], single["mfa"]) == (str(session.session_id), ["pwd", "otp"], True)


async def test_mvp_212_a_refresh_token_without_a_session_is_refused():
    """A token from before MVP-212: it names no session, so no logout could end what it mints."""
    app, state = build_identity_app()
    user = await seed_user(state)
    legacy = state.jwt_service.generate_token_pair(user.user_id, user.email, user.role.value)
    assert "sid" not in claims(legacy.refresh_token) and legacy.session_id is None
    async with client_for(app) as c:
        await login(c)
        r = await c.post(REFRESH, json={"refresh_token": legacy.refresh_token})
    assert _error(r) == (401, "INVALID_TOKEN")


async def test_mvp_212_refresh_needs_its_own_session_not_another_one():
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        ended, other = await login(c), await login(c)
        await state.session_manager.revoke_session(UUID(claims(ended["access_token"])["sid"]))
        r = await c.post(REFRESH, json={"refresh_token": ended["refresh_token"]})
        assert _error(r) == (401, "SESSION_EXPIRED")
        assert (await c.post(REFRESH, json={"refresh_token": other["refresh_token"]})).status_code == 200


async def test_mvp_212_a_revoked_session_with_a_live_record_cannot_refresh():
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        await state.token_blacklist.revoke_session(claims(tokens["access_token"])["sid"], datetime.now(UTC) + QUARTER)
        r = await c.post(REFRESH, json={"refresh_token": tokens["refresh_token"]})
    assert _error(r) == (401, "SESSION_EXPIRED")
    assert len(await state.session_manager.get_user_sessions(user.user_id)) == 1  # no reuse: nothing else is ended


async def test_mvp_212_a_replayed_refresh_token_also_ends_the_access_tokens():
    clock = RotationClock()
    app, state = build_identity_app(rotation_store=auth.InMemoryRefreshRotationStore(clock=clock))
    await seed_user(state)
    async with client_for(app) as c:
        first = await login(c)
        stolen = (await c.post(REFRESH, json={"refresh_token": first["refresh_token"]})).json()
        clock.now += 31  # past the grace of an exact retry
        assert (await c.post(REFRESH, json={"refresh_token": first["refresh_token"]})).status_code == 401
        assert (await c.post(LOGOUT, headers=bearer(stolen["access_token"]))).status_code == 401


# --- Ending sessions ---


async def test_mvp_212_a_verified_token_tells_when_it_expires():
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        token = (await login(c))["access_token"]
    payload = await state.jwt_service.verify_token(token)
    assert payload.expires_at == datetime.fromtimestamp(claims(token)["exp"], tz=UTC)


async def test_mvp_212_a_logout_without_a_session_claim_ends_every_session():
    app, state = build_identity_app()
    user = await seed_user(state)
    legacy = state.jwt_service.generate_token_pair(user.user_id, user.email, user.role.value)
    async with client_for(app) as c:
        other = await login(c)
        assert (await c.post(LOGOUT, headers=bearer(legacy.access_token))).status_code == 204
        for token in (legacy.access_token, other["access_token"]):
            assert (await c.post(LOGOUT, headers=bearer(token))).status_code == 401


@pytest.mark.parametrize("method, path, body, answer", [("POST", PASSWORD_CHANGE, CHANGE, 204), ("DELETE", ME, None, 202)],
                         ids=["password-change", "account-deletion"])
async def test_mvp_212_an_account_change_ends_the_access_tokens_of_every_device(method, path, body, answer):
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        devices = [await login(c), await login(c)]
        r = await c.request(method, path, headers=await _change_headers(c, devices[0], method), json=body)
        assert r.status_code == answer, r.text
        for device in devices:
            assert (await c.post(LOGOUT, headers=bearer(device["access_token"]))).status_code == 401
            assert await state.token_blacklist.is_session_revoked(claims(device["access_token"])["sid"])


@STORES
async def test_mvp_212_a_session_pushed_out_by_newer_logins_still_ends_with_a_password_change(make_manager):
    """The session limit deletes the oldest record, but that session's access token lives on for its minutes."""
    config = SessionConfig(secret_key=SECRET, max_sessions_per_user=2)
    app, state = build_identity_app(session_manager=make_manager(config))
    await seed_user(state)
    async with client_for(app) as c:
        pushed_out, *_, last = [await login(c) for _ in range(3)]
        r = await c.post(REFRESH, json={"refresh_token": pushed_out["refresh_token"]})
        assert _error(r) == (401, "SESSION_EXPIRED")
        assert (await c.post(PASSWORD_CHANGE, headers=bearer(last["access_token"]), json=CHANGE)).status_code == 204
        assert (await c.post(LOGOUT, headers=bearer(pushed_out["access_token"]))).status_code == 401


async def test_mvp_212_google_tokens_carry_the_session_and_method():
    app, state = build_identity_app()
    enable_google_oauth(state, identity=GoogleIdentity(provider_user_id="g-1", email="new@example.com",
                                                       email_verified=True))
    async with client_for(app) as c:
        tokens = (await google_sign_in(c)).json()
        access = claims(tokens["access_token"])
        assert (access["amr"], access["mfa"]) == (["google"], False)
        assert await state.session_manager.validate_session(UUID(access["sid"]))
        assert (await c.post(REFRESH, json={"refresh_token": tokens["refresh_token"]})).status_code == 200


# --- A failing store is a 503, a bad token is a 401 ---


def _signed(**changes) -> str:
    now = datetime.now(UTC)
    body = {"user_id": str(uuid4()), "email": "a@example.com", "role": "user", "type": "access", "jti": "j-1",
            "iss": "solace-ai", "aud": "solace-ai-api", "exp": now + QUARTER} | changes
    return jwt.encode({k: v for k, v in body.items() if v is not None}, SECRET, algorithm="HS256")


@pytest.mark.parametrize("blacklist", [shared_auth.InMemoryTokenBlacklist(), None], ids=["store", "no-store"])
@pytest.mark.parametrize("token", [
    "garbage", "a.b.c", _signed()[:-4] + "AAAA", _signed(jti=None), _signed(exp=None), _signed(aud="other"),
], ids=["garbage", "three-parts", "bad-signature", "no-jti", "no-expiry", "other-audience"])
async def test_mvp_212_revoking_an_unverifiable_token_is_401(token, blacklist):
    app, state = build_identity_app()
    state.jwt_service._blacklist = blacklist
    async with client_for(app) as c:
        r = await c.post(REVOKE, headers=bearer(token))
    assert r.status_code == 401 and r.headers["WWW-Authenticate"] == "Bearer"


async def test_mvp_212_revoking_a_token_works_and_an_expired_one_needs_nothing():
    app, state = build_identity_app()
    token = _signed()
    async with client_for(app) as c:
        assert (await c.post(REVOKE, headers=bearer(token))).status_code == 204
        assert await state.token_blacklist.is_blacklisted("j-1")
        expired = _signed(exp=datetime.now(UTC) - QUARTER)
        assert (await c.post(REVOKE, headers=bearer(expired))).status_code == 204


class _NoWrites(shared_auth.InMemoryTokenBlacklist):
    async def add(self, jti, expires_at):
        raise ConnectionError("synthetic-secret")


@pytest.mark.parametrize("blacklist", [_NoWrites(), None], ids=["store-down", "no-store"])
async def test_mvp_212_revoking_a_good_token_without_a_working_store_is_503(blacklist):
    app, state = build_identity_app()
    state.jwt_service._blacklist = blacklist
    async with client_for(app) as c:
        r = await c.post(REVOKE, headers=bearer(_signed()))
    assert _error(r) == (503, "IDENTITY_BACKEND_UNAVAILABLE") and "synthetic-secret" not in r.text


async def test_mvp_212_refresh_during_an_outage_is_503_and_mints_nothing():
    """A 401 would make the client drop a session that is still good."""
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        rotation_store = state.rotation_store
        for blacklist, rotation in ((_DownBlacklist(), rotation_store),
                                    (state.token_blacklist, SimpleNamespace(consume=_down))):
            state.jwt_service._blacklist, state.rotation_store = blacklist, rotation
            r = await c.post(REFRESH, json={"refresh_token": tokens["refresh_token"]})
            assert _error(r) == (503, "IDENTITY_BACKEND_UNAVAILABLE")
        state.jwt_service._blacklist, state.rotation_store = state.token_blacklist, rotation_store
        assert (await c.post(REFRESH, json={"refresh_token": tokens["refresh_token"]})).status_code == 200


async def test_mvp_212_a_logout_that_could_not_revoke_the_presented_token_says_so():
    """A 204 would promise that the token is dead; one without a session claim is reached by its own id only."""
    app, state = build_identity_app()
    user = await seed_user(state)
    legacy = state.jwt_service.generate_token_pair(user.user_id, user.email, user.role.value)
    state.jwt_service._blacklist = _NoWrites()  # the revoker keeps its working store
    async with client_for(app) as c:
        r = await c.post(LOGOUT, headers=bearer(legacy.access_token))
    assert _error(r) == (503, "IDENTITY_BACKEND_UNAVAILABLE")


async def test_mvp_212_an_unanswered_session_check_is_503_on_every_route():
    """The token's own check still answers: letting it in on that alone would revive a logged-out session."""
    class _NoSessionCheck(shared_auth.InMemoryTokenBlacklist):
        async def is_session_revoked(self, session_id):
            raise ConnectionError("synthetic-secret")

    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        state.jwt_service._blacklist = _NoSessionCheck()
        answers = [
            await c.post(LOGOUT, headers=bearer(tokens["access_token"])),
            await c.post(PASSWORD_CHANGE, headers=bearer(tokens["access_token"]), json=CHANGE),
            await c.post(REFRESH, json={"refresh_token": tokens["refresh_token"]}),
        ]
        assert [_error(r) for r in answers] == [(503, "IDENTITY_BACKEND_UNAVAILABLE")] * 3
        state.jwt_service._blacklist = state.token_blacklist
        assert (await c.post(REFRESH, json={"refresh_token": tokens["refresh_token"]})).status_code == 200


async def _down(*args, **kwargs):
    raise ConnectionError("synthetic-secret")


async def test_mvp_212_a_failing_session_store_is_503_on_every_sign_in_route(monkeypatch):
    app, state = build_identity_app()
    user = await seed_user(state)
    await state.oauth_account_repository.link(user.user_id, "google", "g-1")
    enable_google_oauth(state, identity=GoogleIdentity(provider_user_id="g-1", email="alice@example.com",
                                                       email_verified=True))
    async with client_for(app) as c:
        tokens = await login(c)
        monkeypatch.setattr(state.session_manager, "create_session", _down)
        monkeypatch.setattr(state.session_manager, "get_session", _down)
        with capture_logs() as logs:
            answers = [
                await c.post("/api/v1/auth/login", json={"email": "alice@example.com", "password": PASSWORD}),
                await c.post(REFRESH, json={"refresh_token": tokens["refresh_token"]}),
                await google_sign_in(c),
            ]
    assert [_error(r) for r in answers] == [(503, "IDENTITY_BACKEND_UNAVAILABLE")] * 3
    assert "synthetic-secret" not in repr(logs) + "".join(r.text for r in answers)


async def test_mvp_212_a_password_change_whose_revocation_failed_says_so():
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        _revocations_go_to(state, _DownBlacklist())
        with capture_logs() as logs:
            r = await c.post(PASSWORD_CHANGE, headers=bearer(tokens["access_token"]), json=CHANGE)
        assert _error(r) == (503, "IDENTITY_BACKEND_UNAVAILABLE")
        assert r.json()["error"]["message"].startswith("Your password was changed, but")
        assert (await state.user_repository.get_by_id(user.user_id)).password_hash != user.password_hash
        (line,) = (entry for entry in logs if entry["log_level"] == "error")
        assert (line["user_id"], line["error_type"]) == (str(user.user_id), "ConnectionError")
        # The half that worked holds for good: the sessions are gone, not only blocked for some minutes.
        _revocations_go_to(state, state.token_blacklist)  # it holds no key; while it fails the answer is a 503
        refused = await c.post(REFRESH, json={"refresh_token": tokens["refresh_token"]})
        assert _error(refused) == (401, "SESSION_EXPIRED")


class _Flaky(shared_auth.InMemoryTokenBlacklist):
    """Writes ``left`` session revocations, then fails until ``left`` is None again."""

    left: int | None = None

    async def revoke_session(self, session_id, until):
        if self.left == 0:
            raise ConnectionError("redis down")
        if self.left is not None:
            self.left -= 1
        await super().revoke_session(session_id, until)


async def _devices(client) -> list[dict]:
    """The caller's login is the oldest, so an unordered revocation would end the caller first."""
    return [await login(client) for _ in range(1 + LATER_DEVICES)]


async def _assert_all_ended(client, devices) -> None:
    for device in devices:
        assert (await client.post(REFRESH, json={"refresh_token": device["refresh_token"]})).status_code == 401
        assert (await client.post(LOGOUT, headers=bearer(device["access_token"]))).status_code == 401


@STORES
@pytest.mark.parametrize("broken", ["index", "first-key", "second-key", "last-key"])
@pytest.mark.parametrize("method, path, body", [("POST", PASSWORD_CHANGE, CHANGE), ("DELETE", ME, None)],
                         ids=["password-change", "account-deletion"])
async def test_mvp_212_an_account_change_whose_revocation_failed_still_ends_every_device(
    monkeypatch, make_manager, broken, method, path, body,
):
    """The change itself is stored. A repeated password change ends the sessions. A deletion cannot be repeated, and its
    answer is the receipt (MVP-229), so the ERROR names the user, and each device ends at its own next refresh."""
    store = _Flaky()
    app, state = build_identity_app(session_manager=make_manager(SessionConfig(secret_key=SECRET)),
                                    token_blacklist=store)
    await seed_user(state)
    async with client_for(app) as c:
        devices = await _devices(c)
        headers = await _change_headers(c, devices[0], method)
        with monkeypatch.context() as outage, capture_logs() as logs:
            if broken == "index":
                outage.setattr(state.session_manager, "get_user_sessions", _down)
            else:
                store.left = {"first-key": 0, "second-key": 1, "last-key": LATER_DEVICES}[broken]
            r = await c.request(method, path, headers=headers, json=body)
        store.left = None
        if method == "DELETE":
            assert r.status_code == 202, r.text
            assert [e["event"] for e in logs if e["log_level"] == "error"] == ["erased_account_sessions_not_revoked"]
            assert (await c.request(method, path, headers=headers)).status_code == 401
        else:
            assert _error(r) == (503, "IDENTITY_BACKEND_UNAVAILABLE")
            assert "try again" in r.json()["error"]["message"]
            assert (await c.request(method, path, headers=headers, json=body)).status_code == 204
            assert state.stats["password_changes"] == 1
        await _assert_all_ended(c, devices)


async def test_mvp_212_a_wrong_current_password_ends_nothing():
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        r = await c.post(PASSWORD_CHANGE, headers=bearer(tokens["access_token"]),
                         json={"current_password": "Wrong-Horse-1", "new_password": NEW_PASSWORD})
        assert r.status_code == 400
        assert (await c.post(REFRESH, json={"refresh_token": tokens["refresh_token"]})).status_code == 200
    assert (await state.user_repository.get_by_id(user.user_id)).password_hash == user.password_hash


def _lose_the_answer(monkeypatch, state) -> None:
    """The last step of the erasure is stored, but its answer never arrives: the service reports a failure."""
    last_step = state.user_repository.anonymize_with_links

    async def stored_but_unanswered(*args, **kwargs):
        await last_step(*args, **kwargs)
        raise ConnectionError("synthetic-secret")

    monkeypatch.setattr(state.user_repository, "anonymize_with_links", stored_but_unanswered)


@pytest.mark.parametrize("failing, answer", [
    ("answer-lost", (503, "ERASURE_INCOMPLETE")), ("deleted-meanwhile", (404, "USER_NOT_FOUND")),
])
async def test_mvp_212_a_deletion_that_failed_after_the_account_was_gone_ends_every_device(monkeypatch, failing, answer):
    """Still an error, because nothing here tells how far the erasure went; but nobody could end these sessions later."""
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        devices = await _devices(c)
        headers = await reauth_headers(c, devices[0])
        if failing == "answer-lost":
            _lose_the_answer(monkeypatch, state)
        else:
            assert (await state.user_service.delete_user(user.user_id, "user_request")).success
        r = await c.request("DELETE", ME, headers=headers)
        assert _error(r) == answer
        assert await state.user_repository.get_by_id(user.user_id) is None
        await _assert_all_ended(c, devices)


@pytest.mark.parametrize("failing, answer", [
    ("answer-lost", (503, "ERASURE_INCOMPLETE")), ("account-check", (503, "ERASURE_INCOMPLETE")),
    ("deleted-meanwhile", (404, "USER_NOT_FOUND")),
])
async def test_mvp_212_a_failed_deletion_whose_revocation_failed_too_keeps_its_own_answer(monkeypatch, failing, answer):
    """Whoever reads "your account was deleted" does not try again, so an unfinished erasure must never be called that."""
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        headers = await reauth_headers(c, await login(c))
        _revocations_go_to(state, _DownBlacklist())
        if failing == "answer-lost":
            _lose_the_answer(monkeypatch, state)
        elif failing == "account-check":
            monkeypatch.setattr(state.user_repository, "get_by_id", _down)
        else:
            assert (await state.user_service.delete_user(user.user_id, "user_request")).success
        with capture_logs() as logs:
            r = await c.request("DELETE", ME, headers=headers)
    assert _error(r) == answer and "deleted" not in r.json()["error"]["message"].replace("could not be deleted", "")
    (line,) = (e for e in logs if e["event"] == "erased_account_sessions_not_revoked")
    assert (line["log_level"], line["user_id"]) == ("error", str(user.user_id))
    assert "synthetic-secret" not in r.text


@pytest.mark.parametrize("failing, ended", [("another-store", False), ("anonymize", False), ("get_by_id", True)],
                         ids=["another-store", "account-kept", "account-unknown"])
async def test_mvp_212_a_failed_deletion_ends_the_sessions_unless_the_account_is_known_to_be_there(
    monkeypatch, failing, ended,
):
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        headers = await reauth_headers(c, tokens)
        with monkeypatch.context() as outage:
            if failing == "another-store":
                outage.setattr(state.preferences_repository, "delete", _down)
            else:
                outage.setattr(state.user_repository, failing, _down)
            r = await c.request("DELETE", ME, headers=headers)
        assert _error(r) == (503, "ERASURE_INCOMPLETE")
        after = await c.post(REFRESH, json={"refresh_token": tokens["refresh_token"]})
        assert after.status_code == (401 if ended else 200)


@STORES
async def test_mvp_212_a_logout_whose_revocation_failed_is_503_and_a_later_change_still_ends_it(make_manager):
    """A 204 would promise that every service refuses the token. The session must stay findable until one does."""
    store = _Flaky()
    app, state = build_identity_app(session_manager=make_manager(SessionConfig(secret_key=SECRET)),
                                    token_blacklist=store)
    await seed_user(state)
    async with client_for(app) as c:
        first, other = await login(c), await login(c)
        store.left = 0
        assert _error(await c.post(LOGOUT, headers=bearer(first["access_token"]))) == (
            503, "IDENTITY_BACKEND_UNAVAILABLE")
        store.left = None
        assert (await c.post(PASSWORD_CHANGE, headers=bearer(other["access_token"]), json=CHANGE)).status_code == 204
        await _assert_all_ended(c, [first, other])


@pytest.mark.parametrize("legacy", [False, True], ids=["own-session", "no-session-claim"])
async def test_mvp_212_a_failed_logout_is_503_and_can_be_repeated(legacy):
    store = _Flaky()
    app, state = build_identity_app(token_blacklist=store)
    user = await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        presented = tokens["access_token"]
        if legacy:
            presented = state.jwt_service.generate_token_pair(user.user_id, user.email, user.role.value).access_token
        store.left = 0
        assert _error(await c.post(LOGOUT, headers=bearer(presented))) == (503, "IDENTITY_BACKEND_UNAVAILABLE")
        store.left = None
        assert (await c.post(LOGOUT, headers=bearer(presented))).status_code == 204
        await _assert_all_ended(c, [tokens])


@STORES
async def test_mvp_212_a_replay_whose_family_revocation_failed_names_the_user_and_can_be_repeated(
    monkeypatch, make_manager,
):
    """Until the sessions are ended the thief's rotated token goes on minting, so the log must say whose they are."""
    clock = RotationClock()
    app, state = build_identity_app(session_manager=make_manager(SessionConfig(secret_key=SECRET)),
                                    rotation_store=auth.InMemoryRefreshRotationStore(clock=clock))
    user = await seed_user(state)
    async with client_for(app) as c:
        first = await login(c)
        thief = (await c.post(REFRESH, json={"refresh_token": first["refresh_token"]})).json()
        clock.now += 31  # past the grace of an exact retry
        with monkeypatch.context() as outage, capture_logs() as logs:
            outage.setattr(state.session_manager, "revoke_session", _down)
            r = await c.post(REFRESH, json={"refresh_token": first["refresh_token"]})
        assert r.status_code == 503
        (line,) = (entry for entry in logs if entry["log_level"] == "error")
        assert (line["user_id"], line["error_type"]) == (str(user.user_id), "ConnectionError")
        assert "refresh_token_reuse_detected_family_revoked" not in {entry["event"] for entry in logs}
        assert (await c.post(REFRESH, json={"refresh_token": first["refresh_token"]})).status_code == 401
        await _assert_all_ended(c, [thief])


# --- A Google sign-in that overlaps a change of the account ---


async def _google_app(monkeypatch, meanwhile):
    """``meanwhile(state, user_id)`` runs after the exchange read the account and before its session exists."""
    app, state = build_identity_app()
    user = await seed_user(state)
    await state.oauth_account_repository.link(user.user_id, "google", "g-1")
    enable_google_oauth(state, identity=GoogleIdentity(provider_user_id="g-1", email="alice@example.com",
                                                       email_verified=True))
    create = state.session_manager.create_session

    async def create_late(*args, **kwargs):
        await meanwhile(state, user.user_id)
        return await create(*args, **kwargs)

    monkeypatch.setattr(state.session_manager, "create_session", create_late)
    return app, state, user


async def _delete(state, user_id) -> None:
    assert (await state.user_service.delete_user(user_id)).success
    await state.session_revoker.revoke_all(user_id, reason="account_deletion")


async def _suspend(state, user_id) -> None:
    user = await state.user_repository.get_by_id(user_id)
    await state.user_repository.overwrite(user.model_copy(update={"status": AccountStatus.SUSPENDED}))


@pytest.mark.parametrize("meanwhile", [_delete, _suspend], ids=["deleted", "suspended"])
async def test_mvp_212_a_google_sign_in_overtaken_by_the_end_of_the_account_is_refused(monkeypatch, meanwhile):
    app, state, user = await _google_app(monkeypatch, meanwhile)
    async with client_for(app) as c:
        r = await google_sign_in(c)
    assert _error(r) == (401, "ACCOUNT_UNAVAILABLE") and "access_token" not in r.text
    assert await state.session_manager.get_user_sessions(user.user_id) == [] and "logins" not in state.stats


async def test_mvp_212_a_google_sign_in_that_cannot_recheck_the_account_is_503(monkeypatch):
    async def _database_down(state, user_id) -> None:
        monkeypatch.setattr(state.user_repository, "get_by_id", _down)

    app, state, user = await _google_app(monkeypatch, _database_down)
    async with client_for(app) as c:
        r = await google_sign_in(c)
    assert _error(r) == (503, "IDENTITY_BACKEND_UNAVAILABLE") and "synthetic-secret" not in r.text
    assert await state.session_manager.get_user_sessions(user.user_id) == []


async def test_mvp_212_a_cancelled_request_is_not_an_outage():
    class _Cancelled(shared_auth.InMemoryTokenBlacklist):
        async def is_blacklisted(self, jti):
            raise asyncio.CancelledError

    state = build_identity_state(token_blacklist=_Cancelled())
    with pytest.raises(asyncio.CancelledError):
        await state.jwt_service.verify_token(_signed())


# --- SessionRevoker ---


class _Until(shared_auth.InMemoryTokenBlacklist):
    """Records the end of each session revocation; fails while ``down``."""

    def __init__(self, down: bool = False):
        super().__init__()
        self.until, self.down = {}, down

    async def revoke_session(self, session_id, until):
        if self.down:
            raise ConnectionError("redis down")
        self.until[session_id] = until
        await super().revoke_session(session_id, until)


@pytest.mark.parametrize("minutes", [15, 1440])
async def test_mvp_212_a_revocation_outlives_the_last_access_token(minutes):
    """The access-token lifetime is a setting: a fixed 15 minutes would give a longer token its life back."""
    state = build_identity_state()
    sessions, blacklist = state.session_manager, _Until()
    revoker = auth.SessionRevoker(sessions, blacklist, access_token_ttl=timedelta(minutes=minutes))
    user = await seed_user(state)
    session = await sessions.create_session(user)
    assert await revoker.is_revoked(session.session_id) is False
    before = datetime.now(UTC)
    await revoker.revoke_session(session.session_id, reason="logout")
    life = blacklist.until[str(session.session_id)] - before
    assert timedelta(minutes=minutes, seconds=59) < life < timedelta(minutes=minutes, seconds=90)
    assert await revoker.is_revoked(session.session_id) is True
    assert not await sessions.validate_session(session.session_id)


@STORES
async def test_mvp_212_a_failed_revocation_can_be_repeated(make_manager):
    state = build_identity_state()
    user = await seed_user(state)
    sessions, blacklist = make_manager(SessionConfig(secret_key=SECRET)), _Until(down=True)
    revoker = auth.SessionRevoker(sessions, blacklist, access_token_ttl=QUARTER)
    ids = {str((await sessions.create_session(user)).session_id) for _ in range(3)}
    with pytest.raises(local_jwt.IdentityBackendUnavailable):
        await revoker.revoke_all(user.user_id, reason="password_change")
    assert await sessions.get_user_sessions(user.user_id) == []
    blacklist.down = False
    await revoker.revoke_all(user.user_id, reason="password_change")
    assert set(blacklist.until) == ids


async def test_mvp_212_revoke_all_counts_the_sessions_it_ended():
    state = build_identity_state()
    user, other = await seed_user(state), await seed_user(state, email="bob@example.com")
    for _ in range(2):
        await state.session_manager.create_session(user)
    kept = await state.session_manager.create_session(other)
    assert await state.session_revoker.revoke_all(user.user_id, reason="test") == 2
    assert await state.session_revoker.revoke_all(user.user_id, reason="test") == 0
    assert await state.session_manager.validate_session(kept.session_id)
    assert not await state.session_revoker.is_revoked(kept.session_id)


async def test_mvp_212_revoker_errors_are_one_type_and_name_no_cause():
    state = build_identity_state(token_blacklist=_DownBlacklist())
    with pytest.raises(local_jwt.IdentityBackendUnavailable) as caught:
        await state.session_revoker.is_revoked(uuid4())
    assert "redis down" not in str(caught.value) and caught.value.error_type == "ConnectionError"
    assert isinstance(caught.value, local_jwt.JWTError)
    assert not isinstance(caught.value, local_jwt.TokenInvalidError)


# --- Wiring ---


async def _start(*, redis, environment="test") -> ServiceState:
    app = FastAPI()
    app.state.service = ServiceState()
    app.state.service.settings = UserServiceSettings()
    await identity_wiring.start_identity(fake_runtime(redis=redis, pg_pool=object(), environment=environment), app)
    return app.state.service


async def test_mvp_212_the_service_wires_one_revoker_on_the_runtime_redis(monkeypatch):
    monkeypatch.setenv("USER_SERVICE_ACCESS_TOKEN_EXPIRE_MINUTES", "20")
    client = fakeredis.aioredis.FakeRedis(decode_responses=True)
    state = await _start(redis=client)
    assert isinstance(state.token_blacklist, shared_auth.RedisTokenBlacklist)
    assert isinstance(state.session_manager, RedisSessionManager)
    assert state.jwt_service._blacklist is state.session_revoker._blacklist is state.token_blacklist
    assert state.session_revoker._session_manager is state.session_manager
    assert state.token_blacklist._redis is state.session_manager._redis is client
    sid = uuid4()
    await state.session_revoker.revoke_session(sid, reason="logout")
    assert 20 * 60 < await client.ttl(f"token_blacklist:sid:{sid}") <= 21 * 60


async def test_mvp_212_development_without_redis_uses_memory_with_a_warning(monkeypatch):
    monkeypatch.delenv("REDIS_URL", raising=False)
    with capture_logs() as logs:
        state = await _start(redis=None, environment="development")
    assert isinstance(state.session_manager, SessionManager)
    assert isinstance(state.token_blacklist, shared_auth.InMemoryTokenBlacklist)
    assert [e["log_level"] for e in logs if e["event"] == "identity_redis_unavailable"] == ["warning"]


@pytest.mark.parametrize("own, bare", [("production", "test"), ("development", "staging")])
async def test_mvp_212_strict_by_either_environment_needs_redis(monkeypatch, own, bare):
    monkeypatch.setenv("ENVIRONMENT", bare)
    with pytest.raises(StartupDependencyError, match="REDIS_URL"):
        await _start(redis=None, environment=own)


async def test_mvp_212_strict_refuses_a_memory_blacklist_next_to_redis_sessions(monkeypatch):
    monkeypatch.setenv("AUTH_BLACKLIST_BACKEND", "memory")
    with pytest.raises(RuntimeError, match="AUTH_BLACKLIST_BACKEND"):
        await _start(redis=fakeredis.aioredis.FakeRedis(decode_responses=True), environment="production")


# --- No personal data or exception text in logs ---


async def test_mvp_212_token_logs_carry_neither_the_address_nor_exception_text(monkeypatch):
    state = build_identity_state()
    user = await seed_user(state)
    forged = jwt.encode({"x": 1}, SECRET, algorithm="HS256", headers={"crit": ["attacker-text"]})
    with capture_logs() as logs:
        state.jwt_service.generate_token_pair(user.user_id, user.email, user.role.value)
        for bad in ("attacker-text", forged, _signed(user_id="attacker-text"), _signed(iss="attacker-text")):
            with pytest.raises(local_jwt.TokenInvalidError):
                await state.jwt_service.verify_token(bad)
            state.jwt_service.decode_token_unsafe(bad)
    assert {"generated_token_pair", "token_invalid", "token_malformed"} <= {e["event"] for e in logs}
    assert "alice@example.com" not in repr(logs) and "attacker-text" not in repr(logs)
    assert not any("error" in e for e in logs)


async def test_mvp_212_a_bad_issuer_key_is_not_quoted_in_the_log(monkeypatch):
    """pydantic quotes the rejected value, which here is the signing key."""
    monkeypatch.setenv("AUTH_SECRET_KEY", "synthetic-short")
    with capture_logs() as logs:
        await _start(redis=None)
    assert any(e["event"] == "jwt_issuer_rs256_unavailable" for e in logs)
    assert "synthetic-short" not in repr(logs)
