"""MVP-229: irreversible erasure needs a fresh, single-use, purpose-bound re-authentication."""
from __future__ import annotations

import asyncio
import json
import re
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import fakeredis.aioredis
import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import FastAPI
from identity_testkit import (
    PASSWORD,
    SECRET,
    bearer,
    build_identity_app,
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
from solace_security.auth import AuthSettings, JWTManager
from solace_security.auth import TokenType as SharedTokenType
from src import auth, identity_wiring
from src.config import UserServiceSettings
from src.domain.value_objects import AccountStatus
from src.infrastructure import jwt_service as jwt_module
from src.infrastructure.jwt_service import (
    InMemoryTokenBlacklist,
    JWTConfig,
    JWTService,
    TokenInvalidError,
)
from src.infrastructure.oauth_google import GoogleIdentity
from src.main import ServiceState

ME = "/api/v1/users/me"
REAUTH = "/api/v1/auth/reauth"
REFRESH = "/api/v1/auth/refresh"
LOGOUT = "/api/v1/auth/logout"
WRONG = "Wrong-Horse-1"
AUTH_DOC = Path(__file__).resolve().parents[3] / "docs" / "api" / "auth.md"


def _spy_delete(state):
    deleted: list[UUID] = []
    request_id = uuid4()

    async def delete_user(user_id, reason=None):  # WS-14.16 shape: DeleteUserResult(success, error, error_code, erasure_request_id)
        deleted.append(user_id)
        return SimpleNamespace(success=True, error=None, error_code=None, erasure_request_id=request_id)

    state.user_service.delete_user = delete_user
    return deleted, request_id


def _error(response) -> tuple[int, str]:
    return response.status_code, response.json()["error"]["code"]


async def _down(*args, **kwargs):
    raise ConnectionError("synthetic-secret")


def _sid(tokens) -> UUID:
    return UUID(claims(tokens["access_token"])["sid"])


async def _age_session(state, tokens, seconds: float) -> None:
    session = await state.session_manager.get_session(_sid(tokens))
    session.created_at = datetime.now(UTC) - timedelta(seconds=seconds)


async def _google_app(**overrides):
    app, state = build_identity_app(**overrides)
    enable_google_oauth(state, identity=GoogleIdentity(provider_user_id="g-1", email="new@example.com",
                                                       email_verified=True))
    return app, state


async def test_mvp_229_delete_with_a_bare_access_token_is_refused():
    app, state = build_identity_app()
    await seed_user(state)
    deleted, _ = _spy_delete(state)
    async with client_for(app) as c:
        tokens = await login(c)
        r = await c.delete(ME, headers=bearer(tokens["access_token"]))
    assert r.status_code == 401 and r.json()["error"]["code"] == "REAUTH_REQUIRED"
    assert deleted == []


async def test_mvp_229_reauth_then_delete_returns_the_erasure_request_once():
    app, state = build_identity_app()
    user = await seed_user(state)
    deleted, request_id = _spy_delete(state)
    async with client_for(app) as c:
        tokens = await login(c)
        ra = await c.post(REAUTH, headers=bearer(tokens["access_token"]),
                          json={"password": PASSWORD, "purpose": "account_delete"})
        assert ra.status_code == 200 and ra.json()["expires_in"] == 300
        headers = {**bearer(tokens["access_token"]), "X-Reauth-Token": ra.json()["reauth_token"]}
        r = await c.delete(ME, headers=headers)
        assert r.status_code == 202 and r.json() == {"erasure_request_id": str(request_id)}
        again = await c.delete(ME, headers=headers)
    assert again.status_code == 401 and deleted == [user.user_id]


async def test_mvp_229_reauth_token_is_bound_to_user_session_and_purpose():
    app, state = build_identity_app()
    await seed_user(state)
    await seed_user(state, email="bob@example.com")
    deleted, _ = _spy_delete(state)
    async with client_for(app) as c:
        alice_a, alice_b = await login(c), await login(c)
        bob = await login(c, email="bob@example.com")
        bob_token = (await c.post(REAUTH, headers=bearer(bob["access_token"]),
                                  json={"password": PASSWORD, "purpose": "account_delete"})).json()["reauth_token"]
        other_session = (await c.post(REAUTH, headers=bearer(alice_b["access_token"]),
                                      json={"password": PASSWORD, "purpose": "account_delete"})).json()["reauth_token"]
        sensitive = (await c.post(REAUTH, headers=bearer(alice_a["access_token"]),
                                  json={"password": PASSWORD})).json()["reauth_token"]
        cases = [(bob_token, 401, "REAUTH_REQUIRED"), (other_session, 401, "REAUTH_REQUIRED"),
                 (sensitive, 403, "REAUTH_PURPOSE_MISMATCH")]
        for token, status, code in cases:
            r = await c.delete(ME, headers={**bearer(alice_a["access_token"]), "X-Reauth-Token": token})
            assert _error(r) == (status, code)
    assert deleted == []


async def test_mvp_229_wrong_reauth_passwords_end_the_session_on_the_fifth_try():
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        codes = [(await c.post(REAUTH, headers=bearer(tokens["access_token"]),
                               json={"password": WRONG})).json()["error"]["code"] for _ in range(5)]
        refresh = await c.post(REFRESH, json={"refresh_token": tokens["refresh_token"]})
        bearer_now = await c.post(LOGOUT, headers=bearer(tokens["access_token"]))
    assert codes == ["INVALID_CREDENTIALS"] * 4 + ["SESSION_REVOKED"]
    assert refresh.status_code == 401 and bearer_now.status_code == 401


@pytest.mark.parametrize("error_code,status,code", [("USER_NOT_FOUND", 404, "USER_NOT_FOUND"),
                                                    ("DELETE_FAILED", 503, "ERASURE_INCOMPLETE")])
async def test_mvp_229_failed_erasure_is_an_error_and_keeps_the_session(error_code, status, code):
    app, state = build_identity_app()
    await seed_user(state)

    async def delete_user(user_id, reason=None):
        return SimpleNamespace(success=False, error="internal detail", error_code=error_code, erasure_request_id=None)

    state.user_service.delete_user = delete_user
    async with client_for(app) as c:
        tokens = await login(c)
        ra = await c.post(REAUTH, headers=bearer(tokens["access_token"]),
                          json={"password": PASSWORD, "purpose": "account_delete"})
        r = await c.delete(ME, headers={**bearer(tokens["access_token"]), "X-Reauth-Token": ra.json()["reauth_token"]})
        refresh = await c.post(REFRESH, json={"refresh_token": tokens["refresh_token"]})
    assert r.status_code == status and r.json()["error"]["code"] == code
    assert "internal detail" not in r.text
    assert refresh.status_code == 200


# --- DELETE /users/me ---


async def test_mvp_229_a_deletion_really_erases_and_ends_every_device():
    """No spy: the service erases, and the reason is a code, never the user's words."""
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        devices = [await login(c), await login(c)]
        with capture_logs() as logs:
            r = await c.delete(ME, headers=await reauth_headers(c, devices[0]))
        # No event plane in this kit, so no other service was asked and there is no request to name.
        assert r.status_code == 202 and r.json() == {"erasure_request_id": None}
        for device in devices:
            assert (await c.post(REFRESH, json={"refresh_token": device["refresh_token"]})).status_code == 401
            assert (await c.post(LOGOUT, headers=bearer(device["access_token"]))).status_code == 401
    assert await state.user_repository.get_by_id(user.user_id) is None
    assert [e["reason"] for e in logs if e["event"] == "user_deleted"] == ["user_request"]


async def test_mvp_229_of_parallel_deletions_with_one_token_only_one_erases():
    """Reading the blacklist and writing it later are two steps: every parallel request would pass the first."""
    class _Slow(InMemoryTokenBlacklist):
        async def is_blacklisted(self, jti):
            await asyncio.sleep(0.01)
            return await super().is_blacklisted(jti)

    app, state = build_identity_app(token_blacklist=_Slow())
    user = await seed_user(state)
    deleted, _ = _spy_delete(state)
    async with client_for(app) as c:
        headers = await reauth_headers(c, await login(c))
        answers = await asyncio.gather(*(c.delete(ME, headers=headers) for _ in range(5)))
    assert sorted(r.status_code for r in answers) == [202, 401, 401, 401, 401]
    assert {_error(r)[1] for r in answers if r.status_code == 401} == {"REAUTH_REQUIRED"}
    assert deleted == [user.user_id]


async def test_mvp_229_a_token_is_used_up_by_a_deletion_that_failed():
    app, state = build_identity_app()
    user = await seed_user(state)
    calls = []

    async def delete_user(user_id, reason=None):
        calls.append((user_id, reason))
        return SimpleNamespace(success=False, error="x", error_code="DELETE_FAILED", erasure_request_id=None)

    state.user_service.delete_user = delete_user
    async with client_for(app) as c:
        tokens = await login(c)
        headers = await reauth_headers(c, tokens)
        assert _error(await c.delete(ME, headers=headers)) == (503, "ERASURE_INCOMPLETE")
        assert _error(await c.delete(ME, headers=headers)) == (401, "REAUTH_REQUIRED")
        assert len(calls) == 1
        assert (await c.delete(ME, headers=await reauth_headers(c, tokens))).status_code == 503
        assert calls == [(user.user_id, "user_request")] * 2


async def test_mvp_229_a_deletion_whose_devices_could_not_be_logged_out_still_gives_the_receipt():
    """The erasure cannot be repeated and the id is the user's only receipt, so the answer is no error."""
    app, state = build_identity_app()
    user = await seed_user(state)
    _, request_id = _spy_delete(state)
    async with client_for(app) as c:
        headers = await reauth_headers(c, await login(c))
        state.session_manager.revoke_all_user_sessions = _down
        with capture_logs() as logs:
            r = await c.delete(ME, headers=headers)
    assert r.status_code == 202 and r.json() == {"erasure_request_id": str(request_id)}
    (line,) = (e for e in logs if e["log_level"] == "error")
    assert (line["event"], line["user_id"], line["error_type"]) == (
        "erased_account_sessions_not_revoked", str(user.user_id), "ConnectionError")
    assert "synthetic-secret" not in repr(logs)


@pytest.mark.parametrize("store, method", [("rotation_store", "consume"), ("token_blacklist", "is_blacklisted")])
async def test_mvp_229_a_store_that_cannot_answer_is_503_before_anything_is_erased(monkeypatch, store, method):
    app, state = build_identity_app()
    await seed_user(state)
    deleted, _ = _spy_delete(state)
    async with client_for(app) as c:
        headers = await reauth_headers(c, await login(c))
        monkeypatch.setattr(getattr(state, store), method, _down)
        r = await c.delete(ME, headers=headers)
    assert _error(r) == (503, "IDENTITY_BACKEND_UNAVAILABLE") and "synthetic-secret" not in r.text
    assert deleted == []


async def test_mvp_229_what_is_not_a_reauth_token_is_refused():
    app, state = build_identity_app()
    await seed_user(state)
    deleted, _ = _spy_delete(state)
    async with client_for(app) as c:
        tokens = await login(c)
        good = (await reauth_headers(c, tokens))["X-Reauth-Token"]
        revoked = (await reauth_headers(c, tokens))["X-Reauth-Token"]
        assert (await c.post("/api/v1/auth/revoke-token", headers=bearer(revoked))).status_code == 204
        body = claims(good)
        past = datetime.now(UTC) - timedelta(seconds=1)

        def signed(key=SECRET, **changes) -> str:
            changed = {k: v for k, v in (body | changes).items() if v is not None}
            return jwt.encode(changed, key, algorithm="HS256")

        bad = {"access": tokens["access_token"], "refresh": tokens["refresh_token"], "garbage": "not-a-token", "empty": "",
               "revoked": revoked, "expired": signed(exp=past), "endless": signed(exp=None), "no-id": signed(jti=None),
               "no-session": signed(sid=None), "no-user": signed(sub=None), "other-key": signed(key="k" * 40),
               "other-audience": signed(aud="someone-else"), "as-access": signed(type="access")}
        answers = {name: _error(await c.delete(ME, headers={**bearer(tokens["access_token"]), "X-Reauth-Token": token}))
                   for name, token in bad.items()}
        assert answers == dict.fromkeys(bad, (401, "REAUTH_REQUIRED"))
        assert deleted == []
        r = await c.delete(ME, headers={**bearer(tokens["access_token"]), "X-Reauth-Token": signed()})
        assert r.status_code == 202  # the same claims, unchanged: each case above failed for its own reason


# --- POST /auth/reauth ---


async def test_mvp_229_reauth_needs_an_access_token():
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        assert (await c.post(REAUTH, json={"password": PASSWORD})).status_code == 401


async def test_mvp_229_reauth_refuses_an_access_token_without_a_session():
    app, state = build_identity_app()
    user = await seed_user(state)
    legacy = state.jwt_service.generate_token_pair(user.user_id, user.email, user.role.value)
    async with client_for(app) as c:
        r = await c.post(REAUTH, headers=bearer(legacy.access_token), json={"password": PASSWORD})
        assert _error(r) == (401, "INVALID_TOKEN")
        r = await c.delete(ME, headers={**bearer(legacy.access_token), "X-Reauth-Token": "x"})
        assert _error(r) == (401, "REAUTH_REQUIRED")


@pytest.mark.parametrize("body", [{"purpose": "everything"}, {"password": ""}, {"password": "x" * 1025},
                                  {"password": "\ud800"}], ids=["purpose", "empty", "long", "surrogate"])
async def test_mvp_229_reauth_refuses_a_body_that_does_not_fit(body):
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        r = await c.post(REAUTH, headers={**bearer(tokens["access_token"]), "Content-Type": "application/json"},
                         content=json.dumps(body))
    assert _error(r) == (422, "VALIDATION_ERROR")


@pytest.mark.parametrize("body", [{"code": "123456"}, {"code": "123456", "password": PASSWORD}])
async def test_mvp_229_a_second_factor_code_is_refused_until_mfa_exists(body):
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        r = await c.post(REAUTH, headers=bearer((await login(c))["access_token"]), json=body)
    assert _error(r) == (400, "MFA_NOT_ENROLLED")


async def test_mvp_229_a_right_password_clears_the_count():
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        headers = bearer((await login(c))["access_token"])
        answers = []
        for password in [WRONG] * 4 + [PASSWORD] + [WRONG] * 5:
            r = await c.post(REAUTH, headers=headers, json={"password": password})
            answers.append(200 if r.status_code == 200 else _error(r)[1])
    assert answers == ["INVALID_CREDENTIALS"] * 4 + [200] + ["INVALID_CREDENTIALS"] * 4 + ["SESSION_REVOKED"]


async def test_mvp_229_a_failed_reauth_does_not_lock_the_account_or_the_other_sessions():
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        attacked, other = await login(c), await login(c)
        before = (await state.user_repository.get_by_id(user.user_id)).login_attempts
        for _ in range(5):
            await c.post(REAUTH, headers=bearer(attacked["access_token"]), json={"password": WRONG})
        stored = await state.user_repository.get_by_id(user.user_id)
        assert (stored.login_attempts, stored.locked_until) == (before, None)
        r = await c.post(REAUTH, headers=bearer(other["access_token"]), json={"password": PASSWORD})
        assert r.status_code == 200


async def test_mvp_229_a_revocation_that_failed_on_the_fifth_try_is_503_until_it_is_done(monkeypatch):
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        headers = bearer((await login(c))["access_token"])
        for _ in range(4):
            await c.post(REAUTH, headers=headers, json={"password": WRONG})
        with monkeypatch.context() as outage:
            outage.setattr(state.session_manager, "revoke_session", _down)
            r = await c.post(REAUTH, headers=headers, json={"password": WRONG})
        assert _error(r) == (503, "IDENTITY_BACKEND_UNAVAILABLE")
        r = await c.post(REAUTH, headers=headers, json={"password": WRONG})
        assert _error(r) == (401, "SESSION_REVOKED")


@pytest.mark.parametrize("password, method", [(WRONG, "incr"), (PASSWORD, "clear")])
async def test_mvp_229_a_counter_that_fails_is_503_and_gives_no_token(monkeypatch, password, method):
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        monkeypatch.setattr(state.failure_counter, method, _down)
        r = await c.post(REAUTH, headers=bearer(tokens["access_token"]), json={"password": password})
    assert _error(r) == (503, "IDENTITY_BACKEND_UNAVAILABLE")


async def test_mvp_229_without_a_step_up_guard_reauth_is_closed():
    app, state = build_identity_app(step_up_guard=None)
    await seed_user(state)
    async with client_for(app) as c:
        r = await c.post(REAUTH, headers=bearer((await login(c))["access_token"]), json={"password": PASSWORD})
    assert _error(r) == (503, "IDENTITY_BACKEND_UNAVAILABLE")


async def _stop_account(state, user, status) -> None:
    if status is None:
        assert (await state.user_service.delete_user(user.user_id)).success
    else:
        stored = await state.user_repository.get_by_id(user.user_id)
        await state.user_repository.overwrite(stored.model_copy(update={"status": status}))


@pytest.mark.parametrize("status", [None, AccountStatus.SUSPENDED, AccountStatus.INACTIVE],
                         ids=["deleted", "suspended", "inactive"])
async def test_mvp_229_an_account_that_is_not_usable_cannot_reauthenticate(status):
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        await _stop_account(state, user, status)
        r = await c.post(REAUTH, headers=bearer(tokens["access_token"]), json={"password": PASSWORD})
        assert _error(r) == (401, "ACCOUNT_UNAVAILABLE")
        # As in refresh: this session is over, its access token too.
        assert (await c.post(LOGOUT, headers=bearer(tokens["access_token"]))).status_code == 401


@pytest.mark.parametrize("route", [REAUTH, REFRESH], ids=["reauth", "refresh"])
@pytest.mark.parametrize("own, bare, goes_on", [
    (None, "test", True), (None, "development", True), (None, "staging", False), ("production", "test", False)])
async def test_mvp_229_the_session_of_an_unverified_account_goes_on_only_outside_strict(monkeypatch, route, own, bare,
                                                                                        goes_on):
    """The login lets such an account in during development, so its session must work there, and nowhere else."""
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.delenv("USER_SERVICE_ENV", raising=False)
    app, state = build_identity_app()
    await seed_user(state, status=AccountStatus.PENDING_VERIFICATION, verified=False)
    async with client_for(app) as c:
        tokens = await login(c)
        monkeypatch.setenv("ENVIRONMENT", bare)
        if own is not None:
            monkeypatch.setenv("USER_SERVICE_ENV", own)
        body = {"password": PASSWORD} if route == REAUTH else {"refresh_token": tokens["refresh_token"]}
        r = await c.post(route, headers=bearer(tokens["access_token"]), json=body)
        after = await c.post(LOGOUT, headers=bearer(tokens["access_token"]))
    if goes_on:
        assert r.status_code == 200 and after.status_code == 204
        assert r.json()["reauth_token" if route == REAUTH else "access_token"]
    else:
        assert _error(r) == (401, "ACCOUNT_UNAVAILABLE") and after.status_code == 401


async def test_mvp_229_a_locked_account_can_still_reauthenticate():
    """Whoever guesses passwords at the login must not be able to stop the owner's deletion."""
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        stored = await state.user_repository.get_by_id(user.user_id)
        await state.user_repository.overwrite(
            stored.model_copy(update={"locked_until": datetime.now(UTC) + timedelta(minutes=30)}))
        assert (await c.delete(ME, headers=await reauth_headers(c, tokens))).status_code == 202


async def test_mvp_229_an_account_that_cannot_be_read_is_503(monkeypatch):
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        monkeypatch.setattr(state.user_repository, "get_by_id", _down)
        r = await c.post(REAUTH, headers=bearer(tokens["access_token"]), json={"password": PASSWORD})
    assert _error(r) == (503, "IDENTITY_BACKEND_UNAVAILABLE") and "synthetic-secret" not in r.text


async def test_mvp_229_the_password_is_hashed_off_the_event_loop(monkeypatch):
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        threads, verify = [], state.password_service.verify_password

        def recorded(*args, **kwargs):
            threads.append(threading.current_thread())
            return verify(*args, **kwargs)

        monkeypatch.setattr(state.password_service, "verify_password", recorded)
        assert (await c.post(REAUTH, headers=bearer(tokens["access_token"]), json={"password": PASSWORD})).status_code == 200
    assert threads and threading.main_thread() not in threads


async def test_mvp_229_no_log_line_holds_the_password_or_a_token():
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        with capture_logs() as logs:
            for _ in range(5):
                await c.post(REAUTH, headers=bearer(tokens["access_token"]), json={"password": WRONG})
            headers = await reauth_headers(c, await login(c))
            assert (await c.delete(ME, headers=headers)).status_code == 202
    text = repr(logs)
    for secret in (WRONG, PASSWORD, headers["X-Reauth-Token"], tokens["access_token"]):
        assert secret not in text
    assert {"reauth_failed", "reauth_session_ended", "reauth_succeeded"} <= {e["event"] for e in logs}


# --- A Google account has a password that nobody knows ---


async def test_mvp_229_a_fresh_google_sign_in_can_delete_the_account():
    app, state = await _google_app()
    async with client_for(app) as c:
        tokens = (await google_sign_in(c)).json()
        ra = await c.post(REAUTH, headers=bearer(tokens["access_token"]), json={"purpose": "account_delete"})
        assert ra.status_code == 200, ra.text
        r = await c.delete(ME, headers={**bearer(tokens["access_token"]), "X-Reauth-Token": ra.json()["reauth_token"]})
        assert r.status_code == 202


async def test_mvp_229_an_older_google_sign_in_has_to_be_repeated_and_counts_as_no_failure():
    app, state = await _google_app()
    async with client_for(app) as c:
        tokens = (await google_sign_in(c)).json()
        await _age_session(state, tokens, 290)
        assert (await c.post(REAUTH, headers=bearer(tokens["access_token"]), json={})).status_code == 200
        await _age_session(state, tokens, 301)
        refreshed = (await c.post(REFRESH, json={"refresh_token": tokens["refresh_token"]})).json()  # no new sign-in
        for _ in range(6):
            r = await c.post(REAUTH, headers=bearer(refreshed["access_token"]), json={})
            assert _error(r) == (401, "REAUTH_REQUIRED")
        assert "Google" in r.json()["error"]["message"]
        assert state.failure_counter._entries == {}


async def test_mvp_229_a_google_reauth_does_not_clear_the_wrong_passwords():
    """Otherwise four guesses, one Google re-authentication and four more guesses would go on for five minutes."""
    app, state = await _google_app()
    async with client_for(app) as c:
        headers = bearer((await google_sign_in(c)).json()["access_token"])
        for _ in range(4):
            assert _error(await c.post(REAUTH, headers=headers, json={"password": WRONG}))[1] == "INVALID_CREDENTIALS"
        assert (await c.post(REAUTH, headers=headers, json={})).status_code == 200
        assert _error(await c.post(REAUTH, headers=headers, json={"password": WRONG})) == (401, "SESSION_REVOKED")


async def test_mvp_229_a_password_session_needs_its_password():
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        headers = bearer((await login(c))["access_token"])
        for _ in range(6):
            assert _error(await c.post(REAUTH, headers=headers, json={"purpose": "account_delete"})) == (
                400, "PASSWORD_REQUIRED")


@pytest.mark.parametrize("outage, answer", [(True, (503, "IDENTITY_BACKEND_UNAVAILABLE")),
                                            (False, (401, "REAUTH_REQUIRED"))], ids=["store-down", "no-record"])
async def test_mvp_229_a_google_session_that_cannot_be_dated_gives_no_token(monkeypatch, outage, answer):
    app, state = await _google_app()
    async with client_for(app) as c:
        tokens = (await google_sign_in(c)).json()
        if outage:
            monkeypatch.setattr(state.session_manager, "get_session", _down)
        else:
            del state.session_manager._sessions[_sid(tokens)]  # it timed out; a revocation would end the token (WS-08.13)
        assert _error(await c.post(REAUTH, headers=bearer(tokens["access_token"]), json={})) == answer


# --- The token ---


async def test_mvp_229_the_token_carries_only_what_the_deletion_checks():
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        token = (await reauth_headers(c, tokens))["X-Reauth-Token"]
        body = claims(token)
        assert set(body) == {"sub", "type", "sid", "purpose", "jti", "iat", "nbf", "exp", "iss", "aud"}
        assert (body["sub"], body["type"], body["purpose"]) == (str(user.user_id), "reauth", "account_delete")
        assert UUID(body["sid"]) == _sid(tokens) and body["exp"] - body["iat"] == 300
        # It is no access token here or in any other service, and no refresh token.
        assert (await c.delete(ME, headers=bearer(token) | {"X-Reauth-Token": token})).status_code == 401
        assert _error(await c.post(REFRESH, json={"refresh_token": token})) == (401, "INVALID_TOKEN_TYPE")
    shared = JWTManager(AuthSettings(secret_key=SECRET, issuer=body["iss"], audience=body["aud"]), InMemoryTokenBlacklist())
    assert shared.decode_token(tokens["access_token"]).success  # the shared validator reads this issuer
    assert [t for t in (None, *SharedTokenType) if shared.decode_token(token, t).success] == []


def _rs256_service(blacklist) -> JWTService:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    private = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                serialization.NoEncryption()).decode()
    public = key.public_key().public_bytes(serialization.Encoding.PEM,
                                           serialization.PublicFormat.SubjectPublicKeyInfo).decode()
    return JWTService(JWTConfig(secret_key=SECRET, algorithm="RS256", private_key_pem=private, active_kid="k1",
                                public_keys={"k1": public}), blacklist=blacklist)


async def test_mvp_229_an_rs256_issuer_accepts_no_token_signed_with_the_shared_secret():
    """Every backend container holds the HS256 secret; a reauth token never outlives a rollout, so none is legacy."""
    who = {"user_id": uuid4(), "session_id": uuid4(), "purpose": "account_delete"}
    issuer = _rs256_service(InMemoryTokenBlacklist())
    token = issuer.create_reauth_token(**who)
    assert jwt.get_unverified_header(token) == {"alg": "RS256", "kid": "k1", "typ": "JWT"}
    claim = await issuer.verify_reauth_token(token, **who)
    assert (claim.jti, claim.expires_at) == (
        claims(token)["jti"], datetime.fromtimestamp(claims(token)["exp"], tz=UTC))
    forged = JWTService(JWTConfig(secret_key=SECRET)).create_reauth_token(**who)
    with pytest.raises(TokenInvalidError):
        await issuer.verify_reauth_token(forged, **who)


async def test_mvp_229_a_reauth_token_is_never_accepted_without_a_revocation_store():
    who = {"user_id": uuid4(), "session_id": uuid4(), "purpose": "sensitive"}
    service = JWTService(JWTConfig(secret_key=SECRET))
    with pytest.raises(jwt_module.IdentityBackendUnavailable):
        await service.verify_reauth_token(service.create_reauth_token(**who), **who)


# --- The failure counter ---


async def test_mvp_229_the_redis_counter_gets_its_end_once():
    client = fakeredis.aioredis.FakeRedis(decode_responses=True)
    counter = auth.RedisFailureCounter(client)
    assert await counter.incr("stepup_fail:a", 900) == 1
    await client.expire("stepup_fail:a", 100)
    assert await counter.incr("stepup_fail:a", 900) == 2
    assert 0 < await client.ttl("stepup_fail:a") <= 100  # a new failure does not extend the window
    await client.persist("stepup_fail:a")  # as after a crash between the two commands
    assert await counter.incr("stepup_fail:a", 900) == 3
    assert 800 < await client.ttl("stepup_fail:a") <= 900
    await counter.clear("stepup_fail:a")
    assert await client.exists("stepup_fail:a") == 0


async def test_mvp_229_the_memory_counter_forgets_after_the_window():
    now = [1000.0]
    counter = auth.InMemoryFailureCounter(clock=lambda: now[0])
    assert [await counter.incr("a", 900) for _ in range(2)] == [1, 2]
    assert await counter.incr("b", 900) == 1
    now[0] += 899
    assert await counter.incr("a", 900) == 3
    now[0] += 1
    assert await counter.incr("a", 900) == 1
    assert set(counter._entries) == {"a"}  # what ended is dropped, so the store does not grow
    await counter.clear("a")
    await counter.clear("never-seen")
    assert await counter.incr("a", 900) == 1


async def test_mvp_229_the_guard_counts_per_session_and_revokes_at_the_limit():
    client = fakeredis.aioredis.FakeRedis(decode_responses=True)
    revoked = []

    class _Revoker:
        async def revoke_session(self, session_id, *, reason):
            revoked.append((session_id, reason))

    guard = auth.StepUpGuard(auth.RedisFailureCounter(client), _Revoker(), max_failures=2, window_seconds=60)
    a, b = uuid4(), uuid4()
    assert [await guard.record_failure(a), await guard.record_failure(b)] == [False, False]
    assert await client.keys("*") != [] and 0 < await client.ttl(f"stepup_fail:{a}") <= 60
    await guard.clear(b)
    assert [await guard.record_failure(b), await guard.record_failure(a)] == [False, True]
    assert revoked == [(a, "stepup_failures")]


# --- Wiring ---


async def _start(*, redis, environment="test") -> ServiceState:
    app = FastAPI()
    app.state.service = ServiceState()
    assert app.state.service.step_up_guard is None
    app.state.service.settings = UserServiceSettings()
    await identity_wiring.start_identity(fake_runtime(redis=redis, environment=environment), app)
    return app.state.service


async def test_mvp_229_the_service_counts_on_the_runtime_redis_with_its_one_revoker():
    client = fakeredis.aioredis.FakeRedis(decode_responses=True)
    state = await _start(redis=client)
    sid = uuid4()
    assert await state.step_up_guard.record_failure(sid) is False
    assert await client.get(f"stepup_fail:{sid}") == "1"
    assert 890 < await client.ttl(f"stepup_fail:{sid}") <= 900  # 15 minutes
    assert [await state.step_up_guard.record_failure(sid) for _ in range(4)] == [False, False, False, True]
    assert await state.session_revoker.is_revoked(sid)


async def test_mvp_229_development_without_redis_counts_in_memory_with_a_warning():
    with capture_logs() as logs:
        state = await _start(redis=None, environment="development")
    assert await state.step_up_guard.record_failure(uuid4()) is False
    (warning,) = (e for e in logs if e["event"] == "identity_redis_unavailable")
    assert warning["log_level"] == "warning" and "step-up failures" in warning["hint"]


async def test_mvp_229_strict_never_counts_in_memory(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "staging")
    with pytest.raises(StartupDependencyError, match="REDIS_URL"):
        await _start(redis=None, environment="development")


# --- The page for the clients ---


@pytest.mark.parametrize("heading, texts", [
    ("POST /api/v1/auth/reauth", ["INVALID_CREDENTIALS", "SESSION_REVOKED", "REAUTH_REQUIRED", "PASSWORD_REQUIRED",
                                  "MFA_NOT_ENROLLED", "ACCOUNT_UNAVAILABLE", "INVALID_TOKEN",
                                  "IDENTITY_BACKEND_UNAVAILABLE", "account_delete", "Google", "300"]),
    ("DELETE /api/v1/users/me", ["X-Reauth-Token", "`202`", "erasure_request_id", "REAUTH_REQUIRED", "REAUTH_PURPOSE_MISMATCH",
                                 "USER_NOT_FOUND", "ERASURE_INCOMPLETE", "IDENTITY_BACKEND_UNAVAILABLE", "cannot be undone"]),
])
def test_mvp_229_the_page_tells_a_client_what_it_needs(heading, texts):
    match = re.search(rf"^### `{re.escape(heading)}`$(.*?)(?=^#|\Z)", AUTH_DOC.read_text(encoding="utf-8"), re.M | re.S)
    assert match, heading
    assert [text for text in texts if text not in match.group(1)] == []
