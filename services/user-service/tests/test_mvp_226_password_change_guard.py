"""MVP-226: a stolen access token cannot brute-force the current password through POST /users/me/password."""
from __future__ import annotations

import json
from typing import Any
from uuid import UUID

import httpx
import pytest
from identity_testkit import (
    FAST_PASSWORDS,
    PASSWORD,
    bearer,
    build_identity_app,
    claims,
    client_for,
    install_audit_spy,
    login,
    seed_totp,
    seed_user,
)
from structlog.testing import capture_logs

from solace_security.audit import AuditEventType as E
from solace_security.audit import AuditOutcome as O
from src import api_auth
from src.domain.value_objects import AccountStatus
from src.infrastructure.password_service import PasswordService
from src.main import ServiceState

CHANGE = "/api/v1/users/me/password"
REFRESH = "/api/v1/auth/refresh"
FORGOT = "/api/v1/auth/password/forgot"
RESET = "/api/v1/auth/password/reset"
WRONG = "Wrong-Horse-1"
NEW = "Another-Horse-7"
RIGHT = {"current_password": PASSWORD, "new_password": NEW}
BAD = {"current_password": WRONG, "new_password": NEW}


@pytest.fixture(autouse=True)
def _fresh_budgets():
    api_auth._reset_resend_throttle()
    yield
    api_auth._reset_resend_throttle()


class _CountingPasswords(PasswordService):
    def __init__(self, config):
        super().__init__(config)
        self.new_hashes = 0

    async def hash_password_async(self, password):
        self.new_hashes += 1
        return await super().hash_password_async(password)


def _error(response: httpx.Response) -> tuple[int, str]:
    return response.status_code, response.json()["error"]["code"]


async def _down(*args: Any, **kwargs: Any) -> Any:
    raise ConnectionError("synthetic-secret")


# --- The brief's cases ---


async def test_mvp_226_wrong_current_password_never_hashes_the_new_one():
    passwords = _CountingPasswords(FAST_PASSWORDS)
    app, state = build_identity_app(password_service=passwords)
    await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        passwords.new_hashes = 0
        r = await c.post(CHANGE, headers=bearer(tokens["access_token"]),
                         json={"current_password": "Wrong-Horse-1", "new_password": "Another-Horse-7"})
    assert r.status_code == 400 and r.json()["error"]["code"] == "INVALID_PASSWORD"
    assert passwords.new_hashes == 0


async def test_mvp_226_fifth_wrong_guess_ends_the_session_but_not_the_account():
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        answers = [await c.post(CHANGE, headers=bearer(tokens["access_token"]),
                                json={"current_password": f"Wrong-Horse-{i}", "new_password": "Another-Horse-7"})
                   for i in range(5)]
        refresh = await c.post("/api/v1/auth/refresh", json={"refresh_token": tokens["refresh_token"]})
        relogin = await c.post("/api/v1/auth/login", json={"email": "alice@example.com", "password": PASSWORD})
    assert [_error(r) for r in answers] == [(400, "INVALID_PASSWORD")] * 4 + [(401, "SESSION_REVOKED")]
    assert refresh.status_code == 401 and relogin.status_code == 200


async def test_mvp_226_reauth_and_password_change_failures_share_one_budget():
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        auth = bearer((await login(c))["access_token"])
        for _ in range(3):
            await c.post("/api/v1/auth/reauth", headers=auth, json={"password": "Wrong-Horse-1"})
        await c.post(CHANGE, headers=auth, json={"current_password": "Wrong-Horse-1", "new_password": "Another-Horse-7"})
        fifth = await c.post(CHANGE, headers=auth, json={"current_password": "Wrong-Horse-1",
                                                         "new_password": "Another-Horse-7"})
    assert fifth.json()["error"]["code"] == "SESSION_REVOKED"


async def test_mvp_226_success_persists_through_the_user_repository_and_revokes_sessions():
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        a, b = await login(c), await login(c)
        r = await c.post(CHANGE, headers=bearer(a["access_token"]),
                         json={"current_password": PASSWORD, "new_password": "Another-Horse-7"})
        assert r.status_code == 204
        assert (await c.post("/api/v1/auth/refresh", json={"refresh_token": b["refresh_token"]})).status_code == 401
        assert (await c.post("/api/v1/auth/login", json={"email": "alice@example.com",
                                                         "password": "Another-Horse-7"})).status_code == 200


# --- The second path: a repeated change (readiness section) ---


async def test_mvp_226_a_guess_in_the_new_password_is_counted_like_any_other():
    """With a wrong ``current_password`` the route says whether ``new_password`` is the password. That is a guess as well."""
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        answers = [await c.post(CHANGE, headers=bearer(tokens["access_token"]),
                                json={"current_password": WRONG, "new_password": f"Guessed-Horse-{i}"}) for i in range(5)]
        late = await c.post(CHANGE, headers=bearer(tokens["access_token"]),
                            json={"current_password": WRONG, "new_password": PASSWORD})
    assert [_error(r) for r in answers] == [(400, "INVALID_PASSWORD")] * 4 + [(401, "SESSION_REVOKED")]
    assert late.status_code == 401
    assert (await state.user_repository.get_by_id(user.user_id)).password_hash == user.password_hash


async def test_mvp_226_a_repeated_change_still_ends_the_sessions_and_is_not_counted(monkeypatch):
    passwords = _CountingPasswords(FAST_PASSWORDS)
    app, state = build_identity_app(password_service=passwords)
    await seed_user(state)
    async with client_for(app) as c:
        first, other = await login(c), await login(c)
        auth = bearer(first["access_token"])
        for _ in range(4):
            await c.post(CHANGE, headers=auth, json=BAD)
        with monkeypatch.context() as patch:
            patch.setattr(state.session_manager, "revoke_all_user_sessions", _down)
            half = await c.post(CHANGE, headers=auth, json=RIGHT)
        assert _error(half) == (503, "IDENTITY_BACKEND_UNAVAILABLE")
        assert half.json()["error"]["message"].startswith("Your password was changed, but")
        hashed = passwords.new_hashes
        assert (await c.post(CHANGE, headers=auth, json=RIGHT)).status_code == 204
        assert passwords.new_hashes == hashed
        for device in (first, other):
            assert (await c.post(REFRESH, json={"refresh_token": device["refresh_token"]})).status_code == 401


# --- The count ---


async def test_mvp_226_the_right_password_starts_the_count_again(monkeypatch):
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        auth = bearer((await login(c))["access_token"])
        monkeypatch.setattr(state.user_repository, "replace_password_hash", _down)  # so that the session goes on
        for _ in range(2):
            for _ in range(4):
                assert _error(await c.post(CHANGE, headers=auth, json=BAD)) == (400, "INVALID_PASSWORD")
            assert _error(await c.post(CHANGE, headers=auth, json=RIGHT)) == (400, "CHANGE_FAILED")


async def test_mvp_226_the_other_sessions_go_on_after_too_many_guesses():
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        thief, owner = await login(c), await login(c)
        for _ in range(5):
            await c.post(CHANGE, headers=bearer(thief["access_token"]), json=BAD)
        assert (await c.post(REFRESH, json={"refresh_token": thief["refresh_token"]})).status_code == 401
        assert (await c.post(REFRESH, json={"refresh_token": owner["refresh_token"]})).status_code == 200


async def test_mvp_226_the_guesses_and_the_end_of_the_session_are_audited(monkeypatch):
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        spy = install_audit_spy(monkeypatch)
        for _ in range(5):
            await c.post(CHANGE, headers=bearer(tokens["access_token"]), json=BAD)
    assert [(x["event_type"], x["outcome"], x["details"]["reason_code"]) for x in spy.calls] == (
        [(E.AUTH_LOGIN_FAILED, O.FAILURE, "bad_password")] * 5 + [(E.AUTH_TOKEN_REVOKED, O.SUCCESS, "stepup_failures")])
    assert {(x["action"], x["subject_user_id"], x["resource_id"]) for x in spy.calls} == {
        (f"POST {CHANGE}", str(user.user_id), claims(tokens["access_token"])["sid"])}


# --- Refusals and outages ---


@pytest.mark.parametrize("weak", ["Short-1", "no-capital-1", "NO-SMALL-1", "No-Digit-Here", "aaaaaaaa", "Aa1" + "x" * 126])
async def test_mvp_226_a_weak_new_password_is_refused_even_with_the_right_current_one(weak):
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        auth = bearer((await login(c))["access_token"])
        r = await c.post(CHANGE, headers=auth, json={"current_password": PASSWORD, "new_password": weak})
        assert _error(r) == (422, "VALIDATION_ERROR") and weak not in r.text
        assert (await state.user_repository.get_by_id(user.user_id)).password_hash == user.password_hash
        await login(c)


async def test_mvp_226_a_token_without_a_session_is_refused_before_the_password_is_looked_at():
    """Nobody could count its guesses."""
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        session_id = UUID(claims((await login(c))["access_token"])["sid"])
        old = state.jwt_service.generate_token_pair(user_id=user.user_id, email=user.email, role=user.role.value)
        assert _error(await c.post(CHANGE, headers=bearer(old.access_token), json=RIGHT)) == (401, "INVALID_TOKEN")
        assert await state.session_manager.validate_session(session_id)
    assert (await state.user_repository.get_by_id(user.user_id)).password_hash == user.password_hash


@pytest.mark.parametrize("broken", ["guard", "counter", "account", "links"])
async def test_mvp_226_an_outage_changes_nothing_and_does_not_say_that_the_password_was_changed(monkeypatch, broken):
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        auth = bearer((await login(c))["access_token"])
        if broken == "guard":
            state.step_up_guard = None
        else:
            monkeypatch.setattr(*{"counter": (state.failure_counter, "clear"), "account": (state.user_repository, "get_by_id"),
                                  "links": (state.password_reset_store, "revoke")}[broken], _down)
        with capture_logs() as logs:
            r = await c.post(CHANGE, headers=auth, json=RIGHT)
        monkeypatch.undo()
    assert _error(r) == (503, "IDENTITY_BACKEND_UNAVAILABLE") and "was changed" not in r.text
    assert "synthetic-secret" not in r.text + repr(logs)
    assert (await state.user_repository.get_by_id(user.user_id)).password_hash == user.password_hash


async def test_mvp_226_a_guess_that_cannot_be_counted_is_an_outage_and_is_audited(monkeypatch):
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        auth = bearer((await login(c))["access_token"])
        spy = install_audit_spy(monkeypatch)
        monkeypatch.setattr(state.failure_counter, "incr", _down)
        assert _error(await c.post(CHANGE, headers=auth, json=BAD)) == (503, "IDENTITY_BACKEND_UNAVAILABLE")
    assert [(x["event_type"], x["details"]["reason_code"]) for x in spy.calls] == [(E.AUTH_LOGIN_FAILED, "bad_password")]


@pytest.mark.parametrize("happens", ["changed", "suspended", "ended"])
async def test_mvp_226_an_account_that_changed_meanwhile_keeps_what_it_has(monkeypatch, happens):
    app, state = build_identity_app()
    user = await seed_user(state)
    replace = state.user_repository.replace_password_hash

    async def meanwhile(user_id, *, old_hash, new_hash):
        row = state.user_repository._users[user_id]
        if happens == "changed":
            row.password_hash = "another-hash"
        elif happens == "suspended":
            row.status = AccountStatus.SUSPENDED
        else:
            await state.user_repository.anonymize(user_id)
        return await replace(user_id, old_hash=old_hash, new_hash=new_hash)

    async with client_for(app) as c:
        tokens = await login(c)
        monkeypatch.setattr(state.user_repository, "replace_password_hash", meanwhile)
        spy = install_audit_spy(monkeypatch)
        assert _error(await c.post(CHANGE, headers=bearer(tokens["access_token"]), json=RIGHT)) == (400, "CHANGE_FAILED")
    # somebody had the token and the right password of this account: the trail has it, whatever the store said (WS-13.F5)
    row, = spy.calls
    assert (row["event_type"], row["outcome"], row["details"]["reason_code"]) == (
        E.AUTH_PASSWORD_CHANGED, O.ERROR, "password_change_unavailable")
    assert str(user.user_id) in str(row)
    assert state.user_repository._users[user.user_id].password_hash == {
        "changed": "another-hash", "suspended": user.password_hash, "ended": "DELETED"}[happens]


@pytest.mark.parametrize("current", ["", "x" * 1025, "\ud800"], ids=["empty", "too-long", "surrogate"])
async def test_mvp_226_a_password_that_nobody_can_have_is_no_guess(current):
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        auth = bearer((await login(c))["access_token"])
        r = await c.post(CHANGE, headers={**auth, "Content-Type": "application/json"},
                         content=json.dumps(RIGHT | {"current_password": current}))
    assert _error(r) == (422, "VALIDATION_ERROR")


async def test_mvp_226_a_user_with_a_second_factor_changes_the_password_without_a_code():
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        await seed_totp(state, user)
        assert (await c.post(CHANGE, headers=bearer(tokens["access_token"]), json=RIGHT)).status_code == 204
    assert await state.mfa_service.has_confirmed_factor(user.user_id)


# --- Reset links (WS-08.18) ---


async def test_mvp_226_a_change_ends_the_reset_links_that_are_out():
    app, state = build_identity_app()
    await seed_user(state)
    await seed_user(state, email="bob@example.com")
    async with client_for(app) as c:
        for email in ("alice@example.com", "bob@example.com"):
            await c.post("/api/v1/auth/password/forgot", json={"email": email})
        old, foreign = (token for _email, token, _minutes in state.reset_mailer.sent)
        tokens = await login(c)
        assert (await c.post(CHANGE, headers=bearer(tokens["access_token"]), json=BAD)).status_code == 400
        assert (await c.post(CHANGE, headers=bearer(tokens["access_token"]), json=RIGHT)).status_code == 204
        answers = [await c.post("/api/v1/auth/password/reset", json={"token": token, "new_password": "Third-Horse-3"})
                   for token in (old, foreign)]
        assert [r.status_code for r in answers] == [400, 200]
        await login(c, password=NEW)


async def test_mvp_226_wrong_guesses_do_not_end_the_owners_reset_link():
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        thief = bearer((await login(c))["access_token"])
        await c.post("/api/v1/auth/password/forgot", json={"email": "alice@example.com"})
        await c.post(CHANGE, headers=thief, json=BAD)
        [(_email, token, _minutes)] = state.reset_mailer.sent
        assert (await c.post("/api/v1/auth/password/reset", json={"token": token, "new_password": NEW})).status_code == 200


# --- The count of the service's own statistics ---


async def test_mvp_226_every_password_change_is_in_the_statistics():
    app, identity = build_identity_app()
    state = ServiceState()
    for name, value in vars(identity).items():
        if name != "stats":
            setattr(state, name, value)
    app.state.service = state
    await seed_user(identity)
    async with client_for(app) as c:
        tokens = await login(c)
        assert (await c.post(CHANGE, headers=bearer(tokens["access_token"]), json=RIGHT)).status_code == 204
        assert state.stats["password_changes"] == 1
        await c.post(FORGOT, json={"email": "alice@example.com"})
        [(_email, token, _minutes)] = identity.reset_mailer.sent
        assert state.stats["password_changes"] == 1  # a link is no change yet
        for expected in (200, 400):  # the second use is refused and not counted
            assert (await c.post(RESET, json={"token": token, "new_password": "Third-Horse-9"})).status_code == expected
        assert state.stats["password_changes"] == 2
        state.user_service._stats["password_changes"] += 1  # as an account setup counts itself
    assert state.stats["password_changes"] == 3
