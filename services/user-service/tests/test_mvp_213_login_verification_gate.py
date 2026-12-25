"""MVP-213 / MVP-219: strict environments refuse unverified logins, and a lock always holds.

Also the emailed-link form of verify-email, and that no identity answer or log carries exception text."""
from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import jwt
import pytest
from identity_testkit import (
    PASSWORD,
    SECRET,
    RotationClock,
    bearer,
    build_identity_app,
    build_identity_state,
    client_for,
    login,
    seed_user,
)
from structlog.testing import capture_logs

from src.auth import InMemoryRefreshRotationStore
from src.domain.value_objects import AccountStatus
from src.infrastructure.jwt_service import TokenType
from src.infrastructure.password_service import PasswordConfig, PasswordService

LOGIN = "/api/v1/auth/login"
VERIFY = "/api/v1/auth/verify-email"
REFRESH = "/api/v1/auth/refresh"
PENDING = {"email": "pending@example.com", "status": AccountStatus.PENDING_VERIFICATION, "verified": False}
RIGHT = {"email": "pending@example.com", "password": PASSWORD}
STRICT = [("staging", None), ("production", None), ("development", "staging"), ("development", "production")]


@pytest.fixture
def environment(monkeypatch):
    """Set the bare ENVIRONMENT and the service's own; a strict app also needs its CORS origins."""

    def set_to(bare: str, own: str | None = None) -> None:
        monkeypatch.setenv("ENVIRONMENT", bare)
        monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "https://app.example.test")
        if own is None:
            monkeypatch.delenv("USER_SERVICE_ENV", raising=False)
        else:
            monkeypatch.setenv("USER_SERVICE_ENV", own)

    return set_to


def _future() -> datetime:
    return datetime.now(UTC) + timedelta(minutes=20)


# --- The verification gate ---


@pytest.mark.parametrize(("bare", "own"), STRICT)
async def test_mvp_213_unverified_account_cannot_log_in_in_strict_envs(environment, bare, own):
    environment(bare, own)
    app, state = build_identity_app()
    await seed_user(state, **PENDING)
    async with client_for(app) as c:
        r = await c.post(LOGIN, json=RIGHT)
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "INVALID_CREDENTIALS"  # it does not confirm the password (MVP-217)
    assert "access_token" not in r.text


async def test_mvp_213_the_gate_writes_nothing(environment):
    environment("staging")
    seeded = build_identity_state()
    user = await seed_user(seeded, **PENDING, login_attempts=2)
    # Another argon2 cost, so that a login that got past the gate would also migrate the hash.
    app, state = build_identity_app(
        user_repository=seeded.user_repository, user_service=seeded.user_service,
        password_service=PasswordService(PasswordConfig(argon2_time_cost=2, argon2_memory_cost=8192)))
    before = await state.user_repository.get_by_id(user.user_id)
    async with client_for(app) as c:
        r = await c.post(LOGIN, json=RIGHT)
    assert r.status_code == 401
    assert await state.user_repository.get_by_id(user.user_id) == before
    assert await state.session_manager.get_user_sessions(user.user_id) == [] and state.stats == {}


@pytest.mark.parametrize(("status", "verified"), [
    (AccountStatus.ACTIVE, False), (AccountStatus.PENDING_VERIFICATION, True)])
async def test_mvp_213_either_sign_of_a_missing_verification_is_enough_to_refuse(environment, status, verified):
    environment("production")
    app, state = build_identity_app()
    await seed_user(state, email="pending@example.com", status=status, verified=verified)
    async with client_for(app) as c:
        r = await c.post(LOGIN, json=RIGHT)
    assert r.status_code == 401 and r.json()["error"]["code"] == "INVALID_CREDENTIALS"


@pytest.mark.parametrize("env", ["staging", "production"])
async def test_mvp_213_wrong_password_on_unverified_account_is_a_counted_401(environment, env):
    environment(env)
    app, state = build_identity_app()
    user = await seed_user(state, **PENDING)
    async with client_for(app) as c:
        r = await c.post(LOGIN, json={"email": "pending@example.com", "password": "Wrong-Horse-1"})
    assert r.status_code == 401 and r.json()["error"]["code"] == "INVALID_CREDENTIALS"
    assert (await state.user_repository.get_by_id(user.user_id)).login_attempts == 1


async def test_mvp_213_development_keeps_unverified_login_for_local_work(environment):
    environment("development")
    app, state = build_identity_app()
    await seed_user(state, **PENDING)
    async with client_for(app) as c:
        r = await c.post(LOGIN, json=RIGHT)
    assert r.status_code == 200 and r.json()["access_token"]


@pytest.mark.parametrize("env", ["development", "production"])
async def test_mvp_219_locked_pending_account_gets_no_tokens_with_the_right_password(environment, env):
    environment(env)
    app, state = build_identity_app()
    await seed_user(state, **PENDING, login_attempts=5, locked_until=_future())
    async with client_for(app) as c:
        r = await c.post(LOGIN, json=RIGHT)
    assert r.status_code == 401 and r.json()["error"]["code"] == "INVALID_CREDENTIALS"
    assert "access_token" not in r.text


def _lock(user) -> None:
    user.login_attempts, user.locked_until = 5, _future()


def _suspend(user) -> None:
    user.status = AccountStatus.SUSPENDED


@pytest.mark.parametrize("change", [_lock, _suspend, lambda user: user.soft_delete()],
                         ids=["locked", "suspended", "deleted"])
async def test_mvp_213_the_gate_does_not_confirm_the_password_of_an_account_blocked_meanwhile(
        environment, monkeypatch, change):
    """Parallel guesses read the account before the lock; no answer may tell which one was right."""
    environment("staging")
    app, state = build_identity_app()
    user = await seed_user(state, **PENDING)
    read, stored, after = state.user_repository.get_by_email, state.user_repository._users[user.user_id], []

    async def read_then_change(email):
        found = await read(email)
        change(stored)
        after.append(stored.model_copy())
        return found

    monkeypatch.setattr(state.user_repository, "get_by_email", read_then_change)
    async with client_for(app) as c:
        r = await c.post(LOGIN, json=RIGHT)
    assert r.status_code == 401 and r.json()["error"]["code"] == "INVALID_CREDENTIALS"
    assert [stored] == after


async def test_mvp_213_the_gate_does_not_confirm_the_password_when_the_store_fails(environment, monkeypatch):
    """A wrong password is a 401 when the store fails, so the right one is too."""
    environment("staging")
    app, state = build_identity_app()
    await seed_user(state, **PENDING)

    async def broken(*args, **kwargs):
        raise RuntimeError("synthetic-secret")

    for name in ("get_by_id", "record_login_failure"):
        monkeypatch.setattr(state.user_repository, name, broken)
    # get_by_email of the in-memory store goes through get_by_id.
    found = next(iter(state.user_repository._users.values())).model_copy()

    async def get_by_email(email):
        return found

    monkeypatch.setattr(state.user_repository, "get_by_email", get_by_email)
    with capture_logs() as logs:
        async with client_for(app) as c:
            answers = [await c.post(LOGIN, json=RIGHT | {"password": p}) for p in (PASSWORD, "Wrong-Horse-1")]
    assert [(r.status_code, r.json()["error"]["code"]) for r in answers] == [(401, "INVALID_CREDENTIALS")] * 2
    assert "synthetic-secret" not in repr(logs)


@pytest.mark.parametrize("env", ["development", "production"])
async def test_mvp_213_every_refused_login_gives_the_same_answer(environment, env):
    """Unknown, wrong password and blocked accounts cannot be told apart; only the request id differs."""
    environment(env)
    app, state = build_identity_app()
    await seed_user(state, email="good@example.com")
    await seed_user(state, email="locked@example.com", login_attempts=5, locked_until=_future())
    await seed_user(state, email="suspended@example.com", status=AccountStatus.SUSPENDED, verified=False)
    await seed_user(state, email="inactive@example.com", status=AccountStatus.INACTIVE)
    attempts = [("nobody@example.com", PASSWORD), ("good@example.com", "Wrong-Horse-1"), ("locked@example.com", PASSWORD),
                ("suspended@example.com", PASSWORD), ("inactive@example.com", PASSWORD)]
    async with client_for(app) as c:
        answers = [await c.post(LOGIN, json={"email": email, "password": password}) for email, password in attempts]
    for r in answers:
        error = r.json()["error"]
        assert (r.status_code, error["code"], error["message"]) == (
            401, "INVALID_CREDENTIALS", "Invalid email or password")


@pytest.mark.parametrize("env", ["development", "production"])
@pytest.mark.parametrize("password", ["\ud800", "Correct-Horse-9\udfff", "", "p" * 1025],
                         ids=["surrogate", "right-and-surrogate", "empty", "long"])
async def test_mvp_213_an_unusable_password_gives_the_same_answer_for_every_address(environment, env, password):
    """The hasher cannot take a lone surrogate: it must be refused before the account is looked up."""
    environment(env)
    app, state = build_identity_app()
    await seed_user(state, email="good@example.com")
    await seed_user(state, **PENDING)
    await seed_user(state, email="locked@example.com", login_attempts=5, locked_until=_future())
    await seed_user(state, email="suspended@example.com", status=AccountStatus.SUSPENDED)
    await seed_user(state, email="inactive@example.com", status=AccountStatus.INACTIVE)
    addresses = [user.email for user in state.user_repository._users.values()] + ["nobody@example.com"]
    async with client_for(app) as c:
        answers = [await _post_login(c, email, password) for email in addresses]
    bodies = [{k: v for k, v in r.json()["error"].items() if k != "request_id"} for r in answers]
    assert [r.status_code for r in answers] == [422] * 6 and bodies == [bodies[0]] * 6
    assert bodies[0]["code"] == "VALIDATION_ERROR"


async def test_mvp_213_an_unusable_address_reaches_no_store(monkeypatch):
    app, state = build_identity_app()

    async def get_by_email(email):
        raise AssertionError("not reached")

    monkeypatch.setattr(state.user_repository, "get_by_email", get_by_email)
    async with client_for(app) as c:
        answers = [await _post_login(c, email, PASSWORD) for email in ("\ud800@example.com", "", "e" * 256)]
    assert [(r.status_code, r.json()["error"]["code"]) for r in answers] == [(422, "VALIDATION_ERROR")] * 3


async def _post_login(client, email: str, password: str):
    """Escaped JSON, because httpx cannot send a lone surrogate as UTF-8."""
    body = json.dumps({"email": email, "password": password})
    return await client.post(LOGIN, content=body, headers={"Content-Type": "application/json"})


# --- verify-email ---


async def test_mvp_213_verify_email_accepts_the_token_from_the_emailed_link():
    app, state = build_identity_app()
    uid = uuid4()
    seen: list[tuple] = []

    async def verify_email(user_id, token):  # spy with WS-14.6's signature verify_email(user_id: UUID | None, token)
        seen.append((user_id, token))
        return SimpleNamespace(success=token == "tok-123", error="internal detail", error_code="INVALID_TOKEN", user_id=uid)

    state.user_service.verify_email = verify_email
    async with client_for(app) as c:
        ok = await c.post(VERIFY, json={"token": "tok-123"})
        bad = await c.post(VERIFY, json={"token": "tok-999"})
        with_id = await c.post(VERIFY, json={"token": "tok-123", "user_id": str(uid)})
        legacy = await c.post(VERIFY, params={"user_id": str(uid), "token": "tok-123"})
    assert (ok.status_code, with_id.status_code, legacy.status_code) == (204, 204, 204)
    assert seen == [(None, "tok-123"), (None, "tok-999"), (uid, "tok-123"), (uid, "tok-123")]
    assert bad.status_code == 400 and bad.json()["error"]["code"] == "INVALID_VERIFICATION_TOKEN"
    assert "internal detail" not in bad.text


async def test_mvp_213_the_body_wins_over_the_query():
    app, state = build_identity_app()
    body_id, query_id = uuid4(), uuid4()
    seen: list[tuple] = []

    async def verify_email(user_id, token):
        seen.append((user_id, token))
        return SimpleNamespace(success=True, error=None, error_code=None, user_id=uuid4())

    state.user_service.verify_email = verify_email
    query = {"user_id": str(query_id), "token": "from-query"}
    async with client_for(app) as c:
        await c.post(VERIFY, json={"token": "from-body", "user_id": str(body_id)}, params=query)
        await c.post(VERIFY, json={"token": "from-body"}, params=query)
    assert seen == [(body_id, "from-body"), (query_id, "from-body")]


async def test_mvp_213_verify_email_without_a_usable_token_is_a_422_that_reaches_no_store():
    app, state = build_identity_app()

    async def verify_email(user_id, token):
        raise AssertionError("not reached")

    state.user_service.verify_email = verify_email
    long = "t" * 513
    async with client_for(app) as c:
        answers = [
            await c.post(VERIFY),
            await c.post(VERIFY, json={}),
            await c.post(VERIFY, params={"user_id": str(uuid4())}),
            await c.post(VERIFY, json={"token": ""}),
            await c.post(VERIFY, json={"token": long}),
            await c.post(VERIFY, params={"user_id": str(uuid4()), "token": long}),
            await c.post(VERIFY, json={"token": "tok-123", "user_id": "not-a-uuid"}),
        ]
    assert [(r.status_code, r.json()["error"]["code"]) for r in answers] == [(422, "VALIDATION_ERROR")] * 7
    assert all(long not in r.text for r in answers)


async def test_mvp_213_an_already_verified_address_is_a_400_not_a_failing_store():
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        r = await c.post(VERIFY, json={"token": "tok-123", "user_id": str(user.user_id)})
    assert (await state.user_service.verify_email(user.user_id, "tok-123")).error_code == "ALREADY_VERIFIED"
    assert r.status_code == 400 and r.json()["error"]["code"] == "INVALID_VERIFICATION_TOKEN"


async def test_mvp_213_a_failing_store_does_not_call_the_link_bad():
    app, state = build_identity_app()

    async def broken(*args, **kwargs):
        raise RuntimeError("synthetic store failure")

    state.account_token_repository.complete_email_verification = broken
    async with client_for(app) as c:
        r = await c.post(VERIFY, json={"token": "tok-123"})
    assert r.status_code == 503 and r.json()["error"]["code"] == "VERIFICATION_UNAVAILABLE"
    assert "synthetic" not in r.text


async def test_mvp_213_the_emailed_token_opens_the_strict_gate(environment):
    environment("staging")
    app, state = build_identity_app()
    user = await seed_user(state, **PENDING)
    token = await state.account_token_repository.issue(user.user_id, "email_verification", timedelta(hours=1))
    async with client_for(app) as c:
        assert (await c.post(LOGIN, json=RIGHT)).status_code == 401
        assert (await c.post(VERIFY, json={"token": token})).status_code == 204
        assert (await login(c, email="pending@example.com"))["access_token"]
        again = await c.post(VERIFY, json={"token": token})
    assert again.status_code == 400 and again.json()["error"]["code"] == "INVALID_VERIFICATION_TOKEN"


# --- No exception text in answers or logs ---


def _token_with_alg(alg: str, user_id: object) -> str:
    """An unsigned token whose header names ``alg``: anyone can write one."""
    claims = {"user_id": str(user_id), "type": TokenType.REFRESH.value, "jti": "j-1"}
    signed = jwt.encode(claims, SECRET, algorithm="HS256")
    header = jwt.utils.base64url_encode(f'{{"alg": "{alg}", "typ": "JWT"}}'.encode()).decode()
    return ".".join([header, *signed.split(".")[1:]])


async def test_mvp_213_token_errors_never_quote_the_token():
    app, _ = build_identity_app()
    forged = _token_with_alg("attacker-text", uuid4())
    async with client_for(app) as c:
        refresh = await c.post(REFRESH, json={"refresh_token": forged})
        me = await c.post("/api/v1/auth/logout", headers=bearer(forged))
        header = await c.post("/api/v1/auth/revoke-token", headers={"Authorization": "attacker-text"})
    assert [r.status_code for r in (refresh, me, header)] == [401, 401, 401]
    assert all("attacker-text" not in r.text for r in (refresh, me, header))
    assert me.headers["WWW-Authenticate"] == header.headers["WWW-Authenticate"] == "Bearer"


async def test_mvp_213_an_expired_token_is_still_reported_as_expired():
    app, state = build_identity_app()
    user = await seed_user(state)
    state.jwt_service.config.access_token_expire_minutes = -1
    state.jwt_service.config.refresh_token_expire_days = -1
    pair = state.jwt_service.generate_token_pair(user.user_id, user.email, user.role.value)
    async with client_for(app) as c:
        refresh = await c.post(REFRESH, json={"refresh_token": pair.refresh_token})
        me = await c.post("/api/v1/auth/logout", headers=bearer(pair.access_token))
    assert [(r.status_code, r.json()["error"]["message"]) for r in (refresh, me)] == [(401, "Token has expired")] * 2


async def test_mvp_213_a_forged_token_cannot_end_another_users_sessions():
    """The reuse check must not match on text the caller controls."""
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        await login(c)
        r = await c.post(REFRESH, json={"refresh_token": _token_with_alg("revoke", user.user_id)})
    assert r.status_code == 401
    assert len(await state.session_manager.get_user_sessions(user.user_id)) == 1


async def test_mvp_213_identity_logs_carry_the_error_type_only(monkeypatch):
    clock = RotationClock()
    app, state = build_identity_app(rotation_store=InMemoryRefreshRotationStore(clock=clock))
    await seed_user(state)

    async def broken(*args, **kwargs):
        raise RuntimeError("synthetic-secret")

    def broken_settings(*args, **kwargs):
        raise RuntimeError("synthetic-secret")

    async with client_for(app) as c:
        first, second = await login(c), await login(c)
        await c.post(REFRESH, json={"refresh_token": first["refresh_token"]})
        with capture_logs() as logs:
            clock.now += 31  # past the grace of an exact retry
            monkeypatch.setattr(state.session_manager, "revoke_session", broken)
            assert (await c.post(REFRESH, json={"refresh_token": first["refresh_token"]})).status_code == 503
            monkeypatch.undo()
            monkeypatch.setattr(state.jwt_service, "revoke_token", broken)
            assert (await c.post("/api/v1/auth/logout", headers=bearer(second["access_token"]))).status_code == 204
            monkeypatch.setattr("solace_security.auth.AuthSettings", broken_settings)
            assert (await c.get("/.well-known/jwks.json")).json() == {"keys": []}
    events = {entry["event"]: entry for entry in logs}
    for name in ("refresh_family_revoke_failed", "logout_token_blacklist_failed", "jwks_unavailable"):
        assert events[name]["error_type"] == "RuntimeError"
    assert "synthetic-secret" not in repr(logs)
