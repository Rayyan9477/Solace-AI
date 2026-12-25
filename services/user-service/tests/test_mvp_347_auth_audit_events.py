"""MVP-347: login, lockout, logout, refresh, revocation, password change, Google sign-in and deletion are audited."""
from __future__ import annotations

import asyncio
import inspect
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qs, urlsplit
from uuid import UUID, uuid4

import fakeredis.aioredis
import pytest
from fixtures import InMemoryErasureRequestRepository
from identity_testkit import (
    PASSWORD,
    RotationClock,
    bearer,
    build_identity_app,
    claims,
    client_for,
    enable_google_oauth,
    fake_codec,
    google_round_trip,
    google_sign_in,
    install_audit_spy,
    login,
    reauth_headers,
    redis_sessions,
    seed_user,
)
from structlog.testing import capture_logs

from solace_security import audit_runtime
from solace_security.audit import AuditEventType as E
from solace_security.audit import AuditOutcome as O
from solace_security.phi_codec import get_phi_codec
from src import auth as auth_module
from src.auth import (
    InMemoryRefreshRotationStore,
    RedisFailureCounter,
    SessionConfig,
    SessionManager,
)
from src.domain.value_objects import AccountStatus
from src.infrastructure.jwt_service import IdentityBackendUnavailable
from src.infrastructure.oauth_google import EmailNotVerified, GoogleIdentity
from src.infrastructure.repository import EntityNotFoundError

LOGIN = "/api/v1/auth/login"
REFRESH = "/api/v1/auth/refresh"
REAUTH = "/api/v1/auth/reauth"
LOGOUT = "/api/v1/auth/logout"
REVOKE = "/api/v1/auth/revoke-token"
CHANGE = "/api/v1/users/me/password"
ME = "/api/v1/users/me"
START = "/api/v1/auth/oauth/google/start"
CALLBACK = "/api/v1/auth/oauth/google/callback"
EXCHANGE = "/api/v1/auth/oauth/google/exchange"
LINK = "/api/v1/auth/oauth/google/link"
WRONG = "Wrong-Horse-1"
NEW = "Another-Horse-7"
LOCKOUT = (E.AUTH_LOCKOUT, O.FAILURE, "bad_password")  # the wrong password that locks


@pytest.fixture
def spy(monkeypatch):
    """The audit calls of a test. At the end: none holds personal data, and nothing in one would be redacted."""
    spy = install_audit_spy(monkeypatch)
    fake_codec(monkeypatch)
    yield spy
    for call in spy.calls:
        details = call["details"]
        assert audit_runtime.sanitize_details(details) == details, call
        assert set(details) <= {"sid", "amr", "mfa", "reason_code", "erasure_request_id", "stores", "count"}
        assert not any(secret in repr(call) for secret in ("@", "example.com", PASSWORD, WRONG, NEW, "eyJ")), call
        assert isinstance(call["outcome"], O) and call["actor_type"] == "user"


async def _down(*args: Any, **kwargs: Any) -> Any:
    raise ConnectionError("synthetic-secret")


def _rows(spy) -> list[tuple]:
    return [(c["event_type"], c["outcome"], c["details"].get("reason_code")) for c in spy.calls]


def _failed(reason: str, outcome: O = O.FAILURE) -> tuple:
    return E.AUTH_LOGIN_FAILED, outcome, reason


def _sid(tokens: dict) -> str:
    return claims(tokens["access_token"])["sid"]


def _error(response) -> tuple[int, str]:
    return response.status_code, response.json()["error"]["code"]


async def _set(state, user, **columns: Any) -> None:
    current = await state.user_repository.get_by_id(user.user_id)
    await state.user_repository.overwrite(current.model_copy(update=columns))


# --- The brief's cases ---


async def test_mvp_347_login_success_and_failures_are_audited(monkeypatch):
    spy = install_audit_spy(monkeypatch)
    fake_codec(monkeypatch)
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        await c.post(LOGIN, json={"email": "alice@example.com", "password": "Wrong-Horse-1"})
        await c.post(LOGIN, json={"email": "ghost@example.com", "password": PASSWORD})
        tokens = await login(c)
    assert spy.types() == [E.AUTH_LOGIN_FAILED, E.AUTH_LOGIN_FAILED, E.AUTH_LOGIN_SUCCEEDED]
    known, unknown, ok = spy.calls
    assert (known["subject_user_id"], known["details"]["reason_code"]) == (str(user.user_id), "bad_password")
    assert (unknown["actor_id"], unknown["resource_id"], unknown["details"]["reason_code"]) == (
        "anonymous", "emailhash:" + "h" * 64, "unknown_account")
    assert ok["details"] == {"amr": "pwd", "sid": claims(tokens["access_token"])["sid"], "mfa": False}
    assert "alice@example.com" not in repr(spy.calls) and "ghost@example.com" not in repr(spy.calls)
    assert PASSWORD not in repr(spy.calls)


async def test_mvp_347_lockout_session_and_account_events_are_audited(monkeypatch):
    spy = install_audit_spy(monkeypatch)
    fake_codec(monkeypatch)
    app, state = build_identity_app()
    await seed_user(state, email="bob@example.com")
    await seed_user(state)
    request_id = uuid4()

    async def delete_user(user_id, reason=None):  # WS-14.16 DeleteUserResult shape
        return SimpleNamespace(success=True, error=None, error_code=None, erasure_request_id=request_id)

    state.user_service.delete_user = delete_user
    async with client_for(app) as c:
        for _ in range(5):
            await c.post(LOGIN, json={"email": "bob@example.com", "password": "Wrong-Horse-1"})
        assert spy.types()[-2:] == [E.AUTH_LOGIN_FAILED, E.AUTH_LOCKOUT]
        tokens = await login(c)
        refreshed = (await c.post("/api/v1/auth/refresh", json={"refresh_token": tokens["refresh_token"]})).json()
        await c.post("/api/v1/auth/revoke-token", headers=bearer(tokens["access_token"]))
        await c.post("/api/v1/auth/logout", headers=bearer(refreshed["access_token"]))
        again = await login(c)
        await c.post("/api/v1/users/me/password", headers=bearer(again["access_token"]),
                     json={"current_password": PASSWORD, "new_password": "Another-Horse-7"})
        third = await login(c, password="Another-Horse-7")
        reauth = (await c.post("/api/v1/auth/reauth", headers=bearer(third["access_token"]),
                               json={"password": "Another-Horse-7", "purpose": "account_delete"})).json()
        await c.delete("/api/v1/users/me", headers={**bearer(third["access_token"]),
                                                     "X-Reauth-Token": reauth["reauth_token"]})
    tail = [t for t in spy.types() if t is not E.AUTH_LOGIN_SUCCEEDED][-5:]
    assert tail == [E.AUTH_TOKEN_REFRESHED, E.AUTH_TOKEN_REVOKED, E.AUTH_LOGOUT, E.AUTH_PASSWORD_CHANGED, E.ACCOUNT_DELETED]
    assert spy.calls[-1]["details"]["erasure_request_id"] == str(request_id)


async def test_mvp_347_refresh_reuse_and_google_sign_in_are_audited(monkeypatch):
    spy = install_audit_spy(monkeypatch)
    fake_codec(monkeypatch)
    clock = type("Clock", (), {"now": 0.0, "__call__": lambda self: self.now})()
    app, state = build_identity_app(rotation_store=InMemoryRefreshRotationStore(clock=clock))
    await seed_user(state)
    enable_google_oauth(state, identity=GoogleIdentity(provider_user_id="g-a", email="g@example.com", email_verified=True))
    async with client_for(app) as c:
        tokens = await login(c)
        await c.post("/api/v1/auth/refresh", json={"refresh_token": tokens["refresh_token"]})
        clock.now += 31
        await c.post("/api/v1/auth/refresh", json={"refresh_token": tokens["refresh_token"]})
        reuse = spy.calls[-1]
        code = parse_qs(urlsplit((await google_round_trip(c)).headers["location"]).query)["code"][0]
        await c.post("/api/v1/auth/oauth/google/exchange", json={"code": code})
    assert (reuse["event_type"], reuse["details"]["reason_code"]) == (E.AUTH_TOKEN_REVOKED, "refresh_reuse")
    assert spy.calls[-1]["event_type"] is E.AUTH_OAUTH_LOGIN and spy.calls[-1]["details"]["amr"] == "google"


# --- The row itself ---


async def test_mvp_347_the_row_of_a_session_and_of_an_account(spy):
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        await c.post(LOGIN, json={"email": "alice@example.com", "password": WRONG})
        tokens = await login(c)
    uid = str(user.user_id)
    assert spy.calls == [
        {"event_type": E.AUTH_LOGIN_FAILED, "actor_id": uid, "actor_type": "user", "action": f"POST {LOGIN}",
         "outcome": O.FAILURE, "resource_type": "account", "resource_id": None, "subject_user_id": uid,
         "details": {"reason_code": "bad_password"}},
        {"event_type": E.AUTH_LOGIN_SUCCEEDED, "actor_id": uid, "actor_type": "user", "action": f"POST {LOGIN}",
         "outcome": O.SUCCESS, "resource_type": "session", "resource_id": _sid(tokens), "subject_user_id": uid,
         "details": {"sid": _sid(tokens), "amr": "pwd", "mfa": False}},
    ]


async def test_mvp_347_an_unknown_address_is_hashed_for_this_purpose_only(monkeypatch):
    spy = install_audit_spy(monkeypatch)  # with the real codec
    app, _state = build_identity_app()
    async with client_for(app) as c:
        for typed in ("ghost@example.com", "  GHOST@Example.com ", "other@example.com"):
            assert (await c.post(LOGIN, json={"email": typed, "password": PASSWORD})).status_code == 401
    codec = get_phi_codec()
    first, second, other = (call["resource_id"] for call in spy.calls)
    assert first == second == "emailhash:" + codec.search_hash("ghost@example.com", purpose="auth_login_email")
    assert other not in (None, first)
    assert codec.search_hash("ghost@example.com", purpose="users.email") not in first
    assert {(c["resource_type"], c["subject_user_id"], c["actor_id"]) for c in spy.calls} == {("account", None, "anonymous")}


async def test_mvp_347_a_codec_that_fails_costs_only_the_hash(monkeypatch):
    spy = install_audit_spy(monkeypatch)

    def no_codec():
        raise RuntimeError("synthetic-secret")

    monkeypatch.setattr(auth_module, "get_phi_codec", no_codec)
    app, _state = build_identity_app()
    async with client_for(app) as c:
        with capture_logs() as logs:
            r = await c.post(LOGIN, json={"email": "ghost@example.com", "password": PASSWORD})
    assert _error(r) == (401, "INVALID_CREDENTIALS")
    (row,) = spy.calls
    assert (row["resource_id"], row["details"]) == (None, {"reason_code": "unknown_account"})
    assert "synthetic-secret" not in repr(logs) and "ghost@" not in repr(logs)
    assert [e["error_type"] for e in logs if e["event"] == "audit_email_hash_failed"] == ["RuntimeError"]


async def test_mvp_347_an_audit_that_raises_never_changes_an_answer(monkeypatch):
    fake_codec(monkeypatch)
    monkeypatch.setattr(audit_runtime, "audit", _down)
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        with capture_logs() as logs:
            bad = await c.post(LOGIN, json={"email": "alice@example.com", "password": WRONG})
            unknown = await c.post(LOGIN, json={"email": "ghost@example.com", "password": WRONG})
            tokens = await login(c)
            out = await c.post(LOGOUT, headers=bearer(tokens["access_token"]))
    assert [r.status_code for r in (bad, unknown, out)] == [401, 401, 204]
    assert [(e["error_type"], e["event_type"]) for e in logs if e["event"] == "auth_audit_failed"] == [
        ("ConnectionError", t) for t in ("auth_login_failed", "auth_login_failed", "auth_login_succeeded", "auth_logout")]
    assert "synthetic-secret" not in repr(logs)


async def test_mvp_347_the_extra_details_cannot_replace_the_events_own(spy):
    sid = uuid4()
    await auth_module.audit_auth_event(
        E.AUTH_LOGIN_FAILED, outcome=O.DENIED, action="POST /x", user_id=None, reason_code="mine", session_id=sid,
        amr=("pwd", "otp"), mfa=True, extra={"reason_code": "theirs", "sid": "theirs", "count": 2})
    assert spy.calls[0]["details"] == {"reason_code": "mine", "sid": str(sid), "amr": "pwd,otp", "mfa": True, "count": 2}


def _watched(app, note):
    """``app``, which calls ``note`` when an answer goes out."""

    async def watched(scope, receive, send):
        async def noted(message):
            if message["type"] == "http.response.start":
                note()
            await send(message)

        await app(scope, receive, noted)

    return watched


async def test_mvp_347_the_row_is_written_before_the_answer(monkeypatch):
    """A background task could lose it at a shutdown."""
    written: list[E] = []

    async def slow(event_type, **kwargs):
        await asyncio.sleep(0.05)
        written.append(event_type)

    fake_codec(monkeypatch)
    monkeypatch.setattr(audit_runtime, "audit", slow)
    app, state = build_identity_app()
    await seed_user(state)
    seen = []
    async with client_for(_watched(app, lambda: seen.append(len(written)))) as c:
        for _ in range(4):
            await c.post(LOGIN, json={"email": "alice@example.com", "password": WRONG})
        await c.post(LOGIN, json={"email": "ghost@example.com", "password": WRONG})
        await login(c)
    assert seen == [1, 2, 3, 4, 5, 6]


@pytest.mark.parametrize("who", ["known", "unknown", "link"])
async def test_mvp_347_no_wrong_password_waits_for_a_row_of_the_one_before(monkeypatch, who):
    """The rows share one chain. One row more for an account that gets locked would slow the next answer, and only that
    of an address that has an account."""
    chain, ahead, answered = asyncio.Lock(), [], []
    waiting = 0

    async def audit(event_type, **kwargs):
        nonlocal waiting
        ahead.append(waiting)
        waiting += 1
        async with chain:
            await asyncio.sleep(0.4)  # longer than a password check
        waiting -= 1

    fake_codec(monkeypatch)
    app, _state, _user = await _owner(linked=False)
    async with client_for(app) as plain, client_for(_watched(app, lambda: answered.append((len(ahead), waiting)))) as c:
        codes = [_query(await google_round_trip(plain))["link_code"] for _ in range(7)] if who == "link" else []
        monkeypatch.setattr(audit_runtime, "audit", audit)
        for attempt in range(7):
            if who == "link":
                r = await c.post(LINK, json={"link_code": codes[attempt], "password": WRONG})
            else:
                email = "owner@example.com" if who == "known" else "ghost@example.com"
                r = await c.post(LOGIN, json={"email": email, "password": WRONG})
            assert _error(r) == (401, "INVALID_CREDENTIALS")
    assert ahead == [0] * 7  # no row had to wait for another
    assert answered == [(n, 0) for n in range(1, 8)]  # one row for each answer, and written before it


def test_mvp_347_the_interface_other_tasks_use():
    parameters = inspect.signature(auth_module.audit_auth_event).parameters
    assert list(parameters) == ["event_type", "outcome", "action", "user_id", "reason_code", "session_id", "amr", "mfa",
                                "email_for_hash", "extra"]
    assert all(p.kind is p.KEYWORD_ONLY for name, p in parameters.items() if name != "event_type")


# --- Login ---


@pytest.mark.parametrize("change", [
    {"status": AccountStatus.SUSPENDED}, {"status": AccountStatus.INACTIVE},
    {"locked_until": datetime.now(UTC) + timedelta(minutes=30)},
], ids=["suspended", "inactive", "locked"])
async def test_mvp_347_a_blocked_account_is_one_row(spy, change):
    app, state = build_identity_app()
    user = await seed_user(state)
    await _set(state, user, **change)
    async with client_for(app) as c:
        for password in (PASSWORD, WRONG):
            assert (await c.post(LOGIN, json={"email": "alice@example.com", "password": password})).status_code == 401
    assert _rows(spy) == [_failed("account_unavailable", O.DENIED)] * 2
    assert {call["subject_user_id"] for call in spy.calls} == {str(user.user_id)}


async def test_mvp_347_an_unverified_address_is_refused_in_strict_and_let_in_elsewhere(spy, monkeypatch):
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "https://app.example")
    app, state = build_identity_app()
    await seed_user(state, status=AccountStatus.PENDING_VERIFICATION, verified=False)
    async with client_for(app) as c:
        await login(c)
        assert _rows(spy) == [(E.AUTH_LOGIN_SUCCEEDED, O.SUCCESS, None)]
        monkeypatch.setenv("USER_SERVICE_ENV", "production")
        assert (await c.post(LOGIN, json={"email": "alice@example.com", "password": PASSWORD})).status_code == 401
        assert (await c.post(LOGIN, json={"email": "alice@example.com", "password": WRONG})).status_code == 401
    assert _rows(spy)[1:] == [_failed("email_not_verified", O.DENIED), _failed("bad_password")]


async def test_mvp_347_the_failure_that_locks_writes_the_lockout_as_its_one_row(spy):
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        for _ in range(6):
            await c.post(LOGIN, json={"email": "alice@example.com", "password": WRONG})
    assert _rows(spy) == [*[_failed("bad_password")] * 4, LOCKOUT, _failed("account_unavailable", O.DENIED)]
    assert spy.calls[4]["subject_user_id"] == str(user.user_id) and spy.calls[4]["action"] == f"POST {LOGIN}"


@pytest.mark.parametrize("guard", ["counts", "counts-in-redis", "is-down", "is-missing"])
async def test_mvp_347_a_lock_under_parallel_guessing_is_one_lockout(spy, monkeypatch, guard):
    """All of them see the lock at the end. Without the counter a row too many is better than none."""
    monkeypatch.setattr(auth_module, "LOCKOUT_CLAIM_TIMEOUT_SECONDS", 20)  # a busy test machine is no outage
    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    app, state = build_identity_app(failure_counter=RedisFailureCounter(redis) if guard == "counts-in-redis" else None)
    user = await seed_user(state)
    if guard == "is-down":
        monkeypatch.setattr(state.failure_counter, "incr", _down)
    elif guard == "is-missing":
        state.step_up_guard = None
    body = {"email": "alice@example.com", "password": WRONG}
    async with client_for(app) as c:
        for lock in (1, 2):
            answers = await asyncio.gather(*(c.post(LOGIN, json=body) for _ in range(12)))
            assert {r.status_code for r in answers} == {401}
            lockouts = _rows(spy).count(LOCKOUT)
            assert len(spy.calls) == 12 * lock
            assert lockouts == lock if guard.startswith("counts") else lockouts >= lock
            await _set(state, user, locked_until=datetime.now(UTC) - timedelta(seconds=1))  # the lock is over
    if guard == "counts-in-redis":  # one key per lock, for the lock and a minute
        lives = [await redis.ttl(key) for key in await redis.keys("lockout_seen:*")]
        assert len(lives) == 2 and all(0 < seconds <= 31 * 60 for seconds in lives)


async def test_mvp_347_a_counter_that_hangs_delays_no_answer_and_no_lockout(spy, monkeypatch):
    async def hangs(*args: Any) -> int:
        return await asyncio.Event().wait()

    app, state = build_identity_app()
    await seed_user(state)
    monkeypatch.setattr(state.failure_counter, "incr", hangs)
    async with client_for(app) as c:
        for _ in range(5):
            r = await asyncio.wait_for(c.post(LOGIN, json={"email": "alice@example.com", "password": WRONG}), 20)
            assert _error(r) == (401, "INVALID_CREDENTIALS")
    assert _rows(spy) == [*[_failed("bad_password")] * 4, LOCKOUT]
    assert auth_module.LOCKOUT_CLAIM_TIMEOUT_SECONDS <= 0.1  # less than a password check, or the wait would show


async def test_mvp_347_a_lock_that_cannot_be_read_costs_only_its_row(spy, monkeypatch):
    app, state = build_identity_app()
    await seed_user(state)
    record = state.user_repository.record_login_failure

    async def then_down(*args, **kwargs):
        monkeypatch.setattr(state.user_repository, "get_by_id", _down)
        return await record(*args, **kwargs)

    monkeypatch.setattr(state.user_repository, "record_login_failure", then_down)
    async with client_for(app) as c:
        with capture_logs() as logs:
            r = await c.post(LOGIN, json={"email": "alice@example.com", "password": WRONG})
    assert _error(r) == (401, "INVALID_CREDENTIALS") and _rows(spy) == [_failed("bad_password")]
    assert "synthetic-secret" not in repr(logs)
    assert "lockout_recheck_failed" in [e["event"] for e in logs]


async def test_mvp_347_an_account_that_changes_during_the_login_leaves_a_row(spy, monkeypatch):
    """The three late refusals: another password, a lock at the success record, a suspension after the session."""
    app, state = build_identity_app()
    user = await seed_user(state)
    users, verify = state.user_repository, state.password_service.verify_password_async
    create = state.session_manager.create_session

    async def new_password(password, stored):
        result = await verify(password, stored)
        await _set(state, user, password_hash=state.password_service.hash_password(NEW))
        return result

    async def not_recorded(user_id):
        return False

    async def suspended(**kwargs):
        session = await create(**kwargs)
        await _set(state, user, status=AccountStatus.SUSPENDED)
        return session

    async with client_for(app) as c:
        for target, name, fault, password, reason in (
            (state.password_service, "verify_password_async", new_password, PASSWORD, _failed("bad_password")),
            (users, "record_login_success", not_recorded, NEW, _failed("account_unavailable", O.DENIED)),
            (state.session_manager, "create_session", suspended, NEW, _failed("account_unavailable", O.DENIED)),
        ):
            with monkeypatch.context() as patch:
                patch.setattr(target, name, fault)
                r = await c.post(LOGIN, json={"email": "alice@example.com", "password": password})
            assert _error(r) == (401, "INVALID_CREDENTIALS") and _rows(spy) == [reason]
            spy.calls.clear()


def _no_blacklist(state, monkeypatch) -> None:
    """The session record can be deleted, but its access tokens cannot be stopped: a revocation ends half way."""
    monkeypatch.setattr(state.token_blacklist, "revoke_session", _down)


async def _open_sessions(state, user) -> int:
    return len(await state.session_manager.get_user_sessions(user.user_id))


UNFINISHED = _failed("session_unavailable", O.ERROR)


async def test_mvp_347_the_right_password_leaves_a_row_when_no_session_can_be_made(spy, monkeypatch):
    """Its 503 tells a guesser that the password is right, so the trail must hold that guess too."""
    app, state = build_identity_app()
    user = await seed_user(state)

    def no_tokens(**kwargs):
        raise RuntimeError("synthetic-secret")

    async with client_for(app) as c:
        with monkeypatch.context() as patch:
            patch.setattr(state.session_manager, "create_session", _down)
            assert (await c.post(LOGIN, json={"email": "alice@example.com", "password": WRONG})).status_code == 401
            r = await c.post(LOGIN, json={"email": "alice@example.com", "password": PASSWORD})
            assert _error(r) == (503, "IDENTITY_BACKEND_UNAVAILABLE")
        assert _rows(spy) == [_failed("bad_password"), UNFINISHED]
        assert (spy.calls[1]["subject_user_id"], spy.calls[1]["action"]) == (str(user.user_id), f"POST {LOGIN}")
        assert spy.calls[1]["resource_type"] == "account"
        spy.calls.clear()
        with monkeypatch.context() as patch:  # the session is there, and no token names it
            patch.setattr(state.jwt_service, "generate_token_pair", no_tokens)
            with pytest.raises(RuntimeError):
                await c.post(LOGIN, json={"email": "alice@example.com", "password": PASSWORD})
        (session,) = await state.session_manager.get_user_sessions(user.user_id)
    assert _rows(spy) == [UNFINISHED] and spy.calls[0]["resource_id"] == str(session.session_id)


async def test_mvp_347_the_right_password_leaves_a_row_when_it_cannot_be_checked_again(spy, monkeypatch):
    app, state = build_identity_app()
    user = await seed_user(state)
    verify = state.password_service.verify_password_async

    async def once(password, stored):
        result = await verify(password, stored)
        await _set(state, user, password_hash=state.password_service.hash_password(PASSWORD))
        monkeypatch.setattr(state.password_service, "verify_password_async", _down)
        return result

    monkeypatch.setattr(state.password_service, "verify_password_async", once)
    async with client_for(app) as c:
        with pytest.raises(ConnectionError):
            await c.post(LOGIN, json={"email": "alice@example.com", "password": PASSWORD})
    assert _rows(spy) == [UNFINISHED]


# --- The session limit ---


PUSHED_OUT = E.AUTH_TOKEN_REVOKED, O.SUCCESS, "session_limit"


@pytest.fixture(params=["memory", "redis"])
def sessions(request):
    if request.param == "memory":
        return SessionManager(SessionConfig(secret_key="k" * 32))
    return redis_sessions(fakeredis.aioredis.FakeRedis(decode_responses=True))


async def test_mvp_347_a_session_pushed_out_by_a_new_login_leaves_a_row(spy, sessions):
    app, state = build_identity_app(session_manager=sessions)
    user = await seed_user(state, email="owner@example.com")
    await state.oauth_account_repository.link(user.user_id, "google", "g-own")
    enable_google_oauth(state, identity=_identity())
    async with client_for(app) as c:
        opened = [await login(c, email="owner@example.com") for _ in range(5)]
        assert {row[0] for row in _rows(spy)} == {E.AUTH_LOGIN_SUCCEEDED}
        await c.post(LOGOUT, headers=bearer(opened.pop(1)["access_token"]))  # makes room for one
        opened.append(await login(c, email="owner@example.com"))
        spy.calls.clear()
        opened.append(await login(c, email="owner@example.com"))
        google = (await google_sign_in(c)).json()
        gone = await c.post(REFRESH, json={"refresh_token": opened[0]["refresh_token"]})
    assert _error(gone) == (401, "SESSION_EXPIRED")
    assert _rows(spy) == [PUSHED_OUT, (E.AUTH_LOGIN_SUCCEEDED, O.SUCCESS, None),
                          PUSHED_OUT, (E.AUTH_OAUTH_LOGIN, O.SUCCESS, None)]
    assert [(c["resource_id"], c["action"]) for c in spy.calls] == [
        (_sid(opened[0]), f"POST {LOGIN}"), (_sid(opened[-1]), f"POST {LOGIN}"),
        (_sid(opened[1]), f"POST {EXCHANGE}"), (_sid(google), f"POST {EXCHANGE}")]
    assert {c["subject_user_id"] for c in spy.calls} == {str(user.user_id)}


async def test_mvp_347_parallel_logins_record_each_pushed_out_session_once(spy, monkeypatch):
    """Both logins see the same two sessions over the limit before either of them ends one."""
    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    sessions = redis_sessions(redis)
    app, state = build_identity_app(session_manager=sessions)
    user = await seed_user(state)
    async with client_for(app) as c:
        opened = {_sid(await login(c)) for _ in range(5)}
        spy.calls.clear()
        both_stored, both_read = asyncio.Barrier(2), asyncio.Barrier(2)
        listed, read = sessions._listed_sessions, redis.mget

        async def list_together(key):
            await both_stored.wait()
            return await listed(key)

        async def read_together(keys):
            records = await read(keys)
            await both_read.wait()
            return records

        with monkeypatch.context() as patch:
            patch.setattr(sessions, "_listed_sessions", list_together)
            patch.setattr(redis, "mget", read_together)
            opened |= {_sid(tokens) for tokens in await asyncio.wait_for(asyncio.gather(login(c), login(c)), 30)}
    live = {str(s.session_id) for s in await sessions.get_user_sessions(user.user_id)}
    ended = [c["resource_id"] for c, row in zip(spy.calls, _rows(spy), strict=True) if row == PUSHED_OUT]
    assert len(live) == 5 and sorted(ended) == sorted(opened - live)


async def test_mvp_347_a_session_that_timed_out_is_not_called_pushed_out(spy):
    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    app, state = build_identity_app(session_manager=redis_sessions(redis))
    await seed_user(state)
    async with client_for(app) as c:
        first = await login(c)
        await redis.delete(f"session:{_sid(first)}")  # its record expired
        for _ in range(5):
            await login(c)
    assert {row[0] for row in _rows(spy)} == {E.AUTH_LOGIN_SUCCEEDED}


async def test_mvp_347_a_limit_that_fails_half_way_leaves_both_rows(spy, monkeypatch):
    """Redis has ended the oldest session, and its reply is lost: 503."""
    sessions = redis_sessions(fakeredis.aioredis.FakeRedis(decode_responses=True))
    app, state = build_identity_app(session_manager=sessions)
    await seed_user(state)
    queue_end = sessions._queue_end

    def lose_the_reply(pipe, *args, **kwargs):
        queue_end(pipe, *args, **kwargs)
        execute = pipe.execute

        async def executed(*a, **k):
            await execute(*a, **k)
            raise ConnectionError("synthetic-secret")

        pipe.execute = executed

    async with client_for(app) as c:
        first, *_ = [await login(c) for _ in range(5)]
        spy.calls.clear()
        monkeypatch.setattr(sessions, "_queue_end", lose_the_reply)
        r = await c.post(LOGIN, json={"email": "alice@example.com", "password": PASSWORD})
    assert _error(r) == (503, "IDENTITY_BACKEND_UNAVAILABLE")
    assert await sessions.get_session(UUID(_sid(first))) is None
    assert _rows(spy) == [(E.AUTH_TOKEN_REVOKED, O.ERROR, "session_limit"), UNFINISHED]
    assert spy.calls[0]["resource_id"] == _sid(first)


# --- Refresh ---


async def test_mvp_347_a_refresh_names_its_session_and_method(spy):
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        await c.post(REFRESH, json={"refresh_token": tokens["refresh_token"]})
    row = spy.calls[-1]
    assert (row["event_type"], row["subject_user_id"], row["resource_id"]) == (
        E.AUTH_TOKEN_REFRESHED, str(user.user_id), _sid(tokens))
    assert row["details"] == {"sid": _sid(tokens), "amr": "pwd", "mfa": False}


@pytest.mark.parametrize("amr,mfa", [(("google",), False), (("pwd", "otp"), True)], ids=["google", "second-factor"])
async def test_mvp_347_a_refresh_keeps_the_method_of_its_sign_in(spy, amr, mfa):
    app, state = build_identity_app()
    user = await seed_user(state)
    session = await state.session_manager.create_session(user=user)
    pair = state.jwt_service.generate_token_pair(
        user_id=user.user_id, email=user.email, role=user.role.value, session_id=session.session_id, amr=amr, mfa=mfa,
        not_after=state.session_manager.ends_at(session))
    async with client_for(app) as c:
        assert (await c.post(REFRESH, json={"refresh_token": pair.refresh_token})).status_code == 200
    assert _rows(spy) == [(E.AUTH_TOKEN_REFRESHED, O.SUCCESS, None)] and spy.calls[0]["action"] == f"POST {REFRESH}"
    assert spy.calls[0]["details"] == {"sid": str(session.session_id), "amr": ",".join(amr), "mfa": mfa}


@pytest.mark.parametrize("revoked_first", [False, True], ids=["used", "revoked"])
@pytest.mark.parametrize("store_down", [False, True], ids=["ended", "not-ended"])
async def test_mvp_347_a_reuse_is_recorded_whether_or_not_the_session_could_be_ended(
    spy, monkeypatch, revoked_first, store_down,
):
    clock = RotationClock()
    app, state = build_identity_app(rotation_store=InMemoryRefreshRotationStore(clock=clock))
    user = await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        if revoked_first:
            await c.post(REVOKE, headers=bearer(tokens["refresh_token"]))
        else:
            await c.post(REFRESH, json={"refresh_token": tokens["refresh_token"]})
            clock.now += 31
        spy.calls.clear()
        if store_down:
            monkeypatch.setattr(state.session_manager, "revoke_session", _down)
        r = await c.post(REFRESH, json={"refresh_token": tokens["refresh_token"]})
    assert _error(r) == ((503, "IDENTITY_BACKEND_UNAVAILABLE") if store_down else (401, "REFRESH_REUSED"))
    assert _rows(spy) == [(E.AUTH_TOKEN_REVOKED, O.ERROR if store_down else O.SUCCESS, "refresh_reuse")]
    assert (spy.calls[0]["subject_user_id"], spy.calls[0]["resource_id"]) == (str(user.user_id), _sid(tokens))
    assert spy.calls[0]["action"] == f"POST {REFRESH}"


@pytest.mark.parametrize("route", ["refresh", "reauth"])
async def test_mvp_347_a_session_ended_with_its_account_leaves_a_row(spy, route):
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        await _set(state, user, status=AccountStatus.SUSPENDED)
        spy.calls.clear()
        if route == "refresh":
            r = await c.post(REFRESH, json={"refresh_token": tokens["refresh_token"]})
        else:
            r = await c.post(REAUTH, headers=bearer(tokens["access_token"]), json={"password": PASSWORD})
    assert _error(r) == (401, "ACCOUNT_UNAVAILABLE")
    assert _rows(spy) == [(E.AUTH_TOKEN_REVOKED, O.SUCCESS, "account_unavailable")]
    assert (spy.calls[0]["resource_id"], spy.calls[0]["action"]) == (_sid(tokens), f"POST /api/v1/auth/{route}")


# --- Re-authentication ---


async def test_mvp_347_wrong_reauth_passwords_and_the_end_of_the_session_are_audited(spy):
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        spy.calls.clear()
        for _ in range(5):
            r = await c.post(REAUTH, headers=bearer(tokens["access_token"]), json={"password": WRONG})
    assert _error(r) == (401, "SESSION_REVOKED")
    assert _rows(spy) == [*[_failed("reauth_failed")] * 5, (E.AUTH_TOKEN_REVOKED, O.SUCCESS, "stepup_failures")]
    assert {(c["subject_user_id"], c["resource_id"]) for c in spy.calls} == {(str(user.user_id), _sid(tokens))}


async def test_mvp_347_a_wrong_reauth_password_is_recorded_without_the_counter(spy, monkeypatch):
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        spy.calls.clear()
        monkeypatch.setattr(state.failure_counter, "incr", _down)
        r = await c.post(REAUTH, headers=bearer(tokens["access_token"]), json={"password": WRONG})
    assert _error(r) == (503, "IDENTITY_BACKEND_UNAVAILABLE") and _rows(spy) == [_failed("reauth_failed")]


async def test_mvp_347_a_session_ended_half_way_by_wrong_passwords_leaves_a_row(spy, monkeypatch):
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        spy.calls.clear()
        _no_blacklist(state, monkeypatch)
        for _ in range(5):
            r = await c.post(REAUTH, headers=bearer(tokens["access_token"]), json={"password": WRONG})
    assert _error(r) == (503, "IDENTITY_BACKEND_UNAVAILABLE") and await _open_sessions(state, user) == 0
    assert _rows(spy) == [*[_failed("reauth_failed")] * 5, (E.AUTH_TOKEN_REVOKED, O.ERROR, "stepup_failures")]
    assert {(c["subject_user_id"], c["resource_id"], c["action"]) for c in spy.calls} == {
        (str(user.user_id), _sid(tokens), f"POST {REAUTH}")}


@pytest.mark.parametrize("session", ["old", "gone"])
async def test_mvp_347_a_google_sign_in_that_is_no_proof_any_more_leaves_a_row(spy, session):
    app, state, user = await _owner(linked=True)
    async with client_for(app) as c:
        tokens = (await google_sign_in(c)).json()
        assert (await c.post(REAUTH, headers=bearer(tokens["access_token"]), json={})).status_code == 200
        spy.calls.clear()
        stored = state.session_manager._sessions[UUID(_sid(tokens))]
        if session == "old":
            stored.created_at -= timedelta(minutes=6)
        else:
            stored.deactivate()
        r = await c.post(REAUTH, headers=bearer(tokens["access_token"]), json={"purpose": "account_delete"})
    assert _error(r) == (401, "REAUTH_REQUIRED") and _rows(spy) == [_failed("reauth_refused", O.DENIED)]
    assert (spy.calls[0]["subject_user_id"], spy.calls[0]["resource_id"], spy.calls[0]["action"]) == (
        str(user.user_id), _sid(tokens), f"POST {REAUTH}")


# --- Logout and revocation ---


async def test_mvp_347_a_logout_is_recorded_once_its_session_has_ended(spy, monkeypatch):
    async def token_store_down(token):
        raise IdentityBackendUnavailable("token_revocation", "ConnectionError")

    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        tokens, other = await login(c), await login(c)
        spy.calls.clear()
        with monkeypatch.context() as patch:
            patch.setattr(state.session_manager, "revoke_session", _down)
            assert (await c.post(LOGOUT, headers=bearer(tokens["access_token"]))).status_code == 503
        assert _rows(spy) == [(E.AUTH_LOGOUT, O.ERROR, None)]  # it may have ended half way
        spy.calls.clear()
        with monkeypatch.context() as patch:
            patch.setattr(state.jwt_service, "revoke_token", token_store_down)
            assert (await c.post(LOGOUT, headers=bearer(tokens["access_token"]))).status_code == 503
        assert (await c.post(LOGOUT, headers=bearer(other["access_token"]))).status_code == 204
    assert _rows(spy) == [(E.AUTH_LOGOUT, O.SUCCESS, None)] * 2
    assert [(c["subject_user_id"], c["resource_id"]) for c in spy.calls] == [
        (str(user.user_id), _sid(tokens)), (str(user.user_id), _sid(other))]


@pytest.mark.parametrize("names_its_session", [True, False], ids=["session", "every-session"])
async def test_mvp_347_a_logout_that_ends_half_way_leaves_a_row(spy, monkeypatch, names_its_session):
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        access = tokens["access_token"]
        if not names_its_session:
            old = {k: v for k, v in claims(access).items() if k != "sid"}
            access = state.jwt_service._sign(old)
        spy.calls.clear()
        _no_blacklist(state, monkeypatch)
        assert (await c.post(LOGOUT, headers=bearer(access))).status_code == 503
    assert await _open_sessions(state, user) == 0
    assert _rows(spy) == [(E.AUTH_LOGOUT, O.ERROR, None)] and spy.calls[0]["subject_user_id"] == str(user.user_id)
    assert spy.calls[0]["resource_id"] == (_sid(tokens) if names_its_session else None)


async def test_mvp_347_a_token_that_may_not_be_revoked_leaves_a_row(spy, monkeypatch):
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        spy.calls.clear()
        monkeypatch.setattr(state.token_blacklist, "add", _down)
        assert (await c.post(REVOKE, headers=bearer(tokens["access_token"]))).status_code == 503
        assert (await c.post(REVOKE, headers=bearer("no-token"))).status_code == 401
    assert _rows(spy) == [(E.AUTH_TOKEN_REVOKED, O.ERROR, "user_revoke")]
    assert (spy.calls[0]["actor_id"], spy.calls[0]["resource_id"]) == (str(user.user_id), _sid(tokens))


async def test_mvp_347_the_session_ends_before_its_row_is_written(monkeypatch):
    """An audit trail that is slow must not keep a session open."""
    app, state = build_identity_app()
    await seed_user(state)
    open_sessions = []

    async def audit(event_type, **kwargs):
        if event_type is not E.AUTH_LOGIN_SUCCEEDED:
            open_sessions.append(len(await state.session_manager.get_user_sessions(UUID(kwargs["actor_id"]))))

    monkeypatch.setattr(audit_runtime, "audit", audit)
    async with client_for(app) as c:
        await c.post(LOGOUT, headers=bearer((await login(c))["access_token"]))
        tokens = await login(c)
        await c.post(CHANGE, headers=bearer(tokens["access_token"]),
                     json={"current_password": PASSWORD, "new_password": NEW})
    assert open_sessions == [0, 0]


async def test_mvp_347_a_revoked_token_names_its_own_user_and_session(spy):
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        spy.calls.clear()
        assert (await c.post(REVOKE, headers=bearer(tokens["access_token"]))).status_code == 204
        assert (await c.post(REVOKE, headers=bearer("no-token"))).status_code == 401
    assert _rows(spy) == [(E.AUTH_TOKEN_REVOKED, O.SUCCESS, "user_revoke")]
    assert (spy.calls[0]["actor_id"], spy.calls[0]["resource_id"]) == (str(user.user_id), _sid(tokens))


@pytest.mark.parametrize("claim,rows", [
    ({"exp": datetime.now(UTC) - timedelta(minutes=1)}, []),  # nothing was revoked
    ({"sub": "service:x"}, [("anonymous", None)]),
    ({"sub": None, "sid": 7}, [("anonymous", None)]),
], ids=["expired", "no-user", "no-claims"])
async def test_mvp_347_a_token_with_odd_claims_is_revoked_as_before(spy, claim, rows):
    app, state = build_identity_app()
    now = datetime.now(UTC)
    token = state.jwt_service._sign({
        "type": "access", "jti": str(uuid4()), "iat": now - timedelta(minutes=2), "nbf": now - timedelta(minutes=2),
        "exp": now + timedelta(minutes=5), "iss": state.jwt_service.config.issuer,
        "aud": state.jwt_service.config.audience, **{k: v for k, v in claim.items() if v is not None}})
    async with client_for(app) as c:
        assert (await c.post(REVOKE, headers=bearer(token))).status_code == 204
    assert [(call["actor_id"], call["resource_id"]) for call in spy.calls] == rows


# --- Password change ---


async def test_mvp_347_a_password_change_is_recorded_also_when_the_devices_stay_logged_in(spy, monkeypatch):
    app, state = build_identity_app()
    user = await seed_user(state)
    body = {"current_password": PASSWORD, "new_password": NEW}
    async with client_for(app) as c:
        tokens = await login(c)
        spy.calls.clear()
        with monkeypatch.context() as patch:
            patch.setattr(state.session_manager, "revoke_all_user_sessions", _down)
            assert (await c.post(CHANGE, headers=bearer(tokens["access_token"]), json=body)).status_code == 503
        assert (await c.post(CHANGE, headers=bearer(tokens["access_token"]), json=body)).status_code == 204
    assert _rows(spy) == [(E.AUTH_PASSWORD_CHANGED, O.SUCCESS, None), (E.AUTH_PASSWORD_CHANGED, O.SUCCESS, "already_changed")]
    assert {(c["subject_user_id"], c["resource_id"]) for c in spy.calls} == {(str(user.user_id), _sid(tokens))}


async def test_mvp_347_a_wrong_current_password_is_a_failed_authentication(spy, monkeypatch):
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        spy.calls.clear()
        r = await c.post(CHANGE, headers=bearer(tokens["access_token"]),
                         json={"current_password": WRONG, "new_password": NEW})
        assert r.status_code == 400
        monkeypatch.setattr(state.user_repository, "replace_password_hash", _down)  # not a wrong password
        r = await c.post(CHANGE, headers=bearer(tokens["access_token"]),
                         json={"current_password": PASSWORD, "new_password": NEW})
        assert r.status_code == 400
    # The second may have changed the password (WS-13.F5).
    assert _rows(spy) == [_failed("bad_password"), (E.AUTH_PASSWORD_CHANGED, O.ERROR, "password_change_unavailable")]
    assert spy.calls[0]["action"] == f"POST {CHANGE}" and spy.calls[0]["resource_id"] == _sid(tokens)


# --- Deletion ---


def _result(**fields: Any) -> SimpleNamespace:
    return SimpleNamespace(**{"success": True, "error": None, "error_code": None, "erasure_request_id": None, **fields})


async def _delete(spy, state, app, result: SimpleNamespace):
    async def delete_user(user_id, reason=None):
        return result

    state.user_service.delete_user = delete_user
    async with client_for(app) as c:
        tokens = await login(c)
        headers = await reauth_headers(c, tokens)
        spy.calls.clear()
        return await c.delete(ME, headers=headers), tokens


async def test_mvp_347_the_service_and_the_route_record_the_same_request(spy):
    class Plane:
        async def publish(self, event, *, conn=None):
            return None

    app, state = build_identity_app()
    state.user_service._erasure_requests = InMemoryErasureRequestRepository()
    state.user_service._event_plane = Plane()
    user = await seed_user(state)
    async with client_for(app) as c:
        headers = await reauth_headers(c, await login(c))
        spy.calls.clear()
        r = await c.delete(ME, headers=headers)
    assert r.status_code == 202
    assert [(c["event_type"], c["outcome"], c["action"]) for c in spy.calls] == [
        (E.ACCOUNT_DELETED, O.SUCCESS, "delete_user"), (E.ACCOUNT_DELETED, O.SUCCESS, f"DELETE {ME}")]
    assert {c["details"]["erasure_request_id"] for c in spy.calls} == {r.json()["erasure_request_id"]}
    assert {(c["actor_id"], c["subject_user_id"]) for c in spy.calls} == {(str(user.user_id),) * 2}


async def test_mvp_347_a_deletion_without_a_request_has_no_id(spy):
    app, state = build_identity_app()
    await seed_user(state)
    r, tokens = await _delete(spy, state, app, _result())
    assert r.status_code == 202 and _rows(spy) == [(E.ACCOUNT_DELETED, O.SUCCESS, None)]
    assert spy.calls[0]["details"] == {"sid": _sid(tokens)}


async def test_mvp_347_sessions_that_outlive_their_account_leave_a_row(spy, monkeypatch):
    app, state = build_identity_app()
    await seed_user(state)
    monkeypatch.setattr(state.session_manager, "revoke_all_user_sessions", _down)
    r, _tokens = await _delete(spy, state, app, _result(erasure_request_id=uuid4()))
    assert r.status_code == 202
    assert _rows(spy) == [(E.AUTH_TOKEN_REVOKED, O.ERROR, "account_deleted"), (E.ACCOUNT_DELETED, O.SUCCESS, None)]


@pytest.mark.parametrize("gone,rows", [
    (False, []), (True, [(E.AUTH_TOKEN_REVOKED, O.SUCCESS, "account_deleted")]),
    (None, [(E.AUTH_TOKEN_REVOKED, O.SUCCESS, "deletion_unconfirmed")]),
], ids=["account-is-there", "account-is-gone", "nobody-knows"])
async def test_mvp_347_a_failed_deletion_records_only_the_sessions_it_ended(spy, gone, rows):
    app, state = build_identity_app()
    user = await seed_user(state)

    async def delete_user(user_id, reason=None):
        if gone:
            await state.user_repository.delete(user.user_id)
        elif gone is None:
            state.user_repository.get_by_id = _down
        return _result(success=False, error_code="DELETE_FAILED")

    async with client_for(app) as c:
        headers = await reauth_headers(c, await login(c))
        spy.calls.clear()
        state.user_service.delete_user = delete_user
        assert _error(await c.delete(ME, headers=headers)) == (503, "ERASURE_INCOMPLETE")
    assert _rows(spy) == rows


async def test_mvp_347_a_refused_confirmation_of_a_deletion_leaves_a_row(spy):
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        good = await reauth_headers(c, tokens)
        other = await reauth_headers(c, tokens, purpose="sensitive")
        claim = claims(good["X-Reauth-Token"])
        spy.calls.clear()
        assert (await c.delete(ME, headers=bearer(tokens["access_token"]))).status_code == 401  # none was sent
        assert spy.calls == []
        bad = {**good, "X-Reauth-Token": "forged"}
        await state.rotation_store.consume(claim["jti"], expires_at=datetime.now(UTC) + timedelta(minutes=5),
                                           child_jti=str(uuid4()))
        codes = [_error(await c.delete(ME, headers=h)) for h in (bad, good, other)]
    assert codes == [(401, "REAUTH_REQUIRED"), (401, "REAUTH_REQUIRED"), (403, "REAUTH_PURPOSE_MISMATCH")]
    assert _rows(spy) == [_failed("reauth_refused", O.DENIED)] * 3
    assert {(c["action"], c["actor_id"], c["resource_id"]) for c in spy.calls} == {
        (f"DELETE {ME}", str(user.user_id), _sid(tokens))}


# --- Google ---


def _identity(email: str = "owner@example.com") -> GoogleIdentity:
    return GoogleIdentity(provider_user_id="g-own", email=email, email_verified=True)


async def _owner(*, linked: bool, **fields: Any):
    app, state = build_identity_app()
    user = await seed_user(state, email="owner@example.com", **fields)
    if linked:
        await state.oauth_account_repository.link(user.user_id, "google", "g-own")
    enable_google_oauth(state, identity=_identity())
    return app, state, user


def _query(response) -> dict:
    return {k: v[0] for k, v in parse_qs(urlsplit(response.headers["location"]).query).items()}


async def test_mvp_347_a_google_login_is_one_row(spy):
    app, _state, user = await _owner(linked=True)
    async with client_for(app) as c:
        tokens = (await google_sign_in(c)).json()
    (row,) = spy.calls
    assert _rows(spy) == [(E.AUTH_OAUTH_LOGIN, O.SUCCESS, None)] and row["action"] == f"POST {EXCHANGE}"
    assert (row["subject_user_id"], row["resource_id"]) == (str(user.user_id), _sid(tokens))
    assert row["details"] == {"sid": _sid(tokens), "amr": "google", "mfa": False}


@pytest.mark.parametrize("when", ["before", "during"])
async def test_mvp_347_an_account_that_ended_before_the_exchange_leaves_a_row(spy, monkeypatch, when):
    app, state, user = await _owner(linked=True)
    create = state.session_manager.create_session

    async def suspended(**kwargs):
        session = await create(**kwargs)
        await _set(state, user, status=AccountStatus.SUSPENDED)
        return session

    async with client_for(app) as c:
        code = _query(await google_round_trip(c))["code"]
        if when == "before":
            await _set(state, user, status=AccountStatus.SUSPENDED)
        else:
            monkeypatch.setattr(state.session_manager, "create_session", suspended)
        assert _error(await c.post(EXCHANGE, json={"code": code})) == (401, "ACCOUNT_UNAVAILABLE")
    assert _rows(spy) == [_failed("account_unavailable", O.DENIED)]
    assert (spy.calls[0]["subject_user_id"], spy.calls[0]["action"]) == (str(user.user_id), f"POST {EXCHANGE}")


@pytest.mark.parametrize("fault", ["account-read", "session", "recheck", "tokens"])
async def test_mvp_347_a_google_code_used_up_without_a_session_leaves_a_row(spy, monkeypatch, fault):
    app, state, user = await _owner(linked=True)
    create = state.session_manager.create_session
    opened = []

    async def then_down(**kwargs):
        opened.append(await create(**kwargs))
        monkeypatch.setattr(state.user_repository, "get_by_id", _down)
        return opened[0]

    def no_tokens(**kwargs):
        raise RuntimeError("synthetic-secret")

    async with client_for(app) as c:
        code = _query(await google_round_trip(c))["code"]
        for target, name, broken in {
            "account-read": [(state.user_repository, "get_by_id", _down)],
            "session": [(state.session_manager, "create_session", _down)],
            "recheck": [(state.session_manager, "create_session", then_down)],
            "tokens": [(state.jwt_service, "generate_token_pair", no_tokens)],
        }[fault]:
            monkeypatch.setattr(target, name, broken)
        if fault == "tokens":
            with pytest.raises(RuntimeError):
                await c.post(EXCHANGE, json={"code": code})
        else:
            assert _error(await c.post(EXCHANGE, json={"code": code})) == (503, "IDENTITY_BACKEND_UNAVAILABLE")
    assert _rows(spy) == [UNFINISHED]
    assert (spy.calls[0]["subject_user_id"], spy.calls[0]["action"]) == (str(user.user_id), f"POST {EXCHANGE}")
    if fault == "recheck":
        assert spy.calls[0]["resource_id"] == str(opened[0].session_id)


async def _link(c, password: str = PASSWORD):
    query = _query(await google_round_trip(c))
    assert query["error"] == "account_link_required"
    return await c.post(LINK, json={"link_code": query["link_code"], "password": password})


def _of_link(spy) -> list[tuple]:
    """The rows of /link, without those of the callbacks before it."""
    return [row for row, call in zip(_rows(spy), spy.calls, strict=True) if call["action"] == f"POST {LINK}"]


async def test_mvp_347_a_link_and_its_wrong_passwords_are_audited(spy):
    app, state, user = await _owner(linked=False)
    async with client_for(app) as c:
        assert (await _link(c, WRONG)).status_code == 401
        tokens = (await _link(c)).json()
    assert _of_link(spy) == [_failed("bad_password"), (E.AUTH_OAUTH_LOGIN, O.SUCCESS, "account_linked")]
    assert spy.calls[-1]["details"] == {"reason_code": "account_linked", "sid": _sid(tokens), "amr": "google", "mfa": False}
    assert {call["subject_user_id"] for call in spy.calls} == {str(user.user_id)}


async def test_mvp_347_wrong_link_passwords_lock_the_account_and_leave_the_lockout(spy):
    app, _state, _user = await _owner(linked=False)
    async with client_for(app) as c:
        for _ in range(6):
            assert (await _link(c, WRONG)).status_code == 401
    assert _of_link(spy) == [*[_failed("bad_password")] * 4, LOCKOUT, _failed("account_unavailable", O.DENIED)]


async def test_mvp_347_every_other_refusal_of_a_link_leaves_a_row(spy, monkeypatch):
    app, state, user = await _owner(linked=False)
    verify, accounts = state.password_service.verify_password_async, state.oauth_account_repository

    async def new_password(password, stored):
        result = await verify(password, stored)
        await _set(state, user, password_hash=state.password_service.hash_password(NEW))
        return result

    async def not_recorded(user_id):
        return False

    async def gone(user_id, *args, **kwargs):
        raise EntityNotFoundError("User", user_id)

    async with client_for(app) as c:
        for target, name, fault, password, row in (
            (state.password_service, "verify_password_async", new_password, PASSWORD, _failed("bad_password")),
            (state.user_repository, "record_login_success", not_recorded, NEW, _failed("account_unavailable", O.DENIED)),
            (accounts, "link", gone, NEW, _failed("account_unavailable", O.DENIED)),
        ):
            spy.calls.clear()
            with monkeypatch.context() as patch:
                patch.setattr(target, name, fault)
                assert _error(await _link(c, password)) == (401, "INVALID_CREDENTIALS")
            assert _of_link(spy) == [row]
        spy.calls.clear()
        query = _query(await google_round_trip(c))
        stranger = await seed_user(state, email="stranger@example.com")
        await accounts.link(stranger.user_id, "google", "g-own")
        r = await c.post(LINK, json={"link_code": query["link_code"], "password": NEW})
    assert _error(r) == (409, "OAUTH_SUBJECT_LINKED") and _of_link(spy) == [_failed("oauth_subject_linked", O.DENIED)]


async def test_mvp_347_a_link_that_stays_without_a_login_leaves_a_row(spy, monkeypatch):
    """The link is stored for good, so it must be on record although no session began."""
    linked = (E.AUTH_OAUTH_LOGIN, O.PARTIAL, "account_linked")

    async def suspend_first(state, user):
        create = state.session_manager.create_session

        async def suspended(**kwargs):
            session = await create(**kwargs)
            await _set(state, user, status=AccountStatus.SUSPENDED)
            return session

        state.session_manager.create_session = suspended

    async def no_session(state, user):
        state.session_manager.create_session = _down

    async def not_verified(state, user):
        await _set(state, user, email_verified=False)
        state.user_repository.mark_email_verified = _down

    for fault, status, rows in (
        (suspend_first, 401, [_failed("account_unavailable", O.DENIED), linked]),
        (no_session, 503, [linked, UNFINISHED]),
        (not_verified, 503, [linked, UNFINISHED]),
    ):
        app, state, user = await _owner(linked=False)
        await fault(state, user)
        spy.calls.clear()
        async with client_for(app) as c:
            assert (await _link(c)).status_code == status
        assert await state.oauth_account_repository.get_user_id("google", "g-own") == user.user_id
        assert _of_link(spy) == rows


async def test_mvp_347_a_link_that_was_not_stored_is_not_called_one(spy, monkeypatch):
    app, state, _user = await _owner(linked=False)
    monkeypatch.setattr(state.oauth_account_repository, "link", _down)
    async with client_for(app) as c:
        assert (await _link(c)).status_code == 503
    assert _of_link(spy) == [UNFINISHED]  # the password was right


async def test_mvp_347_every_callback_that_ends_without_a_code_leaves_one_row(spy, monkeypatch):
    def unverified(*args, **kwargs):
        raise EmailNotVerified("synthetic")

    def forged(*args, **kwargs):
        raise ValueError("synthetic-secret")

    async def answer(app) -> tuple[str, str | None]:
        spy.calls.clear()
        async with client_for(app) as c:
            error = _query(await google_round_trip(c))["error"]
        (call,) = spy.calls
        assert call["action"] == f"GET {CALLBACK}" and _rows(spy) == [_failed(error, O.DENIED)]
        return error, call["subject_user_id"]

    app, state, user = await _owner(linked=False)
    assert await answer(app) == ("account_link_required", str(user.user_id))
    for verifier, error in ((unverified, "email_not_verified"), (forged, "oauth_failed")):
        state.oauth_id_token_verifier = verifier
        assert await answer(app) == (error, None)

    app, state, user = await _owner(linked=True)
    await _set(state, user, status=AccountStatus.SUSPENDED)
    assert await answer(app) == ("account_unavailable", str(user.user_id))
    await state.user_repository.anonymize(user.user_id)
    assert await answer(app) == ("account_unavailable", str(user.user_id))

    async def gone(user_id):
        raise EntityNotFoundError("User", user_id)

    app, state, user = await _owner(linked=True, verified=False, status=AccountStatus.PENDING_VERIFICATION)
    monkeypatch.setattr(state.user_repository, "mark_email_verified", gone)
    assert await answer(app) == ("account_unavailable", str(user.user_id))


async def test_mvp_347_a_cancelled_consent_is_no_failure(spy):
    app, _state, _user = await _owner(linked=True)
    async with client_for(app) as c:
        start = await c.get(START, params={"redirect_uri": "https://app.example/done"})
        state = _query(start)["state"]
        r = await c.get(CALLBACK, params={"state": state, "error": "access_denied"})
    assert _query(r)["error"] == "oauth_failed" and spy.calls == []


async def test_mvp_347_refused_steps_of_a_google_sign_in_are_anonymous_rows(spy):
    app, _state, _user = await _owner(linked=True)
    async with client_for(app) as c:
        assert (await c.get(START, params={"redirect_uri": "https://evil.example.net/x"})).status_code == 400
        assert (await c.get(CALLBACK, params={"state": "synthetic-state", "code": "x"})).status_code == 400
        assert (await c.post(EXCHANGE, json={"code": "synthetic-code"})).status_code == 400
        assert (await c.post(LINK, json={"link_code": "synthetic-code", "password": PASSWORD})).status_code == 400
    assert [(call["action"], *row[1:]) for call, row in zip(spy.calls, _rows(spy), strict=True)] == [
        (f"GET {START}", O.DENIED, "oauth_redirect_refused"), (f"GET {CALLBACK}", O.DENIED, "oauth_state_mismatch"),
        (f"POST {EXCHANGE}", O.DENIED, "oauth_code_refused"), (f"POST {LINK}", O.DENIED, "oauth_code_refused")]
    assert {(c["event_type"], c["actor_id"], c["resource_id"]) for c in spy.calls} == {
        (E.AUTH_LOGIN_FAILED, "anonymous", None)}
    assert "synthetic-" not in repr(spy.calls) and "evil" not in repr(spy.calls)
