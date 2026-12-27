"""WS-14.F6: a registration that the store did not confirm names its account, and a sign-in, a refresh or a revocation
that ends half way is in the audit trail."""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qs, urlsplit
from uuid import UUID

import httpx
import pyotp
import pytest
from identity_testkit import (
    PASSWORD,
    SECRET,
    bearer,
    build_identity_app,
    claims,
    enable_google_oauth,
    google_round_trip,
    install_audit_spy,
    login,
    seed_totp,
    seed_user,
)
from structlog.testing import capture_logs

from solace_security import audit_runtime
from solace_security import middleware as mw
from solace_security.audit import AuditEventType as E
from solace_security.audit import AuditOutcome as O
from solace_security.auth import AuthSettings, InMemoryTokenBlacklist, JWTManager
from src.domain.value_objects import UserRole
from src.infrastructure.oauth_google import GoogleIdentity

V1 = "/api/v1/auth"
REGISTER, LOGIN, REFRESH = f"{V1}/register", f"{V1}/login", f"{V1}/refresh"
REVOKE, EXCHANGE = f"{V1}/revoke-token", f"{V1}/oauth/google/exchange"
LINK, REAUTH, LOGOUT = f"{V1}/oauth/google/link", f"{V1}/reauth", f"{V1}/logout"
CHANGE_PASSWORD = "/api/v1/users/me/password"
FORGOT, RESET = f"{V1}/password/forgot", f"{V1}/password/reset"
VERIFY, NEW_CODES = f"{V1}/mfa/verify", f"{V1}/mfa/recovery-codes"
ENROLL, CONFIRM = f"{V1}/mfa/enroll/start", f"{V1}/mfa/enroll/confirm"
SECRET_TEXT = "synthetic text of the store"
ADDRESS = "alice@example.com"


@pytest.fixture
async def world(monkeypatch):
    manager = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=InMemoryTokenBlacklist())
    monkeypatch.setattr(mw, "_get_jwt_manager", lambda: manager)
    spy = install_audit_spy(monkeypatch)
    app, state = build_identity_app()
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="https://auth.example") as client:
        yield SimpleNamespace(app=app, state=state, users=state.user_repository, spy=spy, client=client)
    for call in spy.calls:
        assert audit_runtime.sanitize_details(call["details"]) == call["details"], call
        assert not any(text in repr(call) for text in ("@", "example.com", PASSWORD, SECRET_TEXT)), call


def _what(call: dict[str, Any]) -> tuple:
    return call["event_type"], call["outcome"], call["action"], call["details"].get("reason_code")


def _rows(spy) -> list[tuple]:
    return [_what(call) for call in spy.calls]


def _names_only_the_account(call: dict[str, Any], user_id: UUID | str) -> None:
    """A row of this task: the account, and no session or token."""
    assert (call["actor_type"], call["actor_id"], call["subject_user_id"]) == ("user", str(user_id), str(user_id))
    assert (call["resource_type"], call["resource_id"]) == ("account", None)
    assert set(call["details"]) == {"reason_code"}


def _stalls(monkeypatch, store: Any, method: str, *, after: bool = True, reached: asyncio.Event | None = None,
            ) -> asyncio.Event:
    """``method`` does its work (``after``) or nothing, sets the event and does not return."""
    original, reached = getattr(store, method), reached or asyncio.Event()

    async def stalls(*args: Any, **kwargs: Any) -> Any:
        if after:
            await original(*args, **kwargs)
        reached.set()
        await asyncio.sleep(30)

    monkeypatch.setattr(store, method, stalls)
    return reached


def _raises(monkeypatch, store: Any, method: str, *, after: bool = True) -> None:
    """``method`` does its work (``after``) or nothing, and the connection is lost."""
    original = getattr(store, method)

    async def lost(*args: Any, **kwargs: Any) -> Any:
        if after:
            await original(*args, **kwargs)
        raise ConnectionError(SECRET_TEXT)

    monkeypatch.setattr(store, method, lost)


def _stalls_the_row(monkeypatch, spy, event_type: E) -> asyncio.Event:
    """The write of the first row of ``event_type`` is kept by the spy, sets the event and goes on for a while."""
    reached = asyncio.Event()

    async def audit(kind: E, **kwargs: Any) -> None:
        await spy(kind, **kwargs)
        if kind is event_type and not reached.is_set():
            reached.set()
            await asyncio.sleep(30)

    monkeypatch.setattr(audit_runtime, "audit", audit)
    return reached


async def _cancelled_at(reached: asyncio.Event, request: Any) -> None:
    task = asyncio.create_task(request)
    await asyncio.wait_for(reached.wait(), 10)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 5)


# --- Registration ---------------------------------------------------------------------------------------------------------


def _register(world, email: str = ADDRESS):
    return world.client.post(REGISTER, json={"email": email, "password": PASSWORD, "display_name": "Test User"})


async def test_an_unconfirmed_registration_names_its_account(world, monkeypatch) -> None:
    _raises(monkeypatch, world.users, "save_with_preferences")
    response = await _register(world)
    assert (response.status_code, response.json()["error"]["code"]) == (503, "REGISTRATION_UNAVAILABLE")
    stored = await world.users.get_by_email(ADDRESS)
    [call] = world.spy.calls
    assert _what(call) == (E.SECURITY_EVENT, O.ERROR, f"POST {REGISTER}", "registration_unavailable")
    _names_only_the_account(call, stored.user_id)


async def test_an_unconfirmed_registration_answers_a_known_address_as_a_new_one(world, monkeypatch) -> None:
    known = await seed_user(world.state)
    _raises(monkeypatch, world.users, "save_with_preferences", after=False)
    first, second = await _register(world), await _register(world, "new@example.com")
    assert (first.status_code, second.status_code) == (503, 503)
    assert [(r.json()["error"]["code"], r.json()["error"]["message"]) for r in (first, second)] == [
        (first.json()["error"]["code"], first.json()["error"]["message"])] * 2
    named = [call["subject_user_id"] for call in world.spy.calls]
    assert len(named) == 2 and None not in named and str(known.user_id) not in named


# --- Password login and Google exchange -----------------------------------------------------------------------------------


ROUTES = {"login": LOGIN, "exchange": EXCHANGE, "verify": VERIFY, "enroll": CONFIRM}


async def _sign_in(world, route: str) -> SimpleNamespace:
    """A sign-in that is one request from its session: its request, its account, its action, and the rows that it has
    before that of the sign-in."""
    identity = GoogleIdentity(provider_user_id="google-sub-1", email=ADDRESS, email_verified=True, name="Test User")
    if route == "login":
        user = await seed_user(world.state)

        def send():
            return world.client.post(LOGIN, json={"email": ADDRESS, "password": PASSWORD})
    elif route == "verify":
        user = await seed_user(world.state)
        secret = await seed_totp(world.state, user)
        token = (await login(world.client))["mfa_token"]

        def send():
            return world.client.post(VERIFY, json={"mfa_token": token, "code": pyotp.TOTP(secret).now()})
    elif route == "enroll":
        user = await seed_user(world.state, role=UserRole.CLINICIAN)
        headers = bearer((await login(world.client))["enrollment_token"])
        secret = (await world.client.post(ENROLL, headers=headers)).json()["secret"]

        def send():
            return world.client.post(CONFIRM, headers=headers, json={"code": pyotp.TOTP(secret).now()})
    else:
        enable_google_oauth(world.state, identity=identity)
        callback = await google_round_trip(world.client)
        code = parse_qs(urlsplit(callback.headers["location"]).query)["code"][0]
        user = await world.users.get_by_email(ADDRESS)

        def send():
            return world.client.post(EXCHANGE, json={"code": code})
    world.spy.calls.clear()
    action = f"POST {ROUTES[route]}"
    before = [(E.AUTH_MFA_ENROLLED, O.SUCCESS, action, None)] if route == "enroll" else []
    return SimpleNamespace(send=send, user=user, action=action, before=before)


# The steps between the right credential and the tokens at which the store has a session, or may have one.
AFTER_THE_SESSION = {
    "create": lambda w: (w.state.session_manager, "create_session", True),
    "create-unanswered": lambda w: (w.state.session_manager, "create_session", False),
    "recheck": lambda w: (w.users, "get_by_id", True),
    "consents": lambda w: (w.state.user_service, "get_consent_claim", False),
}


def _stall_after_the_session(world, monkeypatch, step: str) -> asyncio.Event:
    target, method, after = AFTER_THE_SESSION[step](world)
    if step == "recheck":  # the account is read before the session too
        create, reached = world.state.session_manager.create_session, asyncio.Event()

        async def then_stall(**kwargs: Any) -> Any:
            session = await create(**kwargs)

            async def stalls(user_id: UUID) -> Any:
                reached.set()
                await asyncio.sleep(30)

            monkeypatch.setattr(world.users, "get_by_id", stalls)
            return session

        monkeypatch.setattr(world.state.session_manager, "create_session", then_stall)
        return reached
    if step == "consents":  # its read has a time limit of its own, which must not end the wait first
        monkeypatch.setattr("src.auth.CONSENT_READ_TIMEOUT_SECONDS", 20.0)
    return _stalls(monkeypatch, target, method, after=after)


@pytest.mark.parametrize("step", list(AFTER_THE_SESSION))
@pytest.mark.parametrize("route", list(ROUTES))
async def test_a_sign_in_that_is_cancelled_after_its_session_leaves_one_row(world, monkeypatch, route, step) -> None:
    sign_in = await _sign_in(world, route)
    await _cancelled_at(_stall_after_the_session(world, monkeypatch, step), sign_in.send())
    *before, call = world.spy.calls
    assert [_what(row) for row in before] == sign_in.before
    assert _what(call) == (E.AUTH_LOGIN_FAILED, O.ERROR, sign_in.action, "cancelled")
    _names_only_the_account(call, sign_in.user.user_id)


@pytest.mark.parametrize(("route", "store", "method"), [
    ("login", "user_repository", "get_by_email"),
    ("login", "user_repository", "record_login_success"),
    ("exchange", "oauth_code_store", "take"),
    ("exchange", "user_repository", "get_by_id"),
    ("verify", "user_repository", "get_by_id"),
    ("verify", "mfa_repository", "advance_last_used_step"),
    ("verify", "rotation_store", "consume"),
    ("enroll", "rotation_store", "consume"),
])
async def test_a_sign_in_that_is_cancelled_before_its_session_leaves_no_row(world, monkeypatch, route, store, method) -> None:
    sign_in = await _sign_in(world, route)
    await _cancelled_at(_stalls(monkeypatch, getattr(world.state, store), method), sign_in.send())
    assert _rows(world.spy) == sign_in.before


@pytest.mark.parametrize("route", list(ROUTES))
async def test_a_sign_in_that_is_cancelled_during_its_row_has_no_second_one(world, monkeypatch, route) -> None:
    sign_in = await _sign_in(world, route)
    written = E.AUTH_OAUTH_LOGIN if route == "exchange" else E.AUTH_LOGIN_SUCCEEDED
    await _cancelled_at(_stalls_the_row(monkeypatch, world.spy, written), sign_in.send())
    assert _rows(world.spy) == [*sign_in.before, (written, O.SUCCESS, sign_in.action, None)]


@pytest.mark.parametrize("route", ["login", "exchange"])
@pytest.mark.parametrize("ends", ["while-asked", "during-its-row"])
async def test_a_sign_in_that_a_new_second_factor_stops_after_its_session_has_one_row(world, monkeypatch, route, ends) -> None:
    """The factor is turned on once the session exists (MVP-344); the request is cancelled at the second look, or while the
    row of its answer is written."""
    sign_in = await _sign_in(world, route)
    create, reached = world.state.session_manager.create_session, asyncio.Event()

    async def turned_on(**kwargs: Any) -> Any:
        session = await create(**kwargs)
        await seed_totp(world.state, sign_in.user)
        if ends == "while-asked":
            _stalls(monkeypatch, world.state.mfa_repository, "get_factor", reached=reached)
        return session

    monkeypatch.setattr(world.state.session_manager, "create_session", turned_on)
    written = E.AUTH_LOGIN_FAILED if route == "login" else E.AUTH_OAUTH_LOGIN
    if ends == "while-asked":
        await _cancelled_at(reached, sign_in.send())
        assert _rows(world.spy) == [(E.AUTH_LOGIN_FAILED, O.ERROR, sign_in.action, "cancelled")]
    else:
        await _cancelled_at(_stalls_the_row(monkeypatch, world.spy, written), sign_in.send())
        assert _rows(world.spy) == [(written, O.PARTIAL, sign_in.action, "mfa_required")]
    assert not await world.state.session_manager.get_user_sessions(sign_in.user.user_id)


@pytest.mark.parametrize("route", list(ROUTES))
async def test_a_refused_sign_in_that_is_cancelled_during_its_row_has_no_second_one(world, monkeypatch, route) -> None:
    """The account is suspended once the session exists, and the request is cancelled while the refusal is written."""
    sign_in = await _sign_in(world, route)
    create = world.state.session_manager.create_session

    async def suspended(**kwargs: Any) -> Any:
        session = await create(**kwargs)
        world.users._users[sign_in.user.user_id].status = sign_in.user.status.SUSPENDED
        return session

    monkeypatch.setattr(world.state.session_manager, "create_session", suspended)
    await _cancelled_at(_stalls_the_row(monkeypatch, world.spy, E.AUTH_LOGIN_FAILED), sign_in.send())
    assert _rows(world.spy) == [
        *sign_in.before, (E.AUTH_LOGIN_FAILED, O.DENIED, sign_in.action, "account_unavailable")]


async def test_a_wrong_password_after_the_check_that_is_cancelled_during_its_row_has_no_second_one(world, monkeypatch) -> None:
    sign_in = await _sign_in(world, "login")
    reads = world.users.get_by_id

    async def changed(user_id: UUID) -> Any:
        user = await reads(user_id)
        return user.model_copy(update={"password_hash": world.state.password_service.hash_password("Other-Horse-9")})

    monkeypatch.setattr(world.users, "get_by_id", changed)
    await _cancelled_at(_stalls_the_row(monkeypatch, world.spy, E.AUTH_LOGIN_FAILED), sign_in.send())
    assert _rows(world.spy) == [(E.AUTH_LOGIN_FAILED, O.FAILURE, sign_in.action, "bad_password")]


# --- A second factor and its recovery codes -------------------------------------------------------------------------------


async def _factor_change(world, change: str) -> SimpleNamespace:
    """A request that turns a factor on, in a sign-in or in a session, or replaces the recovery codes."""
    if change == "enroll":
        sign_in = await _sign_in(world, change)
        return SimpleNamespace(send=sign_in.send, user=sign_in.user, method="confirm_factor",
                               row=(E.AUTH_MFA_ENROLLED, f"POST {CONFIRM}"))
    user = await seed_user(world.state)
    headers = bearer((await login(world.client))["access_token"])
    path, method, event_type = CONFIRM, "confirm_factor", E.AUTH_MFA_ENROLLED
    if change == "session":
        secret = (await world.client.post(ENROLL, headers=headers)).json()["secret"]
    else:
        secret = await seed_totp(world.state, user)
        path, method, event_type = NEW_CODES, "replace_recovery_codes", E.SECURITY_EVENT
    world.spy.calls.clear()
    return SimpleNamespace(
        send=lambda: world.client.post(path, headers=headers, json={"code": pyotp.TOTP(secret).now()}),
        user=user, method=method, row=(event_type, f"POST {path}"))


FACTOR_CHANGES = ["enroll", "session", "codes"]


@pytest.mark.parametrize("after", [True, False])
@pytest.mark.parametrize("change", FACTOR_CHANGES)
async def test_a_change_of_a_second_factor_that_is_cancelled_leaves_one_row(world, monkeypatch, change, after) -> None:
    request = await _factor_change(world, change)
    await _cancelled_at(
        _stalls(monkeypatch, world.state.mfa_repository, request.method, after=after), request.send())
    [call] = world.spy.calls
    assert _what(call) == (request.row[0], O.ERROR, request.row[1], "cancelled")
    _names_only_the_account(call, request.user.user_id)


@pytest.mark.parametrize("change", FACTOR_CHANGES)
async def test_a_change_of_a_second_factor_that_is_cancelled_before_it_began_leaves_no_row(
    world, monkeypatch, change,
) -> None:
    request = await _factor_change(world, change)
    await _cancelled_at(_stalls(monkeypatch, world.state.mfa_repository, "get_factor"), request.send())
    assert world.spy.calls == []


@pytest.mark.parametrize("step", ["listing", "ending"])
async def test_a_new_factor_that_is_cancelled_while_it_ends_the_other_sessions_has_a_row_of_that(
    world, monkeypatch, step,
) -> None:
    request = await _factor_change(world, "session")
    await login(world.client)  # the other session
    world.spy.calls.clear()
    store, method = {"listing": (world.state.session_manager, "get_user_sessions"),
                     "ending": (world.state.session_revoker, "revoke_session")}[step]
    await _cancelled_at(_stalls(monkeypatch, store, method), request.send())
    assert _rows(world.spy) == [
        (E.AUTH_MFA_ENROLLED, O.SUCCESS, f"POST {CONFIRM}", None),
        *([(E.AUTH_TOKEN_REVOKED, O.ERROR, f"POST {CONFIRM}", "mfa_enrolled")] if step == "ending" else [])]


# --- Refresh --------------------------------------------------------------------------------------------------------------


async def _refresh(world) -> SimpleNamespace:
    user = await seed_user(world.state)
    tokens = await login(world.client)
    world.spy.calls.clear()
    return SimpleNamespace(
        send=lambda: world.client.post(REFRESH, json={"refresh_token": tokens["refresh_token"]}), user=user,
        sid=UUID(claims(tokens["refresh_token"])["sid"]), action=f"POST {REFRESH}")


@pytest.mark.parametrize(("store", "method", "after"), [
    ("session_manager", "update_activity", True),
    ("session_manager", "update_activity", False),
    ("rotation_store", "consume", True),
    ("rotation_store", "consume", False),
    ("user_service", "get_consent_claim", False),
])
async def test_a_refresh_that_is_cancelled_half_way_leaves_one_row(world, monkeypatch, store, method, after) -> None:
    refresh = await _refresh(world)
    monkeypatch.setattr("src.auth.CONSENT_READ_TIMEOUT_SECONDS", 20.0)
    await _cancelled_at(_stalls(monkeypatch, getattr(world.state, store), method, after=after), refresh.send())
    [call] = world.spy.calls
    assert _what(call) == (E.AUTH_TOKEN_REFRESHED, O.ERROR, refresh.action, "cancelled")
    _names_only_the_account(call, refresh.user.user_id)


@pytest.mark.parametrize(("store", "method"), [("session_manager", "get_session"), ("user_repository", "get_by_id")])
async def test_a_refresh_that_is_cancelled_before_it_did_anything_leaves_no_row(world, monkeypatch, store, method) -> None:
    refresh = await _refresh(world)
    await _cancelled_at(_stalls(monkeypatch, getattr(world.state, store), method), refresh.send())
    assert world.spy.calls == []


async def test_a_refresh_of_a_session_that_just_ended_leaves_no_row_when_cancelled(world, monkeypatch) -> None:
    refresh = await _refresh(world)

    async def ended(session_id: UUID) -> bool:
        return False

    monkeypatch.setattr(world.state.session_manager, "update_activity", ended)
    await _cancelled_at(_stalls(monkeypatch, world.state.session_revoker, "revoke_session"), refresh.send())
    assert world.spy.calls == []


async def test_a_refresh_that_is_cancelled_during_its_row_has_no_second_one(world, monkeypatch) -> None:
    refresh = await _refresh(world)
    await _cancelled_at(_stalls_the_row(monkeypatch, world.spy, E.AUTH_TOKEN_REFRESHED), refresh.send())
    assert _rows(world.spy) == [(E.AUTH_TOKEN_REFRESHED, O.SUCCESS, refresh.action, None)]


@pytest.mark.parametrize("ends", ["cancelled", "store-down"])
async def test_a_reused_token_whose_session_end_fails_keeps_its_one_row(world, monkeypatch, ends) -> None:
    refresh = await _refresh(world)
    assert (await refresh.send()).status_code == 200
    world.state.rotation_store._grace_seconds = -1  # the next use of the token is a reuse
    world.spy.calls.clear()
    if ends == "cancelled":
        await _cancelled_at(_stalls(monkeypatch, world.state.session_revoker, "revoke_session"), refresh.send())
    else:
        _raises(monkeypatch, world.state.token_blacklist, "revoke_session", after=False)
        assert (await refresh.send()).status_code == 503
    assert _rows(world.spy) == [(E.AUTH_TOKEN_REVOKED, O.ERROR, refresh.action, "refresh_reuse")]


@pytest.mark.parametrize(("store", "method", "after", "status"), [
    ("rotation_store", "consume", True, 503),
    ("rotation_store", "consume", False, 503),
    ("jwt_service", "generate_token_pair", False, 500),
])
async def test_a_refresh_that_fails_once_its_token_may_be_used_up_leaves_one_error_row(
    world, monkeypatch, store, method, after, status,
) -> None:
    refresh = await _refresh(world)
    if method == "generate_token_pair":
        def broken(**kwargs: Any) -> Any:
            raise RuntimeError(SECRET_TEXT)

        monkeypatch.setattr(world.state.jwt_service, method, broken)
    else:
        _raises(monkeypatch, getattr(world.state, store), method, after=after)
    assert (await refresh.send()).status_code == status
    [call] = world.spy.calls
    assert _what(call) == (E.AUTH_TOKEN_REFRESHED, O.ERROR, refresh.action, "refresh_unavailable")
    _names_only_the_account(call, refresh.user.user_id)


async def test_a_refresh_that_fails_before_its_token_is_used_keeps_no_row(world, monkeypatch) -> None:
    refresh = await _refresh(world)
    _raises(monkeypatch, world.state.session_manager, "update_activity", after=False)
    assert (await refresh.send()).status_code == 503
    assert world.spy.calls == []


# --- Revocation of a token ------------------------------------------------------------------------------------------------


async def _revoke(world) -> SimpleNamespace:
    user = await seed_user(world.state)
    headers = bearer((await login(world.client))["access_token"])
    world.spy.calls.clear()
    return SimpleNamespace(send=lambda: world.client.post(REVOKE, headers=headers), user=user)


@pytest.mark.parametrize("after", [True, False])
async def test_a_revocation_that_is_cancelled_leaves_one_row(world, monkeypatch, after) -> None:
    revoke = await _revoke(world)
    await _cancelled_at(_stalls(monkeypatch, world.state.token_blacklist, "add", after=after), revoke.send())
    [call] = world.spy.calls
    assert _what(call) == (E.AUTH_TOKEN_REVOKED, O.ERROR, f"POST {REVOKE}", "cancelled")
    _names_only_the_account(call, revoke.user.user_id)


async def test_a_revocation_that_is_cancelled_during_its_row_has_no_second_one(world, monkeypatch) -> None:
    revoke = await _revoke(world)
    await _cancelled_at(_stalls_the_row(monkeypatch, world.spy, E.AUTH_TOKEN_REVOKED), revoke.send())
    assert _rows(world.spy) == [(E.AUTH_TOKEN_REVOKED, O.SUCCESS, f"POST {REVOKE}", "user_revoke")]


# --- A trail that hangs ---------------------------------------------------------------------------------------------------

_ROW_LIMIT = 5.0  # of ``audit_runtime.audit``, which the caller of a row must not wait out
_ONE_WAIT, _TWO_WAITS = 2.0, 3.0  # a wait is one second long; the rest is for a busy machine


@pytest.fixture
async def trail(monkeypatch):
    """A trail whose store hangs, once ``hang`` was called: a row begins, and ends at the limit of ``audit``.

    ``begun`` has the rows and ``at`` the seconds from the cancellation (``since``) to the start of each.
    """
    release, waiting = asyncio.Event(), []
    state = SimpleNamespace(begun=[], at=[], since=None, first=asyncio.Event())

    async def hangs(event_type: E, **kwargs: Any) -> None:
        state.begun.append((event_type, kwargs["outcome"], kwargs["details"].get("reason_code")))
        state.at.append(0.0 if state.since is None else time.monotonic() - state.since)
        state.first.set()
        waiting.append(work := asyncio.ensure_future(release.wait()))
        await asyncio.wait({work}, timeout=_ROW_LIMIT)

    state.hang = lambda: monkeypatch.setattr(audit_runtime, "audit", hangs)
    yield state
    release.set()
    await asyncio.gather(*waiting)


async def _seconds_to_cancel(trail, reached: asyncio.Event, request: Any) -> float:
    """How long the request goes on once it is cancelled at ``reached``."""
    task = asyncio.create_task(request)
    await asyncio.wait_for(reached.wait(), 10)
    trail.since = time.monotonic()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    return time.monotonic() - trail.since


async def _live_sessions(world, user: Any, *, displaced: int) -> None:
    """Five live sessions, and a limit at which the next sign-in ends ``displaced`` of them."""
    for _ in range(5):
        await world.state.session_manager.create_session(user=user)
    world.state.session_manager._config.max_sessions_per_user = 6 - displaced


async def _sign_in_that_displaces(world, route: str, displaced: int) -> SimpleNamespace:
    if route != "link":
        sign_in = await _sign_in(world, route)
    else:
        user = await seed_user(world.state)
        enable_google_oauth(world.state, identity=GoogleIdentity(
            provider_user_id="google-sub-1", email=ADDRESS, email_verified=True, name="Test User"))
        callback = await google_round_trip(world.client)
        code = parse_qs(urlsplit(callback.headers["location"]).query)["link_code"][0]
        sign_in = SimpleNamespace(
            user=user, send=lambda: world.client.post(LINK, json={"link_code": code, "password": PASSWORD}))
    await _live_sessions(world, sign_in.user, displaced=displaced)
    return sign_in


DISPLACED = E.AUTH_TOKEN_REVOKED, O.ERROR, "session_limit"
LAST_ROW = {
    "login": (E.AUTH_LOGIN_FAILED, O.ERROR, "cancelled"),
    "exchange": (E.AUTH_LOGIN_FAILED, O.ERROR, "cancelled"),
    "verify": (E.AUTH_LOGIN_FAILED, O.ERROR, "cancelled"),
    "link": (E.AUTH_OAUTH_LOGIN, O.PARTIAL, "account_linked"),  # its own row for a link without a session (WS-13.F6)
}


async def test_a_trail_that_hangs_holds_a_cancelled_sign_in_back_a_second_at_most(world, monkeypatch, trail) -> None:
    sign_in = await _sign_in(world, "login")
    reached = _stalls(monkeypatch, world.state.session_manager, "create_session")
    trail.hang()
    assert await _seconds_to_cancel(trail, reached, sign_in.send()) < _ONE_WAIT
    assert trail.begun == [LAST_ROW["login"]]


@pytest.mark.parametrize(("route", "displaced"), [
    ("login", 1), ("login", 4), ("exchange", 1), ("link", 1), ("verify", 1)])
async def test_a_trail_that_hangs_does_not_hold_back_a_cancelled_sign_in_for_each_session_it_ended(
    world, monkeypatch, trail, route, displaced,
) -> None:
    """All rows are begun, the last one soon: a stop that cancelled the request closes the store next."""
    sign_in = await _sign_in_that_displaces(world, route, displaced)
    reached = _stalls(monkeypatch, world.state.session_manager, "create_session")
    trail.hang()
    assert await _seconds_to_cancel(trail, reached, sign_in.send()) < _TWO_WAITS
    assert trail.begun == [DISPLACED] * displaced + [LAST_ROW[route]]
    assert max(trail.at[:displaced]) < 0.5 and trail.at[-1] < _ONE_WAIT


@pytest.mark.parametrize("route", ["login", "exchange", "verify"])
async def test_a_sign_in_that_is_cancelled_during_the_row_of_a_displaced_session_has_all_rows(world, trail, route) -> None:
    sign_in = await _sign_in_that_displaces(world, route, 4)
    trail.hang()
    assert await _seconds_to_cancel(trail, trail.first, sign_in.send()) < _ONE_WAIT
    assert trail.begun == [(E.AUTH_TOKEN_REVOKED, O.SUCCESS, "session_limit")] * 4 + [LAST_ROW[route]]


async def _ends_a_session(world, act: str) -> SimpleNamespace:
    """A request that ends sessions: its request, the step that ends them and the row of that."""
    user = await seed_user(world.state)
    tokens = await login(world.client)
    headers = bearer(tokens["access_token"])
    method, row = "revoke_session", (E.AUTH_TOKEN_REVOKED, O.ERROR, "account_unavailable")
    if act.startswith("refresh"):
        def send():
            return world.client.post(REFRESH, json={"refresh_token": tokens["refresh_token"]})

        if act == "refresh-reuse":
            assert (await send()).status_code == 200
            world.state.rotation_store._grace_seconds = -1
            row = E.AUTH_TOKEN_REVOKED, O.ERROR, "refresh_reuse"
    elif act == "logout":
        def send():
            return world.client.post(LOGOUT, headers=headers)

        row = E.AUTH_LOGOUT, O.ERROR, None
    elif act == "password":
        def send():
            return world.client.post(CHANGE_PASSWORD, headers=headers, json={
                "current_password": PASSWORD, "new_password": "Other-Horse-9-Battery"})

        method, row = "revoke_all", (E.AUTH_PASSWORD_CHANGED, O.SUCCESS, None)
    elif act == "reset":
        await world.client.post(FORGOT, json={"email": ADDRESS})
        [(_, token, _)] = world.state.reset_mailer.sent

        def send():
            return world.client.post(RESET, json={"token": token, "new_password": "Other-Horse-9-Battery"})

        method, row = "revoke_all", (E.AUTH_PASSWORD_RESET, O.SUCCESS, None)
    else:
        def send():
            return world.client.post(REAUTH, headers=headers, json={"password": PASSWORD})
    if act.endswith("suspended"):
        world.users._users[user.user_id].status = user.status.SUSPENDED
    return SimpleNamespace(send=send, method=method, row=row)


@pytest.mark.parametrize("act", ["refresh-reuse", "refresh-suspended", "reauth-suspended", "logout", "password", "reset"])
async def test_a_trail_that_hangs_holds_a_cancelled_end_of_a_session_back_a_second_at_most(
    world, monkeypatch, trail, act,
) -> None:
    ends = await _ends_a_session(world, act)
    reached = _stalls(monkeypatch, world.state.session_revoker, ends.method)
    trail.hang()
    assert await _seconds_to_cancel(trail, reached, ends.send()) < _ONE_WAIT
    assert trail.begun == [ends.row]


async def _wrong_reauth(world, *, before: int):
    """A wrong password of a session that has ``before`` of them."""
    await seed_user(world.state)
    headers = bearer((await login(world.client))["access_token"])

    def send():
        return world.client.post(REAUTH, headers=headers, json={"password": "Wrong-Horse-1"})

    for _ in range(before):
        assert (await send()).status_code == 401
    return send


async def test_a_trail_that_hangs_holds_a_cancelled_wrong_reauth_back_a_second_at_most(world, monkeypatch, trail) -> None:
    send = await _wrong_reauth(world, before=0)
    reached = _stalls(monkeypatch, world.state.step_up_guard, "record_failure")
    trail.hang()
    assert await _seconds_to_cancel(trail, reached, send()) < _ONE_WAIT
    assert trail.begun == [(E.AUTH_LOGIN_FAILED, O.FAILURE, "reauth_failed")]


async def test_a_wrong_reauth_that_is_cancelled_during_its_first_row_has_both(world, trail) -> None:
    send = await _wrong_reauth(world, before=4)
    trail.hang()
    assert await _seconds_to_cancel(trail, trail.first, send()) < _ONE_WAIT
    assert trail.begun == [
        (E.AUTH_LOGIN_FAILED, O.FAILURE, "reauth_failed"), (E.AUTH_TOKEN_REVOKED, O.SUCCESS, "stepup_failures")]


async def test_a_trail_that_hangs_holds_the_cancelled_end_of_a_guessing_session_back_a_second_at_most(
    world, monkeypatch, trail,
) -> None:
    """The fifth wrong code for new recovery codes ends the session, like that of a reauth."""
    user = await seed_user(world.state)
    headers = bearer((await login(world.client))["access_token"])
    await seed_totp(world.state, user)

    def send():
        return world.client.post(NEW_CODES, headers=headers, json={"code": "wrong-codes"})

    for _ in range(4):
        assert (await send()).status_code == 401
    reached = asyncio.Event()

    async def stalls(*args: Any, **kwargs: Any) -> None:
        trail.hang()  # the row of the wrong code is written
        reached.set()
        await asyncio.sleep(30)

    monkeypatch.setattr(world.state.session_revoker, "revoke_session", stalls)
    assert await _seconds_to_cancel(trail, reached, send()) < _ONE_WAIT
    assert trail.begun == [(E.AUTH_TOKEN_REVOKED, O.ERROR, "stepup_failures")]


@pytest.mark.parametrize("change", ["session", "codes"])
async def test_a_trail_that_hangs_holds_the_error_of_a_factor_change_back_a_second_at_most(
    world, monkeypatch, trail, change,
) -> None:
    request = await _factor_change(world, change)
    _raises(monkeypatch, world.state.mfa_repository, request.method)
    trail.hang()
    started = time.monotonic()
    assert (await request.send()).status_code == 503
    assert time.monotonic() - started < _ONE_WAIT
    assert [row[:2] for row in trail.begun] == [(request.row[0], O.ERROR)]
