"""MVP-344: users enroll TOTP and get 10 one-time recovery codes; clinicians enroll with their enrollment token."""
from __future__ import annotations

import asyncio
import re
import time
from datetime import timedelta
from types import SimpleNamespace
from urllib.parse import parse_qs, unquote, urlsplit
from uuid import UUID, uuid4

import httpx
import pyotp
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from fixtures import (
    InMemoryConsentRepository,
    InMemoryErasureRequestRepository,
    InMemoryUserPreferencesRepository,
)
from identity_testkit import (
    PASSWORD,
    PlainCodec,
    bearer,
    build_identity_app,
    claims,
    client_for,
    enable_google_oauth,
    google_sign_in,
    install_audit_spy,
    login,
    seed_totp,
    seed_user,
)
from runtime_fakes import fake_runtime
from structlog.testing import capture_logs

from solace_security.audit import AuditEventType as E
from solace_security.audit import AuditOutcome as O
from solace_testing import e2e
from src import identity_wiring
from src.config import UserServiceSettings
from src.domain.service import UserService
from src.domain.value_objects import AccountStatus, UserRole
from src.infrastructure.jwt_service import IdentityBackendUnavailable, TokenType
from src.infrastructure.mfa_repository import PostgresMFARepository
from src.infrastructure.oauth_google import GoogleIdentity
from src.main import ServiceState
from src.mfa import MFAAlreadyEnrolled, generate_recovery_codes

LOGIN = "/api/v1/auth/login"
VERIFY = "/api/v1/auth/mfa/verify"
START = "/api/v1/auth/mfa/enroll/start"
CONFIRM = "/api/v1/auth/mfa/enroll/confirm"
REAUTH = "/api/v1/auth/reauth"
REFRESH = "/api/v1/auth/refresh"
ME = "/api/v1/users/me"
RECOVERY = "abcde-fghij"
GOOGLE = GoogleIdentity(provider_user_id="g-1", email="alice@example.com", email_verified=True, name="Alice")


def _code(secret: str, steps: int = 0) -> str:
    """The code of now, or of ``steps`` later: one step ahead is inside the window and newer than the one of now."""
    return pyotp.TOTP(secret).at(time.time() + 30 * steps)


def _wrong(secret: str) -> str:
    good = {_code(secret, steps) for steps in range(-3, 4)}
    return next(code for code in (f"{digit}" * 6 for digit in range(9)) if code not in good)


def _error(response) -> tuple[int, str]:
    return response.status_code, response.json()["error"]["code"]


async def _down(*args, **kwargs):
    raise ConnectionError("synthetic-secret")


async def _enrollment_token(c, email="alice@example.com") -> str:
    r = await c.post(LOGIN, json={"email": email, "password": PASSWORD})
    return r.json()["enrollment_token"]


def _age_sessions(state, by: timedelta) -> None:
    for session in state.session_manager._sessions.values():
        session.created_at -= by


# --- Setting a factor up ---


async def test_mvp_344_enrollment_shows_the_secret_once_and_confirm_returns_ten_recovery_codes():
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        auth = bearer((await login(c))["access_token"])
        started = await c.post(START, headers=auth)
        start = started.json()
        assert started.status_code == 200 and set(start) == {"otpauth_uri", "secret"}
        assert start["otpauth_uri"].startswith("otpauth://totp/") and "issuer=Solace-AI" in start["otpauth_uri"]
        confirm = await c.post(CONFIRM, headers=auth, json={"code": _code(start["secret"])})
        again = await c.post(START, headers=auth)
        challenge = (await c.post(LOGIN, json={"email": "alice@example.com", "password": PASSWORD})).json()
        recovered = await c.post(VERIFY, json={"mfa_token": challenge["mfa_token"],
                                               "recovery_code": confirm.json()["recovery_codes"][3]})
    codes = confirm.json()["recovery_codes"]
    assert confirm.status_code == 200 and len(codes) == 10 and len(set(codes)) == 10
    assert set(confirm.json()) == {"recovery_codes"}  # an access token has its session already
    assert all(re.fullmatch(r"[a-z0-9]{5}-[a-z0-9]{5}", code) for code in codes)
    assert _error(again) == (409, "MFA_ALREADY_ENROLLED")
    assert challenge["mfa_required"] is True and recovered.status_code == 200
    stored = repr(state.mfa_repository.__dict__)
    assert start["secret"] not in stored and not any(code in stored for code in codes)
    assert {r.headers["cache-control"] for r in (started, confirm)} == {"no-store"}


async def test_mvp_344_the_uri_is_what_an_authenticator_app_reads():
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        start = (await c.post(START, headers=bearer((await login(c))["access_token"]))).json()
    uri = urlsplit(start["otpauth_uri"])
    assert (uri.scheme, uri.netloc, unquote(uri.path)) == ("otpauth", "totp", "/Solace-AI:alice@example.com")
    assert parse_qs(uri.query)["secret"] == [start["secret"]] and len(start["secret"]) == 32
    assert pyotp.parse_uri(start["otpauth_uri"]).at(59) == pyotp.TOTP(start["secret"]).at(59)


async def test_mvp_344_wrong_confirmation_code_leaves_mfa_off():
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        auth = bearer((await login(c))["access_token"])
        secret = (await c.post(START, headers=auth)).json()["secret"]
        r = await c.post(CONFIRM, headers=auth, json={"code": _wrong(secret)})
        assert _error(r) == (401, "MFA_INVALID")
        assert "access_token" in (await c.post(LOGIN, json={"email": "alice@example.com", "password": PASSWORD})).json()


async def test_mvp_344_a_code_without_a_start_confirms_nothing():
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        auth = bearer((await login(c))["access_token"])
        assert _error(await c.post(CONFIRM, headers=auth, json={"code": "123456"})) == (401, "MFA_INVALID")
        assert _error(await c.post(CONFIRM, headers=auth, json={"code": "12345"})) == (422, "VALIDATION_ERROR")


async def test_mvp_344_a_new_start_replaces_the_secret_of_the_one_before():
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        auth = bearer((await login(c))["access_token"])
        first, second = [(await c.post(START, headers=auth)).json()["secret"] for _ in range(2)]
        assert first != second
        assert (await c.post(CONFIRM, headers=auth, json={"code": _code(first)})).status_code == 401
        assert (await c.post(CONFIRM, headers=auth, json={"code": _code(second)})).status_code == 200


async def test_mvp_344_a_start_while_a_code_is_checked_does_not_lock_the_user_out(monkeypatch):
    """The app shows the first secret. Confirming the second one with its code would shut the user out for good."""
    _app, state = build_identity_app()
    user = await seed_user(state)
    service, confirm = state.mfa_service, state.mfa_repository.confirm_factor
    _uri, first = await service.begin_enrollment(user.user_id, "a")

    async def after_another_start(*args, **kwargs):
        monkeypatch.undo()
        await service.begin_enrollment(user.user_id, "a")
        return await confirm(*args, **kwargs)

    monkeypatch.setattr(state.mfa_repository, "confirm_factor", after_another_start)
    assert await service.confirm_enrollment(user.user_id, _code(first)) is None
    assert await service.has_confirmed_factor(user.user_id) is False


async def test_mvp_344_the_service_refuses_a_second_factor_and_does_not_replace_the_first():
    _app, state = build_identity_app()
    user = await seed_user(state)
    secret = await seed_totp(state, user)
    for call in (state.mfa_service.begin_enrollment(user.user_id, "a"), state.mfa_service.confirm_enrollment(user.user_id, _code(secret))):
        with pytest.raises(MFAAlreadyEnrolled):
            await call
    assert await state.mfa_service.verify_code(user.user_id, _code(secret)) is True


async def test_mvp_344_the_confirming_code_cannot_sign_in():
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        auth = bearer((await login(c))["access_token"])
        secret = (await c.post(START, headers=auth)).json()["secret"]
        code = _code(secret)
        assert (await c.post(CONFIRM, headers=auth, json={"code": code})).status_code == 200
        token = (await c.post(LOGIN, json={"email": "alice@example.com", "password": PASSWORD})).json()["mfa_token"]
        assert _error(await c.post(VERIFY, json={"mfa_token": token, "code": code})) == (401, "MFA_INVALID")


def test_mvp_344_recovery_codes_are_random_and_easy_to_read():
    codes = generate_recovery_codes()
    assert len(codes) == 10 and len(set(codes + generate_recovery_codes())) == 20
    assert not set("".join(codes)) & set("01lo")  # mistaken for each other on paper


# --- The enrollment token of a clinician ---


@pytest.mark.parametrize("role", [UserRole.CLINICIAN, UserRole.ADMIN])
async def test_mvp_344_clinician_enrolls_with_the_enrollment_token_and_gets_mfa_tokens(role):
    app, state = build_identity_app()
    await seed_user(state, role=role)
    async with client_for(app) as c:
        enroll = bearer(await _enrollment_token(c))
        assert (await c.post("/api/v1/auth/logout", headers=enroll)).status_code == 401
        start = (await c.post(START, headers=enroll)).json()
        done = (await c.post(CONFIRM, headers=enroll, json={"code": _code(start["secret"])})).json()
        spent = [_error(await c.post(path, headers=enroll, json={"code": _code(start["secret"], 1)})) for path in (START, CONFIRM)]
        next_login = (await c.post(LOGIN, json={"email": "alice@example.com", "password": PASSWORD})).json()
    assert set(done) == {"recovery_codes", "access_token", "refresh_token", "token_type", "expires_in"}
    access = claims(done["access_token"])
    assert (access["roles"], access["mfa"], access["amr"]) == ([role.value], True, ["pwd", "otp"])
    assert access["loc"] == "en-US" and len(done["recovery_codes"]) == 10
    assert await state.session_manager.validate_session(UUID(access["sid"])) and state.stats["logins"] == 1
    assert spent == [(409, "MFA_ALREADY_ENROLLED")] * 2 and next_login["mfa_required"] is True


async def test_mvp_344_a_clinician_who_came_with_google_keeps_that_first_factor():
    app, state = build_identity_app()
    user = await seed_user(state, role=UserRole.CLINICIAN)
    await state.oauth_account_repository.link(user.user_id, "google", GOOGLE.provider_user_id)
    enable_google_oauth(state, identity=GOOGLE)
    async with client_for(app) as c:
        enroll = bearer((await google_sign_in(c)).json()["enrollment_token"])
        secret = (await c.post(START, headers=enroll)).json()["secret"]
        done = (await c.post(CONFIRM, headers=enroll, json={"code": _code(secret)})).json()
    assert claims(done["access_token"])["amr"] == ["google", "otp"]


@pytest.mark.parametrize("change", ["password", "suspended", "deleted"])
@pytest.mark.parametrize("path", [START, CONFIRM])
async def test_mvp_344_the_enrollment_token_dies_with_the_password_and_the_account(change, path):
    app, state = build_identity_app()
    user = await seed_user(state, role=UserRole.CLINICIAN)
    async with client_for(app) as c:
        enroll = bearer(await _enrollment_token(c))
        secret = (await c.post(START, headers=enroll)).json()["secret"]
        now = await state.user_repository.get_by_id(user.user_id)
        if change == "deleted":
            await state.user_repository.delete(user.user_id)
        else:
            now = now.model_copy(update={"password_hash": "changed"} if change == "password" else {"status": AccountStatus.SUSPENDED})
            await state.user_repository.overwrite(now)
        r = await c.post(path, headers=enroll, json={"code": _code(secret)})
    assert _error(r) == (401, "MFA_TOKEN_INVALID") and not await state.mfa_service.has_confirmed_factor(user.user_id)


@pytest.mark.parametrize("path", [START, CONFIRM])
async def test_mvp_344_the_enrollment_routes_take_no_challenge_and_no_refresh_token(path):
    app, state = build_identity_app()
    user = await seed_user(state)
    pair = state.jwt_service.generate_token_pair(user.user_id, user.email, "user", session_id=uuid4())
    challenge = state.jwt_service.create_step_up_token(user.user_id, TokenType.MFA, ("pwd",), user.password_hash)
    async with client_for(app) as c:
        answers = [await c.post(path, headers=headers, json={"code": "123456"}) for headers in (
            {}, {"Authorization": "Basic x"}, bearer("a.b.c"), bearer(pair.refresh_token), bearer(challenge))]
    assert [_error(r) for r in answers] == [(401, "UNAUTHORIZED")] * 5
    assert await state.mfa_repository.get_factor(user.user_id) is None


async def test_mvp_344_the_recovery_codes_are_shown_even_when_no_session_can_start(monkeypatch):
    """They are shown once. The factor is on, so an answer without them would leave the user without a way back."""
    app, state = build_identity_app()
    user = await seed_user(state, role=UserRole.CLINICIAN)
    async with client_for(app) as c:
        enroll = bearer(await _enrollment_token(c))
        secret = (await c.post(START, headers=enroll)).json()["secret"]
        monkeypatch.setattr(state.session_manager, "create_session", _down)
        done = await c.post(CONFIRM, headers=enroll, json={"code": _code(secret)})
        monkeypatch.undo()
        token = (await c.post(LOGIN, json={"email": "alice@example.com", "password": PASSWORD})).json()["mfa_token"]
        r = await c.post(VERIFY, json={"mfa_token": token, "recovery_code": done.json()["recovery_codes"][0]})
    assert done.status_code == 200 and set(done.json()) == {"recovery_codes"} and r.status_code == 200
    assert await state.mfa_service.has_confirmed_factor(user.user_id)


async def test_mvp_344_of_parallel_confirms_one_enrolls():
    app, state = build_identity_app()
    await seed_user(state, role=UserRole.CLINICIAN)
    async with client_for(app) as c:
        enroll = bearer(await _enrollment_token(c))
        code = _code((await c.post(START, headers=enroll)).json()["secret"])
        answers = await asyncio.gather(*(c.post(CONFIRM, headers=enroll, json={"code": code}) for _ in range(5)))
    assert sum(r.status_code == 200 for r in answers) == 1 and state.stats["logins"] == 1


# --- The sessions from before the second factor ---


async def _works(c, tokens) -> tuple[int, int]:
    """What the access token and the refresh token of a sign-in still get: 400 (no reauth without a password) and 200."""
    access = await c.post(REAUTH, headers=bearer(tokens["access_token"]), json={})
    return access.status_code, (await c.post(REFRESH, json={"refresh_token": tokens["refresh_token"]})).status_code


async def _confirm(c, headers):
    secret = (await c.post(START, headers=headers)).json()["secret"]
    return await c.post(CONFIRM, headers=headers, json={"code": _code(secret)})


async def _confirm_again(c, headers):
    """Without a new start. The code does not matter to an account that has its factor."""
    return await c.post(CONFIRM, headers=headers, json={"code": "123456"})


def _undecryptable(*args, **kwargs):
    raise ValueError("synthetic-secret")


async def test_mvp_344_an_enrollment_ends_the_other_sessions_of_the_user_and_keeps_its_own(monkeypatch):
    """They were opened with the password alone, perhaps by the one whom the second factor is to keep out."""
    app, state = build_identity_app()
    await seed_user(state)
    await seed_user(state, email="bob@example.com")
    async with client_for(app) as c:
        others, bob = [await login(c) for _ in range(2)], await login(c, email="bob@example.com")
        own = await login(c)
        assert await _works(c, others[0]) == (400, 200)
        spy = install_audit_spy(monkeypatch)
        done = await _confirm(c, bearer(own["access_token"]))
        rows = [x for x in spy.calls if x["event_type"] is E.AUTH_TOKEN_REVOKED]
        assert done.status_code == 200 and set(done.json()) == {"recovery_codes"}
        assert [await _works(c, tokens) for tokens in others] == [(401, 401)] * 2
        assert await _works(c, own) == await _works(c, bob) == (400, 200)
    assert [(x["outcome"], x["action"], x["actor_id"], x["details"]) for x in rows] == [
        (O.SUCCESS, f"POST {CONFIRM}", claims(own["access_token"])["sub"], {"reason_code": "mfa_enrolled", "count": 2})]


async def _staff_with_an_old_session(state):
    """A clinician from before the rule: signed in with the password alone."""
    user = await seed_user(state, role=UserRole.CLINICIAN)
    session = await state.session_manager.create_session(user=user)
    pair = state.jwt_service.generate_token_pair(user.user_id, user.email, "clinician", session_id=session.session_id)
    return user, {"access_token": pair.access_token, "refresh_token": pair.refresh_token}


async def test_mvp_344_an_enrollment_at_the_sign_in_ends_every_session_from_before_it():
    app, state = build_identity_app()
    _user, old = await _staff_with_an_old_session(state)
    async with client_for(app) as c:
        done = (await _confirm(c, bearer(await _enrollment_token(c)))).json()
        assert await _works(c, old) == (401, 401)
        assert await _works(c, done) == (400, 200) and "other_sessions_ended" not in done


async def test_mvp_344_an_enrollment_stops_the_access_token_of_a_session_that_ended_before(monkeypatch):
    """A logout that failed half way: the session is over, and its access token goes on."""
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        old, own = await login(c), await login(c)
        with monkeypatch.context() as outage:
            outage.setattr(state.token_blacklist, "revoke_session", _down)
            assert (await c.post("/api/v1/auth/logout", headers=bearer(old["access_token"]))).status_code == 503
        # Not the refresh token: a refresh of an ended session would stop the access token itself.
        assert (await c.post(REAUTH, headers=bearer(old["access_token"]), json={})).status_code == 400
        spy = install_audit_spy(monkeypatch)
        done = await _confirm(c, bearer(own["access_token"]))
        assert done.status_code == 200 and set(done.json()) == {"recovery_codes"}
        assert E.AUTH_TOKEN_REVOKED not in spy.types()  # it had ended already
        assert await _works(c, old) == (401, 401) and await _works(c, own) == (400, 200)


@pytest.mark.parametrize("stored", [True, False], ids=["stored", "not-stored"])
@pytest.mark.parametrize("staff", [False, True], ids=["session", "enrollment-token"])
@pytest.mark.parametrize("revocable", [True, False])
async def test_mvp_344_an_enrollment_with_a_lost_answer_ends_the_other_sessions_too(monkeypatch, stored, staff, revocable):
    """The factor may be on, and a second try is a 409, which ends nothing: whoever knows the password would stay in."""
    app, state = build_identity_app()
    async with client_for(app) as c:
        if staff:
            _user, other = await _staff_with_an_old_session(state)
            headers, sid = bearer(await _enrollment_token(c)), {}
        else:
            await seed_user(state)
            other, own = await login(c), await login(c)
            headers, sid = bearer(own["access_token"]), {"sid": claims(own["access_token"])["sid"]}
        confirm = state.mfa_repository.confirm_factor

        async def answer_lost(*args, **kwargs):
            if stored:
                assert await confirm(*args, **kwargs)
            raise ConnectionError("synthetic-secret")

        monkeypatch.setattr(state.mfa_repository, "confirm_factor", answer_lost)
        if not revocable:
            monkeypatch.setattr(state.session_revoker, "revoke_session", _down)
        spy = install_audit_spy(monkeypatch)
        assert _error(await _confirm(c, headers)) == (503, "IDENTITY_BACKEND_UNAVAILABLE")
        rows = [(x["event_type"], x["outcome"], x["action"], x["actor_id"], x["details"]) for x in spy.calls]
        if stored:
            assert _error(await _confirm_again(c, headers)) == (409, "MFA_ALREADY_ENROLLED")
        assert await _works(c, other) == ((401, 401) if revocable else (400, 200))
        if not staff:
            assert await _works(c, own) == (400, 200)
    who = (f"POST {CONFIRM}", claims(other["access_token"])["sub"])
    assert rows == [
        (E.AUTH_MFA_ENROLLED, O.ERROR, *who, sid),
        (E.AUTH_TOKEN_REVOKED, O.SUCCESS if revocable else O.ERROR, *who, {"reason_code": "mfa_enrolled", "count": 1}),
        *([(E.AUTH_LOGIN_FAILED, O.ERROR, *who, {"reason_code": "session_unavailable"})] if staff else [])]


@pytest.mark.parametrize("what", ["get_factor", "decrypt", "incr"])
async def test_mvp_344_an_outage_before_the_factor_is_written_ends_no_session(monkeypatch, what):
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        other, own = await login(c), await login(c)
        headers = bearer(own["access_token"])
        await c.post(START, headers=headers)
        spy = install_audit_spy(monkeypatch)
        with monkeypatch.context() as outage:
            store = {"get_factor": state.mfa_repository, "incr": state.failure_counter}.get(what, state.mfa_service._codec)
            outage.setattr(store, what, _undecryptable if what == "decrypt" else _down)
            assert _error(await _confirm_again(c, headers)) == (503, "IDENTITY_BACKEND_UNAVAILABLE")
        assert spy.calls == [] and await _works(c, other) == (400, 200)


@pytest.mark.parametrize("broken", ["one", "list", "missing"])
@pytest.mark.parametrize("staff", [False, True], ids=["session", "enrollment-token"])
async def test_mvp_344_sessions_that_cannot_be_ended_cost_no_recovery_code_and_are_told(monkeypatch, broken, staff):
    app, state = build_identity_app()
    async with client_for(app) as c:
        if staff:
            _user, first = await _staff_with_an_old_session(state)
            second, headers = None, bearer(await _enrollment_token(c))
        else:
            await seed_user(state)
            first, second = await login(c), await login(c)
            headers = bearer((await login(c))["access_token"])
        spy = install_audit_spy(monkeypatch)
        revoke, stuck = state.session_revoker.revoke_session, UUID(claims(first["access_token"])["sid"])

        async def one_fails(session_id, *, reason):
            if session_id == stuck:
                raise IdentityBackendUnavailable("session_revocation", "ConnectionError")
            await asyncio.sleep(0.05)  # the answer waits for the others too
            await revoke(session_id, reason=reason)

        if broken == "one":
            monkeypatch.setattr(state.session_revoker, "revoke_session", one_fails)
        elif broken == "list":
            monkeypatch.setattr(state.session_manager, "get_user_sessions", _down)
        else:
            state.session_revoker = None
        with capture_logs() as logs:
            done = await _confirm(c, headers)
    assert done.status_code == 200 and len(done.json()["recovery_codes"]) == 10
    assert done.json()["other_sessions_ended"] is False and ("access_token" in done.json()) is staff
    assert [(x["outcome"], x["details"]["reason_code"]) for x in spy.calls if x["event_type"] is E.AUTH_TOKEN_REVOKED] == [
        (O.ERROR, "mfa_enrolled")]
    assert [e["log_level"] for e in logs if e["event"] == "mfa_enrolled_other_sessions_left"] == ["error"]
    if broken == "one" and second:  # one that fails does not save the others
        assert not await state.session_manager.validate_session(UUID(claims(second["access_token"])["sid"]))


@pytest.mark.parametrize("google", [False, True], ids=["password", "google"])
@pytest.mark.parametrize("recheck_fails", [False, True])
async def test_mvp_344_a_sign_in_that_overlaps_the_enrollment_gets_no_session(monkeypatch, google, recheck_fails):
    """It was let through while there was no factor, and its session began after the others had ended."""
    app, state = build_identity_app()
    user = await seed_user(state)
    await state.oauth_account_repository.link(user.user_id, "google", GOOGLE.provider_user_id)
    enable_google_oauth(state, identity=GOOGLE)
    create = state.session_manager.create_session

    async def enrolled_first(**kwargs):
        await seed_totp(state, user)
        if recheck_fails:
            monkeypatch.setattr(state.mfa_repository, "get_factor", _down)
        return await create(**kwargs)

    monkeypatch.setattr(state.session_manager, "create_session", enrolled_first)
    spy = install_audit_spy(monkeypatch)
    async with client_for(app) as c:
        r = await google_sign_in(c) if google else await c.post(LOGIN, json={"email": user.email, "password": PASSWORD})
    if recheck_fails:
        assert _error(r) == (503, "IDENTITY_BACKEND_UNAVAILABLE")
    else:
        assert r.status_code == 200 and set(r.json()) == {"mfa_required", "mfa_token", "expires_in"}
    assert await state.session_manager.get_user_sessions(user.user_id) == [] and state.stats.get("logins", 0) == 0
    assert [x["details"]["reason_code"] for x in spy.calls] == ["session_unavailable" if recheck_fails else "mfa_required"]


# --- Guessing the confirming code ---


async def test_mvp_344_no_count_of_an_enrollment_names_the_user_or_the_session_afterwards():
    """It would outlive the account: the deletion test of the E2E finds every key that names the user or the session."""
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        auth, sid = bearer(tokens["access_token"]), claims(tokens["access_token"])["sid"]
        secret = (await c.post(START, headers=auth)).json()["secret"]
        await c.post(CONFIRM, headers=auth, json={"code": _wrong(secret)})
        assert [key for key in state.failure_counter._entries if sid in key]
        assert (await c.post(CONFIRM, headers=auth, json={"code": _code(secret)})).status_code == 200
        assert _error(await c.post(CONFIRM, headers=auth, json={"code": _code(secret)})) == (409, "MFA_ALREADY_ENROLLED")
        assert (await c.post(REAUTH, headers=auth, json={"code": _wrong(secret)})).status_code == 401
        assert (await c.post(REAUTH, headers=auth, json={"code": _code(secret, 1)})).status_code == 200
    assert not [key for key in state.failure_counter._entries if sid in key or str(user.user_id) in key]


@pytest.mark.parametrize("enrolled", [True, False])
async def test_mvp_344_an_access_token_cannot_use_up_the_attempts_of_the_account(enrolled):
    """Whoever stole two of them, without the password, could lock the owner out of the sign-in or of the enrollment."""
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        stolen = [bearer((await login(c))["access_token"]) for _ in range(2)]
        own = bearer((await login(c))["access_token"])
        secret = await seed_totp(state, user) if enrolled else (await c.post(START, headers=own)).json()["secret"]
        answers = {_error(await c.post(CONFIRM, headers=auth, json={"code": _wrong(secret)})) for auth in stolen for _ in range(5)}
        assert answers == {(409, "MFA_ALREADY_ENROLLED") if enrolled else (401, "MFA_INVALID")}
        assert f"mfa_fail:{user.user_id}" not in state.failure_counter._entries
        if enrolled:
            token = (await c.post(LOGIN, json={"email": user.email, "password": PASSWORD})).json()["mfa_token"]
            r = await c.post(VERIFY, json={"mfa_token": token, "code": _code(secret)})
        else:
            r = await c.post(CONFIRM, headers=own, json={"code": _code(secret)})
    assert r.status_code == 200, r.text


async def test_mvp_344_an_enrollment_token_allows_five_wrong_codes():
    app, state = build_identity_app()
    user = await seed_user(state, role=UserRole.CLINICIAN)
    async with client_for(app) as c:
        enroll = bearer(await _enrollment_token(c))
        secret = (await c.post(START, headers=enroll)).json()["secret"]
        for _ in range(5):
            assert _error(await c.post(CONFIRM, headers=enroll, json={"code": _wrong(secret)})) == (401, "MFA_INVALID")
        assert _error(await c.post(CONFIRM, headers=enroll, json={"code": _code(secret)})) == (401, "MFA_TOKEN_INVALID")
    assert not await state.mfa_service.has_confirmed_factor(user.user_id)


async def test_mvp_344_a_session_allows_five_wrong_codes_and_goes_on():
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        auth = bearer((await login(c))["access_token"])
        secret = (await c.post(START, headers=auth)).json()["secret"]
        for _ in range(5):
            assert _error(await c.post(CONFIRM, headers=auth, json={"code": _wrong(secret)})) == (401, "MFA_INVALID")
        r = await c.post(CONFIRM, headers=auth, json={"code": _code(secret)})
        assert _error(r) == (429, "MFA_LOCKED") and int(r.headers["retry-after"]) == 900
        assert (await c.post("/api/v1/auth/logout", headers=auth)).status_code == 204
    assert not await state.mfa_service.has_confirmed_factor(user.user_id)


# --- A stolen access token must not enroll ---


async def test_mvp_344_an_older_session_needs_a_fresh_proof_to_enroll():
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        auth = bearer((await login(c))["access_token"])
        _age_sessions(state, timedelta(seconds=301))

        async def proof(purpose: str) -> dict[str, str]:
            r = await c.post(REAUTH, headers=auth, json={"password": PASSWORD, "purpose": purpose})
            return {**auth, "X-Reauth-Token": r.json()["reauth_token"]}

        for headers in (auth, {**auth, "X-Reauth-Token": "a.b.c"}, await proof("account_delete")):
            assert _error(await c.post(START, headers=headers)) == (401, "REAUTH_REQUIRED")
        assert await state.mfa_repository.get_factor(user.user_id) is None
        good = await proof("sensitive")
        secret = (await c.post(START, headers=good)).json()["secret"]
        assert _error(await c.post(START, headers=good)) == (401, "REAUTH_REQUIRED")  # one use
        assert (await c.post(CONFIRM, headers=auth, json={"code": _code(secret)})).status_code == 200


async def test_mvp_344_a_session_just_under_the_limit_may_enroll_and_an_ended_one_may_not():
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        auth = bearer((await login(c))["access_token"])
        _age_sessions(state, timedelta(seconds=290))
        assert (await c.post(START, headers=auth)).status_code == 200
        state.session_manager._sessions.clear()  # no key says that its tokens are dead, so the record decides
        assert _error(await c.post(START, headers=auth)) == (401, "REAUTH_REQUIRED")
        await state.user_repository.delete(user.user_id)
        assert _error(await c.post(START, headers=auth)) == (401, "ACCOUNT_UNAVAILABLE")


@pytest.mark.parametrize("path", [START, CONFIRM])
async def test_mvp_344_a_suspended_account_cannot_enroll_with_an_access_token(path):
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        auth = bearer((await login(c))["access_token"])
        secret = (await c.post(START, headers=auth)).json()["secret"]
        before = await state.mfa_repository.get_factor(user.user_id)
        await state.user_repository.overwrite(user.model_copy(update={"status": AccountStatus.SUSPENDED}))
        assert _error(await c.post(path, headers=auth, json={"code": _code(secret)})) == (401, "ACCOUNT_UNAVAILABLE")
    assert before.confirmed_at is None and await state.mfa_repository.get_factor(user.user_id) == before


async def test_mvp_344_an_access_token_without_a_session_cannot_enroll():
    app, state = build_identity_app()
    user = await seed_user(state)
    pair = state.jwt_service.generate_token_pair(user.user_id, user.email, "user")
    async with client_for(app) as c:
        for path in (START, CONFIRM):
            r = await c.post(path, headers=bearer(pair.access_token), json={"code": "123456"})
            assert _error(r) == (401, "INVALID_TOKEN")


@pytest.mark.parametrize("what", ["get_factor", "upsert_pending_factor"])
async def test_mvp_344_an_enrollment_that_cannot_be_stored_is_an_outage(monkeypatch, what):
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        auth = bearer((await login(c))["access_token"])
        monkeypatch.setattr(state.mfa_repository, what, _down)
        r = await c.post(START, headers=auth)
        if what == "get_factor":
            r = await c.post(CONFIRM, headers=auth, json={"code": "123456"})
    assert _error(r) == (503, "IDENTITY_BACKEND_UNAVAILABLE") and "secret" not in r.json()


async def test_mvp_344_an_account_that_ended_meanwhile_gets_no_factor(monkeypatch):
    app, state = build_identity_app()
    await seed_user(state)

    async def nothing_stored(*args):
        return False

    async with client_for(app) as c:
        auth = bearer((await login(c))["access_token"])
        monkeypatch.setattr(state.mfa_repository, "upsert_pending_factor", nothing_stored)
        assert _error(await c.post(START, headers=auth)) == (401, "ACCOUNT_UNAVAILABLE")


# --- What is recorded ---


async def test_mvp_344_an_enrollment_is_in_the_audit_trail(monkeypatch):
    app, state = build_identity_app()
    await seed_user(state)
    clinician = await seed_user(state, email="doc@example.com", role=UserRole.CLINICIAN)
    spy = install_audit_spy(monkeypatch)
    async with client_for(app) as c:
        tokens = await login(c)
        auth, sid = bearer(tokens["access_token"]), claims(tokens["access_token"])["sid"]
        spy.calls.clear()
        with capture_logs() as logs:
            secret = (await c.post(START, headers=auth)).json()["secret"]
            await c.post(CONFIRM, headers=auth, json={"code": _wrong(secret)})
            codes = (await c.post(CONFIRM, headers=auth, json={"code": _code(secret)})).json()["recovery_codes"]
            own = [(x["event_type"], x["outcome"], x["details"]) for x in spy.calls]
            spy.calls.clear()
            enroll = bearer(await _enrollment_token(c, "doc@example.com"))
            other = (await c.post(START, headers=enroll)).json()["secret"]
            done = (await c.post(CONFIRM, headers=enroll, json={"code": _code(other)})).json()
    assert own == [(E.AUTH_MFA_FAILED, O.FAILURE, {"reason_code": "bad_code", "sid": sid}),
                   (E.AUTH_MFA_ENROLLED, O.SUCCESS, {"sid": sid})]
    signed_in = {"sid": claims(done["access_token"])["sid"], "amr": "pwd,otp", "mfa": True}
    asked = {"reason_code": "mfa_enrollment_required", "amr": "pwd"}
    assert [(x["event_type"], x["action"], x["actor_id"], x["details"]) for x in spy.calls] == [
        (E.AUTH_LOGIN_FAILED, f"POST {LOGIN}", str(clinician.user_id), asked),
        (E.AUTH_MFA_ENROLLED, f"POST {CONFIRM}", str(clinician.user_id), {}),
        (E.AUTH_LOGIN_SUCCEEDED, f"POST {CONFIRM}", str(clinician.user_id), signed_in)]
    private = (secret, other, *codes, *done["recovery_codes"], "otpauth", "@example.com", _code(other))
    assert logs and not [text for text in private if text in repr(logs) + repr(spy.calls)]


@pytest.mark.parametrize("path, what", [
    *((START, what) for what in ("upsert_pending_factor", "get_by_id", "is_blacklisted")),
    *((CONFIRM, what) for what in ("get_factor", "confirm_factor", "incr", "get_by_id", "is_blacklisted"))])
async def test_mvp_344_an_outage_between_the_sign_in_and_the_enrollment_leaves_a_row(monkeypatch, path, what):
    app, state = build_identity_app()
    user = await seed_user(state, role=UserRole.CLINICIAN)
    async with client_for(app) as c:
        enroll = bearer(await _enrollment_token(c))
        secret = (await c.post(START, headers=enroll)).json()["secret"]
        spy = install_audit_spy(monkeypatch)
        store = {"incr": state.failure_counter, "get_by_id": state.user_repository,
                 "is_blacklisted": state.token_blacklist}.get(what, state.mfa_repository)
        monkeypatch.setattr(store, what, _down)
        r = await c.post(path, headers=enroll, json={"code": _code(secret)})
    assert _error(r) == (503, "IDENTITY_BACKEND_UNAVAILABLE")
    maybe_on = [(E.AUTH_MFA_ENROLLED, O.ERROR, f"POST {path}", str(user.user_id), {})] if what == "confirm_factor" else []
    assert [(x["event_type"], x["outcome"], x["action"], x["actor_id"], x["details"]) for x in spy.calls] == [
        *maybe_on, (E.AUTH_LOGIN_FAILED, O.ERROR, f"POST {path}", str(user.user_id), {"reason_code": "session_unavailable"})]


# --- Confirming it again (hand-off 897) ---


async def test_mvp_344_reauth_accepts_a_totp_code_for_enrolled_users():
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        auth = bearer((await login(c))["access_token"])
        secret = (await c.post(START, headers=auth)).json()["secret"]
        code = _code(secret)
        await c.post(CONFIRM, headers=auth, json={"code": code})
        used = await c.post(REAUTH, headers=auth, json={"code": code})
        r = await c.post(REAUTH, headers=auth, json={"code": _code(secret, 1)})
    assert _error(used) == (401, "MFA_INVALID")  # the code that confirmed the factor
    assert r.status_code == 200 and r.json()["reauth_token"]


async def _signed_in(c, state, *, google: bool = False) -> tuple[dict, str]:
    """The bearer of an enrolled user, and the secret, of which the code of now is used up."""
    if google:
        enable_google_oauth(state, identity=GOOGLE)
        user = await seed_user(state, email="alice@example.com")
        await state.oauth_account_repository.link(user.user_id, "google", GOOGLE.provider_user_id)
    else:
        user = await seed_user(state)
    secret = await seed_totp(state, user, recovery_codes=[RECOVERY])
    first = await google_sign_in(c) if google else await c.post(LOGIN, json={"email": "alice@example.com", "password": PASSWORD})
    r = await c.post(VERIFY, json={"mfa_token": first.json()["mfa_token"], "code": _code(secret)})
    return bearer(r.json()["access_token"]), secret


@pytest.mark.parametrize("google", [False, True], ids=["password", "google"])
@pytest.mark.parametrize("body", [{}, {"password": PASSWORD}, {"password": "Wrong-Horse-1"}], ids=["empty", "password", "wrong"])
async def test_mvp_344_reauth_of_an_enrolled_user_takes_only_a_code(google, body):
    app, state = build_identity_app()
    async with client_for(app) as c:
        auth, _secret = await _signed_in(c, state, google=google)
        for _ in range(6):  # and it is not counted: the session goes on
            assert _error(await c.post(REAUTH, headers=auth, json=body)) == (400, "MFA_CODE_REQUIRED")
        assert (await c.post(REAUTH, headers=auth, json={"code": RECOVERY})).status_code == 200


async def test_mvp_344_a_user_without_their_phone_can_delete_the_account():
    app, state = build_identity_app()
    async with client_for(app) as c:
        auth, _secret = await _signed_in(c, state)
        [user_id] = state.mfa_repository._factors
        r = await c.post(REAUTH, headers=auth, json={"code": RECOVERY.upper(), "purpose": "account_delete"})
        assert _error(await c.post(REAUTH, headers=auth, json={"code": RECOVERY})) == (401, "MFA_INVALID")  # used up
        gone = await c.request("DELETE", ME, headers={**auth, "X-Reauth-Token": r.json()["reauth_token"]})
    assert gone.status_code == 202
    assert await state.mfa_repository.get_factor(user_id) is None and not state.mfa_repository._recovery


async def test_mvp_344_wrong_codes_and_wrong_passwords_have_one_count_that_ends_the_session(monkeypatch):
    app, state = build_identity_app()
    async with client_for(app) as c:
        user = await seed_user(state)
        tokens = await login(c)
        auth = bearer(tokens["access_token"])
        spy = install_audit_spy(monkeypatch)
        for _ in range(2):
            assert (await c.post(REAUTH, headers=auth, json={"password": "Wrong-Horse-1"})).status_code == 401
        secret = await seed_totp(state, user)
        answers = [_error(await c.post(REAUTH, headers=auth, json={"code": code})) for code in (_wrong(secret), "abcde-fghik", _wrong(secret))]
        assert answers == [(401, "MFA_INVALID")] * 2 + [(401, "SESSION_REVOKED")]
        assert (await c.post(REAUTH, headers=auth, json={"code": _code(secret)})).status_code == 401
    assert [x["details"]["reason_code"] for x in spy.calls] == ["reauth_failed"] * 5 + ["stepup_failures"]


async def test_mvp_344_a_right_code_at_reauth_starts_the_count_of_the_session_again():
    app, state = build_identity_app()
    async with client_for(app) as c:
        auth, secret = await _signed_in(c, state)
        for good in (RECOVERY, _code(secret, 1)):
            for _ in range(4):
                assert _error(await c.post(REAUTH, headers=auth, json={"code": _wrong(secret)})) == (401, "MFA_INVALID")
            assert (await c.post(REAUTH, headers=auth, json={"code": good})).status_code == 200


async def test_mvp_344_a_reauth_that_cannot_look_the_factor_up_is_an_outage(monkeypatch):
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        auth = bearer((await login(c))["access_token"])
        monkeypatch.setattr(state.mfa_repository, "get_factor", _down)
        assert _error(await c.post(REAUTH, headers=auth, json={"password": PASSWORD})) == (503, "IDENTITY_BACKEND_UNAVAILABLE")


# --- The end of the account (R-10) ---


def _erasing(state, *, fanout: bool, publish=None):
    """The user service as ``main`` builds it, with or without a request that tells the other services."""
    async def nothing(event, *, conn=None) -> None:
        return None

    requests = InMemoryErasureRequestRepository()
    service = UserService(
        user_repository=state.user_repository, preferences_repository=InMemoryUserPreferencesRepository(),
        consent_repository=InMemoryConsentRepository(), password_service=state.password_service,
        oauth_account_repository=state.oauth_account_repository, mfa_repository=state.mfa_repository,
        erasure_request_repository=requests if fanout else None,
        event_plane=SimpleNamespace(publish=publish or nothing) if fanout else None)
    return service, requests


@pytest.mark.parametrize("fanout", [True, False], ids=["request", "local"])
@pytest.mark.parametrize("enrolled", [True, False])
async def test_mvp_344_the_deletion_of_an_account_erases_and_counts_its_factor(fanout, enrolled):
    _app, state = build_identity_app()
    user, other = await seed_user(state), await seed_user(state, email="bob@example.com")
    await seed_totp(state, other, recovery_codes=[RECOVERY])
    if enrolled:
        await seed_totp(state, user, recovery_codes=[RECOVERY])
    service, requests = _erasing(state, fanout=fanout)
    with capture_logs() as logs:
        result = await service.delete_user(user.user_id)
    assert result.success and await state.mfa_repository.get_factor(user.user_id) is None
    [stores] = [e["stores"] for e in logs if e["event"] == "gdpr_erasure_audit"]
    assert stores["identity_mfa"] == int(enrolled) and "oauth_accounts" in stores
    if fanout:
        assert requests.local_stores[result.erasure_request_id]["identity_mfa"] == int(enrolled)
    assert await state.mfa_repository.consume_recovery_code(other.user_id, "x") is False
    assert await state.mfa_service.has_confirmed_factor(other.user_id) and state.mfa_repository._recovery[other.user_id]


@pytest.mark.parametrize("fanout", [True, False], ids=["request", "local"])
async def test_mvp_344_a_deletion_that_fails_leaves_the_account_its_factor(monkeypatch, fanout):
    """Without it a clinician who still has the account would enroll again, with nothing but the password."""
    _app, state = build_identity_app()
    user = await seed_user(state)
    secret = await seed_totp(state, user, recovery_codes=[RECOVERY])
    service, _requests = _erasing(state, fanout=fanout, publish=_down)
    if not fanout:
        monkeypatch.setattr(state.oauth_account_repository, "delete_for_user", _down)
    assert (await service.delete_user(user.user_id)).success is False
    assert await state.mfa_service.verify_code(user.user_id, _code(secret))
    assert await state.mfa_service.consume_recovery_code(user.user_id, RECOVERY)


def test_mvp_344_the_store_names_fit_the_audit_detail():
    """The limit is 128 characters; a longer list of stores would be [REDACTED]. WS-08.18 adds the last one."""
    names = ("user_preferences", "clinician_assignments", "account_tokens", "event_tables", "oauth_accounts",
             "identity_mfa", "identity_reset_tokens")
    assert len(",".join(sorted(names))) <= 128


# --- Wiring ---


def _wired_app() -> FastAPI:
    app = FastAPI()
    app.state.service = ServiceState()
    app.state.service.settings = UserServiceSettings()
    return app


async def test_mvp_344_the_factors_are_in_postgres_wherever_there_is_a_pool():
    app = _wired_app()
    await identity_wiring.start_identity(fake_runtime(pg_pool=object(), environment="development"), app)
    state = app.state.service
    assert isinstance(state.mfa_repository, PostgresMFARepository) and state.mfa_service._repository is state.mfa_repository


async def test_mvp_344_the_user_service_erases_from_the_store_that_identity_provides():
    from src import main

    state = await main.build_user_service_state(fake_runtime(redis=None), FastAPI())
    assert state.user_service._mfa_factors is state.mfa_repository is not None


async def test_mvp_344_the_secret_is_encrypted_with_the_key_that_the_row_names():
    _app, state = build_identity_app()
    user = await seed_user(state)
    _uri, secret = await state.mfa_service.begin_enrollment(user.user_id, "a")
    factor = await state.mfa_repository.get_factor(user.user_id)
    assert factor.encryption_key_id == PlainCodec.active_key_id and factor.confirmed_at is None
    assert PlainCodec().decrypt(factor.secret_ciphertext, field="user_mfa_factors.secret", owner_id=user.user_id) == secret


# --- The E2E harness against the real routes (05.18a) ---


class _AuthSite:
    """The auth site of an E2E stack, answered by the identity app in this process. Its edge refuses the first request to
    each route, for a minute."""

    def __init__(self, client: TestClient) -> None:
        self._client, self._seen = client, set()

    def _edge_sync(self, method, path, *, site, json=None, token=None, headers=None):
        assert site == "auth"
        if path not in self._seen:
            self._seen.add(path)
            return httpx.Response(429, headers={"Retry-After": "60"})
        return self._client.request(method, path, json=json, headers={**(headers or {}), **(bearer(token) if token else {})})

    async def edge(self, method, path, **request):
        return await asyncio.to_thread(self._edge_sync, method, path, **request)


@pytest.mark.parametrize("role", [UserRole.CLINICIAN, UserRole.USER])
async def test_mvp_344_the_harness_enrolls_signs_in_and_reauthenticates(monkeypatch, role):
    ahead, real = [0.0], time.time
    monkeypatch.setattr(time, "time", lambda: real() + ahead[0])
    monkeypatch.setattr(e2e.time, "sleep", lambda seconds: ahead.__setitem__(0, ahead[0] + seconds))
    app, state = build_identity_app()
    user, site = await seed_user(state, role=role), _AuthSite(TestClient(app))
    if role is UserRole.CLINICIAN:
        authenticator, tokens = await asyncio.to_thread(e2e._login_and_enroll, site, user.email, PASSWORD)
        assert claims(tokens["access_token"])["mfa"] is True
        person = e2e.TestUser(user.user_id, user.email, PASSWORD, tokens["access_token"], authenticator=authenticator)
    else:
        tokens = await asyncio.to_thread(e2e._login_tokens, site, user.email, PASSWORD)
        person = await e2e.enroll_second_factor(site, e2e.TestUser(user.user_id, user.email, PASSWORD, tokens["access_token"]))
    assert claims((await e2e.sign_in(site, person))["access_token"])["amr"] == ["pwd", "otp"]
    assert await e2e.reauth(site, person)
