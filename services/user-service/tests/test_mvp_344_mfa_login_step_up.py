"""MVP-344: TOTP step-up at login; clinicians and admins cannot obtain tokens without a second factor."""
from __future__ import annotations

import asyncio
import json
import time
from urllib.parse import parse_qs, urlparse
from uuid import UUID, uuid4

import jwt
import pyotp
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import FastAPI
from identity_testkit import (
    PASSWORD,
    SECRET,
    PlainCodec,
    bearer,
    build_identity_app,
    claims,
    client_for,
    enable_google_oauth,
    fake_codec,
    google_round_trip,
    google_sign_in,
    install_audit_spy,
    seed_totp,
    seed_user,
)
from runtime_fakes import fake_runtime
from structlog.testing import capture_logs

from solace_security.audit import AuditEventType as E
from solace_security.audit import AuditOutcome as O
from solace_security.auth import AuthSettings, JWTManager
from src import identity_wiring
from src.config import UserServiceSettings
from src.domain.value_objects import AccountStatus, UserRole
from src.infrastructure.jwt_service import (
    InMemoryTokenBlacklist,
    JWTConfig,
    JWTService,
    TokenInvalidError,
    TokenType,
)
from src.infrastructure.mfa_repository import InMemoryMFARepository
from src.infrastructure.oauth_google import GoogleIdentity
from src.infrastructure.password_service import PasswordConfig, PasswordService
from src.main import ServiceState
from src.mfa import MFAService, TOTPVerifier, hash_recovery_code

LOGIN = "/api/v1/auth/login"
VERIFY = "/api/v1/auth/mfa/verify"
LINK = "/api/v1/auth/oauth/google/link"
EXCHANGE = "/api/v1/auth/oauth/google/exchange"
RECOVERY = "abcde-fghij"
GOOGLE = GoogleIdentity(provider_user_id="g-1", email="alice@example.com", email_verified=True, name="Alice")


async def _challenge(c, email="alice@example.com") -> dict:
    r = await c.post(LOGIN, json={"email": email, "password": PASSWORD})
    assert r.status_code == 200, r.text
    return r.json()


async def _verify(c, token: str, code: str, **more):
    return await c.post(VERIFY, json={"mfa_token": token, "code": code, **more})


def _error(response) -> tuple[int, str]:
    return response.status_code, response.json()["error"]["code"]


def _wrong(secret: str) -> str:
    """Six digits that are not a code of now, nor of the steps around it."""
    now = int(time.time())
    good = {pyotp.TOTP(secret).at(now + 30 * offset) for offset in range(-3, 4)}
    return next(code for code in ("000000", "111111", "222222", "333333", "444444", "555555", "666666", "777777")
                if code not in good)


async def _down(*args, **kwargs):
    raise ConnectionError("synthetic-secret")


async def _enrolled(**overrides):
    app, state = build_identity_app(**overrides)
    user = await seed_user(state)
    return app, state, user, await seed_totp(state, user, recovery_codes=[RECOVERY])


# --- The answer of the login ---


async def test_mvp_344_enrolled_user_gets_an_mfa_challenge_not_tokens():
    app, state, _user, secret = await _enrolled()
    async with client_for(app) as c:
        challenge = await _challenge(c)
        assert set(challenge) == {"mfa_required", "mfa_token", "expires_in"}
        assert (challenge["mfa_required"], challenge["expires_in"]) == (True, 300)
        assert state.session_manager.get_statistics()["total_sessions"] == 0 and state.stats.get("logins", 0) == 0
        r = await _verify(c, challenge["mfa_token"], pyotp.TOTP(secret).now())
    assert r.status_code == 200 and r.headers["cache-control"] == "no-store"
    access, refresh = claims(r.json()["access_token"]), claims(r.json()["refresh_token"])
    assert (access["amr"], access["mfa"], access["roles"]) == (["pwd", "otp"], True, ["user"])
    assert access["loc"] == "en-US" and access["cns"]["ok"] is False     # every issuance path carries both
    assert (refresh["amr"], refresh["mfa"], refresh["sid"]) == (["pwd", "otp"], True, access["sid"])
    assert await state.session_manager.validate_session(UUID(access["sid"])) and state.stats["logins"] == 1


@pytest.mark.parametrize("role", [UserRole.CLINICIAN, UserRole.ADMIN])
async def test_mvp_344_privileged_role_without_a_factor_must_enroll(role):
    app, state = build_identity_app()
    await seed_user(state, email="staff@example.com", role=role)
    async with client_for(app) as c:
        body = await _challenge(c, "staff@example.com")
    assert set(body) == {"mfa_enrollment_required", "enrollment_token", "expires_in"}
    assert (body["mfa_enrollment_required"], body["expires_in"]) == (True, 600)
    assert claims(body["enrollment_token"])["type"] == "mfa_enroll"
    assert state.session_manager.get_statistics()["total_sessions"] == 0


@pytest.mark.parametrize("role", [UserRole.CLINICIAN, UserRole.ADMIN])
async def test_mvp_344_privileged_role_with_a_factor_gets_tokens_with_mfa(role):
    app, state = build_identity_app()
    secret = await seed_totp(state, await seed_user(state, role=role))
    async with client_for(app) as c:
        r = await _verify(c, (await _challenge(c))["mfa_token"], pyotp.TOTP(secret).now())
    access = claims(r.json()["access_token"])
    assert (access["roles"], access["mfa"]) == ([role.value], True)


@pytest.mark.parametrize("pending", [False, True], ids=["no-factor", "unconfirmed-factor"])
async def test_mvp_344_plain_user_without_a_factor_logs_in_directly(pending):
    app, state = build_identity_app()
    user = await seed_user(state)
    if pending:
        await seed_totp(state, user, confirmed=False)
    async with client_for(app) as c:
        body = await _challenge(c)
    access = claims(body["access_token"])
    assert (access["mfa"], access["amr"]) == (False, ["pwd"]) and body["token_type"] == "Bearer"


async def test_mvp_344_a_wrong_password_tells_nothing_about_the_factor():
    app, _state, *_ = await _enrolled()
    async with client_for(app) as c:
        r = await c.post(LOGIN, json={"email": "alice@example.com", "password": "Wrong-Horse-1"})
    assert _error(r) == (401, "INVALID_CREDENTIALS") and "mfa" not in r.text


@pytest.mark.parametrize("broken", ["store", "cipher-text", "missing"])
@pytest.mark.parametrize("role", [UserRole.USER, UserRole.CLINICIAN])
async def test_mvp_344_a_factor_that_cannot_be_looked_up_is_an_outage_never_no_factor(monkeypatch, broken, role):
    app, state = build_identity_app()
    user = await seed_user(state, role=role)
    secret = await seed_totp(state, user)
    async with client_for(app) as c:
        if broken == "store":
            monkeypatch.setattr(state.mfa_repository, "get_factor", _down)
        elif broken == "missing":
            state.mfa_service = None
        else:  # read only when a code is checked
            token = (await _challenge(c))["mfa_token"]
            state.mfa_repository._factors[user.user_id].secret_ciphertext = "enc:v1:another"
            with capture_logs() as logs:
                r = await _verify(c, token, pyotp.TOTP(secret).now())
        if broken != "cipher-text":
            with capture_logs() as logs:
                r = await c.post(LOGIN, json={"email": "alice@example.com", "password": PASSWORD})
    assert _error(r) == (503, "IDENTITY_BACKEND_UNAVAILABLE") and "token" not in r.json()
    assert state.session_manager.get_statistics()["total_sessions"] == 0
    assert any(e["event"] == "identity_backend_unavailable" for e in logs) and "synthetic-secret" not in repr(logs)


# --- The code ---


async def test_mvp_344_a_totp_code_cannot_be_replayed():
    app, _state, _user, secret = await _enrolled()
    code = pyotp.TOTP(secret).now()
    async with client_for(app) as c:
        first = await _verify(c, (await _challenge(c))["mfa_token"], code)
        second = await _verify(c, (await _challenge(c))["mfa_token"], code)
    assert first.status_code == 200
    assert _error(second) == (401, "MFA_INVALID")


async def test_mvp_344_an_older_code_does_not_work_after_a_newer_one():
    app, _state, _user, secret = await _enrolled()
    now = time.time()
    async with client_for(app) as c:
        first = await _verify(c, (await _challenge(c))["mfa_token"], pyotp.TOTP(secret).at(now + 30))
        second = await _verify(c, (await _challenge(c))["mfa_token"], pyotp.TOTP(secret).at(now))
    assert (first.status_code, second.status_code) == (200, 401)


async def test_mvp_344_one_code_sent_many_times_at_once_signs_in_once():
    app, state, _user, secret = await _enrolled()
    async with client_for(app) as c:
        tokens = [(await _challenge(c))["mfa_token"] for _ in range(5)]
        code = pyotp.TOTP(secret).now()
        answers = await asyncio.gather(*(_verify(c, token, code) for token in tokens))
    assert sorted(r.status_code for r in answers) == [200, 401, 401, 401, 401]
    assert state.session_manager.get_statistics()["total_sessions"] == 1


def test_mvp_344_window_is_one_step_either_side():
    secret = pyotp.random_base32()
    now = 1_800_000_000.0
    verifier = TOTPVerifier()
    totp = pyotp.TOTP(secret)
    assert verifier.matching_step(secret, totp.at(now), at=now) == int(now // 30)
    assert verifier.matching_step(secret, totp.at(now - 30), at=now) == int(now // 30) - 1
    assert verifier.matching_step(secret, totp.at(now + 30), at=now) == int(now // 30) + 1
    assert verifier.matching_step(secret, totp.at(now - 60), at=now) is None
    assert verifier.matching_step(secret, totp.at(now + 60), at=now) is None


def test_mvp_344_the_codes_are_those_of_rfc_6238():
    """Appendix B, SHA-1, cut to six digits."""
    secret = "GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ"
    for at, code in ((59, "287082"), (1111111109, "081804"), (1234567890, "005924"), (20000000000, "353130")):
        assert TOTPVerifier(window=0).matching_step(secret, code, at=at) == at // 30


@pytest.mark.parametrize("code", ["", "12345", "1234567", "12345\u0663", "abcdef", " 12345", "123456\n"])
def test_mvp_344_only_six_ascii_digits_are_a_code(code):
    assert TOTPVerifier().matching_step(pyotp.random_base32(), code) is None


@pytest.mark.parametrize("body", [
    {}, {"code": "123456", "recovery_code": RECOVERY}, {"code": "12345"}, {"code": "12345\u0663"}, {"code": "123456\n"},
    {"recovery_code": ""}, {"recovery_code": "a" * 33}, {"recovery_code": "\ud800"}, {"recovery_code": "\u00e4bcde"},
])
async def test_mvp_344_a_body_without_exactly_one_well_formed_code_is_refused(body):
    app, state, *_ = await _enrolled()
    async with client_for(app) as c:
        token = (await _challenge(c))["mfa_token"]
        r = await c.post(VERIFY, content=json.dumps({"mfa_token": token, **body}),
                         headers={"content-type": "application/json"})
    assert _error(r) == (422, "VALIDATION_ERROR")
    assert not any(key.startswith("mfa_") for key in state.failure_counter._entries)


async def test_mvp_344_recovery_code_works_once():
    app, _state, *_ = await _enrolled()
    async with client_for(app) as c:
        ok = await c.post(VERIFY, json={"mfa_token": (await _challenge(c))["mfa_token"], "recovery_code": RECOVERY})
        again = await c.post(VERIFY, json={"mfa_token": (await _challenge(c))["mfa_token"], "recovery_code": RECOVERY})
    assert ok.status_code == 200 and claims(ok.json()["access_token"])["amr"] == ["pwd", "otp"]
    assert _error(again) == (401, "MFA_INVALID")


def test_mvp_344_a_recovery_code_may_be_typed_in_capitals_and_without_the_dash():
    assert len(hash_recovery_code(RECOVERY)) == 64 and hash_recovery_code(RECOVERY) != hash_recovery_code("abcde-fghik")
    assert {hash_recovery_code(typed) for typed in (RECOVERY, "ABCDEFGHIJ", " abcde fghij ")} == {hash_recovery_code(RECOVERY)}


# --- Guessing ---


async def test_mvp_344_mfa_token_allows_five_wrong_codes_then_dies():
    app, _state, _user, secret = await _enrolled()
    async with client_for(app) as c:
        token = (await _challenge(c))["mfa_token"]
        for _ in range(5):
            assert _error(await _verify(c, token, _wrong(secret))) == (401, "MFA_INVALID")
        last = await _verify(c, token, pyotp.TOTP(secret).now())
    assert _error(last) == (401, "MFA_TOKEN_INVALID")


async def test_mvp_344_parallel_guesses_get_no_more_than_five(monkeypatch):
    """Counted after the check, any number of parallel guesses would pass."""
    app, state, _user, secret = await _enrolled()
    checked, verify = [], state.mfa_service.verify_code

    async def slow(user_id, code):
        checked.append(code)
        await asyncio.sleep(0.05)
        return await verify(user_id, code)

    monkeypatch.setattr(state.mfa_service, "verify_code", slow)
    async with client_for(app) as c:
        token = (await _challenge(c))["mfa_token"]
        answers = await asyncio.gather(*(_verify(c, token, _wrong(secret)) for _ in range(20)))
    assert len(checked) == 5
    assert sorted(_error(r)[1] for r in answers) == ["MFA_INVALID"] * 5 + ["MFA_TOKEN_INVALID"] * 15


async def test_mvp_344_ten_wrong_codes_lock_the_second_factor_of_the_account_whatever_the_token():
    app, state, _user, secret = await _enrolled()
    other = await seed_user(state, email="bob@example.com")
    others_secret = await seed_totp(state, other)
    async with client_for(app) as c:
        for _ in range(2):
            token = (await _challenge(c))["mfa_token"]
            for _ in range(5):
                assert (await _verify(c, token, _wrong(secret))).status_code == 401
        token = (await _challenge(c))["mfa_token"]
        locked = await _verify(c, token, pyotp.TOTP(secret).now())
        recovery = await c.post(VERIFY, json={"mfa_token": token, "recovery_code": RECOVERY})
        free = await _verify(c, (await _challenge(c, "bob@example.com"))["mfa_token"], pyotp.TOTP(others_secret).now())
    assert _error(locked) == _error(recovery) == (429, "MFA_LOCKED") and 0 < int(locked.headers["retry-after"]) <= 900
    assert free.status_code == 200
    assert await state.mfa_service.consume_recovery_code(_user.user_id, RECOVERY)  # a refused request used nothing up


async def test_mvp_344_a_right_code_starts_the_count_of_the_account_again():
    app, state, user, secret = await _enrolled()
    async with client_for(app) as c:
        for _ in range(2):
            token = (await _challenge(c))["mfa_token"]
            for _ in range(4):
                assert (await _verify(c, token, _wrong(secret))).status_code == 401
        assert (await _verify(c, token, pyotp.TOTP(secret).now())).status_code == 200
    assert f"mfa_fail:{user.user_id}" not in state.failure_counter._entries


async def test_mvp_344_without_a_count_nobody_gets_in(monkeypatch):
    app, state, _user, secret = await _enrolled()
    async with client_for(app) as c:
        token = (await _challenge(c))["mfa_token"]
        monkeypatch.setattr(state.failure_counter, "incr", _down)
        assert _error(await _verify(c, token, pyotp.TOTP(secret).now())) == (503, "IDENTITY_BACKEND_UNAVAILABLE")
        state.failure_counter = None
        assert _error(await _verify(c, token, pyotp.TOTP(secret).now())) == (503, "IDENTITY_BACKEND_UNAVAILABLE")
    assert state.session_manager.get_statistics()["total_sessions"] == 0


async def _changes_hash_on_the_way(state, monkeypatch, user) -> None:
    """The next right password is checked, and meanwhile a parallel login stores another hash of the same password."""
    verify = state.password_service.verify_password_async

    async def migrated_meanwhile(password, stored):
        result = await verify(password, stored)
        monkeypatch.setattr(state.password_service, "verify_password_async", verify)
        now = await state.user_repository.get_by_id(user.user_id)
        await state.user_repository.overwrite(now.model_copy(
            update={"password_hash": state.password_service.hash_password(PASSWORD)}))
        return result

    monkeypatch.setattr(state.password_service, "verify_password_async", migrated_meanwhile)


@pytest.mark.parametrize("how", ["own-login", "parallel-login"])
async def test_mvp_344_the_token_names_the_hash_that_the_login_leaves_behind(monkeypatch, how):
    """A login can migrate the hash. Named with the one from before, its token would always be refused."""
    app, state, user, secret = await _enrolled()
    if how == "own-login":
        old = PasswordService(PasswordConfig(argon2_time_cost=2, argon2_memory_cost=8192)).hash_password(PASSWORD)
        await state.user_repository.overwrite(user.model_copy(update={"password_hash": old}))
    else:
        old = user.password_hash
        await _changes_hash_on_the_way(state, monkeypatch, user)
    async with client_for(app) as c:
        token = (await _challenge(c))["mfa_token"]
        assert (await state.user_repository.get_by_id(user.user_id)).password_hash != old
        assert (await _verify(c, token, pyotp.TOTP(secret).now())).status_code == 200


# --- The token of the step ---


async def test_mvp_344_the_step_up_token_names_no_email_and_no_role():
    app, _state, *_ = await _enrolled()
    async with client_for(app) as c:
        body = claims((await _challenge(c))["mfa_token"])
    assert set(body) == {"sub", "type", "amr", "pwm", "jti", "iat", "nbf", "exp", "iss", "aud"}
    assert (body["type"], body["amr"], body["exp"] - body["iat"], len(body["pwm"])) == ("mfa", ["pwd"], 300, 16)


async def test_mvp_344_an_mfa_token_works_for_one_sign_in():
    app, _state, _user, secret = await _enrolled()
    async with client_for(app) as c:
        token = (await _challenge(c))["mfa_token"]
        assert (await _verify(c, token, pyotp.TOTP(secret).at(time.time()))).status_code == 200
        again = await _verify(c, token, pyotp.TOTP(secret).at(time.time() + 30))
    assert _error(again) == (401, "MFA_TOKEN_INVALID")


@pytest.mark.parametrize("kind", ["access", "refresh", "enrollment", "garbage"])
async def test_mvp_344_no_other_token_answers_the_challenge(kind):
    app, state, user, secret = await _enrolled()
    pair = state.jwt_service.generate_token_pair(user.user_id, user.email, "user", session_id=uuid4())
    token = {"access": pair.access_token, "refresh": pair.refresh_token, "garbage": "a.b.c",
             "enrollment": state.jwt_service.create_step_up_token(
                 user.user_id, TokenType.MFA_ENROLL, ("pwd",), user.password_hash)}[kind]
    async with client_for(app) as c:
        assert _error(await _verify(c, token, pyotp.TOTP(secret).now())) == (401, "MFA_TOKEN_INVALID")


@pytest.mark.parametrize("change", ["password", "suspended", "deleted"])
async def test_mvp_344_the_token_dies_with_the_password_and_the_account(change):
    app, state, user, secret = await _enrolled()
    async with client_for(app) as c:
        token = (await _challenge(c))["mfa_token"]
        now = await state.user_repository.get_by_id(user.user_id)
        if change == "password":
            now.password_hash = state.password_service.hash_password("Another-Horse-7")
        elif change == "suspended":
            now.status = AccountStatus.SUSPENDED
        if change == "deleted":
            await state.user_repository.delete(user.user_id)
        else:
            await state.user_repository.overwrite(now)
        r = await _verify(c, token, pyotp.TOTP(secret).now())
    assert _error(r) == (401, "MFA_TOKEN_INVALID")
    assert state.session_manager.get_statistics()["total_sessions"] == 0


async def test_mvp_344_a_password_changed_while_the_code_is_checked_ends_the_new_session(monkeypatch):
    app, state, user, secret = await _enrolled()
    create = state.session_manager.create_session

    async def changed_first(**kwargs):
        now = await state.user_repository.get_by_id(user.user_id)
        now.password_hash = "changed"
        await state.user_repository.overwrite(now)
        return await create(**kwargs)

    monkeypatch.setattr(state.session_manager, "create_session", changed_first)
    async with client_for(app) as c:
        r = await _verify(c, (await _challenge(c))["mfa_token"], pyotp.TOTP(secret).now())
    assert _error(r) == (401, "MFA_TOKEN_INVALID")
    assert await state.session_manager.get_user_sessions(user.user_id) == []


@pytest.mark.parametrize("token_type", [TokenType.MFA, TokenType.MFA_ENROLL])
async def test_mvp_344_a_step_up_token_opens_nothing_else(token_type):
    app, state, user, _secret = await _enrolled()
    token = state.jwt_service.create_step_up_token(user.user_id, token_type, ("pwd",), user.password_hash)
    async with client_for(app) as c:
        assert (await c.post("/api/v1/auth/logout", headers=bearer(token))).status_code == 401
        assert (await c.post("/api/v1/auth/refresh", json={"refresh_token": token})).status_code == 401
    shared = JWTManager(AuthSettings(secret_key=SECRET, issuer="solace-ai", audience="solace-ai-api"),
                        token_blacklist=InMemoryTokenBlacklist())
    assert shared.validate_access_token(token).success is False  # what every other service asks


async def test_mvp_344_the_holder_of_the_old_shared_secret_cannot_make_a_step_up_token():
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    public = key.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    service = JWTService(JWTConfig(secret_key=SECRET, algorithm="RS256", private_key_pem=pem.decode(), active_kid="k",
                                   public_keys={"k": public.decode()}), blacklist=InMemoryTokenBlacklist())
    user_id = uuid4()
    good = service.create_step_up_token(user_id, TokenType.MFA, ("pwd",), "hash")
    assert (await service.verify_step_up_token(good, token_type=TokenType.MFA)).user_id == user_id
    forged = jwt.encode(claims(good), SECRET, algorithm="HS256")
    with pytest.raises(TokenInvalidError):
        await service.verify_step_up_token(forged, token_type=TokenType.MFA)


def test_mvp_344_a_step_up_token_is_only_of_the_two_types():
    service = JWTService(JWTConfig(secret_key=SECRET))
    with pytest.raises(ValueError, match="step-up"):
        service.create_step_up_token(uuid4(), TokenType.ACCESS, ("pwd",), "hash")


# --- Google ---


async def test_mvp_344_a_google_sign_in_of_an_enrolled_account_needs_the_code_too():
    app, state = build_identity_app()
    enable_google_oauth(state, identity=GOOGLE)
    async with client_for(app) as c:
        first = (await google_sign_in(c)).json()
        user = await state.user_repository.get_by_id(UUID(claims(first["access_token"])["sub"]))
        secret = await seed_totp(state, user)
        before = state.session_manager.get_statistics()["total_sessions"]
        challenge = (await google_sign_in(c)).json()
        assert set(challenge) == {"mfa_required", "mfa_token", "expires_in"}
        assert state.session_manager.get_statistics()["total_sessions"] == before
        r = await _verify(c, challenge["mfa_token"], pyotp.TOTP(secret).now())
    access = claims(r.json()["access_token"])
    assert (access["amr"], access["mfa"]) == (["google", "otp"], True)


async def test_mvp_344_a_clinician_who_signs_in_with_google_must_enroll():
    app, state = build_identity_app()
    user = await seed_user(state, role=UserRole.CLINICIAN)
    await state.oauth_account_repository.link(user.user_id, "google", GOOGLE.provider_user_id)
    enable_google_oauth(state, identity=GOOGLE)
    async with client_for(app) as c:
        body = (await google_sign_in(c)).json()
    assert body["mfa_enrollment_required"] is True and claims(body["enrollment_token"])["amr"] == ["google"]


async def test_mvp_344_a_link_is_stored_and_still_asks_for_the_code(monkeypatch):
    spy = install_audit_spy(monkeypatch)
    app, state, user, secret = await _enrolled()
    enable_google_oauth(state, identity=GOOGLE)
    async with client_for(app) as c:
        query = parse_qs(urlparse((await google_round_trip(c)).headers["location"]).query)
        r = await c.post(LINK, json={"link_code": query["link_code"][0], "password": PASSWORD})
        assert r.status_code == 200 and r.json()["mfa_required"] is True and "access_token" not in r.json()
        assert await state.oauth_account_repository.get_user_id("google", "g-1") == user.user_id
        linked = [(call["outcome"], call["details"]["reason_code"]) for call in spy.calls if call["event_type"] is E.AUTH_OAUTH_LOGIN]
        assert linked == [(O.PARTIAL, "account_linked")]  # the link is for good; nobody is signed in yet
        done = await _verify(c, r.json()["mfa_token"], pyotp.TOTP(secret).now())
    assert claims(done.json()["access_token"])["amr"] == ["google", "otp"]


async def test_mvp_344_a_link_whose_password_got_a_new_hash_meanwhile_can_be_completed(monkeypatch):
    app, state, user, secret = await _enrolled()
    enable_google_oauth(state, identity=GOOGLE)
    async with client_for(app) as c:
        query = parse_qs(urlparse((await google_round_trip(c)).headers["location"]).query)
        await _changes_hash_on_the_way(state, monkeypatch, user)
        r = await c.post(LINK, json={"link_code": query["link_code"][0], "password": PASSWORD})
        assert (await state.user_repository.get_by_id(user.user_id)).password_hash != user.password_hash
        assert (await _verify(c, r.json()["mfa_token"], pyotp.TOTP(secret).now())).status_code == 200


# --- What is recorded ---


@pytest.mark.parametrize("google", [False, True], ids=["password", "google"])
@pytest.mark.parametrize("enrolled", [False, True])
async def test_mvp_344_a_sign_in_that_stops_at_the_second_factor_leaves_a_row(monkeypatch, google, enrolled):
    """Whoever sees the step knows that the password was right, so the trail has to know it too."""
    app, state = build_identity_app()
    user = await seed_user(state, role=UserRole.CLINICIAN)
    if enrolled:
        await seed_totp(state, user)
    await state.oauth_account_repository.link(user.user_id, "google", GOOGLE.provider_user_id)
    enable_google_oauth(state, identity=GOOGLE)
    spy = install_audit_spy(monkeypatch)
    async with client_for(app) as c:
        assert (await google_sign_in(c) if google else await c.post(
            LOGIN, json={"email": user.email, "password": PASSWORD})).status_code == 200
    event, path, amr = (E.AUTH_OAUTH_LOGIN, EXCHANGE, "google") if google else (E.AUTH_LOGIN_FAILED, LOGIN, "pwd")
    assert [(x["event_type"], x["outcome"], x["action"], x["actor_id"], x["details"]) for x in spy.calls] == [
        (event, O.PARTIAL, f"POST {path}", str(user.user_id),
         {"reason_code": "mfa_required" if enrolled else "mfa_enrollment_required", "amr": amr})]


async def test_mvp_344_the_audit_trail_names_the_challenge_only_when_it_is_answered(monkeypatch):
    spy = install_audit_spy(monkeypatch)
    app, _state, user, secret = await _enrolled()
    async with client_for(app) as c:
        token = (await _challenge(c))["mfa_token"]
        [asked] = spy.calls  # a right password, and nobody is signed in yet
        assert (asked["outcome"], asked["details"]["reason_code"]) == (O.PARTIAL, "mfa_required")
        spy.calls.clear()
        await _verify(c, token, _wrong(secret))
        await c.post(VERIFY, json={"mfa_token": token, "recovery_code": "zzzzz-zzzzz"})
        r = await _verify(c, token, pyotp.TOTP(secret).now())
        await _verify(c, "a.b.c", "123456")
    sid = claims(r.json()["access_token"])["sid"]
    rows = [(x["event_type"], x["outcome"], x["action"], x["actor_id"], x["details"]) for x in spy.calls]
    action, uid = f"POST {VERIFY}", str(user.user_id)
    assert rows == [
        (E.AUTH_MFA_FAILED, O.FAILURE, action, uid, {"reason_code": "bad_code"}),
        (E.AUTH_MFA_FAILED, O.FAILURE, action, uid, {"reason_code": "bad_recovery_code"}),
        (E.AUTH_LOGIN_SUCCEEDED, O.SUCCESS, action, uid, {"sid": sid, "amr": "pwd,otp", "mfa": True}),
        (E.AUTH_MFA_FAILED, O.DENIED, action, "anonymous", {"reason_code": "mfa_token_refused"}),
    ]


async def test_mvp_344_a_google_sign_in_a_recovery_code_and_a_lock_have_their_own_rows(monkeypatch):
    spy = install_audit_spy(monkeypatch)
    app, state, user, secret = await _enrolled()
    await state.oauth_account_repository.link(user.user_id, "google", GOOGLE.provider_user_id)
    enable_google_oauth(state, identity=GOOGLE)
    async with client_for(app) as c:
        token = (await google_sign_in(c)).json()["mfa_token"]
        spy.calls.clear()
        assert (await c.post(VERIFY, json={"mfa_token": token, "recovery_code": RECOVERY})).status_code == 200
        [row] = spy.calls
        assert row["event_type"] is E.AUTH_OAUTH_LOGIN and row["details"]["reason_code"] == "recovery_code"
        assert (row["details"]["amr"], row["details"]["mfa"]) == ("google,otp", True)
        for _ in range(10):
            await state.failure_counter.incr(f"mfa_fail:{user.user_id}", 900)
        await _verify(c, (await _challenge(c))["mfa_token"], pyotp.TOTP(secret).now())
    assert (spy.calls[-1]["event_type"], spy.calls[-1]["outcome"], spy.calls[-1]["details"]) == (
        E.AUTH_MFA_FAILED, O.DENIED, {"reason_code": "mfa_locked"})


async def test_mvp_344_an_outage_after_the_right_code_leaves_a_row(monkeypatch):
    app, state, _user, secret = await _enrolled()
    async with client_for(app) as c:
        token = (await _challenge(c))["mfa_token"]
        spy = install_audit_spy(monkeypatch)
        monkeypatch.setattr(state.session_manager, "create_session", _down)
        r = await _verify(c, token, pyotp.TOTP(secret).now())
    assert _error(r) == (503, "IDENTITY_BACKEND_UNAVAILABLE")
    assert [(x["event_type"], x["outcome"], x["details"]["reason_code"]) for x in spy.calls] == [
        (E.AUTH_LOGIN_FAILED, O.ERROR, "session_unavailable")]


@pytest.mark.parametrize("what", ["get_factor", "secret", "advance_last_used_step", "incr", "get_by_id", "is_blacklisted"])
async def test_mvp_344_an_outage_while_the_code_is_checked_leaves_a_row(monkeypatch, what):
    app, state, user, secret = await _enrolled()
    async with client_for(app) as c:
        token = (await _challenge(c))["mfa_token"]
        spy = install_audit_spy(monkeypatch)
        if what == "secret":
            state.mfa_repository._factors[user.user_id].secret_ciphertext = "enc:v1:another"
        else:
            store = {"incr": state.failure_counter, "get_by_id": state.user_repository,
                     "is_blacklisted": state.token_blacklist}.get(what, state.mfa_repository)
            monkeypatch.setattr(store, what, _down)
        r = await _verify(c, token, pyotp.TOTP(secret).now())
    assert _error(r) == (503, "IDENTITY_BACKEND_UNAVAILABLE")
    assert [(x["event_type"], x["outcome"], x["action"], x["actor_id"], x["details"]) for x in spy.calls] == [
        (E.AUTH_LOGIN_FAILED, O.ERROR, f"POST {VERIFY}", str(user.user_id), {"reason_code": "session_unavailable"})]


async def test_mvp_344_an_outage_of_the_factor_store_at_login_leaves_a_row(monkeypatch):
    spy = install_audit_spy(monkeypatch)
    fake_codec(monkeypatch)
    app, state, *_ = await _enrolled()
    monkeypatch.setattr(state.mfa_repository, "get_factor", _down)
    async with client_for(app) as c:
        assert (await c.post(LOGIN, json={"email": "alice@example.com", "password": PASSWORD})).status_code == 503
    assert [x["details"]["reason_code"] for x in spy.calls] == ["session_unavailable"]


async def test_mvp_344_no_code_token_or_secret_reaches_the_log():
    app, _state, _user, secret = await _enrolled()
    codes = [_wrong(secret), pyotp.TOTP(secret).now()]
    with capture_logs() as logs:
        async with client_for(app) as c:
            token = (await _challenge(c))["mfa_token"]
            for code in codes:
                await _verify(c, token, code)
            await c.post(VERIFY, json={"mfa_token": (await _challenge(c))["mfa_token"], "recovery_code": RECOVERY})
    assert logs and not [text for text in (*codes, token, secret, RECOVERY, "alice@example.com") if text in repr(logs)]


async def test_mvp_344_a_refresh_keeps_the_second_factor():
    app, _state, _user, secret = await _enrolled()
    async with client_for(app) as c:
        pair = (await _verify(c, (await _challenge(c))["mfa_token"], pyotp.TOTP(secret).now())).json()
        new = (await c.post("/api/v1/auth/refresh", json={"refresh_token": pair["refresh_token"]})).json()
    access = claims(new["access_token"])
    assert (access["amr"], access["mfa"]) == (["pwd", "otp"], True)


# --- Store and wiring ---


async def test_mvp_344_the_store_compares_and_sets():
    repo, user_id = InMemoryMFARepository(), uuid4()
    assert await repo.get_factor(user_id) is None and not await repo.advance_last_used_step(user_id, 5)
    assert await repo.upsert_pending_factor(user_id, "one", "k")
    assert (await repo.get_factor(user_id)).confirmed_at is None
    assert not await repo.advance_last_used_step(user_id, 5)  # not confirmed
    assert not await repo.confirm_factor(user_id, 5, [], secret_ciphertext="another")
    assert await repo.confirm_factor(user_id, 5, ["h1", "h2"], secret_ciphertext="one")
    assert not await repo.confirm_factor(user_id, 6, ["h3"], secret_ciphertext="one")
    assert not await repo.upsert_pending_factor(user_id, "two", "k")
    assert [await repo.advance_last_used_step(user_id, step) for step in (5, 4, 6, 6)] == [False, False, True, False]
    assert [await repo.consume_recovery_code(user_id, code) for code in ("h1", "h1", "h3", "h2")] == [True, False, False, True]
    assert not await repo.consume_recovery_code(uuid4(), "h2")
    assert await repo.delete_for_user(user_id) == 1 and await repo.delete_for_user(user_id) == 0
    assert await repo.get_factor(user_id) is None and not await repo.consume_recovery_code(user_id, "h2")


async def test_mvp_344_the_secret_is_bound_to_its_field_and_owner():
    calls = []

    class Codec(PlainCodec):
        def decrypt(self, value, *, field, owner_id):
            calls.append((field, owner_id))
            return super().decrypt(value, field=field, owner_id=owner_id)

    _app, state, user, secret = await _enrolled()
    service = MFAService(state.mfa_repository, codec=Codec())
    assert await service.verify_code(user.user_id, pyotp.TOTP(secret).now())
    assert calls == [("user_mfa_factors.secret", user.user_id)]
    assert secret not in repr(state.mfa_repository.__dict__)


async def test_mvp_344_identity_wires_the_service_and_the_counter():
    app = FastAPI()
    app.state.service = ServiceState()
    assert (app.state.service.mfa_service, app.state.service.mfa_repository, app.state.service.failure_counter) == (None,) * 3
    app.state.service.settings = UserServiceSettings()
    with capture_logs() as logs:
        await identity_wiring.start_identity(fake_runtime(environment="development"), app)
    state = app.state.service
    assert isinstance(state.mfa_service, MFAService) and isinstance(state.mfa_repository, InMemoryMFARepository)
    assert state.mfa_service._repository is state.mfa_repository
    assert state.failure_counter is state.step_up_guard._counter  # one store of counts
    assert any(e["event"] == "mfa_store_in_memory" and e["log_level"] == "warning" for e in logs)
