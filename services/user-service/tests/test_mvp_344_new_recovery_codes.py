"""MVP-344 (WS-08.F1): a user makes new recovery codes with a code, never with the session alone."""
from __future__ import annotations

import asyncio
import re
import time
from uuid import UUID, uuid4

import pyotp
import pytest
from identity_testkit import (
    PASSWORD,
    PlainCodec,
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
from src.domain.value_objects import AccountStatus, UserRole
from src.infrastructure.mfa_repository import CodeProof
from src.mfa import hash_recovery_code

NEW_CODES = "/api/v1/auth/mfa/recovery-codes"
LOGIN = "/api/v1/auth/login"
VERIFY = "/api/v1/auth/mfa/verify"
REAUTH = "/api/v1/auth/reauth"
ME = {"email": "alice@example.com", "password": PASSWORD}
OLD = ("abcde-fghij", "bcdef-ghijk")


def _code(secret: str, steps: int = 0) -> str:
    return pyotp.TOTP(secret).at(time.time() + 30 * steps)


def _wrong(secret: str) -> str:
    good = {_code(secret, steps) for steps in range(-3, 4)}
    return next(code for code in (f"{digit}" * 6 for digit in range(9)) if code not in good)


def _error(response) -> tuple[int, str]:
    return response.status_code, response.json()["error"]["code"]


async def _down(*args, **kwargs):
    raise ConnectionError("synthetic-secret")


async def _in_session(c, state, *, role=UserRole.USER, codes=OLD):
    """A user in a session from before their factor: its secret, the user and the headers."""
    user = await seed_user(state)
    auth = bearer((await login(c))["access_token"])
    if role is not UserRole.USER:
        await state.user_repository.overwrite(user.model_copy(update={"role": role}))
    return await seed_totp(state, user, recovery_codes=codes), user, auth


async def _works_at_login(c, recovery_code: str) -> bool:
    token = (await c.post(LOGIN, json=ME)).json()["mfa_token"]
    r = await c.post(VERIFY, json={"mfa_token": token, "recovery_code": recovery_code})
    return r.status_code == 200


# --- New codes for old ---


async def test_mvp_344_a_code_of_the_app_gives_ten_new_codes_and_ends_the_old_ones():
    app, state = build_identity_app()
    async with client_for(app) as c:
        secret, _user, auth = await _in_session(c, state)
        code = _code(secret)
        r = await c.post(NEW_CODES, headers=auth, json={"code": code})
        assert r.status_code == 200, r.text
        codes = r.json()["recovery_codes"]
        again = await c.post(NEW_CODES, headers=auth, json={"code": code})
        works = [await _works_at_login(c, one) for one in (*OLD, codes[0], codes[0], codes[9])]
    assert set(r.json()) == {"recovery_codes"} and r.headers["cache-control"] == "no-store"
    assert len(set(codes)) == 10 and all(re.fullmatch(r"[a-z0-9]{5}-[a-z0-9]{5}", one) for one in codes)
    assert _error(again) == (401, "MFA_INVALID")  # a code works once, here too
    assert works == [False, False, True, False, True]
    assert not any(one in repr(state.mfa_repository.__dict__) for one in codes)


async def test_mvp_344_a_recovery_code_does_too_and_goes_with_the_others():
    app, state = build_identity_app()
    async with client_for(app) as c:
        _secret, _user, auth = await _in_session(c, state)
        r = await c.post(NEW_CODES, headers=auth, json={"code": "ABCDE fghij"})
        assert r.status_code == 200, r.text
        for old in OLD:
            assert _error(await c.post(NEW_CODES, headers=auth, json={"code": old})) == (401, "MFA_INVALID")
        assert await _works_at_login(c, r.json()["recovery_codes"][4])


@pytest.mark.parametrize("body", [None, {}, {"code": None}, {"code": ""}, {"code": "a" * 65}, {"password": PASSWORD}])
async def test_mvp_344_the_session_alone_is_never_enough(body):
    app, state = build_identity_app()
    async with client_for(app) as c:
        _secret, user, auth = await _in_session(c, state)
        assert _error(await c.post(NEW_CODES, headers=auth, json=body)) == (422, "VALIDATION_ERROR")
    assert await state.mfa_service.consume_recovery_code(user.user_id, OLD[0])


async def test_mvp_344_a_code_alone_is_not_enough_either():
    """It takes an access token that names a session; the tokens of a half finished sign-in are none."""
    app, state = build_identity_app()
    async with client_for(app) as c:
        secret, user, auth = await _in_session(c, state)
        tokens = await login_step(c)
        no_session = state.jwt_service.generate_token_pair(user.user_id, user.email, "user").access_token
        assert (await c.post(NEW_CODES, json={"code": _code(secret)})).status_code == 401
        assert (await c.post(NEW_CODES, headers=bearer(tokens["mfa_token"]), json={"code": _code(secret)})).status_code == 401
        r = await c.post(NEW_CODES, headers=bearer(no_session), json={"code": _code(secret)})
        assert _error(r) == (401, "INVALID_TOKEN")
        assert (await c.post("/api/v1/auth/logout", headers=auth)).status_code == 204
        assert (await c.post(NEW_CODES, headers=auth, json={"code": _code(secret)})).status_code == 401
    assert await state.mfa_service.consume_recovery_code(user.user_id, OLD[0])


async def login_step(c) -> dict:
    return (await c.post(LOGIN, json=ME)).json()


FULL_WIDTH = "".join(chr(0xFF10 + digit) for digit in range(6))


@pytest.mark.parametrize("code", ["wrong", "zzzzz-zzzzz", "12345", FULL_WIDTH])
async def test_mvp_344_a_wrong_code_changes_nothing(code):
    app, state = build_identity_app()
    async with client_for(app) as c:
        secret, _user, auth = await _in_session(c, state)
        r = await c.post(NEW_CODES, headers=auth, json={"code": _wrong(secret) if code == "wrong" else code})
        assert _error(r) == (401, "MFA_INVALID")
        assert [await _works_at_login(c, one) for one in OLD] == [True, True]


@pytest.mark.parametrize("pending", [False, True])
async def test_mvp_344_without_a_confirmed_factor_there_is_nothing_to_renew(pending):
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        auth = bearer((await login(c))["access_token"])
        secret = await seed_totp(state, user, confirmed=False) if pending else pyotp.random_base32()
        for _ in range(7):  # there is no code to guess, so nothing is counted
            assert _error(await c.post(NEW_CODES, headers=auth, json={"code": _code(secret)})) == (400, "MFA_NOT_ENROLLED")
    assert not await state.mfa_service.has_confirmed_factor(user.user_id) and not state.failure_counter._entries


async def test_mvp_344_a_suspended_account_gets_no_codes():
    app, state = build_identity_app()
    async with client_for(app) as c:
        secret, user, auth = await _in_session(c, state)
        await state.user_repository.overwrite(user.model_copy(update={"status": AccountStatus.SUSPENDED}))
        r = await c.post(NEW_CODES, headers=auth, json={"code": _code(secret)})
    assert _error(r) == (401, "ACCOUNT_UNAVAILABLE")
    assert await state.mfa_service.consume_recovery_code(user.user_id, OLD[0])


# --- Guessing ---


async def test_mvp_344_the_fifth_wrong_code_ends_this_session_and_the_sign_in_stays_open(monkeypatch):
    """As at reauth: a stolen session gets five guesses, not five every 15 minutes. Whoever stole it must not lock the owner
    out."""
    app, state = build_identity_app()
    async with client_for(app) as c:
        secret, user, auth = await _in_session(c, state)
        other = await state.session_manager.create_session(user=user)
        sid = claims(auth["Authorization"].removeprefix("Bearer "))["sid"]
        spy, wrong = install_audit_spy(monkeypatch), {"code": _wrong(secret)}
        for _ in range(4):
            assert _error(await c.post(NEW_CODES, headers=auth, json=wrong)) == (401, "MFA_INVALID")
        assert await state.session_manager.validate_session(UUID(sid))
        assert _error(await c.post(NEW_CODES, headers=auth, json=wrong)) == (401, "SESSION_REVOKED")
        assert not await state.session_manager.validate_session(UUID(sid))
        assert _error(await c.post(NEW_CODES, headers=auth, json={"code": _code(secret)})) == (401, "UNAUTHORIZED")
        assert await state.session_manager.validate_session(other.session_id)
        assert f"mfa_fail:{user.user_id}" not in state.failure_counter._entries
        assert await _works_at_login(c, OLD[0])
    ended = [(x["outcome"], x["details"]["sid"], x["action"]) for x in spy.calls
             if x["event_type"] is E.AUTH_TOKEN_REVOKED and x["details"]["reason_code"] == "stepup_failures"]
    assert ended == [(O.SUCCESS, sid, f"POST {NEW_CODES}")]


async def test_mvp_344_guesses_at_once_are_no_more_than_five():
    app, state = build_identity_app()
    async with client_for(app) as c:
        secret, _user, auth = await _in_session(c, state)
        checked, verify = [], state.mfa_service.renew_recovery_codes

        async def counted(*args):
            checked.append(args)
            await asyncio.sleep(0.05)
            return await verify(*args)

        state.mfa_service.renew_recovery_codes = counted
        answers = await asyncio.gather(*(c.post(NEW_CODES, headers=auth, json={"code": _wrong(secret)}) for _ in range(7)))
    assert sorted(_error(r) for r in answers) == [
        *[(401, "MFA_INVALID")] * 4, (401, "SESSION_REVOKED"), *[(429, "MFA_LOCKED")] * 2]
    assert len(checked) == 5
    assert [r.headers["retry-after"] for r in answers if r.status_code == 429] == ["900"] * 2


async def test_mvp_344_a_session_that_cannot_be_ended_is_told_and_gets_no_more_guesses(monkeypatch):
    app, state = build_identity_app()
    async with client_for(app) as c:
        secret, _user, auth = await _in_session(c, state)
        spy, wrong = install_audit_spy(monkeypatch), {"code": _wrong(secret)}
        for _ in range(4):
            await c.post(NEW_CODES, headers=auth, json=wrong)
        with monkeypatch.context() as outage:
            outage.setattr(state.session_manager, "revoke_session", _down)
            assert _error(await c.post(NEW_CODES, headers=auth, json=wrong)) == (503, "IDENTITY_BACKEND_UNAVAILABLE")
        rows = [(x["event_type"], x["outcome"], x["details"]["reason_code"]) for x in spy.calls[-2:]]
        assert rows == [(E.AUTH_MFA_FAILED, O.FAILURE, "bad_code"), (E.AUTH_TOKEN_REVOKED, O.ERROR, "stepup_failures")]
        assert _error(await c.post(NEW_CODES, headers=auth, json={"code": _code(secret)})) == (429, "MFA_LOCKED")


@pytest.mark.parametrize("last", [REAUTH, NEW_CODES])
async def test_mvp_344_the_attempts_of_a_session_are_one_budget_with_those_of_reauth(last):
    app, state = build_identity_app()
    async with client_for(app) as c:
        secret, _user, auth = await _in_session(c, state)
        wrong = {"code": _wrong(secret)}
        for _ in range(4):
            r = await c.post(NEW_CODES if last == REAUTH else REAUTH, headers=auth, json=wrong)
            assert _error(r) == (401, "MFA_INVALID")
        assert _error(await c.post(last, headers=auth, json=wrong)) == (401, "SESSION_REVOKED")


async def test_mvp_344_the_right_code_at_the_fifth_attempt_still_counts():
    app, state = build_identity_app()
    async with client_for(app) as c:
        secret, _user, auth = await _in_session(c, state)
        for _ in range(4):
            await c.post(NEW_CODES, headers=auth, json={"code": _wrong(secret)})
        assert (await c.post(NEW_CODES, headers=auth, json={"code": _code(secret)})).status_code == 200


async def test_mvp_344_a_right_code_clears_the_count_and_leaves_no_key_behind():
    app, state = build_identity_app()
    async with client_for(app) as c:
        secret, user, auth = await _in_session(c, state)
        for _ in range(4):
            await c.post(NEW_CODES, headers=auth, json={"code": _wrong(secret)})
        assert (await c.post(NEW_CODES, headers=auth, json={"code": _code(secret)})).status_code == 200
        sid = claims(auth["Authorization"].removeprefix("Bearer "))["sid"]
        assert not [key for key in state.failure_counter._entries if sid in key or str(user.user_id) in key]
        assert _error(await c.post(NEW_CODES, headers=auth, json={"code": _wrong(secret)})) == (401, "MFA_INVALID")


# --- Two at once ---


@pytest.mark.parametrize("codes", ["same", "two recovery codes"])
async def test_mvp_344_of_calls_at_once_whose_code_is_gone_one_wins(codes):
    app, state = build_identity_app()
    async with client_for(app) as c:
        secret, _user, auth = await _in_session(c, state)
        sent = [_code(secret)] * 4 if codes == "same" else OLD
        answers = await asyncio.gather(*(c.post(NEW_CODES, headers=auth, json={"code": one}) for one in sent))
        won = [r for r in answers if r.status_code == 200]
        assert len(won) == 1 and {_error(r) for r in answers if r not in won} == {(401, "MFA_INVALID")}
        assert await _works_at_login(c, won[0].json()["recovery_codes"][0])


@pytest.mark.parametrize("lookup_fails", [False, True])
async def test_mvp_344_the_codes_that_a_later_call_replaced_are_not_shown(monkeypatch, lookup_fails):
    """Two codes of the app, one step apart: both are right. The first answer is held up until the second is out."""
    app, state = build_identity_app()
    audit, first_waits, go_on = install_audit_spy(monkeypatch), asyncio.Event(), asyncio.Event()
    async with client_for(app) as c:
        secret, user, auth = await _in_session(c, state)

        async def slow_once(event_type, **kwargs):
            await audit(event_type, **kwargs)
            if not first_waits.is_set():
                first_waits.set()
                await go_on.wait()

        monkeypatch.setattr("solace_security.audit_runtime.audit", slow_once)
        first = asyncio.create_task(c.post(NEW_CODES, headers=auth, json={"code": _code(secret)}))
        await asyncio.wait_for(first_waits.wait(), 5)
        second = await c.post(NEW_CODES, headers=auth, json={"code": _code(secret, 1)})
        if lookup_fails:
            monkeypatch.setattr(state.mfa_repository, "has_recovery_code", _down)
        go_on.set()
        late = await asyncio.wait_for(first, 5)
    assert second.status_code == 200, second.text
    assert await state.mfa_service.consume_recovery_code(user.user_id, second.json()["recovery_codes"][0])
    if lookup_fails:  # nobody can say; these codes can be the only ones there are
        assert late.status_code == 200 and len(late.json()["recovery_codes"]) == 10
    else:
        assert _error(late) == (409, "RECOVERY_CODES_REPLACED") and "recovery_codes" not in late.text


async def test_mvp_344_a_code_of_another_secret_replaces_nothing():
    """The factor was reset and set up again while the code of the old app was checked."""
    _app, state = build_identity_app()
    user, repo = await seed_user(state), state.mfa_repository
    await seed_totp(state, user, recovery_codes=OLD)
    old_secret = PlainCodec().encrypt("old", field="f", owner_id=user.user_id)
    now = int(time.time() // 30)
    assert not await repo.replace_recovery_codes(user.user_id, ["a" * 64], CodeProof(step=now, secret_ciphertext=old_secret))
    assert not await repo.replace_recovery_codes(uuid4(), ["a" * 64], CodeProof(recovery_hash=hash_recovery_code(OLD[0])))
    assert await repo.consume_recovery_code(user.user_id, hash_recovery_code(OLD[0]))


# --- Outages ---


@pytest.mark.parametrize("what", ["get_factor", "replace_recovery_codes", "incr", "get_by_id"])
async def test_mvp_344_an_outage_costs_neither_the_code_nor_the_old_ones(monkeypatch, what):
    app, state = build_identity_app()
    async with client_for(app) as c:
        _secret, user, auth = await _in_session(c, state, codes=OLD[:1])
        spy = install_audit_spy(monkeypatch)
        store = {"incr": state.failure_counter, "get_by_id": state.user_repository}.get(what, state.mfa_repository)
        with monkeypatch.context() as outage:
            outage.setattr(store, what, _down)
            r = await c.post(NEW_CODES, headers=auth, json={"code": OLD[0]})
        assert _error(r) == (503, "IDENTITY_BACKEND_UNAVAILABLE") and "synthetic-secret" not in r.text
        rows = [(x["event_type"], x["outcome"], x["details"]["reason_code"]) for x in spy.calls]
        assert rows == ([(E.SECURITY_EVENT, O.ERROR, "recovery_codes_replaced")] if what == "replace_recovery_codes" else [])
        assert (await c.post(NEW_CODES, headers=auth, json={"code": OLD[0]})).status_code == 200  # the user's last code


async def test_mvp_344_a_count_that_cannot_be_cleared_costs_no_codes(monkeypatch):
    app, state = build_identity_app()
    async with client_for(app) as c:
        secret, _user, auth = await _in_session(c, state)
        monkeypatch.setattr(state.failure_counter, "clear", _down)
        r = await c.post(NEW_CODES, headers=auth, json={"code": _code(secret)})
    assert r.status_code == 200 and len(r.json()["recovery_codes"]) == 10


# --- What is recorded ---


async def test_mvp_344_success_and_every_refusal_are_in_the_audit_trail(monkeypatch):
    app, state = build_identity_app()
    async with client_for(app) as c:
        user = await seed_user(state)
        auth = bearer((await login(c))["access_token"])
        sid = claims(auth["Authorization"].removeprefix("Bearer "))["sid"]
        spy = install_audit_spy(monkeypatch)
        with capture_logs() as logs:
            await c.post(NEW_CODES, headers=auth, json={"code": "123456"})
            secret = await seed_totp(state, user, recovery_codes=OLD)
            codes = (await c.post(NEW_CODES, headers=auth, json={"code": _code(secret)})).json()["recovery_codes"]
            for code in (_wrong(secret), OLD[0], _wrong(secret)):
                await c.post(NEW_CODES, headers=auth, json={"code": code})
            state.failure_counter._entries[f"stepup_fail:{sid}"] = (5, float("inf"))  # five others are being checked
            await c.post(NEW_CODES, headers=auth, json={"code": _wrong(secret)})
            await state.user_repository.overwrite(user.model_copy(update={"status": AccountStatus.SUSPENDED}))
            await c.post(NEW_CODES, headers=auth, json={"code": _code(secret)})
    assert [(x["event_type"], x["outcome"], x["details"]["reason_code"]) for x in spy.calls] == [
        (E.AUTH_MFA_FAILED, O.DENIED, "mfa_not_enrolled"),
        (E.SECURITY_EVENT, O.SUCCESS, "recovery_codes_replaced"),
        (E.AUTH_MFA_FAILED, O.FAILURE, "bad_code"),
        (E.AUTH_MFA_FAILED, O.FAILURE, "bad_recovery_code"),
        (E.AUTH_MFA_FAILED, O.FAILURE, "bad_code"),
        (E.AUTH_MFA_FAILED, O.DENIED, "mfa_attempts_used_up"),
        (E.AUTH_MFA_FAILED, O.DENIED, "account_unavailable")]
    assert {(x["action"], x["subject_user_id"], x["details"]["sid"]) for x in spy.calls} == {
        (f"POST {NEW_CODES}", str(user.user_id), sid)}
    assert logs and not [text for text in (secret, *codes, *OLD, "@example.com") if text in repr(logs) + repr(spy.calls)]
