"""WS-08.F6: the way back into an account belongs to its owner.

A stranger who knows an address cannot use up the reset mails of its owner. A second factor of an account whose mailbox nobody had
proved ends with the reset through that mailbox. And the old sign-in path, which knows no second factor, is out of reach."""
from __future__ import annotations

import ast
import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx
import pyotp
import pytest
from fastapi import FastAPI
from identity_testkit import (
    PASSWORD,
    bearer,
    build_identity_app,
    client_for,
    install_audit_spy,
    login,
    seed_totp,
    seed_user,
)
from runtime_fakes import fake_runtime

from solace_security.audit import AuditEventType as E
from solace_security.audit import AuditOutcome as O
from solace_security.audit_runtime import sanitize_details
from src import api_auth, auth, main, password_reset
from src.domain.service import ServiceIntegrationSettings
from src.domain.value_objects import UserRole
from src.infrastructure.mfa_repository import InMemoryMFARepository
from src.mfa import hash_recovery_code

V1 = "/api/v1/auth"
FORGOT, RESET, LOGIN = f"{V1}/password/forgot", f"{V1}/password/reset", f"{V1}/login"
CHANGE = "/api/v1/users/me/password"
START, CONFIRM = f"{V1}/mfa/enroll/start", f"{V1}/mfa/enroll/confirm"
EMAIL, NEW, NEWER = "alice@example.com", "Brand-New-Horse-3", "Newer-Horse-4"
STRANGER, OWNER = "198.51.100.7", "203.0.113.9"
CODE = "aaaaa-bbbbb"
STAFF = pytest.mark.parametrize("role", [UserRole.CLINICIAN, UserRole.ADMIN])
ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "services" / "user-service" / "src"


@pytest.fixture(autouse=True)
def _fresh_budgets():
    api_auth._reset_resend_throttle()
    yield
    api_auth._reset_resend_throttle()


@pytest.fixture
async def world(monkeypatch):
    app, state = build_identity_app()
    async with client_for(app) as client:
        yield SimpleNamespace(app=app, state=state, client=client, mails=state.reset_mailer.sent,
                              spy=install_audit_spy(monkeypatch))


@pytest.fixture
def minutes(monkeypatch):
    """Moves the clock of the budgets and of the links to this many minutes from now."""
    passed, monotonic = timedelta(), api_auth.time.monotonic

    class Moved(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.now(tz) + passed

    def move(to: int) -> None:
        nonlocal passed
        passed = timedelta(minutes=to)

    monkeypatch.setattr(api_auth, "time", SimpleNamespace(monotonic=lambda: monotonic() + passed.total_seconds()))
    monkeypatch.setattr(password_reset, "datetime", Moved)
    return move


async def _use_the_total_up(world) -> None:
    """Ten mails, asked for by strangers in four networks."""
    for n in range(1, 5):
        await _forgot(world, f"198.51.100.{n}", times=3)
    assert len(world.mails) == 10


async def _forgot(world, address: str, times: int = 1, **headers: str) -> set[tuple[int, str]]:
    """Ask for reset links from this network address; the different answers."""
    transport = httpx.ASGITransport(app=world.app, client=(address, 40000))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        answers = [await c.post(FORGOT, json={"email": EMAIL}, headers=headers) for _ in range(times)]
    return {(r.status_code, r.text) for r in answers}


async def _reset(world, new: str = NEW) -> httpx.Response:
    """Reset with a new mailed link. The rows of what came before are left out."""
    await world.state.password_reset.request_reset(EMAIL)
    world.spy.calls.clear()
    return await world.client.post(RESET, json={"token": world.mails[-1][1], "new_password": new})


async def _change_password(world, old: str, new: str, *, recovery_code: str | None = None) -> httpx.Response:
    """Log in, with this recovery code if there is a second factor, and change the password in the app."""
    tokens = await login(world.client, password=old)
    if recovery_code is not None:
        r = await world.client.post(f"{V1}/mfa/verify", json={"mfa_token": tokens["mfa_token"], "recovery_code": recovery_code})
        assert r.status_code == 200, r.text
        tokens = r.json()
    return await world.client.post(CHANGE, headers=bearer(tokens["access_token"]),
                                   json={"current_password": old, "new_password": new})


async def _enroll(world, password: str) -> None:
    """Log in and set a second factor up in the new session."""
    headers = bearer((await login(world.client, password=password))["access_token"])
    secret = (await world.client.post(START, headers=headers)).json()["secret"]
    done = await world.client.post(CONFIRM, headers=headers, json={"code": pyotp.TOTP(secret).now()})
    assert done.status_code == 200, done.text


async def _has_factor(world, user) -> bool:
    return await world.state.mfa_service.has_confirmed_factor(user.user_id)


async def _down(*args: Any, **kwargs: Any) -> Any:
    raise ConnectionError("synthetic-secret")


# --- HUNT-identity-2: the reset mails ---


async def test_ws08_f6_a_stranger_who_locks_the_account_does_not_use_up_the_way_back(world) -> None:
    await seed_user(world.state)
    accepted = {(202, '{"status":"accepted"}')}
    assert await _forgot(world, STRANGER, times=4) == accepted and len(world.mails) == 3
    for _ in range(5):
        await world.client.post(LOGIN, json={"email": EMAIL, "password": "Wrong-Horse-1"})
    assert (await world.client.post(LOGIN, json={"email": EMAIL, "password": PASSWORD})).status_code == 401
    assert await _forgot(world, OWNER) == accepted and len(world.mails) == 4
    r = await world.client.post(RESET, json={"token": world.mails[-1][1], "new_password": NEW})
    assert r.status_code == 200 and (await login(world.client, password=NEW))["access_token"]


async def test_ws08_f6_one_address_gets_at_most_ten_mails_an_hour_from_everybody(world) -> None:
    await seed_user(world.state)
    answers = set()
    for n in range(1, 7):
        answers |= await _forgot(world, f"198.51.100.{n}", times=3)
    assert answers == {(202, '{"status":"accepted"}')} and len(world.mails) == 10


async def test_ws08_f6_refused_requests_of_one_client_do_not_count_for_the_address(world) -> None:
    await seed_user(world.state)
    await _forgot(world, STRANGER, times=30)
    for n in range(1, 5):
        await _forgot(world, f"203.0.113.{n}", times=3)
    assert len(world.mails) == 10


@pytest.mark.parametrize(("again", "mails"), [
    ("2001:db8:1:2:ffff::9", 3),  # one connection has a whole /64
    ("2001:db8:1:3::1", 4),
], ids=["same-network", "other-network"])
async def test_ws08_f6_an_ipv6_network_is_one_client(world, again, mails) -> None:
    await seed_user(world.state)
    await _forgot(world, "2001:db8:1:2::1", times=3)
    await _forgot(world, again)
    assert len(world.mails) == mails


async def test_ws08_f6_an_ipv4_address_in_its_ipv6_form_is_the_same_client(world) -> None:
    await seed_user(world.state)
    await _forgot(world, STRANGER, times=3)
    await _forgot(world, f"::ffff:{STRANGER}")
    assert len(world.mails) == 3


async def test_ws08_f6_a_header_that_the_client_wrote_gives_no_new_budget(world, monkeypatch) -> None:
    monkeypatch.setenv("TRUSTED_PROXY_HOPS", "0")
    await seed_user(world.state)
    for n in range(5):
        await _forgot(world, STRANGER, **{"X-Forwarded-For": f"203.0.113.{n}"})
    assert len(world.mails) == 3


async def test_ws08_f6_a_request_that_sent_no_mail_costs_its_client_nothing(world, minutes) -> None:
    await seed_user(world.state)
    await _use_the_total_up(world)
    for minute in (5, 15, 25):
        minutes(minute)
        await _forgot(world, OWNER)
    assert len(world.mails) == 10  # the newest of them still works
    minutes(61)
    await _forgot(world, OWNER, times=4)
    assert len(world.mails) == 13


async def test_ws08_f6_no_flood_keeps_the_owner_without_a_link_that_works(world, minutes) -> None:
    """Whoever asks, and however often: while no link of the account works, the next request is mailed."""
    await seed_user(world.state)
    await _use_the_total_up(world)
    accepted = {(202, '{"status":"accepted"}')}
    minutes(29)
    assert await _forgot(world, OWNER) == accepted and len(world.mails) == 10
    minutes(31)
    assert await _forgot(world, OWNER, times=5) == accepted and len(world.mails) == 11
    minutes(59)
    assert await _forgot(world, STRANGER, times=5) == accepted and len(world.mails) == 11
    r = await world.client.post(RESET, json={"token": world.mails[-1][1], "new_password": NEW})
    assert r.status_code == 200


async def test_ws08_f6_a_neighbour_in_the_network_of_the_owner_does_not_keep_them_out_either(world, minutes) -> None:
    """A clinic is one client: one address for all of its people."""
    await seed_user(world.state)
    await _forgot(world, OWNER, times=5)
    assert len(world.mails) == 3
    minutes(31)
    await _forgot(world, OWNER, times=5)
    assert len(world.mails) == 4


async def test_ws08_f6_a_flood_stays_within_twelve_mails_an_hour(world, minutes) -> None:
    await seed_user(world.state)
    for minute in range(0, 60, 2):
        minutes(minute)
        for n in range(1, 7):
            await _forgot(world, f"198.51.100.{n}")
    assert 10 < len(world.mails) <= 12


def _mails_end_with(world, monkeypatch, *results: bool | None) -> None:
    """The next mails end like this and reach nobody; those after them go out."""
    left, deliver = list(results), world.state.reset_mailer.send

    async def send(user, token, *, expiry_minutes):
        return left.pop(0) if left else await deliver(user, token, expiry_minutes=expiry_minutes)

    monkeypatch.setattr(world.state.reset_mailer, "send", send)


async def test_ws08_f6_a_refused_mail_over_the_budget_does_not_keep_the_next_one_back(world, minutes, monkeypatch) -> None:
    """A link that reached nobody is none that works."""
    await seed_user(world.state)
    await _use_the_total_up(world)
    minutes(31)
    _mails_end_with(world, monkeypatch, False, False)
    accepted = {(202, '{"status":"accepted"}')}
    assert await _forgot(world, OWNER, times=2) == accepted and len(world.mails) == 10
    assert await _forgot(world, OWNER, times=3) == accepted and len(world.mails) == 11
    r = await world.client.post(RESET, json={"token": world.mails[-1][1], "new_password": NEW})
    assert r.status_code == 200


async def test_ws08_f6_refused_mails_that_used_the_budget_up_do_not_keep_the_next_one_back(world, monkeypatch) -> None:
    await seed_user(world.state)
    _mails_end_with(world, monkeypatch, False, False, False)
    await _forgot(world, OWNER, times=3)
    assert world.mails == []
    await _forgot(world, OWNER, times=2)
    assert len(world.mails) == 1


async def test_ws08_f6_a_mail_that_may_have_arrived_keeps_its_link(world, minutes, monkeypatch) -> None:
    """Else every link would be dead on arrival while the mails are slow, and nothing would bound their number."""
    await seed_user(world.state)
    await _use_the_total_up(world)
    minutes(31)
    tokens: list[str] = []

    async def arrives_late(user, token, *, expiry_minutes):
        tokens.append(token)

    monkeypatch.setattr(world.state.reset_mailer, "send", arrives_late)
    await _forgot(world, STRANGER, times=5)
    assert len(tokens) == 1
    r = await world.client.post(RESET, json={"token": tokens[0], "new_password": NEW})
    assert r.status_code == 200


def _mailer(monkeypatch, notification_service) -> password_reset.PasswordResetMailer:
    """The real mailer; this function answers in the place of notification-service."""
    async def headers(target_service, *, on_behalf_of=None):
        return {}

    monkeypatch.setattr(password_reset, "service_auth_headers", headers)
    return password_reset.PasswordResetMailer(
        settings=ServiceIntegrationSettings(notification_service_url="http://n.test", frontend_url="https://app.example"),
        http_client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(notification_service)))


@pytest.mark.parametrize(("error", "sent"), [
    (httpx.ConnectError, False), (httpx.ConnectTimeout, False), (httpx.PoolTimeout, False), (httpx.WriteError, False),
    (httpx.ReadTimeout, None), (httpx.ReadError, None), (httpx.RemoteProtocolError, None), (httpx.DecodingError, None),
])
async def test_ws08_f6_the_mailer_tells_a_mail_that_was_not_sent_from_a_lost_answer(monkeypatch, error, sent) -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise error("synthetic")

    assert await _mailer(monkeypatch, fail).send(SimpleNamespace(email=EMAIL), "raw-token", expiry_minutes=30) is sent


@pytest.mark.parametrize(("status", "sent"), [
    (202, True),
    (400, False), (401, False), (403, False), (404, False), (422, False), (429, False), (503, False),
    (500, None), (502, None), (504, None),
])
async def test_ws08_f6_only_an_answer_from_before_the_sending_proves_that_no_mail_went_out(monkeypatch, status, sent) -> None:
    """Notification-service answers 502 also for a mail that the relay has but did not confirm within 7 s."""
    mailer = _mailer(monkeypatch, lambda request: httpx.Response(status))
    assert await mailer.send(SimpleNamespace(email=EMAIL), "raw-token", expiry_minutes=30) is sent


def _slow_relay(world, monkeypatch) -> list[str]:
    """Every mail arrives, and notification-service has given up on it before: 502. The tokens of the mails."""
    inbox: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        link = json.loads(request.content)["variables"]["reset_link"]
        inbox.append(parse_qs(urlsplit(link).query)["token"][0])
        return httpx.Response(502, json={"error": {"code": "DELIVERY_FAILED"}})

    monkeypatch.setattr(world.state.password_reset, "_mailer", _mailer(monkeypatch, answer))
    return inbox


async def test_ws08_f6_the_link_of_a_mail_that_arrived_in_spite_of_a_502_works(world, monkeypatch) -> None:
    await seed_user(world.state)
    inbox = _slow_relay(world, monkeypatch)
    await _forgot(world, OWNER)
    r = await world.client.post(RESET, json={"token": inbox[-1], "new_password": NEW})
    assert r.status_code == 200 and (await login(world.client, password=NEW))["access_token"]


async def test_ws08_f6_a_flood_stays_within_twelve_mails_an_hour_while_the_relay_is_slow(world, minutes, monkeypatch) -> None:
    await seed_user(world.state)
    inbox = _slow_relay(world, monkeypatch)
    for minute in range(0, 60, 2):
        minutes(minute)
        for n in range(1, 7):
            await _forgot(world, f"198.51.100.{n}")
    assert 10 < len(inbox) <= 12
    r = await world.client.post(RESET, json={"token": inbox[-1], "new_password": NEW})
    assert r.status_code == 200


async def test_ws08_f6_a_refused_mail_ends_its_own_link_only(world) -> None:
    alice, bob = await seed_user(world.state), await seed_user(world.state, email="bob@example.com")
    store, hashes = world.state.password_reset_store, [password_reset.hash_reset_token(name) for name in ("used", "alice", "bob")]
    later = datetime.now(UTC) + timedelta(minutes=30)
    await store.issue(alice.user_id, hashes[0], later)
    assert await store.redeem(hashes[0]) == alice.user_id
    await store.issue(alice.user_id, hashes[1], later)
    await store.issue(bob.user_id, hashes[2], later)
    for token_hash in (*hashes[:2], "unknown"):
        await store.withdraw(token_hash)
    assert [await store.redeem(token_hash) for token_hash in hashes] == [None, None, bob.user_id]
    assert await store.delete_for_user(alice.user_id) == 1  # what the used one proved is kept


# --- HUNT-identity-3: a second factor that somebody else set up ---


async def test_ws08_f6_the_factor_of_a_foreign_registration_ends_with_the_reset(world) -> None:
    """The owner opened the verification link of a registration that a stranger had made."""
    user = await seed_user(world.state)
    await _enroll(world, PASSWORD)
    r = await _reset(world)
    assert (r.status_code, r.json()) == (200, {"status": "password_reset", "second_factor_removed": True})
    [row] = [call for call in world.spy.calls if call["event_type"] is E.AUTH_PASSWORD_RESET]
    assert (row["outcome"], row["details"]["stores"]) == (O.SUCCESS, "identity_mfa=1")
    assert sanitize_details(row["details"]) == row["details"]
    assert not await _has_factor(world, user)
    assert (await login(world.client, password=NEW))["access_token"]


async def test_ws08_f6_the_recovery_codes_go_with_the_factor(world) -> None:
    user = await seed_user(world.state)
    await seed_totp(world.state, user, recovery_codes=[CODE])
    assert (await _reset(world)).status_code == 200
    assert not await world.state.mfa_repository.has_recovery_code(user.user_id, hash_recovery_code(CODE))


async def test_ws08_f6_a_google_account_of_the_same_address_proves_the_mailbox_too(world) -> None:
    """Google confirmed the address before anything was linked, and the account may have been made that way."""
    user = await seed_user(world.state)
    await world.state.oauth_account_repository.link(user.user_id, "google", "g-1")
    await seed_totp(world.state, user)
    assert (await _reset(world)).json() == {"status": "password_reset", "google_link_removed": True}
    assert await _has_factor(world, user)


async def test_ws08_f6_a_factor_that_one_reset_kept_stays_at_the_next(world) -> None:
    """The first reset removes the Google link that proved the mailbox, but not what it proved."""
    user = await seed_user(world.state)
    await world.state.oauth_account_repository.link(user.user_id, "google", "g-1")
    await seed_totp(world.state, user)
    assert (await _reset(world)).json() == {"status": "password_reset", "google_link_removed": True}
    for new in (NEWER, NEW):
        assert (await _reset(world, new)).json() == {"status": "password_reset"}
    answer = (await world.client.post(LOGIN, json={"email": EMAIL, "password": NEW})).json()
    assert answer["mfa_required"] is True and "access_token" not in answer


@pytest.mark.parametrize("factor_first", [True, False], ids=["factor-before-change", "factor-after-change"])
async def test_ws08_f6_a_password_change_ends_the_google_link_but_not_what_it_proved(world, factor_first) -> None:
    user = await seed_user(world.state)
    await world.state.oauth_account_repository.link(user.user_id, "google", "g-1")
    if factor_first:
        await seed_totp(world.state, user, recovery_codes=[CODE])
    r = await _change_password(world, PASSWORD, NEW, recovery_code=CODE if factor_first else None)
    assert (r.status_code, r.json()["google_link_removed"]) == (200, True)
    if not factor_first:
        await seed_totp(world.state, user)
    assert (await _reset(world, NEWER)).json() == {"status": "password_reset"} and await _has_factor(world, user)


async def test_ws08_f6_a_password_change_without_a_google_link_proves_nothing(world) -> None:
    """The stranger who registered the address knows its password, too."""
    user = await seed_user(world.state)
    assert (await _change_password(world, PASSWORD, NEW)).status_code == 204
    await seed_totp(world.state, user)
    assert (await _reset(world, NEWER)).json()["second_factor_removed"] is True


async def test_ws08_f6_a_link_that_was_used_after_the_factor_is_no_proof(world) -> None:
    """A reset judges the factor that it finds. A link used later than the factor, such as one from before this rule, says nothing
    of who set the factor up."""
    user = await seed_user(world.state)
    await seed_totp(world.state, user)
    await world.state.password_reset.request_reset(EMAIL)
    used = password_reset.hash_reset_token(world.mails[-1][1])
    assert await world.state.password_reset_store.redeem(used) == user.user_id
    assert (await _reset(world)).json()["second_factor_removed"] is True and not await _has_factor(world, user)


@STAFF
async def test_ws08_f6_a_clinician_or_an_admin_never_loses_the_factor_by_a_mail(world, role) -> None:
    user = await seed_user(world.state, role=role)
    await seed_totp(world.state, user)
    r = await _reset(world)
    assert (r.status_code, r.json()) == (200, {"status": "password_reset"})
    assert "stores" not in world.spy.calls[-1]["details"] and await _has_factor(world, user)
    answer = (await world.client.post(LOGIN, json={"email": EMAIL, "password": NEW})).json()
    assert answer["mfa_required"] is True and "access_token" not in answer


async def test_ws08_f6_a_factor_that_the_owner_of_the_mailbox_set_up_stays(world) -> None:
    user = await seed_user(world.state)
    assert (await _reset(world)).status_code == 200
    await _enroll(world, NEW)
    r = await _reset(world, NEWER)
    assert (r.status_code, r.json()) == (200, {"status": "password_reset"}) and await _has_factor(world, user)
    answer = (await world.client.post(LOGIN, json={"email": EMAIL, "password": NEWER})).json()
    assert answer["mfa_required"] is True and "access_token" not in answer


async def test_ws08_f6_a_link_that_was_only_mailed_or_replaced_proves_nothing(world) -> None:
    """A stranger can ask for the mails, too."""
    user = await seed_user(world.state)
    for _ in range(2):
        await world.state.password_reset.request_reset(EMAIL)
    await world.state.password_reset_store.revoke(user.user_id)
    await seed_totp(world.state, user)
    assert (await _reset(world)).json()["second_factor_removed"] is True


@pytest.mark.parametrize("role", list(UserRole))
async def test_ws08_f6_a_factor_that_waits_for_its_first_code_cannot_be_turned_on_after_the_reset(world, role) -> None:
    user = await seed_user(world.state, role=role)
    secret = await seed_totp(world.state, user, confirmed=False)
    r = await _reset(world)
    assert (r.status_code, r.json()) == (200, {"status": "password_reset"})  # it was no factor yet
    assert "stores" not in world.spy.calls[-1]["details"]
    assert await world.state.mfa_service.confirm_enrollment(user.user_id, pyotp.TOTP(secret).now()) is None


async def test_ws08_f6_a_factor_that_cannot_be_deleted_keeps_the_password_and_the_link(world, monkeypatch) -> None:
    user = await seed_user(world.state)
    await seed_totp(world.state, user)
    with monkeypatch.context() as patch:
        patch.setattr(InMemoryMFARepository, "delete_for_user", _down)
        r = await _reset(world)
    assert r.status_code == 503 and "synthetic" not in r.text
    assert (await world.state.user_repository.get_by_id(user.user_id)).password_hash == user.password_hash
    r = await world.client.post(RESET, json={"token": world.mails[-1][1], "new_password": NEW})
    assert r.status_code == 200 and r.json()["second_factor_removed"] is True


async def test_ws08_f6_a_session_that_may_be_left_does_not_hide_the_removed_factor(world, monkeypatch) -> None:
    user = await seed_user(world.state)
    await seed_totp(world.state, user)
    monkeypatch.setattr(world.state.session_manager, "revoke_all_user_sessions", _down)
    r = await _reset(world)
    assert r.status_code == 503 and "second factor was removed" in r.json()["error"]["message"]
    [row] = [call for call in world.spy.calls if call["event_type"] is E.AUTH_PASSWORD_RESET]
    assert row["details"]["stores"] == "identity_mfa=1"


async def test_ws08_f6_main_gives_the_reset_the_factors_of_the_service(monkeypatch) -> None:
    monkeypatch.setenv("USER_SERVICE_FRONTEND_URL", "https://app.example")
    state = await main.build_user_service_state(fake_runtime(redis=None), FastAPI())
    assert state.mfa_repository is not None and state.password_reset._factors is state.mfa_repository
    assert state.password_reset_store._oauth_accounts is state.oauth_account_repository


# --- AUD-WS-08-2: the old sign-in path ---

OLD_PATH = {"AuthenticationService", "create_authentication_service", "refresh_access_token"}


async def test_ws08_f6_no_state_of_the_service_offers_the_old_sign_in(monkeypatch) -> None:
    monkeypatch.setenv("USER_SERVICE_FRONTEND_URL", "https://app.example")
    state = await main.build_user_service_state(fake_runtime(redis=None), FastAPI())
    assert [name for name, value in vars(state).items() if isinstance(value, auth.AuthenticationService)] == []
    assert not hasattr(state, "auth_service")


def test_ws08_f6_no_code_of_the_service_reaches_the_old_sign_in() -> None:
    """Names, attributes and imports; the definitions themselves wait for WS-12.13."""
    users, minting = set(), set()
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        skipped = {id(inner) for node in tree.body if getattr(node, "name", None) in OLD_PATH for inner in ast.walk(node)}
        for node in ast.walk(tree):
            if id(node) in skipped:
                continue
            for field in ("id", "attr", "name"):
                name = getattr(node, field, None)
                if name in OLD_PATH and not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                    users.add((path.name, name))
                if field == "attr" and name == "generate_token_pair":
                    minting.add(path.name)
    assert users == set()
    assert minting == {"auth.py"}  # issue_token_pair


def test_ws08_f6_the_module_says_that_the_old_sign_in_waits_for_the_owner() -> None:
    for old in (auth.AuthenticationService, auth.create_authentication_service):
        assert "WS-12.13" in (old.__doc__ or "")


# --- What clients and people read ---


def _section(text: str, heading: str) -> str:
    match = re.search(rf"^#+ {re.escape(heading)}$(.*?)(?=^#|\Z)", text, re.M | re.S)
    assert match, heading
    return " ".join(match.group(1).split())


def test_ws08_f6_the_contract_says_who_counts_and_when_the_second_factor_goes() -> None:
    text = (ROOT / "docs" / "api" / "auth.md").read_text(encoding="utf-8")
    forgot = _section(text, f"`POST {FORGOT}`")
    assert [part for part in ("3 an hour", "10 an hour", "network address", "no link of the account works", "12 mails an hour")
            if part not in forgot] == []
    reset = _section(text, f"`POST {RESET}`")
    assert [part for part in ('"second_factor_removed": true', "clinician", "administrator", "also when the link to Google is gone")
            if part not in reset] == []
    link = _section(text, f"`POST {V1}/oauth/google/link`")
    assert "second factor that the other person set up" in link


def test_ws08_f6_the_limit_of_the_first_reset_is_known() -> None:
    text = (ROOT / "docs" / "KNOWN-LIMITATIONS.md").read_text(encoding="utf-8")
    section = _section(text, "2.8 Data and accounts")
    assert "first reset" in section and "takes the second factor off" in section
    assert "newest mail" in section and "12 mails an hour" in section


@pytest.mark.parametrize(("name", "heading"), [
    ("api/auth.md", f"`POST {FORGOT}`"), ("KNOWN-LIMITATIONS.md", "2.8 Data and accounts")])
def test_ws08_f6_the_docs_say_when_a_mail_that_never_came_delays_the_next(name, heading) -> None:
    section = _section((ROOT / "docs" / name).read_text(encoding="utf-8"), heading)
    assert [part for part in ("did not take", "reports a failed delivery", "no answer", "30 minutes") if part not in section] == []
    assert "refused by the mail service" not in section  # it can report that for a mail that arrives


def test_ws08_f6_the_docs_do_not_promise_that_a_reset_stops_the_guessing() -> None:
    limits = _section((ROOT / "docs" / "KNOWN-LIMITATIONS.md").read_text(encoding="utf-8"), "2.8 Data and accounts")
    assert "cannot keep the owner out" not in limits
    assert [part for part in ("lock it again", "at once after the reset", "no operator command lifts a lock") if part not in limits] == []
    text = (ROOT / "docs" / "api" / "auth.md").read_text(encoding="utf-8")
    reset = _section(text, f"`POST {RESET}`")
    assert [part for part in ("can lock it again", "directly after the `200`") if part not in reset] == []


async def test_ws08_f6_a_stranger_can_lock_the_account_again_after_the_reset(world) -> None:
    """The limit that the docs name. A login that comes first is not touched by it, and another reset lifts the lock again."""
    await seed_user(world.state)
    assert (await _reset(world)).status_code == 200
    tokens = await login(world.client, password=NEW)
    for _ in range(5):
        await world.client.post(LOGIN, json={"email": EMAIL, "password": "Wrong-Horse-1"})
    assert (await world.client.post(LOGIN, json={"email": EMAIL, "password": NEW})).status_code == 401
    refreshed = await world.client.post(f"{V1}/refresh", json={"refresh_token": tokens["refresh_token"]})
    assert refreshed.status_code == 200
    assert (await _reset(world, NEWER)).status_code == 200 and (await login(world.client, password=NEWER))["access_token"]
