"""WS-08.F5: a new password also ends the links to Google accounts.

Whoever held an account for a moment may have linked a Google account of their own. The person who then sets a new password,
with "Forgot password" or in the app, ends that way in too, and learns that Google sign-in has to be linked again."""
from __future__ import annotations

import asyncio
import re
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import bcrypt
import httpx
import pytest
from fastapi import FastAPI
from identity_testkit import (
    PASSWORD,
    bearer,
    build_identity_app,
    client_for,
    enable_google_oauth,
    google_round_trip,
    install_audit_spy,
    login,
    seed_user,
)
from runtime_fakes import fake_runtime

from solace_security.audit import AuditEventType as E
from solace_security.audit import AuditOutcome as O
from solace_security.audit_runtime import sanitize_details
from src import api_auth, main
from src.api import router as users_router
from src.domain.value_objects import AccountStatus, UserRole
from src.infrastructure.oauth_google import GoogleIdentity

V1 = "/api/v1"
FORGOT, RESET, CHANGE = f"{V1}/auth/password/forgot", f"{V1}/auth/password/reset", f"{V1}/users/me/password"
EXCHANGE, LINK = f"{V1}/auth/oauth/google/exchange", f"{V1}/auth/oauth/google/link"
SETUP = f"{V1}/users/account-setup"
EMAIL = "alice@example.com"
NEW = "Brand-New-Horse-3"
THEIRS, OWN = "g-somebody-else", "g-their-own"
BOTH_WAYS = pytest.mark.parametrize("way", ["reset", "change"])
DOCS = Path(__file__).resolve().parents[3] / "docs"


@pytest.fixture(autouse=True)
def _fresh_budgets():
    api_auth._reset_resend_throttle()
    yield
    api_auth._reset_resend_throttle()


@pytest.fixture
async def world(monkeypatch):
    """An account to which somebody else has linked their Google account; that one proves the same address."""
    app, state = build_identity_app()
    user = await seed_user(state, email=EMAIL)
    enable_google_oauth(state, identity=GoogleIdentity(THEIRS, EMAIL, True))
    async with client_for(app) as client:
        yield SimpleNamespace(app=app, state=state, user=user, uid=user.user_id, client=client,
                              accounts=state.oauth_account_repository, spy=install_audit_spy(monkeypatch))


async def _linked(world, *subjects: str) -> None:
    for subject in subjects or (THEIRS,):
        await world.accounts.link(world.uid, "google", subject)


def _links(world) -> int:
    return sum(owner == world.uid for owner in world.accounts._links.values())


async def _token(world) -> str:
    """The token of a mailed link."""
    assert (await world.client.post(FORGOT, json={"email": EMAIL})).status_code == 202
    return world.state.reset_mailer.sent[-1][1]


async def _sets(world, way: str, new: str = NEW) -> httpx.Response:
    """The person sets a new password. The rows of what comes before it are left out."""
    if way == "reset":
        send = {"url": RESET, "json": {"token": await _token(world), "new_password": new}}
    else:
        headers = bearer((await login(world.client))["access_token"])
        send = {"url": CHANGE, "headers": headers, "json": {"current_password": PASSWORD, "new_password": new}}
    world.spy.calls.clear()
    return await world.client.post(**send)


async def _callback(world) -> dict[str, str]:
    query = parse_qs(urlsplit((await google_round_trip(world.client)).headers["location"]).query)
    return {name: value for name, [value] in query.items()}


async def _link(world, code: str, password: str) -> httpx.Response:
    return await world.client.post(LINK, json={"link_code": code, "password": password})


def _error(response: httpx.Response) -> tuple[int, str]:
    return response.status_code, response.json()["error"]["code"]


async def _sessions(world) -> int:
    return len(await world.state.session_manager.get_user_sessions(world.uid))


async def _down(*args: Any, **kwargs: Any) -> Any:
    raise ConnectionError(f"synthetic-secret {EMAIL}")


# --- The way in is closed ---


@BOTH_WAYS
async def test_ws08_f5_after_a_new_password_the_google_account_of_somebody_else_opens_nothing(world, way) -> None:
    await _linked(world, THEIRS, OWN)
    bystander = uuid4()
    await world.accounts.link(bystander, "google", "g-bystander")
    assert "code" in await _callback(world)
    assert (await _sets(world, way)).is_success
    assert _links(world) == 0 and await world.accounts.get_user_id("google", "g-bystander") == bystander
    answer = await _callback(world)
    assert answer["error"] == "account_link_required" and set(answer) == {"error", "link_code"}
    assert _error(await _link(world, answer["link_code"], PASSWORD)) == (401, "INVALID_CREDENTIALS")
    assert _links(world) == 0


@BOTH_WAYS
async def test_ws08_f5_the_person_links_their_own_google_account_again(world, way) -> None:
    await _linked(world)
    assert (await _sets(world, way)).is_success
    enable_google_oauth(world.state, identity=GoogleIdentity(OWN, EMAIL, True))
    r = await _link(world, (await _callback(world))["link_code"], NEW)
    assert r.status_code == 200 and "access_token" in r.json()
    assert await world.accounts.get_user_id("google", OWN) == world.uid and _links(world) == 1


@BOTH_WAYS
async def test_ws08_f5_a_google_account_with_another_address_comes_back_only_with_the_password(world, way) -> None:
    """The limit that the contract names: the link was found by Google's own ID, and without it only the address leads to
    the account. A Google account that has a new address since then opens a new, empty account."""
    await _linked(world, OWN)
    enable_google_oauth(world.state, identity=GoogleIdentity(OWN, "alice.new@example.com", True))
    assert "code" in await _callback(world) and await world.accounts.get_user_id("google", OWN) == world.uid
    assert (await _sets(world, way)).json()["google_link_removed"] is True
    assert set(await _callback(world)) == {"code"}  # no account_link_required
    assert await world.accounts.get_user_id("google", OWN) not in (None, world.uid)
    assert (await login(world.client, password=NEW))["access_token"]


async def test_ws08_f5_the_password_change_of_the_service_removes_the_links_too(world) -> None:
    """No route calls it today."""
    await _linked(world)
    svc = world.state.user_service
    assert not (await svc.change_password(world.uid, "Wrong-Horse-1", "new-hash")).success and _links(world) == 1
    assert (await svc.change_password(world.uid, PASSWORD, "new-hash")).success and _links(world) == 0


async def test_ws08_f5_a_service_that_knows_no_links_changes_no_password(world) -> None:
    await _linked(world)
    world.state.user_service._oauth_accounts = None
    result = await world.state.user_service.change_password(world.uid, PASSWORD, "new-hash")
    assert (result.success, result.error_code) == (False, "SERVICE_UNAVAILABLE")
    assert (await world.state.user_repository.get_by_id(world.uid)).password_hash == world.user.password_hash


async def test_ws08_f5_main_gives_the_reset_the_links_of_the_service(monkeypatch) -> None:
    monkeypatch.setenv("USER_SERVICE_FRONTEND_URL", "https://app.example")
    state = await main.build_user_service_state(fake_runtime(redis=None), FastAPI())
    assert state.oauth_account_repository is not None
    assert state.password_reset._oauth_accounts is state.oauth_account_repository


# --- What does not remove a link ---


async def test_ws08_f5_a_login_that_stores_the_same_password_in_a_new_form_keeps_the_links(world) -> None:
    await _linked(world)
    old_form = bcrypt.hashpw(PASSWORD.encode(), bcrypt.gensalt(rounds=4)).decode()
    await world.state.user_repository.overwrite(world.user.model_copy(update={"password_hash": old_form}))
    await login(world.client)
    assert (await world.state.user_repository.get_by_id(world.uid)).password_hash.startswith("$argon2")
    assert _links(world) == 1


async def test_ws08_f5_a_refused_change_keeps_the_links(world) -> None:
    await _linked(world)
    headers = bearer((await login(world.client))["access_token"])
    r = await world.client.post(CHANGE, headers=headers, json={"current_password": "Wrong-Horse-1", "new_password": NEW})
    assert _error(r) == (400, "INVALID_PASSWORD") and _links(world) == 1
    r = await world.client.post(RESET, json={"token": "x" * 40, "new_password": NEW})
    assert _error(r) == (400, "INVALID_RESET_TOKEN") and _links(world) == 1


async def test_ws08_f5_a_change_that_is_sent_again_keeps_a_link_of_the_new_password(world) -> None:
    """The first answer may be all that was lost. The password is there already, and the links of before it went with it."""
    assert (await _sets(world, "change")).status_code == 204
    headers = bearer((await login(world.client, password=NEW))["access_token"])
    await _linked(world, OWN)
    r = await world.client.post(CHANGE, headers=headers, json={"current_password": PASSWORD, "new_password": NEW})
    assert (r.status_code, r.content) == (204, b"") and _links(world) == 1
    assert world.spy.calls[-1]["details"].get("stores") is None


# --- All or none ---


@BOTH_WAYS
async def test_ws08_f5_links_that_cannot_be_removed_keep_the_old_password(world, monkeypatch, way) -> None:
    await _linked(world)
    with monkeypatch.context() as outage:
        outage.setattr(world.accounts, "delete_for_user", _down)
        r = await _sets(world, way)
    assert _error(r) == ((503, "IDENTITY_BACKEND_UNAVAILABLE") if way == "reset" else (400, "CHANGE_FAILED"))
    assert "synthetic" not in r.text and _links(world) == 1
    assert (await world.state.user_repository.get_by_id(world.uid)).password_hash == world.user.password_hash
    if way == "reset":  # the mailed link was not used up
        token = world.state.reset_mailer.sent[-1][1]
        assert (await world.client.post(RESET, json={"token": token, "new_password": NEW})).status_code == 200
        assert _links(world) == 0


async def test_ws08_f5_without_a_store_of_links_no_password_changes(world) -> None:
    headers = bearer((await login(world.client))["access_token"])
    world.state.oauth_account_repository = None
    r = await world.client.post(CHANGE, headers=headers, json={"current_password": PASSWORD, "new_password": NEW})
    assert _error(r) == (503, "IDENTITY_BACKEND_UNAVAILABLE")
    assert (await world.state.user_repository.get_by_id(world.uid)).password_hash == world.user.password_hash


# --- What the person is told ---


@pytest.mark.parametrize("links", [0, 1, 2])
async def test_ws08_f5_the_reset_says_that_google_has_to_be_linked_again(world, links) -> None:
    for subject in (THEIRS, OWN)[:links]:
        await _linked(world, subject)
    r = await _sets(world, "reset")
    assert (r.status_code, r.json()) == (
        200, {"status": "password_reset"} | ({"google_link_removed": True} if links else {}))


async def test_ws08_f5_the_change_says_that_google_has_to_be_linked_again(world) -> None:
    await _linked(world)
    r = await _sets(world, "change")
    assert (r.status_code, r.json()) == (200, {"google_link_removed": True})


async def test_ws08_f5_a_change_without_a_link_answers_as_before(world) -> None:
    r = await _sets(world, "change")
    assert (r.status_code, r.content) == (204, b"")


async def test_ws08_f5_who_only_asks_for_a_link_learns_nothing_of_google(world) -> None:
    before = await world.client.post(FORGOT, json={"email": EMAIL})
    await _linked(world)
    after, nobody = [await world.client.post(FORGOT, json={"email": email}) for email in (EMAIL, "ghost@example.com")]
    assert before.json() == after.json() == nobody.json() == {"status": "accepted"}
    assert {r.status_code for r in (before, after, nobody)} == {202}


@pytest.mark.parametrize("linked", [True, False])
@BOTH_WAYS
async def test_ws08_f5_devices_that_stay_logged_in_do_not_hide_that_the_link_is_gone(world, monkeypatch, way, linked) -> None:
    """A repeat finds no link any more, so this answer is the only one that can say it."""
    if linked:
        await _linked(world)
    monkeypatch.setattr(world.state.session_manager, "revoke_all_user_sessions", _down)
    r = await _sets(world, way)
    message = r.json()["error"]["message"]
    assert _error(r) == (503, "IDENTITY_BACKEND_UNAVAILABLE") and message.startswith("Your password was changed, but")
    assert ("Google" in message) is linked
    assert ("Log in with the email address of this account" in message) is linked  # Google need not have the same one
    assert world.spy.calls[-1]["details"].get("stores") == ("oauth_accounts=1" if linked else None)


# --- The audit trail ---


@pytest.mark.parametrize("links", [0, 1, 2])
@pytest.mark.parametrize("way, event", [("reset", E.AUTH_PASSWORD_RESET), ("change", E.AUTH_PASSWORD_CHANGED)])
async def test_ws08_f5_the_audit_row_counts_the_links_and_names_none(world, way, event, links) -> None:
    for subject in (THEIRS, OWN)[:links]:
        await _linked(world, subject)
    assert (await _sets(world, way)).is_success
    [row] = [call for call in world.spy.calls if call["event_type"] is event]
    assert (row["outcome"], row["subject_user_id"]) == (O.SUCCESS, str(world.uid))
    assert row["details"].get("stores") == (f"oauth_accounts={links}" if links else None)
    assert sanitize_details(row["details"]) == row["details"]  # the trail keeps it as it is
    assert not [text for text in (THEIRS, OWN, EMAIL) if text in repr(world.spy.calls)]


async def test_ws08_f5_a_change_without_an_answer_says_that_the_links_may_be_gone(world, monkeypatch) -> None:
    """The change commits and the connection drops: the same request, sent again, finds the new password and no link."""
    await _linked(world)
    change = world.state.user_repository.change_password

    async def answer_lost(*args, **kwargs):
        await change(*args, **kwargs)
        raise ConnectionError

    monkeypatch.setattr(world.state.user_repository, "change_password", answer_lost)
    assert _error(await _sets(world, "change")) == (400, "CHANGE_FAILED") and _links(world) == 0
    [row] = world.spy.calls
    assert (row["outcome"], row["details"]["reason_code"], row["details"]["stores"]) == (
        O.ERROR, "password_change_unavailable", "oauth_accounts")


async def test_ws08_f5_a_change_that_is_cancelled_says_that_the_links_may_be_gone(world, monkeypatch) -> None:
    await _linked(world)
    change, stored = world.state.user_repository.change_password, asyncio.Event()

    async def stalls(*args, **kwargs):
        await change(*args, **kwargs)
        stored.set()
        await asyncio.sleep(60)

    monkeypatch.setattr(world.state.user_repository, "change_password", stalls)
    request = asyncio.create_task(_sets(world, "change"))
    await asyncio.wait_for(stored.wait(), 10)
    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request
    [row] = world.spy.calls
    assert (row["outcome"], row["subject_user_id"], row["details"]) == (
        O.ERROR, str(world.uid), {"reason_code": "cancelled", "stores": "oauth_accounts"})


async def test_ws08_f5_a_change_that_the_store_refused_says_nothing_of_links(world, monkeypatch) -> None:
    await _linked(world)
    headers = bearer((await login(world.client))["access_token"])
    world.spy.calls.clear()
    hashed = world.state.password_service.hash_password_async

    async def suspended_meanwhile(password):
        world.state.user_repository._users[world.uid].status = AccountStatus.SUSPENDED
        return await hashed(password)

    monkeypatch.setattr(world.state.password_service, "hash_password_async", suspended_meanwhile)
    r = await world.client.post(CHANGE, headers=headers, json={"current_password": PASSWORD, "new_password": NEW})
    assert _error(r) == (400, "CHANGE_FAILED") and _links(world) == 1
    [row] = world.spy.calls
    assert row["outcome"] is O.ERROR and "stores" not in row["details"]


# --- A Google sign-in that began before the change ---


@BOTH_WAYS
async def test_ws08_f5_a_login_code_from_before_opens_nothing(world, way) -> None:
    """Also when the person has linked their own Google account within the 60 seconds of the code."""
    await _linked(world)
    codes = [(await _callback(world))["code"] for _ in range(2)]
    assert (await _sets(world, way)).is_success
    before = await _sessions(world)
    assert _error(await world.client.post(EXCHANGE, json={"code": codes[0]})) == (401, "ACCOUNT_UNAVAILABLE")
    await _linked(world, OWN)
    assert _error(await world.client.post(EXCHANGE, json={"code": codes[1]})) == (401, "ACCOUNT_UNAVAILABLE")
    assert await _sessions(world) == before == 0


@pytest.mark.parametrize("password, answer", [(PASSWORD, (401, "INVALID_CREDENTIALS")), (NEW, (400, "INVALID_CODE"))])
@BOTH_WAYS
async def test_ws08_f5_a_link_code_from_before_links_nothing_with_either_password(world, way, password, answer) -> None:
    """Whoever began that sign-in need not be the one who set the new password."""
    code = (await _callback(world))["link_code"]
    assert (await _sets(world, way)).is_success
    assert _error(await _link(world, code, password)) == answer
    assert _links(world) == 0 and await _sessions(world) == 0
    [row] = [call for call in world.spy.calls if call["event_type"] is E.AUTH_LOGIN_FAILED]
    assert row["subject_user_id"] == str(world.uid) and THEIRS not in repr(world.spy.calls)
    assert (await _link(world, (await _callback(world))["link_code"], NEW)).status_code == 200


async def test_ws08_f5_a_link_code_that_names_no_password_links_nothing(world) -> None:
    """One that the release before this one stored."""
    await world.state.oauth_code_store.put("old", {"user_id": str(world.uid), "subject": THEIRS, "flow": "link"})
    assert _error(await _link(world, "old", PASSWORD)) == (400, "INVALID_CODE") and _links(world) == 0


async def test_ws08_f5_the_code_store_holds_no_password_hash(world) -> None:
    await _callback(world)
    [(payload, _expiry)] = world.state.oauth_code_store._entries.values()
    assert payload["flow"] == "link" and world.user.password_hash not in repr(payload)


@BOTH_WAYS
async def test_ws08_f5_a_link_just_before_the_change_goes_with_it_and_opens_no_session(world, monkeypatch, way) -> None:
    """The race of the two, with the link first. The other order needs the database: see tests/realinfra."""
    code, link, answers = (await _callback(world))["link_code"], world.accounts.link, []

    async def then_the_change(*args, **kwargs):
        monkeypatch.setattr(world.accounts, "link", link)
        await link(*args, **kwargs)
        assert _links(world) == 1
        answers.append(await _sets(world, way))

    monkeypatch.setattr(world.accounts, "link", then_the_change)
    r = await _link(world, code, PASSWORD)
    assert [answer.json()["google_link_removed"] for answer in answers] == [True]
    assert _error(r) == (401, "INVALID_CREDENTIALS") and _links(world) == 0 and await _sessions(world) == 0


# --- The first password of an account that an operator made ---


async def test_ws08_f5_no_link_can_exist_while_a_set_up_link_works() -> None:
    """Nobody knows the password that provisioning gives, so nothing can be linked. The only way to another one before the
    set-up link is "Forgot password", and that ends the set-up link."""
    app, state = build_identity_app()
    app.include_router(users_router, prefix=V1)
    made = await state.user_service.provision_privileged_account(
        email="doc@example.com", display_name="Doc One", phone_e164="+15555550100", role=UserRole.CLINICIAN)
    enable_google_oauth(state, identity=GoogleIdentity(THEIRS, "doc@example.com", True))
    async with client_for(app) as client:
        world = SimpleNamespace(client=client)
        held = (await _callback(world))["link_code"]
        assert (await _link(world, (await _callback(world))["link_code"], PASSWORD)).status_code == 401
        assert state.oauth_account_repository._links == {}
        done = await client.post(SETUP, json={"token": made.setup_token, "new_password": NEW})
        assert done.status_code == 204
        assert _error(await _link(world, held, NEW)) == (400, "INVALID_CODE")  # from before the first password
        assert state.oauth_account_repository._links == {}

        again = await state.account_token_repository.issue(made.user_id, "account_setup", timedelta(hours=72))
        assert (await client.post(FORGOT, json={"email": "doc@example.com"})).status_code == 202
        token = state.reset_mailer.sent[-1][1]
        assert (await client.post(RESET, json={"token": token, "new_password": "Other-Horse-5"})).status_code == 200
        assert (await client.post(SETUP, json={"token": again, "new_password": NEW})).status_code == 400


# --- The documents ---


def test_ws08_f5_the_schema_shows_both_answers_of_a_change() -> None:
    app, _state = build_identity_app()
    schema = app.openapi()
    answers = schema["paths"][CHANGE]["post"]["responses"]
    assert "content" not in answers["204"] and "PasswordChangeResponse" in str(answers["200"])
    assert "google_link_removed" in schema["components"]["schemas"]["ResetPasswordResponse"]["properties"]


def _section(text: str, heading: str) -> str:
    match = re.search(rf"^#+ {re.escape(heading)}$(.*?)(?=^#|\Z)", text, re.M | re.S)
    assert match, heading
    return " ".join(match.group(1).split())


@pytest.mark.parametrize("path", [RESET, CHANGE])
def test_ws08_f5_the_contract_tells_the_app_what_to_show(path) -> None:
    section = _section((DOCS / "api" / "auth.md").read_text(encoding="utf-8"), f"`POST {path}`")
    assert [text for text in ("google_link_removed", "link", "again", "`200`") if text not in section] == []
    shown = re.search(r'Then say "([^"]+)"', section)
    assert shown and "Log in with the email address of this account and your new password" in shown[1]
    assert "same address" in shown[1]  # a Google account with another one opens a new account
    assert "[another address](#a-google-account-with-another-address)" in section


def test_ws08_f5_the_contract_tells_of_a_google_account_with_another_address() -> None:
    text = (DOCS / "api" / "auth.md").read_text(encoding="utf-8")
    limit = _section(text, "A Google account with another address")
    assert [part for part in ("new, empty account", "email address of the account", "new password") if part not in limit] == []
    for heading in ("Google sign-in", f"`POST {LINK}`"):  # wherever it says that the next sign-in asks for the link
        assert "(#a-google-account-with-another-address)" in _section(text, heading), heading


def test_ws08_f5_the_contract_says_that_a_link_code_ends_with_the_password() -> None:
    section = _section((DOCS / "api" / "auth.md").read_text(encoding="utf-8"), f"`POST {LINK}`")
    [row] = [line for line in re.split(r"(?=\| \d{3} \|)", section) if "`INVALID_CODE`" in line]
    assert "password" in row and "every link" in section


def test_ws08_f5_the_limits_of_a_link_are_known() -> None:
    section = _section((DOCS / "KNOWN-LIMITATIONS.md").read_text(encoding="utf-8"), "2.8 Data and accounts")
    assert [text for text in ("Google", "second factor", "cannot see or remove a single", "new password",
                                 "another address", "new, empty account") if text not in section] == []


def test_ws08_f5_the_runbook_no_longer_says_that_a_link_outlives_a_new_password() -> None:
    text = " ".join((DOCS / "runbooks" / "clinician-onboarding.md").read_text(encoding="utf-8").split())
    assert "outlives a new password" not in text
    assert "a Google account with another address opens a new, empty account" in text


def test_ws08_f5_an_operator_reads_the_limit_where_people_are_told_to_link_again() -> None:
    from scripts import reset_mfa

    support = " ".join((DOCS / "runbooks" / "backup-restore.md").read_text(encoding="utf-8").split("**11. ", 1)[1].split())
    for told in (support, reset_mfa._LINK_AGAIN):
        assert "Google account with another address opens a new, empty account" in told
        assert "address of the account" in told
