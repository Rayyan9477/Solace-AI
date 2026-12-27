"""WS-08.F4: a reset of the credentials also removes the links to Google accounts.

Whoever had an account for a moment may have linked a Google account of their own. It signs in without the password, so it
outlives a new one, and once the second factor is off it leads straight into the account."""
from __future__ import annotations

import asyncio
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import pytest
from identity_testkit import PASSWORD, enable_google_oauth, google_round_trip, login
from test_mvp_344_reset_mfa_cli import (  # noqa: F401 - fixtures
    EMAIL,
    World,
    _no_waiting,
    _own_event_loop_policy,
)
from test_ws03_f7_after_a_restore import World as Restored
from test_ws03_f7_after_a_restore import _ids

from scripts import end_credentials
from scripts import reset_mfa as cli
from solace_security.audit import AuditOutcome as O
from solace_security.audit_runtime import sanitize_details
from src.domain.value_objects import UserRole
from src.infrastructure.oauth_account_repository import InMemoryOAuthAccountRepository
from src.infrastructure.oauth_google import GoogleIdentity

EXCHANGE = "/api/v1/auth/oauth/google/exchange"
LINK = "/api/v1/auth/oauth/google/link"
THEIRS = "g-somebody-else"
NEW_PASSWORD = "Another-Horse-10"
STAFF_AND_PATIENT = pytest.mark.parametrize("role", [UserRole.CLINICIAN, UserRole.USER])
EVERY_REASON = pytest.mark.parametrize("reason", ["lost_device", "lost_codes", "compromised"])


def _links(state, user_id) -> int:
    return sum(owner == user_id for owner in state.oauth_account_repository._links.values())


def _taken_over(*, role: UserRole = UserRole.CLINICIAN, subjects: tuple[str, ...] = (THEIRS,), **fields) -> World:
    """An account whose links somebody else made. Their Google account proves the same address."""
    world = World(role=role, **fields)
    for subject in subjects:
        asyncio.run(world.state.oauth_account_repository.link(world.user.user_id, "google", subject))
    enable_google_oauth(world.state, identity=GoogleIdentity(THEIRS, EMAIL, True))
    return world


async def _callback(c) -> dict[str, str]:
    query = parse_qs(urlsplit((await google_round_trip(c)).headers["location"]).query)
    return {name: value for name, [value] in query.items()}


async def _by_google(c):
    """What the Google sign-in gives in the end: the answer of the exchange, or the callback's when it sends no code."""
    answer = await _callback(c)
    return answer if "code" not in answer else (await c.post(EXCHANGE, json={"code": answer["code"]})).json()


# --- What the link is worth, and what the reset does about it ---


@STAFF_AND_PATIENT
def test_ws08_f4_a_link_stands_behind_the_second_factor_and_nothing_else(role) -> None:
    """Why the reset has to remove it: the password does not stand in its way, and the factor is what the reset takes off."""
    world = _taken_over(role=role)
    asyncio.run(world.state.user_repository.reset_password(
        world.user.user_id, world.state.password_service.hash_password(NEW_PASSWORD)))
    assert set(world.asks(_by_google)) == {"mfa_required", "mfa_token", "expires_in"}
    asyncio.run(world.state.mfa_repository.delete_for_user(world.user.user_id))
    assert ("enrollment_token" if role is UserRole.CLINICIAN else "access_token") in world.asks(_by_google)


@EVERY_REASON
@STAFF_AND_PATIENT
def test_ws08_f4_after_a_reset_a_linked_google_account_opens_nothing(role, reason) -> None:
    world = _taken_over(role=role, subjects=(THEIRS, "g-their-own"))
    bystander = uuid4()
    asyncio.run(world.state.oauth_account_repository.link(bystander, "google", "g-bystander"))
    assert world.reset(reason, "--confirm")[1]["result"] == "reset"
    answer = world.asks(_by_google)
    assert answer["error"] == "account_link_required" and set(answer) == {"error", "link_code"}
    assert (_links(world.state, world.user.user_id), _links(world.state, bystander)) == (0, 1)


def test_ws08_f4_a_compromised_account_without_a_factor_loses_its_links_too() -> None:
    world = _taken_over(role=UserRole.USER, enrolled=False)
    assert "access_token" in world.asks(_by_google)
    assert world.reset("compromised", "--confirm")[1]["result"] == "sessions_ended"
    assert world.asks(_by_google)["error"] == "account_link_required"


# --- It does not come back by the address ---


@STAFF_AND_PATIENT
def test_ws08_f4_the_address_alone_never_links_again_and_neither_does_the_old_password(role) -> None:
    world = _taken_over(role=role)
    assert world.reset("compromised", "--confirm")[0] == 0

    async def again(c) -> list[int]:
        return [(await c.post(LINK, json={"link_code": (await _callback(c))["link_code"], "password": password})).status_code
                for password in (PASSWORD, "Wrong-Horse-1")]

    assert world.asks(again) == [401, 401] and _links(world.state, world.user.user_id) == 0


def test_ws08_f4_a_link_code_from_before_the_reset_links_nothing_with_the_old_password() -> None:
    world = _taken_over(subjects=())
    code = world.asks(_callback)["link_code"]
    assert world.reset("compromised", "--confirm")[0] == 0
    r = world.asks(lambda c: c.post(LINK, json={"link_code": code, "password": PASSWORD}))
    assert r.status_code == 401 and _links(world.state, world.user.user_id) == 0


def test_ws08_f4_the_person_links_again_with_the_new_password() -> None:
    world = _taken_over(role=UserRole.USER)
    assert world.reset("compromised", "--confirm")[0] == 0

    async def by_mail(c) -> dict:
        await world.state.password_reset.request_reset(EMAIL)
        assert (await c.post("/api/v1/auth/password/reset", json={
            "token": world.state.reset_mailer.sent[-1][1], "new_password": NEW_PASSWORD})).status_code == 200
        return (await c.post(LINK, json={"link_code": (await _callback(c))["link_code"], "password": NEW_PASSWORD})).json()

    assert "access_token" in world.asks(by_mail) and "access_token" in world.asks(_by_google)


# --- A Google sign-in that began before the reset ---


@EVERY_REASON
@STAFF_AND_PATIENT
def test_ws08_f4_a_google_code_from_before_the_reset_opens_nothing_after_it(role, reason) -> None:
    """The code lives 60 seconds in the browser, and the reset takes less."""
    world = _taken_over(role=role)
    code = world.asks(_callback)["code"]
    assert world.reset(reason, "--confirm")[0] == 0
    r = world.asks(lambda c: c.post(EXCHANGE, json={"code": code}))
    assert (r.status_code, r.json()["error"]["code"]) == (401, "ACCOUNT_UNAVAILABLE") and world.open_sessions() == 0


@pytest.mark.parametrize("role, reason, store, name", [
    (UserRole.CLINICIAN, "lost_device", "mfa_repository", "get_factor"),
    (UserRole.USER, "compromised", "session_manager", "create_session")])
def test_ws08_f4_a_reset_in_the_middle_of_the_exchange_wins(monkeypatch, role, reason, store, name) -> None:
    """The factor is looked up, or the session of somebody without one begins, only when the whole reset is over."""
    world = _taken_over(role=role, enrolled=reason == "lost_device")
    code, owner = world.asks(_callback)["code"], getattr(world.state, store)
    original, reports = getattr(owner, name), []

    async def after_the_reset(*args, **kwargs):
        monkeypatch.setattr(owner, name, original)
        tools, _close = await world.factory()
        reports.append(await cli.reset(cli.build_parser().parse_args(
            ["--user-id", world.uid, "--reason", reason, "--operator", "ops.jane", "--confirm"]), tools))
        return await original(*args, **kwargs)

    monkeypatch.setattr(owner, name, after_the_reset)
    r = world.asks(lambda c: c.post(EXCHANGE, json={"code": code}))
    assert [report.exit_code for report in reports] == [0]
    assert r.status_code == 401 and "token" not in r.text and world.open_sessions() == 0


def test_ws08_f4_links_that_cannot_be_looked_up_are_an_outage(monkeypatch) -> None:
    world = _taken_over(role=UserRole.USER, enrolled=False)
    code = world.asks(_callback)["code"]

    async def down(*args, **kwargs):
        raise ConnectionError("synthetic-secret")

    asyncio.run(world.state.session_manager.revoke_all_user_sessions(world.user.user_id))
    monkeypatch.setattr(world.state.oauth_account_repository, "get_user_id", down)
    r = world.asks(lambda c: c.post(EXCHANGE, json={"code": code}))
    assert (r.status_code, r.json()["error"]["code"]) == (503, "IDENTITY_BACKEND_UNAVAILABLE") and world.open_sessions() == 0


@pytest.mark.parametrize("role, enrolled, reason", [
    *((role, True, reason) for role in (UserRole.CLINICIAN, UserRole.USER) for reason in ("lost_device", "lost_codes", "compromised")),
    (UserRole.USER, False, "compromised")])
def test_ws08_f4_a_link_that_the_owner_makes_anew_does_not_revive_the_code_of_somebody_else(role, enrolled, reason) -> None:
    """Both happen within the 60 seconds of the code. It is worth what the Google account behind it is worth."""
    world = _taken_over(role=role, enrolled=enrolled)
    code = world.asks(_callback)["code"]
    assert world.reset(reason, "--confirm")[0] == 0
    asyncio.run(world.state.oauth_account_repository.link(world.user.user_id, "google", "g-owner"))
    r = world.asks(lambda c: c.post(EXCHANGE, json={"code": code}))
    assert (r.status_code, r.json()["error"]["code"]) == (401, "ACCOUNT_UNAVAILABLE") and world.open_sessions() == 0
    enable_google_oauth(world.state, identity=GoogleIdentity("g-owner", EMAIL, True))
    assert ("enrollment_token" if role is UserRole.CLINICIAN else "access_token") in world.asks(_by_google)


def test_ws08_f4_a_code_without_a_google_account_opens_nothing() -> None:
    """One that the release before this one stored."""
    world = _taken_over(role=UserRole.USER, enrolled=False)
    asyncio.run(world.state.oauth_code_store.put("old", {"user_id": world.uid, "amr": ["google"], "flow": "login"}))
    r = world.asks(lambda c: c.post(EXCHANGE, json={"code": "old"}))
    assert (r.status_code, r.json()["error"]["code"]) == (401, "ACCOUNT_UNAVAILABLE")


# --- All or none ---


@pytest.mark.parametrize("store", ["mfa_repository", "oauth_account_repository"])
@pytest.mark.parametrize("reason", ["lost_device", "compromised"])
def test_ws08_f4_a_deletion_that_fails_keeps_all_three_and_can_be_repeated(monkeypatch, reason, store) -> None:
    world = _taken_over()

    async def down(*args, **kwargs):
        raise ConnectionError(f"synthetic-secret {EMAIL}")

    with monkeypatch.context() as outage:
        outage.setattr(getattr(world.state, store), "delete_for_user", down)
        code, out, err = world.reset(reason, "--confirm")
    assert (code, out["result"]) == (1, "failed") and "Google" in err[-1] and "again" in err[-1]
    assert world.has_factor() and _links(world.state, world.user.user_id) == 1
    assert "mfa_token" in world.asks(lambda c: login(c, email=EMAIL))  # the password too
    assert world.reset(reason, "--confirm")[1]["result"] == "reset" and _links(world.state, world.user.user_id) == 0


# --- What the operator and the audit trail are told ---


@EVERY_REASON
def test_ws08_f4_the_dry_run_and_the_result_say_how_many_links_go(reason) -> None:
    world = _taken_over(subjects=(THEIRS, "g-their-own"))
    for argv, tense in (((), "will"), (("--confirm",), "removed")):
        code, _out, err = world.reset(reason, *argv)
        assert code == 0 and "2 links to Google accounts" in err[-1] and tense in err[-1]
        assert not [subject for subject in (THEIRS, "g-their-own") if subject in "\n".join(err)]
        assert _links(world.state, world.user.user_id) == (0 if argv else 2)


def test_ws08_f4_somebody_who_never_had_a_password_is_told_the_way_back() -> None:
    """An account that Google made has a password that nobody knows, and ``lost_device`` leaves it."""
    said = " ".join(_taken_over().reset("lost_device", "--confirm")[2][-1].split())
    assert "Forgot password" in said
    assert "Forgot password" not in World().reset("lost_device", "--confirm")[2][-1]


@EVERY_REASON
def test_ws08_f4_the_audit_row_says_how_many_links_went_and_names_none(reason) -> None:
    world = _taken_over(subjects=(THEIRS, "g-their-own"))
    assert world.reset(reason, "--confirm")[0] == 0
    first, last = (fields["details"] for _type, fields in world.rows)
    assert first["stores"] == last["stores"] == "oauth_accounts=2"
    assert sanitize_details(last) == last and sanitize_details(first) == first  # the trail keeps it as it is
    assert THEIRS not in repr(world.rows) and EMAIL not in repr(world.rows)


def test_ws08_f4_a_session_that_may_be_left_does_not_hide_the_removed_links(monkeypatch) -> None:
    world = _taken_over()
    revoke, calls = world.state.session_manager.revoke_all_user_sessions, []

    async def fails_the_second_time(*args, **kwargs):
        calls.append(args)
        if len(calls) == 2:
            raise ConnectionError
        return await revoke(*args, **kwargs)

    monkeypatch.setattr(world.state.session_manager, "revoke_all_user_sessions", fails_the_second_time)
    assert world.reset("compromised", "--confirm")[0] == 1
    assert (world.rows[-1][1]["outcome"], world.rows[-1][1]["details"]["stores"]) == (O.ERROR, "oauth_accounts=1")


@pytest.mark.parametrize("found", [1, 0])
@EVERY_REASON
def test_ws08_f4_links_that_went_without_an_answer_are_in_the_audit_trail(monkeypatch, reason, found) -> None:
    """The deletion commits and the connection drops: the repeat finds no link, and only these rows still tell of it.

    ``found`` is 0 for a link that was made after the command had looked."""
    world = _taken_over(subjects=(THEIRS,) * found)
    close = world.state.user_repository.close_credentials

    async def answer_lost(*args, **kwargs):
        if not found:
            await world.state.oauth_account_repository.link(world.user.user_id, "google", THEIRS)
        await close(*args, **kwargs)
        raise ConnectionError

    with monkeypatch.context() as outage:
        outage.setattr(world.state.user_repository, "close_credentials", answer_lost)
        assert world.reset(reason, "--confirm")[1]["result"] == "failed"
    assert _links(world.state, world.user.user_id) == 0
    assert world.reset("compromised", "--confirm")[1]["result"] == "sessions_ended"
    assert [(fields["outcome"], fields["details"].get("stores")) for _type, fields in world.rows] == [
        (O.PARTIAL, "oauth_accounts=1" if found else None), (O.ERROR, "oauth_accounts"), (O.PARTIAL, None), (O.SUCCESS, None)]


def test_ws08_f4_a_run_that_stops_before_the_deletion_does_not_say_that_links_may_be_gone(monkeypatch) -> None:
    world = _taken_over()

    async def down(*args, **kwargs):
        raise ConnectionError

    monkeypatch.setattr(world.state.session_manager, "revoke_all_user_sessions", down)
    assert world.reset("compromised", "--confirm")[0] == 1
    assert [(fields["outcome"], fields["details"].get("stores")) for _type, fields in world.rows] == [
        (O.PARTIAL, "oauth_accounts=1"), (O.ERROR, None)]


@pytest.mark.parametrize("argv", [(), ("--confirm",)])
@pytest.mark.parametrize("subjects, said", [
    ((THEIRS,), "1 link to a Google account"), ((THEIRS, "g-their-own"), "2 links to Google accounts"), ((), None)])
@pytest.mark.parametrize("reason", ["lost_device", "lost_codes"])
def test_ws08_f4_nothing_to_do_says_which_links_stay(reason, subjects, said, argv) -> None:
    """Without a second factor these reasons change nothing, and a link still opens the account."""
    world = _taken_over(role=UserRole.USER, subjects=subjects, enrolled=False)
    code, out, err = world.reset(reason, *argv)
    assert (code, out["result"]) == (0, "nothing_to_do") and _links(world.state, world.user.user_id) == len(subjects)
    assert "--reason compromised" in err[-1] and THEIRS not in err[-1]
    if said is None:
        assert "Google" not in err[-1]
    else:
        assert said in err[-1] and "still open" in err[-1] and "removes" in err[-1]


# --- After a restore ---


def test_ws08_f4_the_restored_credentials_include_the_links() -> None:
    world = Restored()
    patient, doctor = (user.user_id for user in world.users)
    for subject in ("g-1", "g-2"):
        asyncio.run(world.state.oauth_account_repository.link(doctor, "google", subject))
    code, out, said = world.run(end_credentials, *_ids(*world.ids))
    assert code == 0 and [one["google_links"] for one in out] == ["0", "2"] and "Google" in said
    assert _links(world.state, doctor) == 2
    code, out, said = world.run(end_credentials, *_ids(*world.ids), "--confirm")
    assert code == 0 and [one["google_links"] for one in out] == ["0", "2"] and "Google" in said
    assert (_links(world.state, patient), _links(world.state, doctor)) == (0, 0)
    assert [fields["details"].get("stores") for _type, fields in world.rows if fields["outcome"] is O.SUCCESS] == [
        None, "oauth_accounts=2"]


# --- The repository without a database ---


def test_ws08_f4_the_links_of_an_account_are_counted() -> None:
    async def talk() -> None:
        links, owner, other = InMemoryOAuthAccountRepository(), uuid4(), uuid4()
        assert await links.count_for_user(owner) == 0
        for user_id, subject in ((owner, "g-1"), (owner, "g-2"), (other, "g-3")):
            await links.link(user_id, "google", subject)
        assert (await links.count_for_user(owner), await links.count_for_user(other)) == (2, 1)

    asyncio.run(talk())
