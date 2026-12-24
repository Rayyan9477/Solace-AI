"""MVP-102: Google sign-in links by verified subject only; an email match never promotes or merges an account."""
from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi import FastAPI
from identity_testkit import (
    PASSWORD,
    bearer,
    build_identity_app,
    claims,
    client_for,
    enable_google_oauth,
    google_round_trip,
    google_sign_in,
    seed_user,
)
from runtime_fakes import fake_runtime
from structlog.testing import capture_logs

from solace_infrastructure.gdpr.erasure import ErasureIncomplete
from solace_infrastructure.runtime import StartupDependencyError
from src import identity_wiring, main
from src import oauth as oauth_routes
from src.config import UserServiceSettings
from src.domain.service import CreateUserResult
from src.domain.value_objects import AccountStatus
from src.infrastructure.oauth_google import EmailNotVerified, GoogleIdentity
from src.main import ServiceState

EXCHANGE = "/api/v1/auth/oauth/google/exchange"
LINK = "/api/v1/auth/oauth/google/link"
DOC = Path(__file__).resolve().parents[3] / "docs" / "api" / "auth.md"


def _params(response) -> dict:
    return parse_qs(urlsplit(response.headers["location"]).query)


def _error(response: httpx.Response) -> tuple[int, str]:
    return response.status_code, response.json()["error"]["code"]


def _identity(email: str = "owner@example.com", subject: str = "g-own", *, verified: bool = True) -> GoogleIdentity:
    return GoogleIdentity(provider_user_id=subject, email=email, email_verified=verified)


async def _down(*args: Any, **kwargs: Any) -> Any:
    raise ConnectionError("synthetic-secret")


async def _link_code(client: httpx.AsyncClient) -> str:
    params = _params(await google_round_trip(client))
    assert params["error"] == ["account_link_required"] and set(params) == {"error", "link_code"}
    return params["link_code"][0]


async def _link(client: httpx.AsyncClient, code: str, password: str = PASSWORD, **kwargs: Any) -> httpx.Response:
    return await client.post(LINK, json={"link_code": code, "password": password}, **kwargs)


async def _owner(**fields: Any):
    """An app where a password account has the address of the Google identity ``g-own``."""
    app, state = build_identity_app()
    owner = await seed_user(state, email="owner@example.com", **fields)
    enable_google_oauth(state, identity=_identity())
    return app, state, owner


async def _row(state, user):
    return state.user_repository._users.get(user.user_id)


async def _change(state, user, **columns: Any) -> None:
    current = await state.user_repository.get_by_id(user.user_id)
    await state.user_repository.overwrite(current.model_copy(update=columns))


async def _assert_no_access(state, user) -> None:
    """Nobody was let in and nothing was linked."""
    assert await state.oauth_account_repository.get_user_id("google", "g-own") is None
    assert await state.session_manager.get_user_sessions(user.user_id) == [] and "logins" not in state.stats


# --- The brief's cases ---


async def test_mvp_102_google_never_takes_over_a_preregistered_unverified_account():
    app, state = build_identity_app()
    squatter = await seed_user(state, email="victim@gmail.com", password="Attacker-Pass-1",
                               status=AccountStatus.PENDING_VERIFICATION, verified=False)
    enable_google_oauth(state, identity=_identity("victim@gmail.com", "g-victim"))
    async with client_for(app) as c:
        params = _params(await google_round_trip(c))
    assert params["error"] == ["account_link_required"] and "code" not in params
    assert await state.user_repository.get_by_id(squatter.user_id) == squatter  # the whole row
    assert await state.oauth_account_repository.get_user_id("google", "g-victim") is None
    assert await state.user_repository.count() == 1


async def test_mvp_102_linked_subject_signs_in_even_after_an_email_change():
    app, state = build_identity_app()
    user = await seed_user(state, email="old@example.com")
    await state.oauth_account_repository.link(user.user_id, "google", "g-1")
    enable_google_oauth(state, identity=_identity("new@example.com", "g-1"))
    async with client_for(app) as c:
        tokens = (await c.post(EXCHANGE, json={"code": _params(await google_round_trip(c))["code"][0]})).json()
    assert claims(tokens["access_token"])["sub"] == str(user.user_id)


async def test_mvp_102_new_identity_creates_a_verified_account_and_a_link_row():
    app, state = build_identity_app()
    enable_google_oauth(state, identity=_identity("fresh@example.com", "g-new"))
    async with client_for(app) as c:
        r = await c.post(EXCHANGE, json={"code": _params(await google_round_trip(c))["code"][0]})
    user = await state.user_repository.get_by_email("fresh@example.com")
    assert r.status_code == 200 and (user.status, user.email_verified) == (AccountStatus.ACTIVE, True)
    assert await state.oauth_account_repository.get_user_id("google", "g-new") == user.user_id


async def test_mvp_102_password_owner_links_by_proving_the_password():
    app, state, owner = await _owner()
    async with client_for(app) as c:
        wrong = await _link(c, await _link_code(c), "Wrong-Horse-1")
        assert _error(wrong) == (401, "INVALID_CREDENTIALS")
        assert (await state.user_repository.get_by_id(owner.user_id)).login_attempts == 1
        await _assert_no_access(state, owner)
        right = await _link(c, await _link_code(c))
        assert right.status_code == 200 and claims(right.json()["access_token"])["amr"] == ["google"]
        assert claims(right.json()["access_token"])["sub"] == str(owner.user_id)
        assert await state.oauth_account_repository.get_user_id("google", "g-own") == owner.user_id
        assert (await state.user_repository.get_by_id(owner.user_id)).login_attempts == 0
        # From now on Google alone is enough.
        assert set(_params(await google_round_trip(c))) == {"code"}
    assert right.headers["cache-control"] == "no-store" and state.stats["logins"] == 1


@pytest.mark.parametrize("subject", ["g-u", "g-linked"])
async def test_mvp_102_unverified_google_email_is_refused(subject):
    app, state = build_identity_app()
    await state.oauth_account_repository.link(uuid4(), "google", "g-linked")
    enable_google_oauth(state, identity=_identity("u@example.com", subject, verified=False))
    async with client_for(app) as c:
        params = _params(await google_round_trip(c))
    assert params == {"error": ["email_not_verified"]}
    assert await state.user_repository.get_by_email("u@example.com") is None


# --- Which account a Google identity belongs to ---


async def test_mvp_102_the_verifiers_own_refusal_of_an_unverified_email_is_told_apart():
    """The real verifier raises before the account is looked up."""
    app, state = build_identity_app()
    enable_google_oauth(state, identity=_identity())

    def verifier(*args: Any, **kwargs: Any) -> GoogleIdentity:
        raise EmailNotVerified("synthetic-secret")

    state.oauth_id_token_verifier = verifier
    async with client_for(app) as c:
        with capture_logs() as logs:
            assert _params(await google_round_trip(c)) == {"error": ["email_not_verified"]}
    assert "synthetic-secret" not in repr(logs)


@pytest.mark.parametrize("email", ["Owner@Example.com", "owner@BÜCHER.example"])
async def test_mvp_102_another_spelling_of_the_address_finds_the_same_account(email):
    app, state = build_identity_app()
    await seed_user(state, email="owner@example.com")
    await seed_user(state, email="owner@xn--bcher-kva.example")
    enable_google_oauth(state, identity=_identity(email))
    async with client_for(app) as c:
        await _link_code(c)
    assert await state.user_repository.count() == 2


async def test_mvp_102_a_reused_address_with_another_subject_does_not_open_the_linked_account():
    """A mailbox can get a new owner at Google; the subject cannot."""
    app, state, owner = await _owner()
    await state.oauth_account_repository.link(owner.user_id, "google", "g-the-owner-before")
    async with client_for(app) as c:
        await _link_code(c)


@pytest.mark.parametrize("columns", [
    {"status": AccountStatus.SUSPENDED}, {"status": AccountStatus.INACTIVE},
    {"locked_until": datetime.now(UTC) + timedelta(minutes=30)}, None,
], ids=["suspended", "inactive", "locked", "gone"])
async def test_mvp_102_a_linked_account_that_may_not_sign_in_is_not_replaced(columns):
    app, state = build_identity_app()
    user = await seed_user(state, email="linked@example.com")
    await state.oauth_account_repository.link(user.user_id, "google", "g-own")
    if columns is None:
        await state.user_repository.delete(user.user_id)
    else:
        await _change(state, user, **columns)
    enable_google_oauth(state, identity=_identity())  # another address, so nothing else stops a second account
    users = await state.user_repository.count()
    async with client_for(app) as c:
        assert _params(await google_round_trip(c)) == {"error": ["account_unavailable"]}
    assert await state.user_repository.count() == users


@pytest.mark.parametrize(("email", "verified"), [("Owner@example.com", True), ("other@example.com", False)])
async def test_mvp_102_only_the_address_that_google_proved_is_marked_verified(email, verified):
    """The account can be left unverified when the last step of a first sign-in failed."""
    app, state, owner = await _owner(status=AccountStatus.PENDING_VERIFICATION, verified=False)
    await state.oauth_account_repository.link(owner.user_id, "google", "g-own")
    enable_google_oauth(state, identity=_identity(email))
    async with client_for(app) as c:
        assert set(_params(await google_round_trip(c))) == {"code"}
    assert (await state.user_repository.get_by_id(owner.user_id)).email_verified is verified


# --- A first sign-in ---


async def test_mvp_102_a_new_account_gets_no_verification_email(monkeypatch):
    app, state = build_identity_app()
    monkeypatch.setattr(state.user_service, "send_verification_email", lambda user: pytest.fail("Google proved the address"))
    enable_google_oauth(state, identity=_identity())
    async with client_for(app) as c:
        assert set(_params(await google_round_trip(c))) == {"code"}


async def test_mvp_102_an_account_that_cannot_be_linked_is_removed_again(monkeypatch):
    """Nobody knows its password, so it would block the address for its owner."""
    app, state = build_identity_app()
    enable_google_oauth(state, identity=_identity())
    async with client_for(app) as c:
        with monkeypatch.context() as outage, capture_logs() as logs:
            outage.setattr(state.oauth_account_repository, "link", _down)
            assert _params(await google_round_trip(c)) == {"error": ["oauth_failed"]}
        [line] = [e for e in logs if e["log_level"] == "error"]
        assert (line["event"], line["error_type"]) == ("google_oauth_new_account_not_linked", "ConnectionError")
        assert "synthetic-secret" not in repr(logs) and await state.user_repository.count() == 0
        assert set(_params(await google_round_trip(c))) == {"code"}


async def test_mvp_102_an_account_that_cannot_be_removed_either_is_named_in_the_log(monkeypatch):
    app, state = build_identity_app()
    enable_google_oauth(state, identity=_identity())
    monkeypatch.setattr(state.oauth_account_repository, "link", _down)
    monkeypatch.setattr(state.user_repository, "delete", _down)
    async with client_for(app) as c:
        with capture_logs() as logs:
            assert _params(await google_round_trip(c)) == {"error": ["oauth_failed"]}
    left = await state.user_repository.get_by_email("owner@example.com")
    [line] = [e for e in logs if e["event"] == "google_oauth_new_account_not_removed"]
    assert (line["log_level"], line["user_id"]) == ("error", str(left.user_id)) and "synthetic-secret" not in repr(logs)


async def test_mvp_102_an_account_left_unverified_is_repaired_at_the_next_sign_in(monkeypatch):
    app, state = build_identity_app()
    enable_google_oauth(state, identity=_identity())
    async with client_for(app) as c:
        with monkeypatch.context() as outage:
            outage.setattr(state.user_repository, "mark_email_verified", _down)
            assert _params(await google_round_trip(c)) == {"error": ["oauth_failed"]}
        left = await state.user_repository.get_by_email("owner@example.com")
        assert left.email_verified is False
        assert set(_params(await google_round_trip(c))) == {"code"}
    user = await state.user_repository.get_by_id(left.user_id)
    assert (user.status, user.email_verified) == (AccountStatus.ACTIVE, True) and await state.user_repository.count() == 1


async def test_mvp_102_a_verified_account_that_stayed_pending_is_activated_at_the_next_sign_in():
    app, state, owner = await _owner(status=AccountStatus.PENDING_VERIFICATION, verified=True)
    await state.oauth_account_repository.link(owner.user_id, "google", "g-own")
    async with client_for(app) as c:
        assert set(_params(await google_round_trip(c))) == {"code"}
    assert (await state.user_repository.get_by_id(owner.user_id)).status is AccountStatus.ACTIVE


def _lose_the_reply(state, patch) -> None:
    """The new account is committed, but the connection breaks before the service hears of it."""
    save = state.user_repository.save_with_preferences

    async def lost(*args: Any, **kwargs: Any) -> Any:
        await save(*args, **kwargs)
        raise ConnectionError("synthetic-secret")

    patch.setattr(state.user_repository, "save_with_preferences", lost)


async def test_mvp_102_a_sign_up_whose_commit_was_not_confirmed_is_finished(monkeypatch):
    """Else the person is asked for the password of an account that they never made, and nobody knows it."""
    app, state = build_identity_app()
    enable_google_oauth(state, identity=_identity())
    async with client_for(app) as c:
        with monkeypatch.context() as outage, capture_logs() as logs:
            _lose_the_reply(state, outage)
            assert set(_params(await google_round_trip(c))) == {"code"}
        assert set(_params(await google_round_trip(c))) == {"code"}
    user = await state.user_repository.get_by_email("owner@example.com")
    assert (user.status, user.email_verified) == (AccountStatus.ACTIVE, True) and await state.user_repository.count() == 1
    assert await state.oauth_account_repository.get_user_id("google", "g-own") == user.user_id
    [line] = [e for e in logs if e["event"] == "google_oauth_new_account_recovered"]
    assert (line["log_level"], line["user_id"]) == ("warning", str(user.user_id)) and "synthetic-secret" not in repr(logs)


async def test_mvp_102_an_unconfirmed_sign_up_that_cannot_be_linked_is_removed(monkeypatch):
    app, state = build_identity_app()
    enable_google_oauth(state, identity=_identity())
    async with client_for(app) as c:
        with monkeypatch.context() as outage:
            _lose_the_reply(state, outage)
            outage.setattr(state.oauth_account_repository, "link", _down)
            assert _params(await google_round_trip(c)) == {"error": ["oauth_failed"]}
        assert await state.user_repository.count() == 0
        assert set(_params(await google_round_trip(c))) == {"code"}


async def test_mvp_102_an_unconfirmed_sign_up_that_cannot_be_checked_is_logged(monkeypatch):
    app, state = build_identity_app()
    enable_google_oauth(state, identity=_identity())
    read, reads = state.user_repository.get_by_email, []

    async def down_after_the_first(email: str) -> Any:
        reads.append(email)
        return await read(email) if len(reads) == 1 else await _down()

    _lose_the_reply(state, monkeypatch)
    monkeypatch.setattr(state.user_repository, "get_by_email", down_after_the_first)
    async with client_for(app) as c:
        with capture_logs() as logs:
            assert _params(await google_round_trip(c)) == {"error": ["oauth_failed"]}
    [line] = [e for e in logs if e["event"] == "google_oauth_new_account_state_unknown"]
    assert (line["log_level"], line["error_type"]) == ("error", "ConnectionError") and "synthetic-secret" not in repr(logs)


@pytest.mark.parametrize("linked", [True, False])
async def test_mvp_102_a_sign_up_that_another_one_overtook_takes_nothing_over(monkeypatch, linked):
    """Two callbacks at once, or a registration in between: only the subject decides."""
    app, state = build_identity_app()
    enable_google_oauth(state, identity=_identity())

    async def overtaken(**kwargs: Any) -> CreateUserResult:
        other = await seed_user(state, email="owner@example.com", verified=False, status=AccountStatus.PENDING_VERIFICATION)
        if linked:
            await _change(state, other, email_verified=True, status=AccountStatus.ACTIVE)
            await state.oauth_account_repository.link(other.user_id, "google", "g-own")
        return CreateUserResult(error="synthetic", error_code="EMAIL_EXISTS")

    monkeypatch.setattr(state.user_service, "create_user", overtaken)
    async with client_for(app) as c:
        params = _params(await google_round_trip(c))
    assert params["error"] == ["account_link_required"] if not linked else set(params) == {"code"}
    user = await state.user_repository.get_by_email("owner@example.com")
    assert user.email_verified is linked


# --- Proving the password ---


async def test_mvp_102_a_pending_account_becomes_active_when_both_are_proven(monkeypatch):
    """Google proved the address and the password proved the account, so strict lets it in too."""
    monkeypatch.setenv("USER_SERVICE_ENV", "production")
    app, state, owner = await _owner(status=AccountStatus.PENDING_VERIFICATION, verified=False)
    async with client_for(app) as c:
        assert (await _link(c, await _link_code(c), "Wrong-Horse-1")).status_code == 401
        assert (await state.user_repository.get_by_id(owner.user_id)).email_verified is False
        assert (await _link(c, await _link_code(c))).status_code == 200
    user = await state.user_repository.get_by_id(owner.user_id)
    assert (user.status, user.email_verified) == (AccountStatus.ACTIVE, True)


async def test_mvp_102_a_pending_account_whose_address_is_verified_already_becomes_active():
    app, state, owner = await _owner(status=AccountStatus.PENDING_VERIFICATION, verified=True)
    async with client_for(app) as c:
        assert (await _link(c, await _link_code(c))).status_code == 200
    assert (await state.user_repository.get_by_id(owner.user_id)).status is AccountStatus.ACTIVE


@pytest.mark.parametrize("first", ["right", "wrong"])
async def test_mvp_102_a_link_code_works_once_whatever_the_answer(first):
    app, _state, _user = await _owner()
    async with client_for(app) as c:
        code = await _link_code(c)
        await _link(c, code, PASSWORD if first == "right" else "Wrong-Horse-1")
        assert _error(await _link(c, code)) == (400, "INVALID_CODE")


async def test_mvp_102_each_route_takes_only_its_own_kind_of_code():
    app, state, owner = await _owner()
    async with client_for(app) as c:
        assert _error(await c.post(EXCHANGE, json={"code": await _link_code(c)})) == (400, "INVALID_CODE")
        await _assert_no_access(state, owner)
        await state.oauth_account_repository.link(owner.user_id, "google", "g-own")
        login_code = _params(await google_round_trip(c))["code"][0]
        assert _error(await _link(c, login_code)) == (400, "INVALID_CODE")
        assert _error(await _link(c, "never-issued")) == (400, "INVALID_CODE")
    assert await state.session_manager.get_user_sessions(owner.user_id) == []


@pytest.mark.parametrize(("seconds", "status"), [(299, 200), (300, 400)])
async def test_mvp_102_a_link_code_lives_five_minutes(seconds, status):
    now = 0.0
    app, state, _user = await _owner()
    state.oauth_code_store = oauth_routes.InMemoryOneTimeCodeStore(clock=lambda: now)
    async with client_for(app) as c:
        code = await _link_code(c)
        now += seconds
        assert (await _link(c, code)).status_code == status


async def test_mvp_102_wrong_passwords_count_towards_the_lock():
    app, state, owner = await _owner()
    async with client_for(app) as c:
        for _ in range(5):
            assert (await _link(c, await _link_code(c), "Wrong-Horse-1")).status_code == 401
        assert _error(await _link(c, await _link_code(c))) == (401, "INVALID_CREDENTIALS")
    assert (await state.user_repository.get_by_id(owner.user_id)).is_locked()
    await _assert_no_access(state, owner)


@pytest.mark.parametrize("columns", [
    {"status": AccountStatus.SUSPENDED}, {"status": AccountStatus.INACTIVE},
    {"locked_until": datetime.now(UTC) + timedelta(minutes=30), "login_attempts": 5}, None,
], ids=["suspended", "inactive", "locked", "deleted"])
async def test_mvp_102_a_blocked_account_is_refused_without_checking_the_password(monkeypatch, columns):
    app, state, owner = await _owner()
    if columns is not None:
        await _change(state, owner, **columns)
    verified: list[str] = []
    verify = state.password_service.verify_password_async

    async def spy(password: str, hashed: str) -> Any:
        verified.append(hashed)
        return await verify(password, hashed)

    monkeypatch.setattr(state.password_service, "verify_password_async", spy)
    async with client_for(app) as c:
        code = await _link_code(c)
        if columns is None:
            assert (await state.user_service.delete_user(owner.user_id)).success
        before = (await _row(state, owner)).model_copy()
        assert _error(await _link(c, code)) == (401, "INVALID_CREDENTIALS")
    # As much work as a wrong password, but on a hash that belongs to nobody.
    assert len(verified) == 1 and owner.password_hash not in verified
    assert await _row(state, owner) == before
    await _assert_no_access(state, owner)


async def test_mvp_102_a_subject_that_another_account_got_meanwhile_is_a_conflict():
    app, state, owner = await _owner(status=AccountStatus.PENDING_VERIFICATION, verified=False)
    other = await seed_user(state, email="other@example.com")
    async with client_for(app) as c:
        code = await _link_code(c)
        await state.oauth_account_repository.link(other.user_id, "google", "g-own")
        assert _error(await _link(c, code)) == (409, "OAUTH_SUBJECT_LINKED")
    assert await state.oauth_account_repository.get_user_id("google", "g-own") == other.user_id
    assert (await state.user_repository.get_by_id(owner.user_id)).email_verified is False
    assert await state.session_manager.get_user_sessions(owner.user_id) == [] and "logins" not in state.stats


async def test_mvp_102_a_refused_success_record_links_nothing(monkeypatch):
    async def refused(user_id: UUID, success: bool) -> bool:
        assert success
        return False

    app, state, owner = await _owner()
    monkeypatch.setattr(state.user_service, "record_login_attempt", refused)
    async with client_for(app) as c:
        assert _error(await _link(c, await _link_code(c))) == (401, "INVALID_CREDENTIALS")
    await _assert_no_access(state, owner)


async def test_mvp_102_a_password_that_was_changed_during_the_check_links_nothing(monkeypatch):
    app, state, owner = await _owner()
    verify = state.password_service.verify_password_async
    new_hash = state.password_service.hash_password("Another-Horse-1")

    async def slow(password: str, hashed: str) -> Any:
        result = await verify(password, hashed)
        await _change(state, owner, password_hash=new_hash)
        return result

    monkeypatch.setattr(state.password_service, "verify_password_async", slow)
    async with client_for(app) as c:
        assert _error(await _link(c, await _link_code(c))) == (401, "INVALID_CREDENTIALS")
    await _assert_no_access(state, owner)


async def test_mvp_102_the_link_is_written_only_for_the_verified_password(monkeypatch):
    """The store compares the hash itself: a password change that commits before the insert must win."""
    app, state, owner = await _owner()
    link, given = state.oauth_account_repository.link, []

    async def spy(*args: Any, **kwargs: Any) -> None:
        given.append((args, kwargs))
        await link(*args, **kwargs)

    monkeypatch.setattr(state.oauth_account_repository, "link", spy)
    async with client_for(app) as c:
        assert (await _link(c, await _link_code(c))).status_code == 200
    assert given == [((owner.user_id, "google", "g-own"), {"password_hash": owner.password_hash})]


async def test_mvp_102_an_account_that_ended_before_the_insert_is_not_linked(monkeypatch):
    from src.infrastructure.repository import EntityNotFoundError

    async def gone(user_id: UUID, *args: Any, **kwargs: Any) -> None:
        raise EntityNotFoundError("User", user_id)

    app, state, owner = await _owner()
    monkeypatch.setattr(state.oauth_account_repository, "link", gone)
    async with client_for(app) as c:
        assert _error(await _link(c, await _link_code(c))) == (401, "INVALID_CREDENTIALS")
    await _assert_no_access(state, owner)


@pytest.mark.parametrize("columns", [{"status": AccountStatus.SUSPENDED}, {"password_hash": "synthetic-other"}])
async def test_mvp_102_a_change_during_the_session_start_ends_that_session(monkeypatch, columns):
    app, state, owner = await _owner()
    create = state.session_manager.create_session

    async def create_late(*args: Any, **kwargs: Any) -> Any:
        await _change(state, owner, **columns)
        return await create(*args, **kwargs)

    monkeypatch.setattr(state.session_manager, "create_session", create_late)
    async with client_for(app) as c:
        r = await _link(c, await _link_code(c))
    assert _error(r) == (401, "INVALID_CREDENTIALS") and "access_token" not in r.text
    assert await state.session_manager.get_user_sessions(owner.user_id) == [] and "logins" not in state.stats


# --- Faults ---


@pytest.mark.parametrize(("store", "method"), [
    ("oauth_code_store", "take"), ("user_repository", "get_by_id"), ("oauth_account_repository", "link"),
    ("user_repository", "mark_email_verified"), ("session_manager", "create_session"),
])
async def test_mvp_102_a_failing_store_is_503_and_signs_nobody_in(monkeypatch, store, method):
    app, state, owner = await _owner(status=AccountStatus.PENDING_VERIFICATION, verified=False)
    async with client_for(app) as c:
        code = await _link_code(c)
        monkeypatch.setattr(getattr(state, store), method, _down)
        with capture_logs() as logs:
            r = await _link(c, code)
        assert _error(r) == (503, "IDENTITY_BACKEND_UNAVAILABLE") and "synthetic-secret" not in repr(logs) + r.text
        assert await state.session_manager.get_user_sessions(owner.user_id) == [] and "logins" not in state.stats
        monkeypatch.undo()
        # A new Google sign-in finishes the job, whether or not the link was stored.
        if set(_params(await google_round_trip(c))) != {"code"}:
            assert (await _link(c, await _link_code(c))).status_code == 200
    assert (await state.user_repository.get_by_id(owner.user_id)).email_verified is True


async def test_mvp_102_a_missing_account_link_store_is_503_and_uses_nothing_up():
    app, state, _user = await _owner()
    accounts = state.oauth_account_repository
    async with client_for(app) as c:
        code = await _link_code(c)
        start = await c.get("/api/v1/auth/oauth/google/start", params={"redirect_uri": "https://app.example/x"})
        callback = {"code": "g", "state": _params(start)["state"][0]}
        state.oauth_account_repository = None
        answers = [await c.get("/api/v1/auth/oauth/google/callback", params=callback), await _link(c, code)]
        assert [_error(r) for r in answers] == [(503, "IDENTITY_BACKEND_UNAVAILABLE")] * 2
        state.oauth_account_repository = accounts
        assert (await c.get("/api/v1/auth/oauth/google/callback", params=callback)).status_code == 302
        assert (await _link(c, code)).status_code == 200


async def test_mvp_102_with_google_off_the_route_is_404():
    app, _state = build_identity_app()
    async with client_for(app) as c:
        assert (await _link(c, "x")).status_code == 404


@pytest.mark.parametrize("password", ["", "x" * 1025, "\ud800"])
async def test_mvp_102_a_password_that_cannot_be_checked_does_not_use_the_code_up(password):
    app, _state, _user = await _owner()
    async with client_for(app) as c:
        code = await _link_code(c)
        import json

        body = json.dumps({"link_code": code, "password": password})
        r = await c.post(LINK, content=body, headers={"Content-Type": "application/json"})
        assert _error(r) == (422, "VALIDATION_ERROR")
        assert (await _link(c, code)).status_code == 200


async def test_mvp_102_no_log_line_holds_the_identity_the_code_or_the_password():
    app, state, owner = await _owner()
    async with client_for(app) as c:
        with capture_logs() as logs:
            code = await _link_code(c)
            await _link(c, code, "Wrong-Horse-1")
            tokens = (await _link(c, await _link_code(c))).json()
    events = {entry["event"]: entry for entry in logs}
    assert events["google_oauth_account_linked"]["user_id"] == str(owner.user_id)
    assert "google_oauth_link_required" in events
    secrets = ["g-own", "owner@example.com", code, PASSWORD, "Wrong-Horse-1", tokens["access_token"], owner.password_hash]
    assert [secret for secret in secrets if secret in repr(logs)] == []


async def test_mvp_326_the_session_of_a_link_records_the_forwarded_client_ip(monkeypatch):
    monkeypatch.setenv("TRUSTED_PROXY_HOPS", "1")
    app, state, _user = await _owner()
    async with client_for(app) as c:
        r = await _link(c, await _link_code(c), headers={"X-Forwarded-For": "198.51.100.7"})
    session = await state.session_manager.get_session(UUID(claims(r.json()["access_token"])["sid"]))
    assert session.ip_address == "198.51.100.7"


# --- The store, its wiring and the erasure ---


async def test_mvp_102_the_in_memory_store_keeps_the_contract_of_the_postgres_one():
    from src.infrastructure.oauth_account_repository import (
        InMemoryOAuthAccountRepository,
        OAuthSubjectAlreadyLinked,
    )

    repo, owner, other = InMemoryOAuthAccountRepository(), uuid4(), uuid4()
    assert await repo.get_user_id("google", "g-1") is None
    await repo.link(owner, "google", "g-1")
    await repo.link(owner, "google", "g-1")
    await repo.link(owner, "google", "g-2")
    await repo.link(other, "google", "g-3")
    with pytest.raises(OAuthSubjectAlreadyLinked) as refused:
        await repo.link(other, "google", "g-1")
    assert "g-1" not in str(refused.value)
    assert await repo.get_user_id("google", "g-1") == owner and await repo.get_user_id("other", "g-1") is None
    assert (await repo.delete_for_user(owner), await repo.delete_for_user(owner)) == (2, 0)
    assert await repo.get_user_id("google", "g-1") is None and await repo.get_user_id("google", "g-3") == other


async def _delete_account(client: httpx.AsyncClient) -> httpx.Response:
    """Sign in with Google, which is all that such a user can do, and delete the account."""
    headers = bearer((await google_sign_in(client)).json()["access_token"])
    reauth = await client.post("/api/v1/auth/reauth", json={"purpose": "account_delete"}, headers=headers)
    return await client.request("DELETE", "/api/v1/users/me",
                                headers={**headers, "X-Reauth-Token": reauth.json()["reauth_token"]})


@pytest.mark.parametrize("step", ["store", "users_row"])
async def test_mvp_102_a_deletion_that_failed_leaves_the_google_sign_in_so_it_can_be_repeated(monkeypatch, step):
    """The account is still live, and its owner has no other way in."""
    app, state = build_identity_app()
    enable_google_oauth(state, identity=_identity())
    async with client_for(app) as c:
        with monkeypatch.context() as outage:
            if step == "store":
                outage.setattr(state.user_service, "_erase_events", _down)
            else:
                outage.setattr(state.user_repository, "anonymize", _down)
            assert _error(await _delete_account(c)) == (503, "ERASURE_INCOMPLETE")
        state.user_service._user_data_erasure = None  # it holds the failing store
        owner = await state.oauth_account_repository.get_user_id("google", "g-own")
        assert owner is not None and await state.user_repository.get_by_id(owner) is not None
        assert (await _delete_account(c)).status_code == 202
    assert await state.oauth_account_repository.get_user_id("google", "g-own") is None
    assert await state.user_repository.get_by_id(owner) is None


@pytest.mark.parametrize("step", ["store", "users_row"])
async def test_mvp_102_a_failed_deletion_that_cannot_be_checked_either_keeps_the_google_sign_in(monkeypatch, step):
    """One outage can stop the deletion and the read after it. The account may still be live, so its link stays."""
    app, state = build_identity_app()
    enable_google_oauth(state, identity=_identity())
    async with client_for(app) as c:
        with monkeypatch.context() as outage, capture_logs() as logs:
            async def users_go_down(*args: Any, **kwargs: Any) -> Any:
                outage.setattr(state.user_repository, "get_by_id", _down)
                await _down()

            if step == "store":
                outage.setattr(state.user_service, "_erase_events", users_go_down)
            else:
                outage.setattr(state.user_repository, "anonymize", users_go_down)
            assert _error(await _delete_account(c)) == (503, "ERASURE_INCOMPLETE")
        assert "deletion_recheck_failed" in [e["event"] for e in logs]
        state.user_service._user_data_erasure = None  # it holds the failing store
        owner = await state.oauth_account_repository.get_user_id("google", "g-own")
        assert owner is not None and await state.user_repository.get_by_id(owner) is not None
        assert await state.session_manager.get_user_sessions(owner) == []  # ended to be safe: the owner signs in again
        assert (await _delete_account(c)).status_code == 202
    assert await state.oauth_account_repository.get_user_id("google", "g-own") is None


async def test_mvp_102_a_local_deletion_whose_commit_was_not_confirmed_leaves_no_link(monkeypatch):
    """The read after it shows that the account has ended, so its link goes and the person can start again."""
    app, state = build_identity_app()
    enable_google_oauth(state, identity=_identity())
    anonymize = state.user_repository.anonymize

    async def lost(*args: Any, **kwargs: Any) -> Any:
        await anonymize(*args, **kwargs)
        raise ConnectionError("synthetic-secret")

    monkeypatch.setattr(state.user_repository, "anonymize", lost)
    async with client_for(app) as c:
        assert _error(await _delete_account(c)) == (503, "ERASURE_INCOMPLETE")
        assert await state.oauth_account_repository.get_user_id("google", "g-own") is None
        assert set(_params(await google_round_trip(c))) == {"code"}


async def test_mvp_102_a_link_that_outlives_a_local_deletion_is_logged_and_does_not_change_the_answer(monkeypatch):
    app, state = build_identity_app()
    enable_google_oauth(state, identity=_identity())
    monkeypatch.setattr(state.oauth_account_repository, "delete_for_user", _down)
    async with client_for(app) as c:
        with capture_logs() as logs:
            assert (await _delete_account(c)).status_code == 202
    [line] = [e for e in logs if e["event"] == "erased_account_links_not_removed"]
    assert (line["log_level"], line["error_type"]) == ("error", "ConnectionError") and "synthetic-secret" not in repr(logs)


async def test_mvp_102_the_service_keeps_the_links_while_an_erasure_is_not_finished():
    """The wiring of ``main``: without a database every other store fails here."""
    state = await main.build_user_service_state(fake_runtime(redis=None), FastAPI())
    owner = uuid4()
    await state.oauth_account_repository.link(owner, "google", "g-own")
    with pytest.raises(ErasureIncomplete) as failed:
        await state.user_service._get_user_data_erasure().erase(str(owner))
    assert "oauth_accounts" in failed.value.report.deleted
    assert await state.oauth_account_repository.get_user_id("google", "g-own") == owner


async def test_mvp_102_a_deleted_account_leaves_no_link_so_its_owner_can_start_again():
    app, state = build_identity_app()
    enable_google_oauth(state, identity=_identity())
    async with client_for(app) as c:
        await google_round_trip(c)
        first = await state.oauth_account_repository.get_user_id("google", "g-own")
        assert (await _delete_account(c)).status_code == 202
        assert await state.oauth_account_repository.get_user_id("google", "g-own") is None
        assert set(_params(await google_round_trip(c))) == {"code"}
    assert await state.oauth_account_repository.get_user_id("google", "g-own") not in (None, first)


async def _wire(monkeypatch, **runtime: Any) -> ServiceState:
    for name in ("GOOGLE_OAUTH_CLIENT_ID", "GOOGLE_OAUTH_CLIENT_SECRET"):  # off: old links must still be erased
        monkeypatch.delenv(name, raising=False)
    app = FastAPI()
    app.state.service = ServiceState()
    assert app.state.service.oauth_account_repository is None
    app.state.service.settings = UserServiceSettings()
    await identity_wiring.start_identity(fake_runtime(**runtime), app)
    return app.state.service


async def test_mvp_102_the_postgres_store_is_wired_also_with_google_off(monkeypatch):
    from src.infrastructure.oauth_account_repository import PostgresOAuthAccountRepository

    state = await _wire(monkeypatch, pg_pool=object())
    assert isinstance(state.oauth_account_repository, PostgresOAuthAccountRepository)
    assert state.oauth_settings is None


async def test_mvp_102_without_a_pool_dev_warns_and_strict_refuses(monkeypatch):
    import fakeredis.aioredis

    with capture_logs() as logs:
        state = await _wire(monkeypatch, environment="development")
    assert type(state.oauth_account_repository).__name__ == "InMemoryOAuthAccountRepository"
    assert [e["log_level"] for e in logs if e["event"] == "oauth_account_store_in_memory"] == ["warning"]
    with pytest.raises(StartupDependencyError) as refused:
        await _wire(monkeypatch, environment="production", redis=fakeredis.aioredis.FakeRedis())
    assert refused.value.component == "postgres"


# --- The contract document ---


def test_mvp_102_the_contract_document_names_every_answer():
    text = DOC.read_text(encoding="utf-8")

    def section(heading: str) -> str:
        return re.search(rf"^### `{re.escape(heading)}`$(.*?)(?=^#|\Z)", text, re.M | re.S).group(1)

    callback, link = section("GET /api/v1/auth/oauth/google/callback"), section(f"POST {LINK}")
    assert [v for v in ("account_link_required", "email_not_verified", "link_code") if v not in callback] == []
    assert [v for v in ("INVALID_CODE", "INVALID_CREDENTIALS", "OAUTH_SUBJECT_LINKED", "IDENTITY_BACKEND_UNAVAILABLE",
                        "5 minutes", '"google"') if v not in link] == []
    assert "or finds the\naccount with that address" not in text
