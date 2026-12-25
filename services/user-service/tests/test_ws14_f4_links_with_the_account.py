"""WS-14.F4: the links to external accounts begin and end in the transaction of their account."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qs, urlsplit
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from fixtures import InMemoryErasureRequestRepository
from identity_testkit import (
    bearer,
    build_identity_app,
    build_identity_state,
    claims,
    client_for,
    enable_google_oauth,
    google_round_trip,
    google_sign_in,
    install_audit_spy,
    seed_user,
)
from runtime_fakes import fake_runtime
from structlog.testing import capture_logs

from solace_security.audit import AuditOutcome
from src import main
from src.infrastructure.oauth_google import GoogleIdentity

GOOGLE = GoogleIdentity(provider_user_id="g-own", email="owner@example.com", email_verified=True)


class _Plane:
    """The event plane; while ``down`` it cannot take an event."""

    def __init__(self) -> None:
        self.published: list[Any] = []
        self.down = False

    async def publish(self, event: Any, *, conn: Any = None) -> None:
        if self.down:
            raise ConnectionError("synthetic-secret")
        self.published.append(event)


async def _down(*args: Any, **kwargs: Any) -> Any:
    raise ConnectionError("synthetic-secret")


def _state(path: str = "fanout"):
    """The identity stack, whose deletions reach the other services (``fanout``) or, as in development, do not."""
    state = build_identity_state()
    if path == "fanout":
        state.user_service._erasure_requests, state.user_service._event_plane = InMemoryErasureRequestRepository(), _Plane()
    return state


async def _linked_user(state, subjects=("g-own",)) -> UUID:
    user = await seed_user(state, email="owner@example.com")
    for subject in subjects:
        await state.oauth_account_repository.link(user.user_id, "google", subject)
    return user.user_id


def _answer(response) -> dict[str, list[str]]:
    return parse_qs(urlsplit(response.headers["location"]).query)


BOTH_PATHS = pytest.mark.parametrize("path", ["fanout", "local"])


# --- The end of an account ---


@BOTH_PATHS
@pytest.mark.parametrize("subjects", [(), ("g-own",), ("g-own", "g-second")], ids=["none", "one", "two"])
async def test_ws14_f4_a_deletion_erases_the_links_and_reports_how_many(monkeypatch, path, subjects) -> None:
    spy, state = install_audit_spy(monkeypatch), _state(path)
    user_id, other = await _linked_user(state, subjects), uuid4()
    await state.oauth_account_repository.link(other, "google", "g-other")
    with capture_logs() as logs:
        result = await state.user_service.delete_user(user_id)
    assert result.success is True
    assert [await state.oauth_account_repository.get_user_id("google", s) for s in subjects] == [None] * len(subjects)
    assert await state.oauth_account_repository.get_user_id("google", "g-other") == other
    [row] = spy.calls
    assert row["details"]["stores"].split(",").count("oauth_accounts") == 1 and row["details"]["count"] == len(subjects)
    [line] = [e for e in logs if e["event"] == "gdpr_erasure_audit"]
    assert line["stores"]["oauth_accounts"] == len(subjects)
    assert line["total_deleted"] == sum(line["stores"].values())
    if path == "fanout":
        stored = state.user_service._erasure_requests.local_stores[result.erasure_request_id]
        assert stored["oauth_accounts"] == len(subjects)


@BOTH_PATHS
async def test_ws14_f4_the_links_go_only_after_the_account_has_ended(monkeypatch, path) -> None:
    """A callback that waits for the account must find that it has ended, not a live account without its link."""
    state, seen = _state(path), []
    user_id = await _linked_user(state)
    delete = state.oauth_account_repository.delete_for_user

    async def spy(erased_id: UUID, *, conn: Any = None) -> int:
        seen.append((await state.user_repository.get_by_id(erased_id), conn is not None))
        return await delete(erased_id, conn=conn)

    monkeypatch.setattr(state.oauth_account_repository, "delete_for_user", spy)
    assert (await state.user_service.delete_user(user_id)).success is True
    assert seen == [(None, True)]  # once, and on the connection of the transaction


@BOTH_PATHS
async def test_ws14_f4_links_that_cannot_be_deleted_undo_the_deletion(monkeypatch, path) -> None:
    spy, state = install_audit_spy(monkeypatch), _state(path)
    user_id = await _linked_user(state)
    before = await state.user_repository.get_by_id(user_id)
    with monkeypatch.context() as outage, capture_logs() as logs:
        outage.setattr(state.oauth_account_repository, "delete_for_user", _down)
        result = await state.user_service.delete_user(user_id)
    assert (result.success, result.error_code, result.erasure_request_id) == (False, "DELETE_FAILED", None)
    assert await state.user_repository.get_by_id(user_id) == before
    assert await state.oauth_account_repository.get_user_id("google", "g-own") == user_id
    assert not [e for e in logs if e["event"] in ("gdpr_erasure_audit", "user_deleted")]
    [row] = spy.calls  # of what the stores erased; the links are still there (WS-13.F5)
    assert row["outcome"] is AuditOutcome.PARTIAL and "oauth_accounts" not in row["details"]["stores"]
    assert "synthetic-secret" not in repr(logs) and "synthetic-secret" not in repr(row)
    if path == "fanout":
        assert state.user_service._event_plane.published == [] and state.user_service._erasure_requests._requests == {}
    assert (await state.user_service.delete_user(user_id)).success is True
    assert await state.oauth_account_repository.get_user_id("google", "g-own") is None


async def test_ws14_f4_an_event_that_cannot_be_published_keeps_the_link() -> None:
    state = _state()
    user_id, state.user_service._event_plane.down = await _linked_user(state), True
    assert (await state.user_service.delete_user(user_id)).error_code == "DELETE_FAILED"
    assert await state.oauth_account_repository.get_user_id("google", "g-own") == user_id
    assert await state.user_repository.get_by_id(user_id) is not None


async def test_ws14_f4_the_links_are_no_store_that_is_erased_while_the_account_is_live() -> None:
    """The wiring of ``main``: the service has the real links, and its stores do not name them."""
    state = await main.build_user_service_state(fake_runtime(redis=None), FastAPI())
    assert state.user_service._oauth_accounts is state.oauth_account_repository is not None
    assert "oauth_accounts" not in state.user_service._get_user_data_erasure().store_names


@BOTH_PATHS
async def test_ws14_f4_a_link_of_an_erased_account_opens_nothing_and_its_owner_can_start_again(path) -> None:
    app, state = build_identity_app(_state(path))
    enable_google_oauth(state, identity=GOOGLE)
    async with client_for(app) as c:
        old_code = _answer(await google_round_trip(c))["code"][0]
        tokens = (await google_sign_in(c)).json()
        first = UUID(claims(tokens["access_token"])["sub"])
        reauth = await c.post("/api/v1/auth/reauth", json={"purpose": "account_delete"},
                              headers=bearer(tokens["access_token"]))
        gone = await c.delete("/api/v1/users/me", headers={
            **bearer(tokens["access_token"]), "X-Reauth-Token": reauth.json()["reauth_token"]})
        assert gone.status_code == 202 and (gone.json()["erasure_request_id"] is not None) is (path == "fanout")
        refused = await c.post("/api/v1/auth/oauth/google/exchange", json={"code": old_code})
        assert refused.status_code == 401 and "access_token" not in refused.text
        second = UUID(claims((await google_sign_in(c)).json()["access_token"])["sub"])
    assert second != first and await state.user_repository.get_by_id(first) is None
    assert await state.oauth_account_repository.get_user_id("google", "g-own") == second


async def test_ws14_f4_a_callback_that_read_the_link_just_before_the_deletion_opens_nothing(monkeypatch) -> None:
    app, state = build_identity_app(_state())
    user_id = await _linked_user(state)
    enable_google_oauth(state, identity=GOOGLE)
    read = state.oauth_account_repository.get_user_id

    async def deleted_after_the_read(provider: str, subject: str) -> UUID | None:
        owner = await read(provider, subject)
        assert (await state.user_service.delete_user(user_id)).success
        return owner

    async with client_for(app) as c:
        with monkeypatch.context() as patch:
            patch.setattr(state.oauth_account_repository, "get_user_id", deleted_after_the_read)
            assert _answer(await google_round_trip(c)) == {"error": ["account_unavailable"]}
        assert await state.user_repository.count() == 0
        assert set(_answer(await google_round_trip(c))) == {"code"}


# --- The start of an account ---


def _external(subject: str = "g-own"):
    from src.infrastructure.repository import ExternalIdentity

    return ExternalIdentity("google", subject)


async def _sign_up(state, **fields: Any):
    return await state.user_service.create_user(
        email="owner@example.com", password_hash="synthetic", display_name="Pat", send_verification_email=False, **fields)


def _published(state) -> list[Any]:
    """Collects what ``create_user`` publishes."""
    events: list[Any] = []

    async def publish_user_created(user: Any) -> None:
        events.append(user.user_id)

    state.user_service._event_publisher = SimpleNamespace(publish_user_created=publish_user_created)
    return events


async def test_ws14_f4_create_user_stores_the_link_with_the_account(monkeypatch) -> None:
    state, conns = build_identity_state(), []
    events, link = _published(state), state.oauth_account_repository.link

    async def spy(*args: Any, conn: Any = None, **kwargs: Any) -> None:
        conns.append(conn)
        await link(*args, conn=conn, **kwargs)

    monkeypatch.setattr(state.oauth_account_repository, "link", spy)
    result = await _sign_up(state, external_identity=_external())
    assert result.success is True and events == [result.user.user_id]
    assert await state.oauth_account_repository.get_user_id("google", "g-own") == result.user.user_id
    assert len(conns) == 1 and conns[0] is not None


async def test_ws14_f4_create_user_without_an_external_identity_stores_no_link(monkeypatch) -> None:
    state = build_identity_state()
    monkeypatch.setattr(state.oauth_account_repository, "link", _down)
    assert (await _sign_up(state)).success is True


async def test_ws14_f4_a_link_that_cannot_be_stored_leaves_no_account_and_no_event(monkeypatch) -> None:
    state = build_identity_state()
    events = _published(state)
    with monkeypatch.context() as outage, capture_logs() as logs:
        outage.setattr(state.oauth_account_repository, "link", _down)
        result = await _sign_up(state, external_identity=_external())
    assert (result.success, result.user, result.error_code) == (False, None, "CREATE_FAILED")
    assert await state.user_repository.count(include_deleted=True) == 0 and state.preferences_repository._preferences == {}
    assert events == [] and state.user_service.get_statistics()["users_created"] == 0
    assert "synthetic-secret" not in repr(logs) and "g-own" not in repr(logs)
    assert (await _sign_up(state, external_identity=_external())).success is True


async def test_ws14_f4_an_identity_that_has_an_account_already_gets_no_second_one() -> None:
    state, owner = build_identity_state(), uuid4()
    events = _published(state)
    await state.oauth_account_repository.link(owner, "google", "g-own")
    with capture_logs() as logs:
        result = await _sign_up(state, external_identity=_external())
    assert (result.success, result.error_code, events) == (False, "IDENTITY_LINKED", [])
    assert await state.user_repository.count(include_deleted=True) == 0
    assert await state.oauth_account_repository.get_user_id("google", "g-own") == owner
    assert "g-own" not in repr(logs) + repr(result) + repr(_external())
    assert [e for e in logs if e["log_level"] == "error"] == []  # two sign-ins at once are no fault


async def test_ws14_f4_without_a_store_for_links_no_account_is_made_that_nobody_can_enter() -> None:
    state = build_identity_state()
    state.user_service._oauth_accounts = None
    assert (await _sign_up(state, external_identity=_external())).error_code == "CREATE_FAILED"
    assert await state.user_repository.count(include_deleted=True) == 0


# --- The Google callback ---


async def test_ws14_f4_the_callback_makes_account_and_link_in_one_step(monkeypatch) -> None:
    app, state = build_identity_app()
    enable_google_oauth(state, identity=GOOGLE)
    create, given = state.user_service.create_user, []

    async def spy(**kwargs: Any) -> Any:
        given.append(kwargs["external_identity"])
        result = await create(**kwargs)
        assert await state.oauth_account_repository.get_user_id("google", "g-own") == result.user.user_id
        monkeypatch.setattr(state.oauth_account_repository, "link", _down)  # no second write
        return result

    monkeypatch.setattr(state.user_service, "create_user", spy)
    async with client_for(app) as c:
        assert set(_answer(await google_round_trip(c))) == {"code"}
    assert given == [_external()]


async def test_ws14_f4_a_callback_that_another_one_overtook_signs_in_to_its_account(monkeypatch) -> None:
    """The same Google identity under two addresses at once: the address is free, but the subject has an account."""
    app, state = build_identity_app()
    enable_google_oauth(state, identity=GOOGLE)
    other = await seed_user(state, email="same-person@example.com")
    link = state.oauth_account_repository.link

    async def overtaken(*args: Any, **kwargs: Any) -> None:
        monkeypatch.setattr(state.oauth_account_repository, "link", link)
        await link(other.user_id, "google", "g-own")
        await link(*args, **kwargs)

    monkeypatch.setattr(state.oauth_account_repository, "link", overtaken)
    async with client_for(app) as c:
        assert claims((await google_sign_in(c)).json()["access_token"])["sub"] == str(other.user_id)
    assert await state.user_repository.count(include_deleted=True) == 1
