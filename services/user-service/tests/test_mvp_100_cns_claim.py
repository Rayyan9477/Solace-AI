"""Supports MVP-100: access tokens carry the required-consent claim, re-read on login, refresh and Google sign-in."""
from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import fakeredis.aioredis
import pytest
from identity_testkit import (
    PASSWORD,
    SECRET,
    RotationClock,
    bearer,
    build_identity_app,
    build_identity_state,
    claims,
    client_for,
    enable_google_oauth,
    google_round_trip,
    google_sign_in,
    login,
    seed_user,
)
from structlog.testing import capture_logs

from solace_security import auth as shared_auth
from src import auth
from src.api import router as api_router
from src.auth import RedisSessionManager, SessionConfig, SessionManager, SessionRevoker
from src.domain.value_objects import REQUIRED_CONSENTS
from src.infrastructure.jwt_service import IdentityBackendUnavailable
from src.infrastructure.oauth_google import GoogleIdentity

REFRESH = "/api/v1/auth/refresh"
LINK = "/api/v1/auth/oauth/google/link"
CONSENT = "/api/v1/users/me/consent"
QUARTER = timedelta(minutes=15)
OK, NOT_OK = {"ok": True, "version": "2026-10"}, {"ok": False, "version": "2026-10"}
UNKNOWN = {"ok": False, "version": "unknown"}
STORES = pytest.mark.parametrize("make_manager", [
    SessionManager,
    lambda config: RedisSessionManager(fakeredis.aioredis.FakeRedis(decode_responses=True), config),
], ids=["memory", "redis"])


def _consents(state, value):
    box = {"value": value}

    async def get_consent_claim(user_id):  # spy with WS-14.17's name and shape
        if isinstance(box["value"], Exception):
            raise box["value"]
        return box["value"]

    state.user_service.get_consent_claim = get_consent_claim
    return box


def _google(state, *, subject: str = "g-c", email: str = "c@example.com") -> None:
    enable_google_oauth(state, identity=GoogleIdentity(provider_user_id=subject, email=email, email_verified=True))


async def _link(client) -> dict:
    """The Google sign-in of an account that so far has only a password."""
    query = parse_qs(urlsplit((await google_round_trip(client)).headers["location"]).query)
    response = await client.post(LINK, json={"link_code": query["link_code"][0], "password": PASSWORD})
    assert response.status_code == 200, response.text
    return response.json()


async def _refresh(client, tokens) -> dict:
    response = await client.post(REFRESH, json={"refresh_token": tokens["refresh_token"]})
    assert response.status_code == 200, response.text
    return response.json()


# --- The claim ---


async def test_cns_claim_reflects_required_consents_at_login_and_refresh():
    app, state = build_identity_app()
    await seed_user(state)
    box = _consents(state, {"ok": False, "version": "2026-10"})
    async with client_for(app) as c:
        tokens = await login(c)
        assert claims(tokens["access_token"])["cns"] == {"ok": False, "version": "2026-10"}
        box["value"] = {"ok": True, "version": "2026-10"}
        refreshed = (await c.post("/api/v1/auth/refresh", json={"refresh_token": tokens["refresh_token"]})).json()
    assert claims(refreshed["access_token"])["cns"] == {"ok": True, "version": "2026-10"}
    assert "cns" not in claims(refreshed["refresh_token"])


async def test_cns_claim_is_read_again_when_a_refresh_is_repeated():
    """The retry of a lost answer mints a second access token; it must not repeat an old consent state."""
    clock = RotationClock()
    app, state = build_identity_app(rotation_store=auth.InMemoryRefreshRotationStore(clock=clock))
    await seed_user(state)
    box = _consents(state, OK)
    async with client_for(app) as c:
        tokens = await login(c)
        first = await _refresh(c, tokens)
        box["value"] = NOT_OK
        clock.now += 5  # within the grace
        retry = await _refresh(c, tokens)
    assert [claims(t["access_token"])["cns"] for t in (first, retry)] == [OK, NOT_OK]
    assert claims(first["refresh_token"])["jti"] == claims(retry["refresh_token"])["jti"]


async def test_cns_claim_is_minted_on_google_sign_in():
    app, state = build_identity_app()
    _consents(state, {"ok": True, "version": "2026-10"})
    _google(state)
    async with client_for(app) as c:
        code = parse_qs(urlsplit((await google_round_trip(c)).headers["location"]).query)["code"][0]
        tokens = (await c.post("/api/v1/auth/oauth/google/exchange", json={"code": code})).json()
    assert claims(tokens["access_token"])["cns"]["ok"] is True
    assert "cns" not in claims(tokens["refresh_token"])


async def test_cns_claim_is_minted_when_a_google_account_is_linked():
    app, state = build_identity_app()
    await seed_user(state)
    _consents(state, OK)
    _google(state, email="alice@example.com")
    async with client_for(app) as c:
        tokens = await _link(c)
    assert claims(tokens["access_token"])["cns"] == OK and "cns" not in claims(tokens["refresh_token"])


async def test_cns_claim_comes_from_the_stored_consents_without_a_spy():
    """A new account gave no consent. Its refresh after the four grants opens the chat."""
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        assert claims(tokens["access_token"])["cns"] == {"ok": False, "version": "1.0"}
        for consent in REQUIRED_CONSENTS:
            assert (await state.user_service.record_consent(user.user_id, consent, True, "1.0")).success
        assert claims((await _refresh(c, tokens))["access_token"])["cns"] == {"ok": True, "version": "1.0"}


async def test_cns_claim_is_on_no_reauth_token():
    app, state = build_identity_app()
    await seed_user(state)
    _consents(state, OK)
    async with client_for(app) as c:
        tokens = await login(c)
        reauth = await c.post("/api/v1/auth/reauth", json={"password": PASSWORD}, headers=bearer(tokens["access_token"]))
    assert "cns" not in claims(reauth.json()["reauth_token"])


async def test_cns_claim_is_read_by_the_validator_of_the_other_services():
    app, state = build_identity_app()
    await seed_user(state)
    _consents(state, OK)
    async with client_for(app) as c:
        tokens = await login(c)
    seen = shared_auth.JWTManager(
        shared_auth.AuthSettings(secret_key=SECRET), token_blacklist=state.token_blacklist,
    ).decode_token(
        tokens["access_token"], shared_auth.TokenType.ACCESS)
    assert seen.success and seen.payload.cns == OK


# --- A read that fails ---


async def test_cns_lookup_failure_mints_ok_false_and_login_still_works():
    app, state = build_identity_app()
    await seed_user(state)
    _consents(state, ConnectionError("db down"))
    async with client_for(app) as c:
        tokens = await login(c)
    assert claims(tokens["access_token"])["cns"] == {"ok": False, "version": "unknown"}


async def test_cns_lookup_failure_logs_ids_only():
    state = build_identity_state()
    _consents(state, ConnectionError("synthetic-secret"))
    user_id = uuid4()
    with capture_logs() as logs:
        assert await auth.consent_claim_for(state.user_service, user_id) == UNKNOWN
    assert logs == [{"event": "consent_claim_unavailable", "log_level": "warning", "user_id": str(user_id),
                     "error_type": "ConnectionError"}]


@pytest.mark.parametrize("answer", [
    None, {}, {"ok": True}, {"version": "1.0"}, {"ok": "yes", "version": "1.0"}, {"ok": 1, "version": "1.0"},
], ids=repr)
async def test_cns_claim_is_never_ok_unless_the_answer_says_exactly_that(answer):
    state = build_identity_state()
    _consents(state, answer)
    claim = await auth.consent_claim_for(state.user_service, uuid4())
    assert claim["ok"] is False and isinstance(claim["version"], str)


async def test_cns_lookup_that_hangs_does_not_hold_the_login(monkeypatch):
    """A driver may need long to give up a cancelled query, so the login does not wait for that either."""
    monkeypatch.setattr(auth, "CONSENT_READ_TIMEOUT_SECONDS", 0.05)
    app, state = build_identity_app()
    await seed_user(state)
    released, finished = asyncio.Event(), asyncio.Event()

    async def hangs(user_id):
        try:
            await released.wait()
        except asyncio.CancelledError:
            await released.wait()
            finished.set()
            raise ConnectionError("synthetic-secret") from None
        return OK

    state.user_service.get_consent_claim = hangs
    with capture_logs() as logs:
        async with client_for(app) as c:
            tokens = await asyncio.wait_for(login(c), 5)
        assert claims(tokens["access_token"])["cns"] == UNKNOWN
        released.set()
        await asyncio.wait_for(finished.wait(), 5)
    [line] = [e for e in logs if e["event"] == "consent_claim_unavailable"]
    assert line["error_type"] == "TimeoutError" and "synthetic-secret" not in repr(logs)


async def test_cns_lookup_is_limited_to_one_second():
    state = build_identity_state()

    async def hangs(user_id):
        await asyncio.sleep(30)

    state.user_service.get_consent_claim = hangs
    started = time.monotonic()
    assert await auth.consent_claim_for(state.user_service, uuid4()) == UNKNOWN
    assert 0.9 < time.monotonic() - started < 10


async def test_cns_lookup_that_is_cancelled_from_outside_does_not_cancel_the_login():
    """For example a pool that closes: only a cancelled request may end the login."""
    state = build_identity_state()

    async def cancelled(user_id):
        raise asyncio.CancelledError

    state.user_service.get_consent_claim = cancelled
    assert await auth.consent_claim_for(state.user_service, uuid4()) == UNKNOWN


async def test_cns_lookup_ends_with_a_cancelled_request():
    state, cancelled, started = build_identity_state(), asyncio.Event(), asyncio.Event()

    async def hangs(user_id):
        started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    state.user_service.get_consent_claim = hangs
    request = asyncio.create_task(auth.consent_claim_for(state.user_service, uuid4()))
    await asyncio.wait_for(started.wait(), 5)
    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request
    await asyncio.wait_for(cancelled.wait(), 5)


# --- A revocation of consent just before the tokens are minted ---


@pytest.mark.parametrize("way", ["login", "refresh", "exchange", "link"])
async def test_a_consent_revoked_right_after_the_read_leaves_no_token_that_works(way):
    """The consents are read once the session exists, so the revocation that follows the read finds that session."""
    app, state = build_identity_app()
    user = await seed_user(state)
    _google(state, email="alice@example.com")
    if way == "exchange":
        await state.oauth_account_repository.link(user.user_id, "google", "g-c")
    box = _consents(state, OK)
    async with client_for(app) as c:
        earlier = await login(c)

        async def read_then_revoked(user_id):
            await state.session_revoker.revoke_all(user_id, reason="consent_revoked")
            return box["value"]

        state.user_service.get_consent_claim = read_then_revoked
        if way == "login":
            tokens = await login(c)
        elif way == "refresh":
            tokens = await _refresh(c, earlier)
        elif way == "exchange":
            tokens = (await google_sign_in(c)).json()
        else:
            tokens = await _link(c)
        assert claims(tokens["access_token"])["cns"] == OK  # it was read before the revocation
        assert await state.token_blacklist.is_session_revoked(claims(tokens["access_token"])["sid"]) is True
        assert (await c.post(REFRESH, json={"refresh_token": tokens["refresh_token"]})).status_code == 401


# --- The session manager ends the access tokens too (R-14-9) ---


async def test_revoke_all_user_sessions_revokes_each_sid_in_the_shared_blacklist():
    app, state = build_identity_app()
    user = await seed_user(state)
    _consents(state, {"ok": True, "version": "2026-10"})
    async with client_for(app) as c:
        first, second = await login(c), await login(c)
    assert await state.session_manager.revoke_all_user_sessions(user.user_id) == 2  # WS-14.17's consent-revocation call
    for tokens in (first, second):
        assert await state.token_blacklist.is_session_revoked(claims(tokens["access_token"])["sid"]) is True


class _Store(shared_auth.InMemoryTokenBlacklist):
    """Records each session revocation; fails once ``left`` more were written."""

    def __init__(self) -> None:
        super().__init__()
        self.until: dict[str, datetime] = {}
        self.left: int | None = None

    async def revoke_session(self, session_id, until):
        if self.left == 0:
            raise ConnectionError("redis down")
        if self.left is not None:
            self.left -= 1
        self.until[session_id] = until
        await super().revoke_session(session_id, until)


async def _attached(make_manager, *, ttl: timedelta = QUARTER, sessions: int = 3):
    """A manager with an attached store, a user with sessions, and another user with one."""
    state = build_identity_state()
    user, other = await seed_user(state), await seed_user(state, email="bob@example.com")
    manager, store = make_manager(SessionConfig(secret_key=SECRET)), _Store()
    manager.attach_revocation_blacklist(store, access_token_ttl=ttl)
    ids = [(await manager.create_session(user)).session_id for _ in range(sessions)]
    return manager, store, user, ids, await manager.create_session(other)


@STORES
@pytest.mark.parametrize("minutes", [15, 1440])
async def test_ending_all_sessions_reaches_every_access_token_for_its_whole_life(make_manager, minutes):
    """The lifetime is a setting. A session that ended before counts too: its last access token may still be alive."""
    manager, store, user, ids, foreign = await _attached(make_manager, ttl=timedelta(minutes=minutes))
    manager.attach_revocation_blacklist(shared_auth.InMemoryTokenBlacklist(), access_token_ttl=QUARTER)
    await manager.revoke_session(ids[0])  # its key did not reach the store of this test
    manager.attach_revocation_blacklist(store, access_token_ttl=timedelta(minutes=minutes))
    before = datetime.now(UTC)
    assert await manager.revoke_all_user_sessions(user.user_id) == 2
    assert set(store.until) == {str(sid) for sid in ids}
    for until in store.until.values():
        assert timedelta(minutes=minutes, seconds=59) < until - before < timedelta(minutes=minutes, seconds=90)
    assert await manager.validate_session(foreign.session_id)


@STORES
async def test_ending_one_session_stops_its_access_tokens_only(make_manager):
    manager, store, _, ids, _ = await _attached(make_manager)
    assert await manager.revoke_session(ids[1]) is True
    assert set(store.until) == {str(ids[1])}
    assert await manager.validate_session(ids[0])


@STORES
async def test_ending_a_session_whose_record_is_gone_still_stops_its_access_tokens(make_manager):
    """That is what the repeat of a half-done revocation meets."""
    manager, store, _, ids, _ = await _attached(make_manager)
    store.left = 0
    with pytest.raises(IdentityBackendUnavailable):
        await manager.revoke_session(ids[0])
    store.left = None
    await manager.revoke_session(ids[0])
    assert set(store.until) == {str(ids[0])}


@STORES
@pytest.mark.parametrize("written", [0, 1, 2])
async def test_a_failed_revocation_of_all_sessions_is_an_error_and_can_be_repeated(make_manager, written):
    manager, store, user, ids, _ = await _attached(make_manager)
    store.left = written
    with pytest.raises(IdentityBackendUnavailable) as caught:
        await manager.revoke_all_user_sessions(user.user_id)
    assert caught.value.error_type == "ConnectionError" and "redis down" not in str(caught.value)
    assert await manager.get_user_sessions(user.user_id) == []  # no refresh goes on meanwhile
    store.left = None
    await manager.revoke_all_user_sessions(user.user_id)
    assert set(store.until) == {str(sid) for sid in ids}


@STORES
async def test_the_revoker_and_the_manager_take_one_path(make_manager):
    """The caller's own token is stopped last, so that the same request can be sent again after a failure."""
    manager, store, user, ids, _ = await _attached(make_manager)
    revoker = SessionRevoker(manager, store, access_token_ttl=QUARTER)
    assert await revoker.revoke_all(user.user_id, reason="test", caller=ids[0]) == 3
    assert list(store.until)[-1] == str(ids[0]) and set(store.until) == {str(sid) for sid in ids}


@STORES
async def test_a_manager_without_a_store_still_ends_its_sessions(make_manager):
    state = build_identity_state()
    user, manager = await seed_user(state), make_manager(SessionConfig(secret_key=SECRET))
    first, _ = await manager.create_session(user), await manager.create_session(user)
    assert await manager.revoke_session(first.session_id) is True
    assert await manager.revoke_all_user_sessions(user.user_id) == 1


# --- POST /users/me/consent, with the real revoker behind it ---


def _consent_app():
    store = _Store()
    app, state = build_identity_app(token_blacklist=store)
    app.include_router(api_router, prefix="/api/v1")
    return app, state, store


async def test_revoking_a_required_consent_ends_every_device_and_the_next_login_is_not_ok():
    app, state, _ = _consent_app()
    user = await seed_user(state)
    for consent in REQUIRED_CONSENTS:
        await state.user_service.record_consent(user.user_id, consent, True, "1.0")
    async with client_for(app) as c:
        devices = [await login(c), await login(c)]
        assert [claims(d["access_token"])["cns"]["ok"] for d in devices] == [True, True]
        body = {"consent_type": "privacy_policy", "granted": False, "version": "1.0"}
        r = await c.post(CONSENT, json=body, headers=bearer(devices[0]["access_token"]))
        assert r.status_code == 201, r.text
        for device in devices:
            assert await state.token_blacklist.is_session_revoked(claims(device["access_token"])["sid"])
            assert (await c.post(REFRESH, json={"refresh_token": device["refresh_token"]})).status_code == 401
        assert claims((await login(c))["access_token"])["cns"] == {"ok": False, "version": "1.0"}


async def test_a_consent_revocation_whose_sessions_cannot_be_ended_keeps_its_own_answer():
    app, state, store = _consent_app()
    await seed_user(state)
    async with client_for(app) as c:
        caller, other = await login(c), await login(c)
        body = {"consent_type": "privacy_policy", "granted": False, "version": "1.0"}
        store.left = 1
        with capture_logs() as logs:
            r = await c.post(CONSENT, json=body, headers=bearer(caller["access_token"]))
        assert (r.status_code, r.json()["error"]["code"]) == (503, "SESSION_REVOCATION_FAILED")
        [line] = [e for e in logs if e["event"] == "consent_session_revocation_failed"]
        assert line["error_type"] == "IdentityBackendUnavailable"
        store.left = None
        assert (await c.post(CONSENT, json=body, headers=bearer(caller["access_token"]))).status_code == 201
        for device in (caller, other):
            assert await store.is_session_revoked(claims(device["access_token"])["sid"])


# --- The contract page ---


def test_the_contract_page_documents_the_claim_and_the_consent_revocation():
    text = (Path(__file__).resolve().parents[3] / "docs" / "api" / "auth.md").read_text(encoding="utf-8")
    [row] = [line for line in text.splitlines() if line.startswith("| `cns` |")]
    assert "`ok`" in row and "`version`" in row and "access token only" in row.lower()
    section = text[text.index("### `POST /api/v1/users/me/consent`"):]
    section = section[: section.index("\n#", 5)]
    assert "every device" in section and "`SESSION_REVOCATION_FAILED`" in section and "same request" in section
    assert '`"unknown"`' in text and "refresh once" in text.lower()
