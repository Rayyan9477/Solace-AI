"""MVP-214, controller ruling of 2026-12-24: a session ends at the latest 30 days after the sign-in, however often it is
refreshed. No token and no stored entry that keeps a session usable lives longer."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import UUID, uuid4

import fakeredis.aioredis
import pytest
from fastapi import FastAPI
from fixtures import InMemoryUserRepository
from identity_testkit import (
    SECRET,
    bearer,
    build_identity_app,
    claims,
    client_for,
    enable_google_oauth,
    google_sign_in,
    login,
    seed_user,
)
from pydantic import ValidationError
from runtime_fakes import fake_runtime

from src import identity_wiring, main
from src.auth import AuthenticationService, RedisSessionManager, SessionConfig, SessionManager
from src.config import ServiceConfig, UserServiceSettings
from src.domain.entities import User
from src.infrastructure.jwt_service import TokenType
from src.infrastructure.oauth_google import GoogleIdentity
from src.main import ServiceState

REFRESH = "/api/v1/auth/refresh"
LOGOUT = "/api/v1/auth/logout"
LIMIT = timedelta(days=30)
MINUTE = timedelta(minutes=1)
STORES = pytest.mark.parametrize("make_manager", [
    SessionManager,
    lambda config: RedisSessionManager(fakeredis.aioredis.FakeRedis(decode_responses=True), config),
], ids=["memory", "redis"])


def _config(**changes) -> SessionConfig:
    return SessionConfig(secret_key=SECRET, **changes)


def _user() -> SimpleNamespace:
    return SimpleNamespace(user_id=uuid4())


def _sid(tokens: dict) -> UUID:
    return UUID(claims(tokens["refresh_token"])["sid"])


async def _signed_in(manager, session_id: UUID, ago: timedelta) -> datetime:
    """Move the sign-in back; the session was used just now. Returns when the limit ends it."""
    signed_in = datetime.now(UTC) - ago
    if isinstance(manager, RedisSessionManager):
        key = f"session:{session_id}"
        session = await manager.get_session(session_id)
        session.created_at = signed_in
        await manager._redis.set(key, session.model_dump_json(), keepttl=True)
    else:
        manager._sessions[session_id].created_at = signed_in
    return signed_in + LIMIT


async def _stored(manager, session_id: UUID) -> bool:
    if isinstance(manager, RedisSessionManager):
        return bool(await manager._redis.exists(f"session:{session_id}"))
    return manager._sessions[session_id].is_active


# --- Both session managers ---


@STORES
async def test_a_session_past_the_limit_is_not_live_however_recently_it_was_used(make_manager):
    manager, user = make_manager(_config()), _user()
    old, young = await manager.create_session(user=user), await manager.create_session(user=user)
    await _signed_in(manager, old.session_id, LIMIT + timedelta(seconds=1))
    await _signed_in(manager, young.session_id, LIMIT - MINUTE)
    assert {s.session_id for s in await manager.get_user_sessions(user.user_id)} == {young.session_id}
    assert await manager.update_activity(old.session_id) is False
    assert await manager.validate_session(old.session_id) is False
    assert await manager.get_session(old.session_id) is None
    assert await manager.update_activity(young.session_id) is True


@STORES
async def test_a_session_past_the_limit_can_still_be_ended(make_manager):
    """Its record is still there, for example after the limit was lowered."""
    manager, user = make_manager(_config()), _user()
    session = await manager.create_session(user=user)
    await _signed_in(manager, session.session_id, LIMIT + MINUTE)
    assert await manager.revoke_session(session.session_id) is True
    assert await _stored(manager, session.session_id) is False


async def test_a_refresh_near_the_limit_does_not_store_the_session_past_it():
    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    manager = RedisSessionManager(redis, _config())
    session = await manager.create_session(user=_user())
    await _signed_in(manager, session.session_id, LIMIT - 10 * MINUTE)
    assert await manager.update_activity(session.session_id) is True
    assert 590 <= await redis.ttl(f"session:{session.session_id}") <= 600  # not the 60 minutes of inactivity


async def test_a_session_past_the_limit_does_not_push_out_a_live_one():
    manager, user = SessionManager(_config(max_sessions_per_user=2)), _user()
    phone, old = await manager.create_session(user=user), await manager.create_session(user=user)
    await _signed_in(manager, old.session_id, LIMIT + MINUTE)
    await manager.create_session(user=user)
    assert await manager.validate_session(phone.session_id) is True


async def test_statistics_and_cleanup_heed_the_limit():
    manager = SessionManager(_config())
    session = await manager.create_session(user=_user())
    await _signed_in(manager, session.session_id, LIMIT + MINUTE)
    assert manager.get_statistics()["active_sessions"] == 0
    assert await manager.cleanup_expired_sessions() == 1


@STORES
async def test_the_limit_is_one_setting(make_manager):
    manager = make_manager(_config(session_max_age_days=2))
    session = await manager.create_session(user=_user())
    assert manager.ends_at(session) == session.created_at + timedelta(days=2)
    await _signed_in(manager, session.session_id, timedelta(days=2, seconds=1))
    assert await manager.get_session(session.session_id) is None


# --- The routes ---


@STORES
async def test_a_refresh_after_the_limit_is_401_and_ends_the_session(make_manager):
    app, state = build_identity_app(session_manager=make_manager(_config()))
    await seed_user(state)
    async with client_for(app) as c:
        tokens, other = await login(c), await login(c)
        await _signed_in(state.session_manager, _sid(tokens), LIMIT + timedelta(seconds=1))
        r = await c.post(REFRESH, json={"refresh_token": tokens["refresh_token"]})
        assert r.status_code == 401, "new tokens were minted"
        assert r.json()["error"]["code"] == "SESSION_EXPIRED"
        assert await _stored(state.session_manager, _sid(tokens)) is False
        assert (await c.post(LOGOUT, headers=bearer(tokens["access_token"]))).status_code == 401
        assert (await c.post(REFRESH, json={"refresh_token": other["refresh_token"]})).status_code == 200


class _Recording:
    def __init__(self, store):
        self.store, self.until = store, []

    async def consume(self, jti, *, expires_at, child_jti):
        self.until.append(expires_at)
        return await self.store.consume(jti, expires_at=expires_at, child_jti=child_jti)


@STORES
@pytest.mark.parametrize("left", [timedelta(days=3), 5 * MINUTE], ids=["days", "minutes"])
async def test_a_refresh_before_the_limit_gives_no_expiry_past_it(make_manager, left):
    app, state = build_identity_app(session_manager=make_manager(_config()))
    state.rotation_store = store = _Recording(state.rotation_store)
    await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        end = await _signed_in(state.session_manager, _sid(tokens), LIMIT - left)
        for _ in range(2):  # the second one presents the capped token
            r = await c.post(REFRESH, json={"refresh_token": tokens["refresh_token"]})
            assert r.status_code == 200, r.text
            tokens = r.json()
            access, refresh = claims(tokens["access_token"])["exp"], claims(tokens["refresh_token"])["exp"]
            assert refresh == int(end.timestamp())
            assert access <= end.timestamp()
            assert abs(datetime.now(UTC).timestamp() + tokens["expires_in"] - access) <= 2
    assert len(store.until) == 2 and max(store.until) <= end


@pytest.mark.parametrize("how", ["password", "google"])
async def test_the_tokens_of_a_sign_in_end_with_the_session(how):
    app, state = build_identity_app(session_manager=SessionManager(_config(session_max_age_days=2)))
    user = await seed_user(state)
    await state.oauth_account_repository.link(user.user_id, "google", "g-1")
    enable_google_oauth(state, identity=GoogleIdentity(provider_user_id="g-1", email="alice@example.com",
                                                       email_verified=True))
    async with client_for(app) as c:
        tokens = await login(c) if how == "password" else (await google_sign_in(c)).json()
    session = state.session_manager._sessions[_sid(tokens)]
    assert claims(tokens["refresh_token"])["exp"] == int((session.created_at + timedelta(days=2)).timestamp())


async def test_the_default_limit_holds_for_the_first_refresh_token_too():
    """Its lifetime is 30 days as well, but it is minted a moment after the session starts."""
    app, state = build_identity_app()
    state.jwt_service.config.refresh_token_expire_days = 365
    await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
    session = state.session_manager._sessions[_sid(tokens)]
    assert claims(tokens["refresh_token"])["exp"] == int((session.created_at + LIMIT).timestamp())


# --- The other places that mint ---


async def test_the_authentication_service_mints_nothing_past_the_limit():
    app, state = build_identity_app()
    state.jwt_service.config.refresh_token_expire_days = 365
    user = await seed_user(state)
    service = AuthenticationService(state.session_manager, state.jwt_service, state.password_service)
    signed_in = await service.authenticate(user, "Correct-Horse-9")
    end = int((signed_in.session.created_at + LIMIT).timestamp())
    assert claims(signed_in.refresh_token)["exp"] == end
    refreshed = await service.refresh_tokens(signed_in.refresh_token)
    assert claims(refreshed.refresh_token)["exp"] == end
    await _signed_in(state.session_manager, signed_in.session.session_id, LIMIT + MINUTE)
    late = await service.refresh_tokens(refreshed.refresh_token)
    assert (late.success, late.error_code) == (False, "SESSION_EXPIRED")


async def test_an_access_token_does_not_outlive_the_refresh_token_it_came_from():
    app, state = build_identity_app()
    end = datetime.now(UTC) + 5 * MINUTE
    pair = state.jwt_service.generate_token_pair(uuid4(), "a@example.com", "user", session_id=uuid4(), not_after=end)
    access = await state.jwt_service.refresh_access_token(pair.refresh_token)
    assert claims(access)["exp"] <= int(end.timestamp())


async def test_a_pair_without_a_limit_keeps_the_configured_lifetimes():
    app, state = build_identity_app()
    pair = state.jwt_service.generate_token_pair(uuid4(), "a@example.com", "user")
    lives = [claims(token)["exp"] - claims(token)["iat"] for token in (pair.access_token, pair.refresh_token)]
    assert lives == [15 * 60, 30 * 24 * 3600] and pair.expires_in == 15 * 60
    assert (await state.jwt_service.verify_token(pair.refresh_token, TokenType.REFRESH)).jti == pair.refresh_jti


# --- The setting ---


def test_the_limit_is_30_days_by_default(monkeypatch):
    assert SessionConfig(secret_key=SECRET).session_max_age_days == 30
    assert ServiceConfig(env="test").session_max_age_days == 30
    monkeypatch.setenv("USER_SERVICE_SESSION_MAX_AGE_DAYS", "0")
    with pytest.raises(ValidationError):
        ServiceConfig(env="test")


async def test_the_service_passes_its_setting_to_the_session_manager(monkeypatch):
    monkeypatch.setenv("USER_SERVICE_SESSION_MAX_AGE_DAYS", "14")
    app = FastAPI()
    app.state.service = ServiceState()
    app.state.service.settings = UserServiceSettings()
    await identity_wiring.start_identity(fake_runtime(redis=None, environment="test"), app)
    session = await app.state.service.session_manager.create_session(user=_user())
    assert app.state.service.session_manager.ends_at(session) == session.created_at + timedelta(days=14)


async def test_the_service_passes_its_lockout_settings_to_the_user_service(monkeypatch):
    """WS-09.F6 (HUNT-tests-1): the running service locks after the configured wrong passwords, for the configured time.
    Every other lockout test builds UserService itself and so has the defaults."""
    monkeypatch.setenv("SECURITY_MAX_LOGIN_ATTEMPTS", "3")
    monkeypatch.setenv("SECURITY_LOCKOUT_DURATION_MINUTES", "7")
    state = await main.build_user_service_state(fake_runtime(redis=None), FastAPI())
    users = InMemoryUserRepository()  # main composes the Postgres one
    monkeypatch.setattr(state.user_service, "_user_repo", users)
    user = await users.save(User(email="lockout@example.com", password_hash="h", display_name="L"))
    for _ in range(2):
        await state.user_service.record_login_attempt(user.user_id, False)
    assert (await users.get_by_id(user.user_id)).locked_until is None
    before = datetime.now(UTC)
    await state.user_service.record_login_attempt(user.user_id, False)
    locked_until = (await users.get_by_id(user.user_id)).locked_until
    assert before + 7 * MINUTE <= locked_until <= datetime.now(UTC) + 7 * MINUTE
