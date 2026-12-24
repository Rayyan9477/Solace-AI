"""MVP-228 / MVP-330 / MVP-214: refresh checks type first, re-reads the account and extends the session."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import UUID, uuid4

import fakeredis.aioredis
import pytest
from identity_testkit import (
    PASSWORD,
    SECRET,
    bearer,
    build_identity_app,
    claims,
    client_for,
    login,
    seed_user,
)

from solace_security.auth import InMemoryTokenBlacklist
from src.auth import AuthenticationService, RedisSessionManager, SessionConfig, SessionManager
from src.domain.entities import User
from src.domain.value_objects import AccountStatus, UserRole
from src.infrastructure import jwt_service as local_jwt
from src.infrastructure.jwt_service import TokenInvalidError, TokenType

REFRESH = "/api/v1/auth/refresh"
LOGOUT = "/api/v1/auth/logout"
FIVE_MINUTES = SessionConfig(secret_key=SECRET, session_timeout_minutes=5)
STORES = pytest.mark.parametrize("make_manager", [
    SessionManager,
    lambda config: RedisSessionManager(fakeredis.aioredis.FakeRedis(decode_responses=True), config),
], ids=["memory", "redis"])


def _error(response) -> tuple[int, str]:
    assert response.status_code != 200, "new tokens were minted"
    return response.status_code, response.json()["error"]["code"]


def _sid(tokens: dict) -> UUID:
    return UUID(claims(tokens["refresh_token"])["sid"])


async def _refresh(client, tokens: dict, name: str = "refresh_token"):
    return await client.post(REFRESH, json={"refresh_token": tokens[name]})


async def _down(*args, **kwargs):
    raise ConnectionError("synthetic-secret")


# --- MVP-228: the type comes first ---


async def test_mvp_228_revoked_access_token_posted_as_refresh_changes_nothing():
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        a, b = await login(c), await login(c)
        await c.post(LOGOUT, headers=bearer(a["access_token"]))
        r = await _refresh(c, a, "access_token")
        assert _error(r) == (401, "INVALID_TOKEN_TYPE")
        assert (await _refresh(c, b)).status_code == 200


class _Untouchable(InMemoryTokenBlacklist):
    async def is_blacklisted(self, jti):
        raise AssertionError("the store was asked about a token of the wrong type")

    is_session_revoked = is_blacklisted


@pytest.mark.parametrize("used_as", [TokenType.REFRESH, TokenType.ACCESS], ids=lambda t: t.value)
async def test_mvp_228_a_token_of_the_wrong_type_is_refused_before_any_lookup(used_as):
    app, state = build_identity_app()
    user = await seed_user(state)
    pair = state.jwt_service.generate_token_pair(user.user_id, user.email, "user", session_id=uuid4())
    state.jwt_service._blacklist = _Untouchable()
    wrong = pair.access_token if used_as is TokenType.REFRESH else pair.refresh_token
    with pytest.raises(TokenInvalidError) as caught:
        await state.jwt_service.verify_token(wrong, expected_type=used_as)
    assert type(caught.value) is local_jwt.TokenTypeMismatch


async def test_mvp_228_a_refresh_token_is_no_access_token():
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        assert (await c.post(LOGOUT, headers=bearer(tokens["refresh_token"]))).status_code == 401
        assert (await _refresh(c, tokens)).status_code == 200


async def test_mvp_228_reuse_is_recognised_by_the_error_type_not_by_its_text(monkeypatch):
    """Only the check that found the token id revoked may end the user's sessions; a message can quote the token."""
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        with monkeypatch.context() as patch:
            async def refuse(*args, **kwargs):
                raise TokenInvalidError("Token has been revoked")

            patch.setattr(state.jwt_service, "verify_token", refuse)
            assert (await _refresh(c, tokens)).status_code == 401
        assert len(await state.session_manager.get_user_sessions(user.user_id)) == 1

        assert (await _refresh(c, tokens)).status_code == 200
        await state.jwt_service.revoke_token(tokens["refresh_token"])
        with pytest.raises(local_jwt.TokenRevokedError):
            await state.jwt_service.verify_token(tokens["refresh_token"], expected_type=TokenType.REFRESH)
        assert (await _refresh(c, tokens)).status_code == 401  # replayed
    assert await state.session_manager.get_user_sessions(user.user_id) == []


# --- MVP-330: the account is read again ---


async def test_mvp_330_refresh_rereads_the_role_and_the_address():
    app, state = build_identity_app()
    user = await seed_user(state, role=UserRole.PREMIUM)
    async with client_for(app) as c:
        tokens = await login(c)
        user.role, user.email = UserRole.USER, "alice.new@example.com"
        await state.user_repository.overwrite(user)
        r = await _refresh(c, tokens)
    assert r.status_code == 200
    for name in ("access_token", "refresh_token"):
        minted = claims(r.json()[name])
        assert (minted["roles"], minted["role"], minted["email"]) == (["user"], "user", "alice.new@example.com")


PAST, FUTURE = datetime(2026, 1, 1, tzinfo=UTC), datetime.now(UTC) + timedelta(hours=1)


@pytest.mark.parametrize("changes, expected", [
    ({"status": AccountStatus.ACTIVE}, (True, None)),
    ({"status": AccountStatus.ACTIVE, "login_attempts": 5, "locked_until": FUTURE}, (True, None)),
    ({"status": AccountStatus.PENDING_VERIFICATION}, (False, "Email verification required")),
    ({"status": AccountStatus.SUSPENDED}, (False, "Account is suspended")),
    ({"status": AccountStatus.INACTIVE}, (False, "Account is inactive")),
    ({"status": AccountStatus.ACTIVE, "deleted_at": PAST}, (False, "Account has been deleted")),
    ({"status": AccountStatus.PENDING_VERIFICATION, "deleted_at": PAST}, (False, "Account has been deleted")),
], ids=["active", "locked", "pending", "suspended", "inactive", "deleted", "deleted-pending"])
def test_mvp_330_which_accounts_can_refresh(changes, expected):
    user = User(email="alice@example.com", password_hash="x", display_name="A", **changes)
    assert user.can_refresh() == expected


@pytest.mark.parametrize("changes", [
    {"status": AccountStatus.SUSPENDED}, {"status": AccountStatus.INACTIVE}, {"deleted_at": PAST},
], ids=["suspended", "inactive", "deleted"])
async def test_mvp_330_an_unusable_account_cannot_refresh_and_loses_the_session(changes):
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        await state.user_repository.overwrite(user.model_copy(update=changes))
        r = await _refresh(c, tokens)
        assert _error(r) == (401, "ACCOUNT_UNAVAILABLE")
        assert await state.session_manager.get_session(_sid(tokens)) is None
        assert (await c.post(LOGOUT, headers=bearer(tokens["access_token"]))).status_code == 401


@pytest.mark.parametrize("env, strict", [
    ({"ENVIRONMENT": "test"}, False), ({"ENVIRONMENT": "staging"}, True), ({"ENVIRONMENT": "production"}, True),
    ({"ENVIRONMENT": "test", "USER_SERVICE_ENV": "production"}, True),
], ids=["test", "staging", "production", "service-only"])
async def test_mvp_330_a_pending_account_refreshes_outside_strict_environments_only(monkeypatch, env, strict):
    app, state = build_identity_app()
    await seed_user(state, status=AccountStatus.PENDING_VERIFICATION, verified=False)
    async with client_for(app) as c:
        tokens = await login(c)
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        r = await _refresh(c, tokens)
    if strict:
        assert _error(r) == (401, "ACCOUNT_UNAVAILABLE")
    else:
        assert r.status_code == 200, r.text
    assert await state.session_manager.validate_session(_sid(tokens)) is not strict


async def test_mvp_330_guessing_passwords_does_not_log_the_owner_out():
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        await state.user_repository.overwrite(user.model_copy(update={"login_attempts": 5, "locked_until": FUTURE}))
        assert (await _refresh(c, tokens)).status_code == 200


async def test_mvp_330_an_unreadable_account_mints_nothing_and_the_token_stays_good(monkeypatch):
    """Falling back to the token's own claims would let a suspended account go on during a database outage."""
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        with monkeypatch.context() as outage:
            outage.setattr(state.user_repository, "get_by_id", _down)
            r = await _refresh(c, tokens)
        assert _error(r) == (503, "IDENTITY_BACKEND_UNAVAILABLE") and "synthetic-secret" not in r.text
        assert (await _refresh(c, tokens)).status_code == 200


async def test_mvp_330_a_session_that_could_not_be_ended_is_ended_by_the_next_try(monkeypatch):
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        await state.user_repository.overwrite(user.model_copy(update={"status": AccountStatus.SUSPENDED}))
        with monkeypatch.context() as outage:
            outage.setattr(state.session_manager, "revoke_session", _down)
            assert _error(await _refresh(c, tokens)) == (503, "IDENTITY_BACKEND_UNAVAILABLE")
        assert _error(await _refresh(c, tokens)) == (401, "ACCOUNT_UNAVAILABLE")
    assert await state.session_manager.get_session(_sid(tokens)) is None


# --- MVP-214: an active session stays alive, an ended one does not come back ---


async def test_mvp_214_refresh_keeps_an_active_session_alive():
    app, state = build_identity_app(session_manager=SessionManager(FIVE_MINUTES))
    await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        session = state.session_manager._sessions[_sid(tokens)]
        session.last_activity -= timedelta(minutes=4)
        first = await _refresh(c, tokens)
        assert first.status_code == 200
        session.last_activity -= timedelta(minutes=4)
        second = await _refresh(c, first.json())
    assert second.status_code == 200


async def test_mvp_214_redis_activity_also_extends_the_user_index():
    """The index must outlive the session by the life of its last access token, or "end all" misses that token."""
    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    manager = RedisSessionManager(redis, FIVE_MINUTES)
    user = SimpleNamespace(user_id=uuid4())
    index = f"user_sessions:{user.user_id}"
    session, other = await manager.create_session(user=user), await manager.create_session(user=user)
    await redis.expire(index, 10)
    updated = await manager.update_activity(session.session_id)
    full = (5 + FIVE_MINUTES.access_token_expire_minutes + 1) * 60
    assert full - 5 < await redis.ttl(index) <= full
    assert updated is True
    assert set(await redis.zrange(index, 0, -1)) == {str(session.session_id), str(other.session_id)}


@STORES
async def test_mvp_214_activity_tells_whether_the_session_is_still_live(make_manager):
    manager = make_manager(FIVE_MINUTES)
    session = await manager.create_session(user=SimpleNamespace(user_id=uuid4()))
    assert await manager.update_activity(session.session_id) is True
    await manager.revoke_session(session.session_id)
    assert await manager.update_activity(session.session_id) is False
    assert await manager.update_activity(uuid4()) is False


async def test_mvp_214_activity_does_not_revive_a_session_that_timed_out():
    manager = SessionManager(FIVE_MINUTES)
    session = await manager.create_session(user=SimpleNamespace(user_id=uuid4()))
    session.last_activity -= timedelta(minutes=6)
    updated = await manager.update_activity(session.session_id)
    assert await manager.get_session(session.session_id) is None, "the ended session came back"
    assert updated is False


async def test_mvp_214_a_logout_between_the_read_and_the_write_is_not_undone(monkeypatch):
    """Its revocation key lives for minutes and the refresh token for days, so a restored record would let it back in."""
    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    manager = RedisSessionManager(redis, FIVE_MINUTES)
    session = await manager.create_session(user=SimpleNamespace(user_id=uuid4()))
    read = redis.get

    async def read_then_logout(key):
        data = await read(key)
        await redis.delete(key)
        return data

    monkeypatch.setattr(redis, "get", read_then_logout)
    updated = await manager.update_activity(session.session_id)
    assert not await redis.exists(manager._session_key(session.session_id)), "the ended session came back"
    assert updated is False


async def _time_out(manager, session) -> None:
    if isinstance(manager, RedisSessionManager):
        await manager._redis.delete(manager._session_key(session.session_id))
    else:
        manager._sessions[session.session_id].last_activity -= timedelta(hours=2)


async def _ids(manager, user, *, active_only: bool = True) -> set:
    return {s.session_id for s in await manager.get_user_sessions(user.user_id, active_only=active_only)}


@STORES
@pytest.mark.parametrize("cleanup", [False, True], ids=["", "cleanup"])
async def test_mvp_214_sessions_that_timed_out_do_not_push_out_an_active_one(make_manager, cleanup):
    """A phone that refreshes for weeks is the oldest session. Only live sessions count towards the limit."""
    manager, user = make_manager(FIVE_MINUTES), SimpleNamespace(user_id=uuid4())
    phone, *_ = every = [await manager.create_session(user=user)]
    for _ in range(FIVE_MINUTES.max_sessions_per_user + 2):
        every.append(await manager.create_session(user=user))
        await _time_out(manager, every[-1])
        if cleanup:
            await manager.cleanup_expired_sessions()
        assert await manager.update_activity(phone.session_id) is True
    assert await _ids(manager, user) == {phone.session_id}
    # "End all" must still reach the access tokens of the others.
    assert await _ids(manager, user, active_only=False) == {s.session_id for s in every}

    # Live sessions are still limited, and the oldest goes first.
    live = [await manager.create_session(user=user) for _ in range(FIVE_MINUTES.max_sessions_per_user)]
    assert await manager.update_activity(phone.session_id) is False
    assert await _ids(manager, user) == {s.session_id for s in live}


async def test_mvp_214_a_refreshed_session_that_is_pushed_out_stays_listed_while_its_access_token_can_live():
    """Created hours ago, with old logins after it that timed out, but refreshed just now."""
    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    manager, user = RedisSessionManager(redis, FIVE_MINUTES), SimpleNamespace(user_id=uuid4())
    limit = FIVE_MINUTES.max_sessions_per_user
    phone = await manager.create_session(user=user)
    now = datetime.now(UTC).timestamp()
    timed_out = {str(uuid4()): now - hours * 3600 for hours in range(2, limit + 2)}
    await redis.zadd(f"user_sessions:{user.user_id}", {str(phone.session_id): now - 24 * 3600, **timed_out})
    assert await manager.update_activity(phone.session_id) is True
    newer = [await manager.create_session(user=user) for _ in range(limit)]
    assert await _ids(manager, user) == {s.session_id for s in newer}
    assert phone.session_id in await _ids(manager, user, active_only=False)


async def test_mvp_214_the_index_forgets_a_timed_out_session_once_its_last_access_token_is_dead():
    """An active session keeps the index alive for ever, so every other login must leave it in the end."""
    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    manager, user = RedisSessionManager(redis, FIVE_MINUTES), SimpleNamespace(user_id=uuid4())
    ended, life = f"ended_sessions:{user.user_id}", (FIVE_MINUTES.access_token_expire_minutes + 1) * 60
    phone, laptop = [await manager.create_session(user=user) for _ in range(2)]
    await _time_out(manager, laptop)
    second = await manager.create_session(user=user)
    assert await _ids(manager, user, active_only=False) == {s.session_id for s in (phone, laptop, second)}
    assert life - 5 < await redis.ttl(ended) <= life

    await redis.zadd(ended, {str(laptop.session_id): datetime.now(UTC).timestamp() - life - 5}, xx=True)
    await _time_out(manager, second)
    third = await manager.create_session(user=user)
    assert await _ids(manager, user, active_only=False) == {s.session_id for s in (phone, second, third)}


@STORES
async def test_mvp_214_a_logout_during_a_refresh_wins(make_manager, monkeypatch):
    app, state = build_identity_app(session_manager=make_manager(FIVE_MINUTES))
    await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        read = state.user_repository.get_by_id

        async def logout_meanwhile(user_id):
            await state.session_revoker.revoke_session(_sid(tokens), reason="logout")
            return await read(user_id)

        monkeypatch.setattr(state.user_repository, "get_by_id", logout_meanwhile)
        r = await _refresh(c, tokens)
    assert _error(r) == (401, "SESSION_EXPIRED")
    assert await state.session_manager.get_session(_sid(tokens)) is None


async def test_mvp_214_a_failed_extension_is_503_and_the_token_stays_good(monkeypatch):
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        with monkeypatch.context() as outage:
            outage.setattr(state.session_manager, "update_activity", _down)
            assert _error(await _refresh(c, tokens)) == (503, "IDENTITY_BACKEND_UNAVAILABLE")
        assert (await _refresh(c, tokens)).status_code == 200


@pytest.mark.parametrize("operation", ["refresh_tokens", "validate_token"])
async def test_mvp_214_the_authentication_service_heeds_a_session_that_ended_meanwhile(operation, monkeypatch):
    app, state = build_identity_app()
    user = await seed_user(state)
    session = await state.session_manager.create_session(user)
    pair = state.jwt_service.generate_token_pair(user.user_id, user.email, "user", session_id=session.session_id)
    service = AuthenticationService(state.session_manager, state.jwt_service)
    check = state.session_manager.validate_session

    async def logout_after_the_check(session_id):
        live = await check(session_id)
        await state.session_manager.revoke_session(session_id)
        return live

    monkeypatch.setattr(state.session_manager, "validate_session", logout_after_the_check)
    token = pair.refresh_token if operation == "refresh_tokens" else pair.access_token
    result = await getattr(service, operation)(token)
    assert result.error_code == "SESSION_EXPIRED"


# --- Hand-off of WS-08.2: a migration that cannot be stored ---


async def test_mvp_213_a_password_hash_that_cannot_be_migrated_does_not_refuse_the_login(monkeypatch):
    """A 500 here would tell the right password from a wrong one, and the next login can migrate the hash."""
    app, state = build_identity_app()
    user = await seed_user(state)
    verify = state.password_service.verify_password_async

    async def needs_rehash(password, password_hash):
        result = await verify(password, password_hash)
        result.needs_rehash, result.new_hash = True, state.password_service.hash_password(password)
        return result

    monkeypatch.setattr(state.password_service, "verify_password_async", needs_rehash)
    monkeypatch.setattr(state.user_repository, "replace_password_hash", _down)
    async with client_for(app) as c:
        await login(c, password=PASSWORD)
    assert (await state.user_repository.get_by_id(user.user_id)).password_hash == user.password_hash
