"""MVP-224: rotation is atomic, an exact retry within 30 s is idempotent, and later reuse ends only that session."""
from __future__ import annotations

import asyncio
from collections import Counter
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import fakeredis.aioredis
import jwt
import pytest
from fastapi import FastAPI
from identity_testkit import (
    SECRET,
    RotationClock,
    bearer,
    build_identity_app,
    claims,
    client_for,
    login,
    seed_user,
)
from runtime_fakes import fake_runtime
from structlog.testing import capture_logs

from solace_infrastructure.runtime import StartupDependencyError
from solace_security.auth import InMemoryTokenBlacklist
from src import auth, identity_wiring
from src.config import UserServiceSettings
from src.domain.value_objects import AccountStatus
from src.infrastructure.jwt_service import TokenExpiredError
from src.main import ServiceState

REFRESH = "/api/v1/auth/refresh"
LOGOUT = "/api/v1/auth/logout"
GRACE = 30
DAY = timedelta(days=1)
STORES = pytest.mark.parametrize("make_manager", [
    auth.SessionManager,
    lambda config: auth.RedisSessionManager(fakeredis.aioredis.FakeRedis(decode_responses=True), config),
], ids=["memory", "redis"])


def _error(response) -> tuple[int, str]:
    assert response.status_code != 200, "new tokens were minted"
    return response.status_code, response.json()["error"]["code"]


async def _refresh(client, tokens: dict):
    return await client.post(REFRESH, json={"refresh_token": tokens["refresh_token"]})


async def _down(*args, **kwargs):
    raise ConnectionError("synthetic-secret")


def _app(**overrides):
    clock = RotationClock()
    app, state = build_identity_app(rotation_store=auth.InMemoryRefreshRotationStore(clock=clock), **overrides)
    return app, state, clock


# --- The refresh route ---


async def test_mvp_224_retry_within_grace_returns_the_same_refresh_family():
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        first = await _refresh(c, tokens)
        retry = await _refresh(c, tokens)
        assert (first.status_code, retry.status_code) == (200, 200)
        assert claims(first.json()["refresh_token"])["jti"] == claims(retry.json()["refresh_token"])["jti"]
        assert claims(first.json()["refresh_token"])["jti"] != claims(tokens["refresh_token"])["jti"]
        assert (await _refresh(c, first.json())).status_code == 200


async def test_mvp_224_concurrent_refreshes_mint_one_child():
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        r1, r2 = await asyncio.gather(_refresh(c, tokens), _refresh(c, tokens))
    assert (r1.status_code, r2.status_code) == (200, 200)
    assert claims(r1.json()["refresh_token"])["jti"] == claims(r2.json()["refresh_token"])["jti"]


async def test_mvp_224_reuse_after_grace_revokes_only_that_session():
    app, state, clock = _app()
    await seed_user(state)
    async with client_for(app) as c:
        a, b = await login(c), await login(c)
        child = (await _refresh(c, a)).json()
        clock.now += GRACE + 1
        replay = await _refresh(c, a)
        assert _error(replay) == (401, "REFRESH_REUSED")
        assert (await _refresh(c, child)).status_code == 401
        # The thief's access token is dead at once, in every service, and the other device goes on.
        assert await state.session_revoker.is_revoked(UUID(claims(a["access_token"])["sid"]))
        assert (await c.post(LOGOUT, headers=bearer(child["access_token"]))).status_code == 401
        assert (await _refresh(c, b)).status_code == 200


async def test_mvp_224_a_retry_carries_the_account_of_now_and_the_sign_in_method():
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        await _refresh(c, tokens)
        user.email = "alice.new@example.com"
        await state.user_repository.overwrite(user)
        retry = claims((await _refresh(c, tokens)).json()["refresh_token"])
    assert (retry["email"], retry["amr"], retry["mfa"]) == ("alice.new@example.com", ["pwd"], False)
    assert retry["sid"] == claims(tokens["refresh_token"])["sid"]


class _Recording:
    """A rotation store that records what it was asked."""

    def __init__(self):
        self.store, self.calls = auth.InMemoryRefreshRotationStore(), []

    async def consume(self, jti, *, expires_at, child_jti):
        self.calls.append((jti, expires_at, child_jti))
        return await self.store.consume(jti, expires_at=expires_at, child_jti=child_jti)


@pytest.mark.parametrize("case, code", [("logged-out", "SESSION_EXPIRED"), ("suspended", "ACCOUNT_UNAVAILABLE"),
                                        ("ended-meanwhile", "SESSION_EXPIRED")])
async def test_mvp_224_a_refused_token_consumes_nothing(monkeypatch, case, code):
    store = _Recording()
    app, state = build_identity_app(rotation_store=store)
    user = await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        if case == "logged-out":
            await state.session_manager.revoke_session(UUID(claims(tokens["access_token"])["sid"]))
        elif case == "suspended":
            await state.user_repository.overwrite(user.model_copy(update={"status": AccountStatus.SUSPENDED}))
        else:
            async def ended(session_id):
                return False

            monkeypatch.setattr(state.session_manager, "update_activity", ended)
        assert _error(await _refresh(c, tokens)) == (401, code)
    assert store.calls == []


async def test_mvp_224_the_child_id_of_the_store_is_the_one_that_is_minted():
    store = _Recording()
    app, state = build_identity_app(rotation_store=store)
    await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        first, retry = [claims((await _refresh(c, tokens)).json()["refresh_token"])["jti"] for _ in range(2)]
    parent = claims(tokens["refresh_token"])["jti"]
    assert [call[0] for call in store.calls] == [parent, parent]
    assert first == retry == store.calls[0][2] != store.calls[1][2]


async def test_mvp_224_an_entry_outlives_every_copy_of_its_token():
    """A retry mints a second copy of the child up to 30 s later. The entry must not end with the first copy."""
    store = _Recording()
    app, state = build_identity_app(rotation_store=store)
    state.jwt_service.config.refresh_token_expire_days = 7
    await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        await _refresh(c, tokens)
    ((_, kept_until, _),) = store.calls
    assert kept_until.timestamp() == claims(tokens["refresh_token"])["exp"] + 2 * GRACE


async def test_mvp_224_a_failing_rotation_store_is_503_and_the_token_stays_good(monkeypatch):
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        with monkeypatch.context() as outage, capture_logs() as logs:
            outage.setattr(state.rotation_store, "consume", _down)
            r = await _refresh(c, tokens)
        assert _error(r) == (503, "IDENTITY_BACKEND_UNAVAILABLE")
        assert "synthetic-secret" not in r.text + repr(logs)
        assert (await _refresh(c, tokens)).status_code == 200


async def test_mvp_224_without_a_rotation_store_nothing_is_minted():
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        state.rotation_store = None
        assert (await _refresh(c, tokens)).status_code == 503


def _signed(state, tokens, **changes) -> dict:
    body = claims(tokens["refresh_token"]) | changes
    return {"refresh_token": jwt.encode({k: v for k, v in body.items() if v is not None}, SECRET, algorithm="HS256")}


@pytest.mark.parametrize("missing", ["jti", "exp"])
async def test_mvp_224_a_token_that_cannot_be_consumed_once_is_refused(missing):
    store = _Recording()
    app, state = build_identity_app(rotation_store=store)
    await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        assert _error(await _refresh(c, _signed(state, tokens, **{missing: None}))) == (401, "INVALID_TOKEN")
        assert store.calls == []
        assert (await _refresh(c, tokens)).status_code == 200


async def test_mvp_224_a_token_that_expires_during_the_request_is_401(monkeypatch):
    app, state = build_identity_app()
    await seed_user(state)

    async def expired(*args, **kwargs):
        raise TokenExpiredError("Token has expired")

    monkeypatch.setattr(state.rotation_store, "consume", expired)
    async with client_for(app) as c:
        r = await _refresh(c, await login(c))
    assert r.status_code == 401 and r.json()["error"]["message"] == "Token has expired"


@STORES
@pytest.mark.parametrize("half", ["record", "access-tokens"])
async def test_mvp_224_a_reuse_whose_revocation_failed_is_503_and_the_next_try_finishes_it(
    monkeypatch, make_manager, half,
):
    app, state, clock = _app(session_manager=make_manager(auth.SessionConfig(secret_key=SECRET)))
    user = await seed_user(state)
    async with client_for(app) as c:
        first = await login(c)
        thief = (await _refresh(c, first)).json()
        clock.now += GRACE + 1
        with monkeypatch.context() as outage, capture_logs() as logs:
            outage.setattr(state.session_manager if half == "record" else state.token_blacklist, "revoke_session", _down)
            assert _error(await _refresh(c, first)) == (503, "IDENTITY_BACKEND_UNAVAILABLE")
        (line,) = (entry for entry in logs if entry["log_level"] == "error")
        assert (line["event"], line["user_id"], line["error_type"]) == (
            "refresh_family_revoke_failed", str(user.user_id), "ConnectionError")
        assert "refresh_token_reuse_detected_family_revoked" not in {entry["event"] for entry in logs}
        assert (await _refresh(c, first)).status_code == 401
        assert (await c.post(LOGOUT, headers=bearer(thief["access_token"]))).status_code == 401
        assert (await _refresh(c, thief)).status_code == 401


@STORES
@pytest.mark.parametrize("why", ["reuse", "suspended", "past-limit"])
async def test_mvp_224_a_failed_revocation_is_503_every_time_until_it_is_done(monkeypatch, make_manager, why):
    """The record goes first, so the second try finds no session. A 401 there would tell the client that all is done,
    while the access tokens of the session still work."""
    app, state, clock = _app(session_manager=make_manager(auth.SessionConfig(secret_key=SECRET)))
    user = await seed_user(state)
    async with client_for(app) as c:
        first, other = await login(c), await login(c)
        thief = (await _refresh(c, first)).json()
        clock.now += GRACE + 1
        presented = first if why == "reuse" else thief
        with monkeypatch.context() as outage, capture_logs() as logs:
            if why == "suspended":
                await state.user_repository.overwrite(user.model_copy(update={"status": AccountStatus.SUSPENDED}))
            elif why == "past-limit":
                outage.setattr(state.session_manager, "ends_at", lambda session: datetime.now(UTC) - DAY)
            outage.setattr(state.token_blacklist, "revoke_session", _down)
            answers = [_error(await _refresh(c, presented)) for _ in range(3)]
        assert answers == [(503, "IDENTITY_BACKEND_UNAVAILABLE")] * 3
        errors = [entry for entry in logs if entry["log_level"] == "error"]
        assert [(e["user_id"], e["error_type"]) for e in errors] == [(str(user.user_id), "ConnectionError")] * 3
        assert errors[-1]["event"] == "ended_session_revoke_failed"
        await state.user_repository.overwrite(user)
        assert _error(await _refresh(c, presented)) == (401, "SESSION_EXPIRED")
        assert (await c.post(LOGOUT, headers=bearer(thief["access_token"]))).status_code == 401
        assert (await _refresh(c, other)).status_code == 200


@STORES
async def test_mvp_224_a_session_that_ends_during_the_refresh_is_finished_too(monkeypatch, make_manager):
    """Another request ended it since the check, and may have failed before the access tokens were stopped."""
    app, state = build_identity_app(session_manager=make_manager(auth.SessionConfig(secret_key=SECRET)))
    await seed_user(state)
    async with client_for(app) as c:
        tokens = await login(c)
        extend = state.session_manager.update_activity

        async def ended_first(session_id):
            await state.session_manager.revoke_session(session_id)
            return await extend(session_id)

        monkeypatch.setattr(state.session_manager, "update_activity", ended_first)
        with monkeypatch.context() as outage:
            outage.setattr(state.token_blacklist, "revoke_session", _down)
            assert _error(await _refresh(c, tokens)) == (503, "IDENTITY_BACKEND_UNAVAILABLE")
        assert _error(await _refresh(c, tokens)) == (401, "SESSION_EXPIRED")
        assert (await c.post(LOGOUT, headers=bearer(tokens["access_token"]))).status_code == 401


async def test_mvp_224_a_refresh_token_that_was_itself_revoked_ends_only_its_session():
    app, state = build_identity_app()
    await seed_user(state)
    async with client_for(app) as c:
        a, b = await login(c), await login(c)
        await state.jwt_service.revoke_token(a["refresh_token"])
        assert _error(await _refresh(c, a)) == (401, "REFRESH_REUSED")
        assert (await c.post(LOGOUT, headers=bearer(a["access_token"]))).status_code == 401
        assert (await _refresh(c, b)).status_code == 200


async def test_mvp_224_a_revoked_token_without_a_session_ends_nothing():
    app, state = build_identity_app()
    user = await seed_user(state)
    async with client_for(app) as c:
        await login(c)
        legacy = state.jwt_service.generate_token_pair(user.user_id, user.email, "user").refresh_token
        await state.jwt_service.revoke_token(legacy)
        assert _error(await _refresh(c, {"refresh_token": legacy})) == (401, "INVALID_TOKEN")
    assert len(await state.session_manager.get_user_sessions(user.user_id)) == 1


# --- The stores ---


async def test_mvp_224_memory_store_rotates_once_then_grace_then_reuse():
    clock = RotationClock()
    store = auth.InMemoryRefreshRotationStore(clock=clock)
    until = datetime.now(UTC) + DAY
    outcomes = await asyncio.gather(*(store.consume("j-1", expires_at=until, child_jti=str(uuid4()))
                                      for _ in range(20)))
    assert Counter(o.kind for o in outcomes) == {"rotate": 1, "grace": 19}
    (child,) = {o.child_jti for o in outcomes}
    clock.now += GRACE
    assert await store.consume("j-1", expires_at=until, child_jti="x") == auth.RotationOutcome("grace", child)
    clock.now += 1
    # The grace counts from the first use, not from the last retry.
    assert await store.consume("j-1", expires_at=until, child_jti="x") == auth.RotationOutcome("reuse", child)
    assert await store.consume("j-2", expires_at=until, child_jti="y") == auth.RotationOutcome("rotate", "y")


async def test_mvp_224_memory_store_forgets_a_token_only_after_its_expiry():
    clock = RotationClock()
    store = auth.InMemoryRefreshRotationStore(clock=clock)
    await store.consume("j-1", expires_at=datetime.now(UTC) + timedelta(seconds=100), child_jti="a")
    clock.now += 99
    assert (await store.consume("j-1", expires_at=datetime.now(UTC) + DAY, child_jti="b")).kind == "reuse"
    clock.now += 2
    await store.consume("j-2", expires_at=datetime.now(UTC) + DAY, child_jti="c")
    assert set(store._entries) == {"j-2"}


class _ScriptedRedis:
    """Answers EVAL. fakeredis has no Lua, so the script itself is proven in tests/realinfra/identity-auth-mfa."""

    def __init__(self, answer):
        self.answer, self.calls = answer, []

    async def eval(self, script, numkeys, *args):
        self.calls.append((script, numkeys, *args))
        return self.answer


@pytest.mark.parametrize("answer", [["grace", "child"], [b"grace", b"child"]], ids=["text", "bytes"])
async def test_mvp_224_redis_store_sends_ids_only_and_reads_text_and_bytes(answer):
    redis = _ScriptedRedis(answer)
    store = auth.RedisRefreshRotationStore(redis, grace_seconds=2)
    outcome = await store.consume("j-1", expires_at=datetime.now(UTC) + DAY, child_jti="new")
    assert outcome == auth.RotationOutcome("grace", "child")
    assert redis.calls == [(auth.ROTATE_LUA, 1, "refresh_rot:j-1", "new", 86400, 2000)]


@pytest.mark.parametrize("answer", [["other", "child"], None, []], ids=["kind", "nothing", "empty"])
async def test_mvp_224_an_answer_the_store_does_not_know_is_an_error(answer):
    with pytest.raises((TypeError, ValueError)):  # the route makes it a 503; it must never pass as "rotate"
        await auth.RedisRefreshRotationStore(_ScriptedRedis(answer)).consume(
            "j-1", expires_at=datetime.now(UTC) + DAY, child_jti="new")


@pytest.mark.parametrize("make_store", [
    lambda redis: auth.InMemoryRefreshRotationStore(), lambda redis: auth.RedisRefreshRotationStore(redis),
], ids=["memory", "redis"])
async def test_mvp_224_an_expired_token_is_refused_and_never_stored(make_store):
    redis = _ScriptedRedis(["rotate", "new"])
    with pytest.raises(TokenExpiredError):
        await make_store(redis).consume("j-1", expires_at=datetime.now(UTC) - timedelta(seconds=1), child_jti="new")
    assert redis.calls == []


# --- Wiring ---


async def _start(*, redis, environment="test") -> ServiceState:
    app = FastAPI()
    app.state.service = ServiceState()
    assert app.state.service.rotation_store is None
    app.state.service.settings = UserServiceSettings()
    await identity_wiring.start_identity(fake_runtime(redis=redis, environment=environment), app)
    return app.state.service


async def test_mvp_224_the_service_rotates_on_the_runtime_redis():
    client = fakeredis.aioredis.FakeRedis(decode_responses=True)
    state = await _start(redis=client)
    assert isinstance(state.rotation_store, auth.RedisRefreshRotationStore)
    assert state.rotation_store._redis is client
    assert state.rotation_store._grace_seconds == auth.REFRESH_GRACE_SECONDS == GRACE


async def test_mvp_224_development_without_redis_rotates_in_memory_with_a_warning():
    with capture_logs() as logs:
        state = await _start(redis=None, environment="development")
    assert isinstance(state.rotation_store, auth.InMemoryRefreshRotationStore)
    (warning,) = (e for e in logs if e["event"] == "identity_redis_unavailable")
    assert warning["log_level"] == "warning" and "refresh rotation" in warning["hint"]


@pytest.mark.parametrize("own, bare", [("production", "test"), ("development", "staging")])
async def test_mvp_224_strict_by_either_environment_never_rotates_in_memory(monkeypatch, own, bare):
    monkeypatch.setenv("ENVIRONMENT", bare)
    with pytest.raises(StartupDependencyError, match="REDIS_URL") as refused:
        await _start(redis=None, environment=own)
    assert isinstance(refused.value, RuntimeError)


async def test_mvp_224_the_blacklist_is_no_longer_written_by_a_refresh():
    """Two stores for one decision would disagree: a consumed token in the blacklist could never have its grace."""
    class _Writes(InMemoryTokenBlacklist):
        async def add(self, jti, expires_at):
            raise AssertionError("refresh wrote the blacklist")

    app, state = build_identity_app(token_blacklist=_Writes())
    await seed_user(state)
    async with client_for(app) as c:
        assert (await _refresh(c, await login(c))).status_code == 200
