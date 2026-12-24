"""tests/realinfra/identity-auth-mfa/test_mvp_212_logout_revokes_across_services.py
MVP-212 on real Redis: a user-service logout is seen by every other service through the shared sid key."""
from __future__ import annotations

import asyncio
import importlib

import pytest
import redis.asyncio as aioredis
from identity_testkit import (
    PASSWORD,
    SECRET,
    bearer,
    build_identity_app,
    claims,
    client_for,
    login,
    redis_sessions,
    seed_user,
)

from solace_security.auth import AuthSettings, JWTManager
from solace_security.middleware import build_token_blacklist

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]


def test_mvp_212_a_late_import_of_the_service_finds_the_code_under_test():
    """The service imports some modules on first use. In CI's shared process another service's ``src`` may be loaded."""
    late = importlib.import_module("src.auth")
    assert late.RedisSessionManager is type(redis_sessions(None))


async def test_mvp_212_logout_in_user_service_is_seen_by_another_service(redis_url):
    issuer_redis = aioredis.from_url(redis_url, decode_responses=True)
    other_redis = aioredis.from_url(redis_url, decode_responses=True)
    try:
        blacklist = build_token_blacklist(issuer_redis)
        sessions = redis_sessions(issuer_redis)
        app, state = build_identity_app(token_blacklist=blacklist, session_manager=sessions)
        await seed_user(state)
        other_service = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=build_token_blacklist(other_redis))
        async with client_for(app) as c:
            tokens = await login(c)
            assert (await other_service.validate_access_token_async(tokens["access_token"])).success is True
            assert (await c.post("/api/v1/auth/logout", headers=bearer(tokens["access_token"]))).status_code == 204
        result = await other_service.validate_access_token_async(tokens["access_token"])
        assert (result.success, result.error_code) == (False, "TOKEN_REVOKED")
        sid = claims(tokens["access_token"])["sid"]
        assert await other_redis.get(f"token_blacklist:sid:{sid}") == "1"
        assert 0 < await other_redis.ttl(f"token_blacklist:sid:{sid}") <= 16 * 60
    finally:
        await issuer_redis.aclose()
        await other_redis.aclose()


@pytest.mark.parametrize("decode_responses", [True, False], ids=["text", "bytes"])
async def test_mvp_212_a_password_change_ends_parallel_logins_in_every_service(redis_url, decode_responses):
    """Parallel logins used to overwrite each other's session index, and the lost sessions outlived the change."""
    client = aioredis.from_url(redis_url, decode_responses=decode_responses)
    try:
        app, state = build_identity_app(token_blacklist=build_token_blacklist(client),
                                        session_manager=redis_sessions(client))
        user = await seed_user(state)
        other_service = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=build_token_blacklist(client))
        async with client_for(app) as c:
            devices = await asyncio.gather(*(login(c) for _ in range(7)))
            assert len(await state.session_manager.get_user_sessions(user.user_id)) == 5  # the session limit
            assert [(await other_service.validate_access_token_async(d["access_token"])).success
                    for d in devices] == [True] * 7
            changed = await c.post("/api/v1/users/me/password", headers=bearer(devices[0]["access_token"]),
                                   json={"current_password": PASSWORD, "new_password": "Another-Horse-7"})
            assert changed.status_code == 204, changed.text
            for device in devices:
                seen = await other_service.validate_access_token_async(device["access_token"])
                assert seen.error_code == "TOKEN_REVOKED"
                refused = await c.post("/api/v1/auth/refresh", json={"refresh_token": device["refresh_token"]})
                assert refused.status_code == 401
        assert await state.session_manager.get_user_sessions(user.user_id) == []
    finally:
        await client.aclose()


@pytest.mark.parametrize("decode_responses", [True, False], ids=["text", "bytes"])
async def test_mvp_212_a_logout_that_failed_half_way_is_finished_by_a_password_change(redis_url, decode_responses):
    """The logout deleted the session record and could not write the shared key: every service still takes the token."""
    client = aioredis.from_url(redis_url, decode_responses=decode_responses)
    try:
        app, state = build_identity_app(token_blacklist=build_token_blacklist(client),
                                        session_manager=redis_sessions(client))
        await seed_user(state)
        other_service = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=build_token_blacklist(client))
        async with client_for(app) as c:
            left, other = await login(c), await login(c)
            with pytest.MonkeyPatch.context() as outage:
                outage.setattr(state.token_blacklist, "revoke_session", _down)
                failed = await c.post("/api/v1/auth/logout", headers=bearer(left["access_token"]))
            assert failed.status_code == 503, failed.text
            assert (await other_service.validate_access_token_async(left["access_token"])).success is True
            changed = await c.post("/api/v1/users/me/password", headers=bearer(other["access_token"]),
                                   json={"current_password": PASSWORD, "new_password": "Another-Horse-7"})
            assert changed.status_code == 204, changed.text
        for device in (left, other):
            seen = await other_service.validate_access_token_async(device["access_token"])
            assert seen.error_code == "TOKEN_REVOKED"
    finally:
        await client.aclose()


async def _down(*args, **kwargs):
    raise ConnectionError("redis down")
