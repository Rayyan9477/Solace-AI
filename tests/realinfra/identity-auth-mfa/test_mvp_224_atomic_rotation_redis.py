"""tests/realinfra/identity-auth-mfa/test_mvp_224_atomic_rotation_redis.py
MVP-224 on real Redis: the Lua swap admits exactly one rotation under concurrency, then grace, then reuse."""
from __future__ import annotations

import asyncio
from collections import Counter
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
import redis.asyncio as aioredis
from identity_testkit import (
    RedisRefreshRotationStore,
    bearer,
    build_identity_app,
    claims,
    client_for,
    login,
    redis_sessions,
    seed_user,
)

from solace_security.middleware import build_token_blacklist

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]
CLIENTS = pytest.mark.parametrize("decode_responses", [True, False], ids=["text", "bytes"])
REFRESH = "/api/v1/auth/refresh"


@CLIENTS
async def test_mvp_224_lua_swap_is_atomic_then_grace_then_reuse(redis_url, decode_responses):
    client = aioredis.from_url(redis_url, decode_responses=decode_responses)
    try:
        store = RedisRefreshRotationStore(client, grace_seconds=2)
        jti = str(uuid4())
        expires_at = datetime.now(timezone.utc) + timedelta(days=1)
        outcomes = await asyncio.gather(*(store.consume(jti, expires_at=expires_at, child_jti=str(uuid4()))
                                          for _ in range(20)))
        assert Counter(o.kind for o in outcomes) == {"rotate": 1, "grace": 19}
        assert len({o.child_jti for o in outcomes}) == 1
        ttl = await client.ttl(f"refresh_rot:{jti}")
        assert 0 < ttl <= 86400
        await asyncio.sleep(2.3)
        late = await store.consume(jti, expires_at=expires_at + timedelta(days=9), child_jti=str(uuid4()))
        assert late.kind == "reuse" and late.child_jti == outcomes[0].child_jti
        assert await client.ttl(f"refresh_rot:{jti}") < ttl, "a later use changed the entry"
    finally:
        await client.aclose()


async def test_mvp_224_the_grace_counts_from_the_first_use(redis_url):
    """A thief who repeats the token every few seconds must not keep the grace open."""
    client = aioredis.from_url(redis_url, decode_responses=True)
    try:
        store, jti = RedisRefreshRotationStore(client, grace_seconds=4), str(uuid4())
        expires_at = datetime.now(timezone.utc) + timedelta(days=1)
        kinds = []
        for pause in (2, 2.3, 0):
            kinds.append((await store.consume(jti, expires_at=expires_at, child_jti=str(uuid4()))).kind)
            await asyncio.sleep(pause)
        assert kinds == ["rotate", "grace", "reuse"]
    finally:
        await client.aclose()


@CLIENTS
async def test_mvp_224_a_damaged_entry_is_an_error_not_a_rotation(redis_url, decode_responses):
    client = aioredis.from_url(redis_url, decode_responses=decode_responses)
    try:
        store, jti = RedisRefreshRotationStore(client), str(uuid4())
        await client.set(f"refresh_rot:{jti}", "no-separator", ex=60)
        with pytest.raises(aioredis.ResponseError):
            await store.consume(jti, expires_at=datetime.now(timezone.utc) + timedelta(days=1), child_jti="new")
    finally:
        await client.aclose()


@CLIENTS
async def test_mvp_224_parallel_refreshes_keep_one_family_and_reuse_ends_one_session(redis_url, decode_responses):
    """The whole route on two clients, as two instances of the service would run it."""
    client = aioredis.from_url(redis_url, decode_responses=decode_responses)
    other = aioredis.from_url(redis_url, decode_responses=decode_responses)
    try:
        app, state = build_identity_app(token_blacklist=build_token_blacklist(client),
                                        session_manager=redis_sessions(client),
                                        rotation_store=RedisRefreshRotationStore(client, grace_seconds=2))
        await seed_user(state)
        twin, twin_state = build_identity_app(token_blacklist=state.token_blacklist,
                                              session_manager=redis_sessions(other),
                                              rotation_store=RedisRefreshRotationStore(other, grace_seconds=2))
        twin_state.user_repository = state.user_repository
        async with client_for(app) as c1, client_for(twin) as c2:
            stolen, device = await login(c1), await login(c1)

            def refresh(client, tokens):
                return client.post(REFRESH, json={"refresh_token": tokens["refresh_token"]})

            answers = await asyncio.gather(*(refresh(c, stolen) for c in (c1, c2) * 5))
            assert [r.status_code for r in answers] == [200] * 10
            assert len({claims(r.json()["refresh_token"])["jti"] for r in answers}) == 1
            await asyncio.sleep(2.3)
            reuse = await refresh(c2, stolen)
            assert (reuse.status_code, reuse.json()["error"]["code"]) == (401, "REFRESH_REUSED")
            child = answers[0].json()
            assert (await refresh(c1, child)).status_code == 401
            assert (await c1.post("/api/v1/auth/logout", headers=bearer(child["access_token"]))).status_code == 401
            assert (await refresh(c1, device)).status_code == 200
    finally:
        await client.aclose()
        await other.aclose()
