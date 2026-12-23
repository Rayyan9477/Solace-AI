"""tests/realinfra/service-auth-authz/test_mvp_186_cross_service_revocation.py
MVP-186 on real Redis: a revocation written by one service is seen by every other; pins the sid key."""
from __future__ import annotations

import asyncio
import time
from datetime import datetime, timedelta, timezone

import jwt
import pytest
import redis.asyncio as aioredis

from solace_security.auth import AuthSettings, JWTManager
from solace_security.middleware import build_token_blacklist

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]
SECRET = "test-secret-key-32-bytes-long!!!"
SID = "7d2c9e10-3333-4000-8000-000000000003"


def _token(jti: str) -> str:
    now = int(time.time())
    return jwt.encode({"sub": "u-1", "type": "access", "jti": jti, "sid": SID, "iat": now, "exp": now + 600,
                       "iss": "solace-ai", "aud": "solace-ai-api"}, SECRET, algorithm="HS256")


@pytest.mark.asyncio
async def test_revocation_propagates_between_two_service_processes(redis_url):
    a_client = aioredis.from_url(redis_url, decode_responses=True)
    b_client = aioredis.from_url(redis_url, decode_responses=True)
    try:
        service_a = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=build_token_blacklist(a_client))
        service_b = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=build_token_blacklist(b_client))
        assert (await service_b.validate_access_token_async(_token("j-1"))).success is True
        await service_a.revoke_token(_token("j-1"))
        assert (await service_b.validate_access_token_async(_token("j-1"))).error_code == "TOKEN_REVOKED"
        await service_a._blacklist.revoke_session(SID, datetime.now(timezone.utc) + timedelta(minutes=15))
        assert (await service_b.validate_access_token_async(_token("j-2"))).error_code == "TOKEN_REVOKED"
        assert await b_client.get(f"token_blacklist:sid:{SID}") == "1"
        assert 0 < await b_client.ttl(f"token_blacklist:sid:{SID}") <= 15 * 60
    finally:
        await a_client.aclose()
        await b_client.aclose()


@pytest.mark.asyncio
async def test_a_redis_that_accepts_and_never_answers_does_not_hold_the_request():
    """The real client against a hung server: the check is given up at its limit."""
    async def _silent(reader, writer):
        try:
            await reader.read()
        finally:
            writer.close()

    server = await asyncio.start_server(_silent, "127.0.0.1", 0)
    client = aioredis.from_url(f"redis://127.0.0.1:{server.sockets[0].getsockname()[1]}/0", socket_timeout=5.0)
    try:
        manager = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=build_token_blacklist(client))
        started = time.monotonic()
        assert (await manager.validate_access_token_async(_token("j-3"))).success is True
        assert time.monotonic() - started < 1.5
    finally:
        await client.aclose()
        server.close()


@pytest.mark.asyncio
async def test_a_check_that_was_cut_off_does_not_corrupt_the_next_one(redis_url, monkeypatch):
    """A lookup cancelled at the limit must not leave its answer on a connection the next lookup reuses."""
    client = aioredis.from_url(redis_url, decode_responses=True)
    blacklist = build_token_blacklist(client)
    manager = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=blacklist)
    try:
        await manager.revoke_token(_token("j-4"))
        for limit in (0.0, 0.0002, 0.0005, 0.001):
            monkeypatch.setattr("solace_security.auth.REVOCATION_CHECK_TIMEOUT_SECONDS", limit)
            for _ in range(25):
                await manager.validate_access_token_async(_token("j-4"))
            monkeypatch.undo()
            for _ in range(5):
                assert (await manager.validate_access_token_async(_token("j-4"))).error_code == "TOKEN_REVOKED"
                assert (await manager.validate_access_token_async(_token("j-5"))).success is True
    finally:
        await client.aclose()
