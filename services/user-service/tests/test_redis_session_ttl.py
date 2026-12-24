"""REV-31 and MVP-212: what RedisSessionManager stores, and for how long.

REV-31: the manager previously called ``redis.set(key, value, ttl=...)``. The ``redis.asyncio`` client's ``set``
takes ``ex=`` (seconds), so every session write raised ``TypeError`` and **every login failed** the moment a real
Redis was wired in. fakeredis has the real client's signature, so a regression to ``ttl=`` fails here immediately.

MVP-212: the per-user index lists every session whose access token can still be alive, because "end all sessions"
finds them there.
"""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import fakeredis.aioredis
import pytest

from src.auth import RedisSessionManager, SessionConfig

SESSION_SECONDS = 30 * 60
INDEX_SECONDS = SESSION_SECONDS + 10 * 60 + 60  # the session, its last access token and a minute for a late mint


@pytest.fixture
def redis_fake() -> fakeredis.aioredis.FakeRedis:
    return fakeredis.aioredis.FakeRedis(decode_responses=True)


@pytest.fixture
def manager(redis_fake) -> RedisSessionManager:
    return RedisSessionManager(
        redis_fake,
        SessionConfig(session_timeout_minutes=30, access_token_expire_minutes=10, max_sessions_per_user=5),
    )


def _user() -> SimpleNamespace:
    return SimpleNamespace(user_id=uuid4())


async def _ids(manager, user, *, active_only: bool) -> set:
    return {s.session_id for s in await manager.get_user_sessions(user.user_id, active_only=active_only)}


async def test_create_session_does_not_raise_typeerror(manager, redis_fake) -> None:
    """create_session must succeed against the real client's signature (no ttl= kwarg)."""
    session = await manager.create_session(_user(), ip_address="10.0.0.1")

    assert session is not None
    # Session stored with the correct expiry, value round-trips.
    got = await manager.get_session(session.session_id)
    assert got is not None
    assert got.session_id == session.session_id
    assert SESSION_SECONDS - 5 < await redis_fake.ttl(manager._session_key(session.session_id)) <= SESSION_SECONDS


async def test_update_activity_uses_ex_expiry(manager, redis_fake) -> None:
    """update_activity re-writes the session with a full TTL."""
    session = await manager.create_session(_user(), ip_address="10.0.0.1")
    key = manager._session_key(session.session_id)
    await redis_fake.expire(key, 60)

    await manager.update_activity(session.session_id)
    assert SESSION_SECONDS - 5 < await redis_fake.ttl(key) <= SESSION_SECONDS


async def test_user_session_index_persists(manager, redis_fake) -> None:
    """The per-user session-id index is written, not lost to a TypeError."""
    user = _user()
    session = await manager.create_session(user, ip_address="10.0.0.1")

    stored = await redis_fake.zrange(manager._user_key(user.user_id), 0, -1)
    assert str(session.session_id) in stored


async def test_revoke_session_preserves_index_ttl(manager, redis_fake) -> None:
    """M1 gate P2: revoking one of several sessions must not clear the index TTL (the key would never expire)."""
    user = _user()
    s1 = await manager.create_session(user)
    s2 = await manager.create_session(user)
    user_key = manager._user_key(user.user_id)
    assert INDEX_SECONDS - 5 < await redis_fake.ttl(user_key) <= INDEX_SECONDS  # created with a TTL

    assert await manager.revoke_session(s1.session_id) is True  # one session remains
    assert INDEX_SECONDS - 5 < await redis_fake.ttl(user_key) <= INDEX_SECONDS, "revoke_session cleared the index TTL"
    assert await redis_fake.zrange(user_key, 0, -1) == [str(s2.session_id)]
    assert await manager.revoke_session(s1.session_id) is False


async def test_parallel_logins_are_all_in_the_index(manager, redis_fake) -> None:
    """The index was one JSON value: two logins read it, both wrote it, and one session was lost to "end all"."""
    user = _user()
    sessions = await asyncio.gather(*(manager.create_session(user) for _ in range(5)))
    ids = {s.session_id for s in sessions}
    assert await _ids(manager, user, active_only=True) == ids
    assert await manager.revoke_all_user_sessions(user.user_id) == 5
    assert not [i for i in ids if await redis_fake.exists(manager._session_key(i))]
    assert await _ids(manager, user, active_only=True) == set()


async def test_the_session_limit_ends_the_oldest_session(manager) -> None:
    user = _user()
    oldest, *rest = [await manager.create_session(user) for _ in range(6)]
    assert await manager.get_session(oldest.session_id) is None
    assert await _ids(manager, user, active_only=True) == {s.session_id for s in rest}


async def test_logged_out_sessions_do_not_count_towards_the_limit(manager) -> None:
    user = _user()
    kept = await manager.create_session(user)
    for _ in range(6):
        await manager.revoke_session((await manager.create_session(user)).session_id)
    assert await _ids(manager, user, active_only=True) == {kept.session_id}


async def test_an_ended_session_stays_listed_while_its_access_token_can_live(manager, redis_fake) -> None:
    """Expired, pushed out by the limit, or ended with all the others: a later "end all" must still find it."""
    user = _user()
    sessions = [await manager.create_session(user) for _ in range(6)]
    await redis_fake.delete(manager._session_key(sessions[1].session_id))  # its record expired
    ids = {s.session_id for s in sessions}
    listed = await manager.get_user_sessions(user.user_id, active_only=False)
    assert {s.session_id for s in listed} == ids and {s.user_id for s in listed} == {user.user_id}
    assert {s.session_id for s in listed if not s.is_active} == {s.session_id for s in sessions[:2]}
    assert await manager.revoke_all_user_sessions(user.user_id) == 4
    assert await _ids(manager, user, active_only=False) == ids


async def test_the_index_forgets_a_session_once_its_last_access_token_is_dead(manager, redis_fake) -> None:
    """Without this an account that logs in often would grow its index for ever."""
    user = _user()
    sessions = [await manager.create_session(user) for _ in range(7)]
    key = manager._ended_key(user.user_id)

    async def ended(session, seconds_ago: int) -> None:
        at = (datetime.now(UTC) - timedelta(seconds=seconds_ago)).timestamp()
        assert await redis_fake.zadd(key, {str(session.session_id): at}, xx=True, ch=True) == 1

    # The limit pushed the first two out: say 12 and 10 minutes ago. An access token lives for 10 minutes here, and
    # one more minute covers a refresh that was under way.
    for session, seconds_ago in zip(sessions[:2], [720, 600], strict=True):
        await ended(session, seconds_ago)
    newest = await manager.create_session(user)
    assert await _ids(manager, user, active_only=False) == {s.session_id for s in [*sessions[1:], newest]}


async def test_a_logged_out_session_stays_listed_while_its_access_token_can_live(manager, redis_fake) -> None:
    """Its record goes before its access token is revoked. If that revocation fails, "end all" must still find it."""
    user = _user()
    kept, out = await manager.create_session(user), await manager.create_session(user)
    assert await manager.revoke_session(out.session_id) is True
    assert await _ids(manager, user, active_only=True) == {kept.session_id}
    assert await _ids(manager, user, active_only=False) == {kept.session_id, out.session_id}
    ended = f"ended_sessions:{user.user_id}"
    assert 10 * 60 < await redis_fake.ttl(ended) <= 11 * 60

    # The next logout forgets the ones whose access token is dead, or the set would grow with every login.
    await redis_fake.zadd(ended, {str(out.session_id): (datetime.now(UTC) - timedelta(minutes=12)).timestamp()})
    assert await manager.revoke_session(kept.session_id) is True
    assert await _ids(manager, user, active_only=False) == {kept.session_id}
