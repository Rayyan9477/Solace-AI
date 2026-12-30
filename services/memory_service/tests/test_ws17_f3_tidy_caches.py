"""WS-17.F3: an erasure that is cut off keeps what it deleted; the lifespan starts the cache and the sweep; a staff
note among the facts says that it is one."""
from __future__ import annotations

import json
from uuid import uuid4

import pytest
from fakeredis.aioredis import FakeRedis
from fastapi.testclient import TestClient

from services.memory_service.src import main as memory_main
from services.memory_service.src.domain.service import MemoryService
from services.memory_service.src.infrastructure.redis_cache import RedisCache, RedisSettings

PREFIX = "solace:memory:"


async def _seed(client, user_id, sessions: int = 250, others: int = 250):
    own = [f"{PREFIX}working:{user_id}:{uuid4()}", f"{PREFIX}session_count:{user_id}"]
    for key in own:
        await client.set(key, "x")
    blobs = []
    for _ in range(sessions):
        blobs.append(f"{PREFIX}session:{uuid4()}")
        await client.set(blobs[-1], json.dumps({"user_id": str(user_id)}))
    for _ in range(others):
        await client.set(f"{PREFIX}session:{uuid4()}", json.dumps({"user_id": str(uuid4())}))
    return own, blobs


async def test_ws17_f3_an_erasure_that_is_cut_off_keeps_what_it_had_deleted(monkeypatch) -> None:
    client = FakeRedis(decode_responses=True)
    user_id = uuid4()
    own, blobs = await _seed(client, user_id)
    read, calls = client.mget, []

    async def _cut_after_two_batches(keys, *args):
        if len(calls) == 2:
            raise ConnectionError("synthetic cut")
        calls.append(len(keys))
        return await read(keys, *args)

    monkeypatch.setattr(client, "mget", _cut_after_two_batches)
    with pytest.raises(ConnectionError):
        await RedisCache(RedisSettings(), client=client).delete_user_cache(user_id)
    assert not await client.exists(*own)
    left = await client.exists(*blobs)
    assert 0 < left < len(blobs)
    assert max(calls) < 500  # in batches, not all at once

    monkeypatch.setattr(client, "mget", read)
    assert await RedisCache(RedisSettings(), client=client).delete_user_cache(user_id) == left
    assert not await client.exists(*blobs)
    assert await client.dbsize() == 250


def test_ws17_f3_the_lifespan_starts_the_redis_cache(monkeypatch) -> None:
    """AUD-WS-17-4: without the call every read and write of the cache does nothing, and /ready stays ok."""
    monkeypatch.delenv("WEAVIATE_ENABLED", raising=False)
    built = memory_main.build_memory_service

    def _with_cache(runtime, settings):
        service = built(runtime, settings)
        service._redis = RedisCache(RedisSettings(), client=FakeRedis(decode_responses=True))
        service._stores_not_started = tuple(n for n in service._stores_not_started if n != "memory_redis")
        return service

    monkeypatch.setattr(memory_main, "build_memory_service", _with_cache)
    with TestClient(memory_main.app):
        assert memory_main.app.state.memory_service._redis.is_initialized()


def test_ws17_f3_the_lifespan_starts_the_sweep(monkeypatch) -> None:
    monkeypatch.delenv("WEAVIATE_ENABLED", raising=False)
    started = []
    monkeypatch.setattr(MemoryService, "start_crisis_rescreen", lambda self: started.append(self))
    with TestClient(memory_main.app):
        assert started == [memory_main.app.state.memory_service]


class _Repo:
    async def get_user_summaries(self, user_id, **kwargs):
        return []

    async def get_user_facts(self, user_id, **kwargs):
        return [{"content": "synthetic staff observation", "record_metadata": {"author": "staff"}},
                {"content": "synthetic own words", "record_metadata": {}}]


async def test_ws17_f3_a_staff_fact_says_so_in_the_context_and_the_profile() -> None:
    service = MemoryService(postgres_repo=_Repo())
    _, facts = await service._context_background(uuid4(), None)
    assert facts == ["Staff note: synthetic staff observation", "synthetic own words"]
    profile = await service.get_user_profile(uuid4(), True, False, 10)
    assert profile.knowledge_graph["facts"] == facts
