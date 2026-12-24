"""WS-17.F1 on a real Redis: working memory is stored encrypted and read back by another process."""
from __future__ import annotations

import json
from collections.abc import AsyncIterator
from decimal import Decimal
from uuid import uuid4

import pytest
import pytest_asyncio
import redis.asyncio

from services.memory_service.src.domain.models import MemoryServiceSettings
from services.memory_service.src.domain.service import MemoryService
from services.memory_service.src.infrastructure.redis_cache import RedisCache, RedisSettings

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

TEXT = "SYNTHETIC-PHI-MARKER"


@pytest_asyncio.fixture(loop_scope="session")
async def client(redis_url: str) -> AsyncIterator[redis.asyncio.Redis]:
    connection = redis.asyncio.Redis.from_url(redis_url, decode_responses=True)
    try:
        yield connection
    finally:
        await connection.aclose()


async def _service(client, phi_codec) -> MemoryService:
    cache = RedisCache(RedisSettings(key_prefix="solace:memory:"), client=client, codec=phi_codec)
    await cache.initialize()
    return MemoryService(MemoryServiceSettings(enable_auto_consolidation=False, enable_decay=False),
                         redis_cache=cache)


async def test_ws17_f1_real_redis_holds_no_clear_text(client, phi_codec) -> None:
    user_id = uuid4()
    writer = await _service(client, phi_codec)
    session_id = (await writer.start_session(user_id, "therapy", {})).session_id
    try:
        await writer.add_message(user_id=user_id, session_id=session_id, role="user", content=TEXT,
                                 emotion_detected=None, importance_override=None, metadata={})
        raw = {key: await client.get(key) for key in await client.keys("solace:memory:*")}
        key = f"solace:memory:working:{user_id}:{session_id}"
        assert TEXT not in str(raw)
        assert json.loads(raw[key])["items_enc"].startswith("enc:v1:test-k1:")
        assert 0 < await client.ttl(key) <= 14400

        reader = await _service(client, phi_codec)  # empty process memory, as after a restart
        result = await reader.retrieve_memories(
            user_id=user_id, session_id=session_id, tiers=["tier_2_working"], query=None, limit=20,
            min_importance=Decimal("0"), time_range_hours=None)
        assert [record.content for record in result.records] == [TEXT]
    finally:
        await writer.delete_user_data(user_id)
    assert [key for key in await client.keys("*") if str(user_id) in key or str(session_id) in key] == []
