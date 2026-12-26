"""WS-16.F3 (clinical-4, hand2-598): the working memory in Redis holds the turns of its own session, keeps them over a
restart and between workers, and ``/retrieve`` returns each record once.
"""
from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import pytest
from fakeredis import FakeServer
from fakeredis.aioredis import FakeRedis
from redis import exceptions as redis_errors
from structlog.testing import capture_logs

from services.memory_service.src.domain import service as service_module
from services.memory_service.src.domain.models import MemoryRecord, MemoryServiceSettings
from services.memory_service.src.domain.service import MemoryService
from services.memory_service.src.infrastructure.redis_cache import (
    CachedWorkingMemory,
    RedisCache,
    RedisSettings,
)
from solace_security.phi_codec import PHICodec

pytestmark = pytest.mark.asyncio
SETTINGS = MemoryServiceSettings(enable_auto_consolidation=False, enable_decay=False)


@pytest.fixture
def server() -> FakeServer:
    return FakeServer()


async def _worker(server: FakeServer, key: bytes = b"\x11", **parts: Any) -> MemoryService:
    """A process with nothing in memory, on the shared Redis: a second worker, or the first one after a restart."""
    codec = PHICodec(active_key_id="test-k1", keys={"test-k1": key * 32}, search_salt=b"synthetic-salt-0123456789",
                     allow_plaintext=False)
    cache = RedisCache(RedisSettings(key_prefix="solace:memory:"), codec=codec,
                       client=FakeRedis(server=server, decode_responses=True))
    await cache.initialize()
    return MemoryService(SETTINGS, redis_cache=cache, **parts)


async def _say(service: MemoryService, user_id: UUID, session_id: UUID, *texts: str) -> None:
    for text in texts:
        said = await service.add_message(user_id=user_id, session_id=session_id, role="user", content=text,
                                         emotion_detected=None, importance_override=None, metadata={})
        assert said.working_memory_updated is True


async def _kept(service: MemoryService, user_id: UUID, session_id: UUID) -> list[str]:
    """The turns in Redis, the oldest first."""
    held = await service._redis.get_working_memory(user_id, session_id)
    return [item["content"] for item in held.items] if held else []


async def _found(service: MemoryService, user_id: UUID, session_id: UUID | None, *, limit: int = 50,
                 tiers: list[str] | None = None) -> list[MemoryRecord]:
    result = await service.retrieve_memories(
        user_id=user_id, session_id=session_id, tiers=tiers, query=None, limit=limit,
        min_importance=Decimal("0"), time_range_hours=None)
    return result.records


# --- clinical-4: the turns of one session, all of them ----------------------------------------------------------------


async def test_ws16_f3_a_session_does_not_get_the_turns_of_another(server) -> None:
    service, user_id, a, b = await _worker(server), uuid4(), uuid4(), uuid4()
    await _say(service, user_id, a, "A0", "A1")
    await _say(service, user_id, b, "B0")
    await _say(service, user_id, a, "A2")
    for reader in (service, await _worker(server)):
        assert [r.content for r in await _found(reader, user_id, b, tiers=["tier_2_working"])] == ["B0"]
        assert [r.content for r in await _found(reader, user_id, a, tiers=["tier_2_working"])] == ["A2", "A1", "A0"]


async def test_ws16_f3_a_restart_keeps_the_earlier_turns(server) -> None:
    user_id, a = uuid4(), uuid4()
    await _say(await _worker(server), user_id, a, "A0", "A1", "A2")
    restarted = await _worker(server)
    await _say(restarted, user_id, a, "A3")
    assert await _kept(restarted, user_id, a) == ["A0", "A1", "A2", "A3"]
    await _say(restarted, user_id, a, "A4")  # now the process has a turn of the session, but not all of them
    assert await _kept(restarted, user_id, a) == ["A0", "A1", "A2", "A3", "A4"]


async def test_ws16_f3_two_workers_keep_each_others_turns(server) -> None:
    one, two, user_id, a = await _worker(server), await _worker(server), uuid4(), uuid4()
    for i, worker in enumerate((one, two, one, two, two, one)):
        await _say(worker, user_id, a, f"A{i}")
    assert await _kept(one, user_id, a) == [f"A{i}" for i in range(6)]


async def test_ws16_f3_the_start_of_another_session_keeps_the_turns(server) -> None:
    for service in (await _worker(server), MemoryService(SETTINGS)):
        user_id = uuid4()
        a = (await service.start_session(user_id, "therapy", {})).session_id
        await _say(service, user_id, a, "A0")
        await service.start_session(user_id, "therapy", {})
        assert "A0" in service._build_basic_context(user_id, a, None, 100)
        assert [r.content for r in await _found(service, user_id, a, tiers=["tier_2_working"])] == ["A0"]


async def test_ws16_f3_only_the_newest_turns_are_kept(server) -> None:
    one, two, user_id, a = await _worker(server), await _worker(server), uuid4(), uuid4()
    for i in range(24):
        await _say((one, two)[i % 2], user_id, a, f"A{i}")
    assert await _kept(one, user_id, a) == [f"A{i}" for i in range(4, 24)]


async def test_ws16_f3_the_first_message_drops_entries_that_may_be_of_another_session(server) -> None:
    """The old code wrote the turns of every session of the user, without a date."""
    service, user_id, a = await _worker(server), uuid4(), uuid4()
    await service._redis.set_working_memory(CachedWorkingMemory(user_id=user_id, session_id=a, items=[
        {"record_id": str(uuid4()), "content": "old", "role": "user", "importance": 0.6}]))
    assert [r.content for r in await _found(service, user_id, a)] == ["old"]
    await _say(service, user_id, a, "A0")
    assert await _kept(service, user_id, a) == ["A0"]


async def test_ws16_f3_a_list_that_cannot_be_read_does_not_stop_a_message(server) -> None:
    """The next message replaces it, as before (WS-17.F1); the log has no text."""
    user_id, a = uuid4(), uuid4()
    await _say(await _worker(server, key=b"\x22"), user_id, a, "A0")
    service = await _worker(server)
    with capture_logs() as logs:
        await _say(service, user_id, a, "A1")
    assert await _kept(service, user_id, a) == ["A1"]
    [entry] = [e for e in logs if e["event"] == "working_memory_not_read"]
    assert entry == {"event": "working_memory_not_read", "log_level": "warning", "error_type": "PHIDecryptError"}


async def test_ws16_f3_a_silent_redis_is_waited_for_once(server, monkeypatch) -> None:
    """A read without an answer writes nothing: that would replace the turns of other workers, and wait again."""
    monkeypatch.setattr(service_module, "_WORKING_READ_SECONDS", 0.05)
    service, user_id, a = await _worker(server), uuid4(), uuid4()
    await _say(service, user_id, a, "A0")
    monkeypatch.setattr(service._redis, "get_working_memory", lambda *_: asyncio.sleep(30))
    began = asyncio.get_running_loop().time()
    await _say(service, user_id, a, "A1")
    assert asyncio.get_running_loop().time() - began < 5
    monkeypatch.undo()
    assert await _kept(service, user_id, a) == ["A0"]
    await _say(service, user_id, a, "A2")  # the turn that was not written is in the process
    assert await _kept(service, user_id, a) == ["A0", "A1", "A2"]


@pytest.mark.parametrize("error", [redis_errors.ConnectionError, redis_errors.TimeoutError,
                                   redis_errors.BusyLoadingError, redis_errors.ReadOnlyError, OSError])
@pytest.mark.parametrize("reads", ["the first read", "every read"])
async def test_ws16_f3_a_read_that_fails_does_not_replace_the_stored_turns(server, monkeypatch, error, reads) -> None:
    """The cache answers a failed read like a list that is not there, and the write after it can succeed."""
    user_id, a = uuid4(), uuid4()
    await _say(await _worker(server), user_id, a, "A0", "A1", "A2")
    service = await _worker(server)

    async def _fails(*_: Any, **__: Any) -> Any:
        raise error("synthetic")

    for command in ("get",) if reads == "the first read" else ("get", "exists"):
        monkeypatch.setattr(service._redis._client, command, _fails)
    with capture_logs() as logs:
        await _say(service, user_id, a, "A3")
    monkeypatch.undo()
    assert await _kept(service, user_id, a) == ["A0", "A1", "A2"]
    [entry] = [e for e in logs if e["event"] == "working_memory_not_updated"]
    assert set(entry) == {"event", "log_level", "error_type"} and "synthetic" not in str(logs)
    await _say(service, user_id, a, "A4")  # the turn that was not written is in the process
    assert await _kept(service, user_id, a) == ["A0", "A1", "A2", "A3", "A4"]


async def test_ws16_f3_an_unexpected_error_of_the_cache_writes_nothing(server, monkeypatch) -> None:
    """Only a list that does not decrypt is replaced."""
    service, user_id, a = await _worker(server), uuid4(), uuid4()
    await _say(await _worker(server), user_id, a, "A0")

    async def _fails(*_: Any) -> Any:
        raise RuntimeError("synthetic")

    monkeypatch.setattr(service._redis, "get_working_memory", _fails)
    await _say(service, user_id, a, "A1")
    monkeypatch.undo()
    assert await _kept(service, user_id, a) == ["A0"]


async def test_ws16_f3_the_stored_list_has_no_clear_text(server) -> None:
    service, user_id, a = await _worker(server), uuid4(), uuid4()
    await _say(service, user_id, a, "SYNTHETIC-MARKER")
    raw = await FakeRedis(server=server, decode_responses=True).get(f"solace:memory:working:{user_id}:{a}")
    assert "SYNTHETIC-MARKER" not in raw and "items" not in json.loads(raw)


# --- hand2-598: each record once ----------------------------------------------------------------------------------------


class _Rows:
    """A repository that holds the turns like Postgres: the newest first."""

    def __init__(self) -> None:
        self.records: list[MemoryRecord] = []

    async def store_memory_record(self, record: MemoryRecord) -> None:
        self.records.append(record)

    async def get_user_records(self, user_id, tier=None, session_id=None, since=None, min_importance=None, limit=50):
        rows = [r for r in self.records if r.tier == tier and r.user_id == user_id and session_id in (None, r.session_id)]
        rows.sort(key=lambda r: (r.importance_score, r.created_at), reverse=True)
        return [{**vars(r), "id": r.record_id, "record_metadata": r.metadata} for r in rows[:limit]]

    async def get_user_summaries(self, user_id, **_: Any) -> list[dict[str, Any]]:
        return []


@pytest.mark.parametrize("stores", ["process", "postgres", "redis", "redis and postgres"])
async def test_ws16_f3_retrieve_returns_a_message_once(server, stores) -> None:
    parts = {"postgres_repo": _Rows()} if "postgres" in stores else {}
    service = await _worker(server, **parts) if "redis" in stores else MemoryService(SETTINGS, **parts)
    user_id, a = uuid4(), uuid4()
    await _say(service, user_id, a, "A0", "A1", "A2", "A3")
    for session_id in (a, None):
        records = await _found(service, user_id, session_id)
        assert [r.content for r in records] == ["A3", "A2", "A1", "A0"]
        # No place under the limit goes to a copy, nor to an older turn whose stored copy was not read.
        assert [r.content for r in await _found(service, user_id, session_id, limit=2)] == ["A3", "A2"]


async def test_ws16_f3_the_fuller_copy_of_a_record_is_returned() -> None:
    user_id, a = uuid4(), uuid4()
    stored = MemoryRecord(user_id=user_id, session_id=a, content="synthetic", metadata={"seen": 2},
                          is_safety_critical=True, created_at=datetime.now(UTC) - timedelta(hours=1))

    class _Redis:
        async def get_working_memory(self, *_: Any) -> Any:
            return SimpleNamespace(items=[{"record_id": str(stored.record_id), "content": stored.content}])

    service = MemoryService(SETTINGS, redis_cache=_Redis())
    service._store_to_tier(stored, "tier_3_session")
    assert await _found(service, user_id, a) == [stored]
