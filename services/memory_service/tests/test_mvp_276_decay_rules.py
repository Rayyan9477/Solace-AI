"""MVP-276/284/286: safety never decays, counts are honest, end_session is race-free (WS-17.16).

The SQL side is in ``tests/realinfra/memory-service/test_mvp_275_batch_decay.py``. The last part is a hand-off of
WS-16.F3: the time range of ``/retrieve`` and the working memory in Redis.
"""
from __future__ import annotations

import asyncio
import math
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from uuid import UUID, uuid4

import pytest
from fakeredis.aioredis import FakeRedis

from services.memory_service.src.domain.consolidation import ConsolidationPipeline
from services.memory_service.src.domain.decay_manager import DecayAction, DecayManager
from services.memory_service.src.domain.models import MemoryPersistenceError, MemoryRecord, MemoryServiceSettings
from services.memory_service.src.domain.service import MemoryService
from services.memory_service.src.infrastructure.redis_cache import CachedWorkingMemory, RedisCache, RedisSettings

NEVER_DECAY = ["permanent", "clinical", "diagnosis", "safety", "crisis", "emergency"]


def _ago(days: float) -> datetime:
    return datetime.now(timezone.utc) - timedelta(days=days)


def _record(user_id: UUID, *, days: float, **fields) -> MemoryRecord:
    """A record that was stored and last read ``days`` ago."""
    return MemoryRecord(**{"user_id": user_id, "session_id": uuid4(), "content": "synthetic",
                           "created_at": _ago(days), "accessed_at": _ago(days), **fields})


def _service(repo=None, **settings) -> MemoryService:
    return MemoryService(settings=MemoryServiceSettings(**settings), consolidation_pipeline=ConsolidationPipeline(),
                         postgres_repo=repo)


class _Repo:
    """The durable store as far as decay and the end of a session need it."""

    def __init__(self, *, archive_fails: bool = False) -> None:
        self.calls: list[tuple] = []
        self.facts: list[str] = []
        self.archive_fails = archive_fails

    async def get_user_summaries(self, user_id, limit=10) -> list:
        return []

    async def get_max_session_number(self, user_id) -> int | None:
        return None

    async def get_session_records(self, session_id, limit=500) -> list:
        await asyncio.sleep(0)
        return []

    async def store_memory_record(self, record) -> None: ...

    async def store_session_summary(self, summary) -> None: ...

    async def store_user_fact(self, fact) -> None:
        self.facts.append(fact["content"])

    async def apply_batch_decay(self, user_id, decay_factor, exclude_permanent=True) -> int:
        self.calls.append(("decay", user_id))
        return 7

    async def archive_below_threshold(self, user_id, threshold) -> int:
        self.calls.append(("archive", user_id, threshold))
        if self.archive_fails:
            raise RuntimeError("synthetic")
        return 3


# --- MVP-276: what never decays ----------------------------------------------------------------


@pytest.mark.parametrize("category", ["safety", "crisis", "emergency"])
def test_mvp_276_safety_categories_never_decay(category) -> None:
    result = DecayManager().apply_decay(uuid4(), Decimal("1.0"), category,
                                        datetime.now(timezone.utc) - timedelta(days=100))
    assert result.new_strength == Decimal("1.0") and result.action == DecayAction.KEEP


@pytest.mark.parametrize("marks", [{"retention_category": c} for c in NEVER_DECAY]
                         + [{"retention_category": "medium_term", "is_safety_critical": True}], ids=str)
async def test_mvp_276_a_consolidation_leaves_what_never_decays_alone(marks) -> None:
    """The safety mark counts by itself: such a record can have an ordinary category."""
    service, user_id, session_id = _service(), uuid4(), uuid4()
    kept = _record(user_id, days=100, session_id=session_id, **marks)
    plain = _record(user_id, days=100, session_id=session_id)
    service._tier_3_session[user_id] = [kept, plain]
    result = await service.consolidate(user_id, session_id, False, False, False, True)
    assert kept.retention_strength == Decimal("1.0")
    assert float(plain.retention_strength) == pytest.approx(math.exp(-5), abs=0.001)
    assert result.memories_decayed == 1


# --- MVP-275: the same base in the process as in the store ----------------------------------------


@pytest.mark.parametrize(("category", "rate"), [("short_term", 0.15), ("medium_term", 0.05), ("long_term", 0.02),
                                                ("an unknown one", 0.05)])
async def test_mvp_275_decay_in_the_process_does_not_compound(category, rate) -> None:
    service, user_id = _service(), uuid4()
    # Its last access counts, not its age, and no earlier strength
    record = _record(user_id, days=10, retention_category=category, created_at=_ago(300),
                     retention_strength=Decimal("0.4"))
    service._tier_3_session[user_id] = [record]
    for _ in range(3):
        await service._apply_decay_model(user_id)
        assert float(record.retention_strength) == pytest.approx(math.exp(-rate * 10), abs=0.001)


@pytest.mark.parametrize(("days", "strength"), [(-5, 1.0), (1000, 0.0)])
async def test_mvp_275_the_strength_stays_between_zero_and_one(days, strength) -> None:
    """The clock of another host can be ahead; and no floor hides what has faded."""
    service, user_id = _service(), uuid4()
    record = _record(user_id, days=days)
    service._tier_3_session[user_id] = [record]
    await service._apply_decay_model(user_id)
    assert 0 <= record.retention_strength <= 1
    assert float(record.retention_strength) == pytest.approx(strength, abs=0.001)


# --- MVP-286: honest counts ------------------------------------------------------------------------


async def test_mvp_286_archived_count_reports_only_real_archives() -> None:
    service = MemoryService(settings=MemoryServiceSettings(), consolidation_pipeline=ConsolidationPipeline())
    user_id, session_id = uuid4(), uuid4()
    service._tier_3_session[user_id] = [_record(user_id, days=100, session_id=session_id)]
    result = await service.consolidate(user_id, session_id, False, False, False, True)
    assert result.memories_archived == 0


async def test_mvp_286_archival_is_off_unless_the_setting_is_on(monkeypatch) -> None:
    monkeypatch.delenv("MEMORY_SERVICE_ENABLE_DECAY_ARCHIVAL", raising=False)
    assert MemoryServiceSettings().enable_decay_archival is False
    monkeypatch.setenv("MEMORY_SERVICE_ENABLE_DECAY_ARCHIVAL", "true")
    assert MemoryServiceSettings().enable_decay_archival is True


@pytest.mark.parametrize("archival", [False, True])
async def test_mvp_286_the_counts_are_the_rows_of_the_store(archival) -> None:
    """The cached copies are the same memories: they are not counted again."""
    repo, user_id, session_id = _Repo(), uuid4(), uuid4()
    service = _service(repo, enable_decay_archival=archival)
    service._tier_3_session[user_id] = [_record(user_id, days=100, session_id=session_id)]
    result = await service.consolidate(user_id, session_id, False, False, False, True)
    assert (result.memories_decayed, result.memories_archived) == (7, 3 if archival else 0)
    # The strengths have to be new before they decide
    assert repo.calls == [("decay", user_id)] + [("archive", user_id, Decimal("0.3"))] * archival


async def test_mvp_286_a_failed_archival_is_raised() -> None:
    service, user_id = _service(_Repo(archive_fails=True), enable_decay_archival=True), uuid4()
    with pytest.raises(MemoryPersistenceError):
        await service.consolidate(user_id, uuid4(), False, False, False, True)


# --- MVP-284: one end of a session at a time ------------------------------------------------------


async def test_mvp_284_concurrent_end_session_does_not_raise() -> None:
    class _SlowPipeline(ConsolidationPipeline):
        async def generate_summary(self, records):
            await asyncio.sleep(0)
            return await super().generate_summary(records)

    service = MemoryService(settings=MemoryServiceSettings(enable_auto_consolidation=False),
                            consolidation_pipeline=_SlowPipeline())
    user_id = uuid4()
    started = await service.start_session(user_id=user_id, session_type="therapeutic", initial_context={})
    await service.add_message(user_id=user_id, session_id=started.session_id, role="user", content="synthetic",
                              emotion_detected=None, importance_override=None, metadata={})
    results = await asyncio.gather(*(service.end_session(user_id, started.session_id, False, True) for _ in range(2)))
    assert sorted(r.message_count for r in results) == [0, 1]


async def _ready_to_end(repo) -> tuple[MemoryService, UUID, UUID]:
    service, user_id = _service(repo, enable_decay=False), uuid4()
    session_id = (await service.start_session(user_id, "therapeutic", {})).session_id
    await service.add_message(user_id=user_id, session_id=session_id, role="user", content="i enjoy synthetic gardening",
                              emotion_detected=None, importance_override=None, metadata={})
    return service, user_id, session_id


async def test_mvp_284_two_ends_of_a_session_consolidate_it_once() -> None:
    repo = _Repo()
    service, user_id, session_id = await _ready_to_end(repo)
    results = await asyncio.gather(*(service.end_session(user_id, session_id, True, False) for _ in range(2)))
    assert sorted((r.message_count, r.consolidation_triggered) for r in results) == [(0, False), (1, True)]
    assert repo.facts and len(repo.facts) == len(set(repo.facts))
    assert session_id not in service._active_sessions


async def test_mvp_284_a_cancelled_end_can_be_repeated() -> None:
    """A client that hangs up must not leave a session that nobody can end."""
    repo = _Repo()
    service, user_id, session_id = await _ready_to_end(repo)
    reached = asyncio.Event()

    async def _hangs(*_, **__):
        reached.set()
        await asyncio.sleep(3600)

    repo.get_session_records, records = _hangs, repo.get_session_records
    first = asyncio.create_task(service.end_session(user_id, session_id, True, False))
    await asyncio.wait_for(reached.wait(), 5)
    second = await asyncio.wait_for(service.end_session(user_id, session_id, True, False), 5)
    assert second.message_count == 0  # it does not wait for the first
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    repo.get_session_records = records
    assert (await service.end_session(user_id, session_id, True, False)).message_count == 1


# --- hand-off of WS-16.F3: the working memory in Redis ----------------------------------------------


async def test_ws17_16_the_time_range_holds_for_the_working_memory_in_redis(fake_codec) -> None:
    service, user_id, session_id = _service(), uuid4(), uuid4()
    service._redis = RedisCache(RedisSettings(), codec=fake_codec, client=FakeRedis(decode_responses=True))
    await service._redis.initialize()
    await service._redis.set_working_memory(CachedWorkingMemory(user_id=user_id, session_id=session_id, items=[
        {"record_id": str(uuid4()), "content": f"{hours} hours ago", "role": "user", "importance": 0.5,
         "created_at": _ago(hours / 24).isoformat()} for hours in (1, 5)]))

    async def _found(hours: int | None) -> list[str]:
        result = await service.retrieve_memories(
            user_id=user_id, session_id=session_id, tiers=["tier_2_working"], query=None, limit=10,
            min_importance=Decimal("0"), time_range_hours=hours)
        return [r.content for r in result.records]

    assert await _found(None) == ["1 hours ago", "5 hours ago"]
    assert await _found(2) == ["1 hours ago"]
