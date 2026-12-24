"""MVP-061/MVP-283/MVP-149 against the migrated schema (WS-17.6)."""
from __future__ import annotations

import weakref
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest

from services.memory_service.src import main as memory_main
from services.memory_service.src.domain.models import MemoryRecord
from services.memory_service.src.infrastructure.hybrid_search import BM25Index
from solace_common.request_context import acting_as_user

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

NOW = datetime(2026, 10, 2, tzinfo=UTC)


def _service(phi_codec):
    runtime = SimpleNamespace(pg_pool=object(), redis=None, phi_codec=phi_codec, event_plane=None)
    return memory_main.build_memory_service(runtime, memory_main.SETTINGS)


async def _store(service, user_id, session_id, text, tier="tier_3_session"):
    return await service.store_memory(user_id=user_id, session_id=session_id, content=text, content_type="message",
                                      tier=tier, retention_category="medium_term",
                                      importance_score=Decimal("0.5"), metadata={"role": "user"})


async def _retrieve(service, user_id, **overrides):
    result = await service.retrieve_memories(**{
        "user_id": user_id, "session_id": None, "tiers": ["tier_3_session"], "query": None, "limit": 20,
        "min_importance": Decimal("0"), "time_range_hours": None, **overrides})
    return result.records


async def test_mvp_283_older_session_is_found_after_a_restart(cpm_default, seed_users, phi_codec) -> None:
    (user_id,) = await seed_users(1)
    old_session, new_session = uuid4(), uuid4()
    with acting_as_user(str(user_id)):
        writer = _service(phi_codec)
        await _store(writer, user_id, old_session, "synthetic note about my sister")
        for i in range(25):
            await _store(writer, user_id, new_session, f"synthetic filler {i}")
        fresh = _service(phi_codec)  # empty process cache, as after a restart
        result = await fresh.retrieve_memories(user_id=user_id, session_id=old_session, tiers=["tier_3_session"],
                                               query=None, limit=20, min_importance=Decimal("0"),
                                               time_range_hours=None)
        by_query = await _retrieve(_service(phi_codec), user_id, query="sister", limit=5)
    assert [r.content for r in result.records] == ["synthetic note about my sister"]
    assert [r.content for r in by_query] == ["synthetic note about my sister"]


async def test_mvp_061_a_record_is_read_back_as_it_was_stored(cpm_default, seed_users, phi_codec) -> None:
    (user_id,) = await seed_users(1)
    record = MemoryRecord(
        user_id=user_id, session_id=uuid4(), tier="tier_5_semantic", content="synthetic", content_type="note",
        retention_category="permanent", importance_score=Decimal("0.9"), emotional_valence=Decimal("-0.25"),
        metadata={"role": "user", "nested": {"seen": [1, 2]}}, created_at=NOW, accessed_at=NOW,
        retention_strength=Decimal("0.75"), is_safety_critical=True)
    with acting_as_user(user_id):
        await _service(phi_codec)._postgres_repo.store_memory_record(record)
        assert await _retrieve(_service(phi_codec), user_id, tiers=["tier_5_semantic"]) == [record]
        row = await _service(phi_codec)._postgres_repo.get_memory_record(record.record_id)
    assert (row["content"], row["record_metadata"]) == (record.content, record.metadata)


async def test_mvp_283_each_filter_runs_before_the_limit(cpm_default, seed_users, phi_codec) -> None:
    """Every filter must find the one oldest row behind three newer rows, with a limit of one."""
    (user_id,) = await seed_users(1)
    repo = _service(phi_codec)._postgres_repo
    wanted = MemoryRecord(user_id=user_id, session_id=uuid4(), tier="tier_5_semantic", content="synthetic wanted",
                          importance_score=Decimal("0.7"), created_at=NOW)
    newer = [MemoryRecord(user_id=user_id, session_id=uuid4(), content="synthetic other",
                          created_at=NOW + timedelta(hours=i)) for i in range(1, 4)]
    with acting_as_user(user_id):
        for record in (wanted, *newer):
            await repo.store_memory_record(record)
        for filters in ({"tier": wanted.tier}, {"session_id": wanted.session_id},
                        {"min_importance": Decimal("0.7")}):
            assert [r["id"] for r in await repo.get_user_records(user_id, **filters, limit=1)] == [
                wanted.record_id], filters
        since = await repo.get_user_records(user_id, since=NOW + timedelta(hours=2))
        assert [r["id"] for r in since] == [newer[2].record_id, newer[1].record_id]
        assert len(await repo.get_user_records(user_id, since=NOW)) == 4  # the bound is included
        await repo.archive_record(newer[2].record_id)
        assert newer[2].record_id not in {r["id"] for r in await repo.get_user_records(user_id)}


async def test_mvp_283_the_longest_time_ranges_reach_the_store(cpm_default, seed_users, phi_codec) -> None:
    """One range that starts in the year 1, and one that no date can express."""
    (user_id,) = await seed_users(1)
    year_one = (datetime.now(UTC) - datetime(1, 1, 2, tzinfo=UTC)) // timedelta(hours=1)
    with acting_as_user(user_id):
        await _store(_service(phi_codec), user_id, uuid4(), "synthetic note")
        for hours in (year_one, 10**9):
            [record] = await _retrieve(_service(phi_codec), user_id, time_range_hours=hours)
            assert record.content == "synthetic note"


async def test_mvp_061_a_query_leaves_no_text_in_the_process(
        monkeypatch, cpm_default, seed_users, phi_codec) -> None:
    (user_id,) = await seed_users(1)
    indexed, searches, add_document, search = [], [], BM25Index.add_document, BM25Index.search

    def _add_document(self, doc):  # sees each indexed text without keeping it alive
        indexed.append(weakref.ref(doc))
        add_document(self, doc)

    def _search(self, query, limit=20):
        searches.append([doc() for doc in indexed].count(None))
        return search(self, query, limit)

    monkeypatch.setattr(BM25Index, "add_document", _add_document)
    monkeypatch.setattr(BM25Index, "search", _search)
    with acting_as_user(user_id):
        await _store(_service(phi_codec), user_id, uuid4(), "synthetic note about my sister")
        fresh = _service(phi_codec)  # the composed service, with its real ranking
        fresh._stores_not_started = ()  # Postgres is the subject, so let the erasure complete without Redis
        assert len(await _retrieve(fresh, user_id, query="sister")) == 1
        assert searches == [0]  # one search, with the text still there
        assert [doc() for doc in indexed] == [None]
        await fresh.delete_user_data(user_id)
        assert [doc() for doc in indexed] == [None]
        assert await _retrieve(fresh, user_id, query="sister") == []


async def test_mvp_283_pages_are_stable_when_rows_share_a_time(cpm_default, seed_users, phi_codec) -> None:
    (user_id,) = await seed_users(1)
    repo = _service(phi_codec)._postgres_repo
    ids = [uuid4() for _ in range(9)]
    with acting_as_user(user_id):
        for record_id in ids:
            await repo.store_memory_record(MemoryRecord(record_id=record_id, user_id=user_id, created_at=NOW))
        pages = [await repo.get_user_records(user_id, limit=2, offset=offset) for offset in range(0, 10, 2)]
    assert [r["id"] for page in pages for r in page] == sorted(ids, reverse=True)


async def test_mvp_149_summary_is_returned_as_tier_4(cpm_default, seed_users, phi_codec) -> None:
    (user_id,) = await seed_users(1)
    service = _service(phi_codec)
    with acting_as_user(str(user_id)):
        await service._postgres_repo.store_session_summary({"session_id": uuid4(), "user_id": user_id,
                                                            "session_number": 1, "summary_text": "synthetic recap"})
        result = await _service(phi_codec).retrieve_memories(user_id=user_id, session_id=None,
                                                             tiers=["tier_4_episodic"], query=None, limit=5,
                                                             min_importance=Decimal("0"), time_range_hours=None)
    assert [r.content for r in result.records] == ["synthetic recap"]


async def test_mvp_149_a_stored_tier_4_record_is_returned_with_the_summaries(
        cpm_default, seed_users, phi_codec) -> None:
    (user_id,) = await seed_users(1)
    writer, session_ids, now = _service(phi_codec), [uuid4() for _ in range(3)], datetime.now(UTC)
    with acting_as_user(user_id):
        await _store(writer, user_id, session_ids[0], "synthetic episode", tier="tier_4_episodic")
        for number, session_id in enumerate(session_ids, 1):
            await writer._postgres_repo.store_session_summary({
                "session_id": session_id, "user_id": user_id, "session_number": number,
                "summary_text": f"synthetic recap {number}", "session_date": now - timedelta(days=3 - number)})
        service = _service(phi_codec)

        async def _tier_4(**filters) -> list[str]:
            return [r.content for r in await _retrieve(service, user_id, tiers=["tier_4_episodic"], **filters)]

        assert await _tier_4() == [
            "synthetic recap 3", "synthetic recap 2", "synthetic recap 1", "synthetic episode"]
        assert await _tier_4(session_id=session_ids[0], limit=2) == ["synthetic recap 1", "synthetic episode"]
        assert await _tier_4(time_range_hours=30) == ["synthetic recap 3", "synthetic recap 2", "synthetic episode"]
        assert await _tier_4(min_importance=Decimal("0.9")) == []
        repo = service._postgres_repo
        assert [s["summary_text"] for s in await repo.get_user_summaries(
            user_id, limit=1, exclude_session_id=session_ids[2])] == ["synthetic recap 2"]


async def test_mvp_149_another_users_rows_are_invisible(cpm_default, seed_users, phi_codec) -> None:
    owner, other = await seed_users(2)
    service, session_id = _service(phi_codec), uuid4()
    with acting_as_user(str(owner)):
        await _store(service, owner, session_id, "synthetic private note")
        await service._postgres_repo.store_user_fact({"user_id": owner, "content": "synthetic private fact"})
        await service._postgres_repo.store_session_summary({
            "session_id": session_id, "user_id": owner, "session_number": 1, "summary_text": "synthetic"})
    with acting_as_user(str(other)):
        assert await service._postgres_repo.get_user_records(owner) == []
        assert await service._postgres_repo.get_session_records(session_id) == []
        assert await service._postgres_repo.get_user_facts(owner) == []
        assert await service._postgres_repo.get_user_summaries(owner) == []
        assert await _retrieve(service, owner) == []  # not from the owner's process cache either


async def test_mvp_061_a_new_session_and_the_profile_survive_a_restart(cpm_default, seed_users, phi_codec) -> None:
    (user_id,) = await seed_users(1)
    writer = _service(phi_codec)
    with acting_as_user(user_id):
        session_id = (await writer.start_session(user_id, "therapeutic", {})).session_id
        for text in ("i work as a synthetic gardener", "synthetic two", "synthetic three", "synthetic four"):
            await writer.add_message(user_id=user_id, session_id=session_id, role="user", content=text,
                                     emotion_detected=None, importance_override=None, metadata={})
        await writer.end_session(user_id, session_id, trigger_consolidation=True, include_summary=False)
        fresh = _service(phi_codec)
        started = await fresh.start_session(user_id, "therapeutic", {})
        profile = await fresh.get_user_profile(user_id, include_knowledge_graph=True, include_session_history=True,
                                               session_limit=10)
        records = await fresh._postgres_repo.get_session_records(session_id)
        first = await fresh._postgres_repo.get_session_records(session_id, limit=1)
    assert started.session_number == 2
    assert started.previous_session_summary.startswith("Session with 4 exchanges.")
    [recent] = profile.recent_sessions
    assert UUID(recent["session_id"]) == session_id
    assert started.previous_session_summary.startswith(recent["summary"])
    facts = [r.content for r in writer._tier_5_semantic[user_id]]
    assert sorted(profile.knowledge_graph["facts"]) == sorted(facts)
    assert profile.knowledge_graph["nodes"] == len(facts)
    assert [r["content"] for r in records] == [
        "i work as a synthetic gardener", "synthetic two", "synthetic three", "synthetic four"]
    assert [r["content"] for r in first] == ["i work as a synthetic gardener"]


async def test_mvp_061_facts_are_the_most_important_first(cpm_default, seed_users, phi_codec) -> None:
    (user_id,) = await seed_users(1)
    service, session_id = _service(phi_codec), uuid4()
    repo = service._postgres_repo
    with acting_as_user(user_id):
        await _store(service, user_id, None, "synthetic semantic note", tier="tier_5_semantic")
        archived = await repo.store_user_fact({"user_id": user_id, "content": "synthetic archived"})
        await repo.archive_record(archived)
        for text, importance in (("low", "0.3"), ("high", "0.9"), ("middle", "0.6"), ("middle, newer", "0.6")):
            await repo.store_user_fact({"user_id": user_id, "content": text, "importance": Decimal(importance),
                                        "category": "occupation", "source_session_id": session_id})
        facts = await repo.get_user_facts(user_id)
        assert [f["content"] for f in facts] == ["high", "middle, newer", "middle", "low"]
        assert facts[0]["record_metadata"] == {"category": "occupation", "source_session_id": str(session_id)}
        assert [f["content"] for f in await repo.get_user_facts(user_id, limit=1)] == ["high"]


@pytest.mark.parametrize("damage", ["content = 'enc:v1:test-k1:AAAA'", "record_metadata = '{}'::jsonb",
                                    "user_id = $2"])
async def test_mvp_061_an_unreadable_row_fails_the_read(
        cpm_default, seed_users, phi_codec, superuser_conn, damage) -> None:
    """Damaged, never written by the codec, or moved to another user: no row is left out silently."""
    user_id, other = await seed_users(2)
    service = _service(phi_codec)
    with acting_as_user(user_id):
        stored = await _store(service, user_id, uuid4(), "synthetic")
        await _store(service, user_id, uuid4(), "synthetic good")
    moved = (other,) if "$2" in damage else ()
    await superuser_conn.execute(
        f"UPDATE memory_records SET {damage} WHERE id = $1", stored.record_id, *moved)  # noqa: S608
    reader = moved[0] if moved else user_id
    with acting_as_user(reader), pytest.raises(Exception) as exc_info:
        await _retrieve(service, reader)
    assert type(exc_info.value).__name__ == "MemoryPersistenceError"
    assert type(exc_info.value.__cause__).__name__ == "PHIDecryptError"
