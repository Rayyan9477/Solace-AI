"""MVP-061/MVP-283: durable reads decode the schema and filter before LIMIT (WS-17.6)."""
from __future__ import annotations

import asyncio
import json
import weakref
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from uuid import uuid4

import pytest
from structlog.testing import capture_logs

from services.memory_service.src.domain.models import MemoryRecord, MemoryServiceSettings
from services.memory_service.src.domain.service import MemoryService
from services.memory_service.src.infrastructure import hybrid_search
from services.memory_service.src.infrastructure.postgres_repo import PostgresRepository

SETTINGS = MemoryServiceSettings(enable_auto_consolidation=False, enable_decay=False)
MARKER = "SYNTHETIC-PHI-MARKER"
NOW = datetime(2026, 10, 2, tzinfo=UTC)


def _row(**overrides) -> dict:
    """A ``memory_records`` row as the repository returns it."""
    return {"id": uuid4(), "user_id": uuid4(), "session_id": None, "tier": "tier_3_session",
            "content": "synthetic", "content_type": "message", "retention_category": "medium_term",
            "importance_score": 0.5, "emotional_valence": None, "record_metadata": {"role": "user"},
            "retention_strength": 1.0, "is_safety_critical": False, "created_at": NOW, "accessed_at": NOW,
            **overrides}


def _summary(**overrides) -> dict:
    """A ``session_summaries`` row as the repository returns it."""
    return {"id": uuid4(), "user_id": uuid4(), "session_id": uuid4(), "session_number": 1,
            "summary_text": "synthetic recap", "key_topics": [], "message_count": 4, "duration_minutes": 10,
            "session_date": NOW, "retention_strength": 1.0, "created_at": NOW, "updated_at": NOW, **overrides}


class _RecordingRepo:
    """Answers reads from fixed rows and records them; the read named by ``fail_on`` raises instead."""

    def __init__(self, records=(), summaries=(), facts=(), max_session_number=None) -> None:
        self.records, self.summaries, self.facts = list(records), list(summaries), list(facts)
        self.max_session_number = max_session_number
        self.fail_on: str | None = None
        self.calls: list[dict] = []
        self.summary_calls: list[dict] = []

    def _read(self, name: str, rows):
        if name == self.fail_on:
            raise RuntimeError(f"read failed: {MARKER}")
        return rows

    async def get_user_records(self, user_id, **kwargs):
        self.calls.append(kwargs)
        return self._read("get_user_records", self.records)

    async def get_user_summaries(self, user_id, **kwargs):
        self.summary_calls.append(kwargs)
        return self._read("get_user_summaries", self.summaries)

    async def get_user_facts(self, user_id, **kwargs):
        return self._read("get_user_facts", self.facts)

    async def get_max_session_number(self, user_id):
        return self._read("get_max_session_number", self.max_session_number)


def _retrieve(user_id=None, **overrides) -> dict:
    return {"user_id": user_id or uuid4(), "session_id": None, "tiers": ["tier_3_session"], "query": None,
            "limit": 20, "min_importance": Decimal("0"), "time_range_hours": None, **overrides}


# --- the service: rows, filters and candidates -------------------------------------------------


def test_mvp_061_row_converter_reads_schema_keys() -> None:
    row = _row()
    record = MemoryService._row_to_memory_record(row)
    assert record.record_id == row["id"]
    assert record.metadata == {"role": "user"}


def test_mvp_061_row_converter_keeps_every_attribute() -> None:
    record = MemoryRecord(
        user_id=uuid4(), session_id=uuid4(), tier="tier_5_semantic", content="synthetic", content_type="fact",
        retention_category="permanent", importance_score=Decimal("0.9"), emotional_valence=Decimal("-0.25"),
        metadata={"seen": 2}, created_at=NOW, accessed_at=NOW + timedelta(hours=1),
        retention_strength=Decimal("0.75"), is_safety_critical=True)
    row = _row(
        id=record.record_id, user_id=record.user_id, session_id=record.session_id, tier=record.tier,
        content_type="fact", retention_category="permanent", importance_score=0.9, emotional_valence=-0.25,
        record_metadata={"seen": 2}, accessed_at=record.accessed_at, retention_strength=0.75,
        is_safety_critical=True)
    assert MemoryService._row_to_memory_record(row) == record


async def test_mvp_283_filters_reach_the_query_instead_of_running_after_limit() -> None:
    repo = _RecordingRepo()
    service = MemoryService(settings=SETTINGS, postgres_repo=repo)
    session_id = uuid4()
    before = datetime.now(UTC)
    await service.retrieve_memories(**_retrieve(
        session_id=session_id, min_importance=Decimal("0.2"), time_range_hours=48))
    [call] = repo.calls
    assert call["session_id"] == session_id
    assert before <= call["since"] + timedelta(hours=48) <= datetime.now(UTC)
    assert call["min_importance"] == Decimal("0.2")
    assert (call["tier"], call["limit"]) == ("tier_3_session", 20)


async def test_mvp_283_without_a_time_range_nothing_is_too_old() -> None:
    repo = _RecordingRepo()
    await MemoryService(settings=SETTINGS, postgres_repo=repo).retrieve_memories(**_retrieve())
    assert repo.calls[0]["since"] is None


# Too long for a date, for a timedelta and for a float
@pytest.mark.parametrize("hours", [10**9, 10**12, 10**400], ids=["date", "timedelta", "float"])
@pytest.mark.parametrize("durable", [True, False], ids=["store", "process"])
async def test_mvp_283_a_range_longer_than_any_date_leaves_nothing_out(durable, hours) -> None:
    user_id = uuid4()
    repo = _RecordingRepo(records=[_row(content="cached")]) if durable else None
    result = await _cached_service(repo, user_id).retrieve_memories(**_retrieve(user_id, time_range_hours=hours))
    assert [r.content for r in result.records] == ["cached"]
    assert repo is None or repo.calls[0]["since"] is None


async def test_mvp_283_the_time_range_also_filters_the_process_cache() -> None:
    user_id = uuid4()
    service = MemoryService(settings=SETTINGS)
    for hours in (1, 3):
        service._store_to_tier(MemoryRecord(user_id=user_id, tier="tier_3_session", content=f"{hours} hours old",
                                            created_at=datetime.now(UTC) - timedelta(hours=hours)), "tier_3_session")
    result = await service.retrieve_memories(**_retrieve(user_id, time_range_hours=2))
    assert [r.content for r in result.records] == ["1 hours old"]


def test_mvp_283_the_route_accepts_a_very_long_time_range(memory_api, memory_service_inmem) -> None:
    memory_service_inmem._postgres_repo = _RecordingRepo(records=[_row()])
    user_id = str(uuid4())
    response = memory_api(user_id).post("/api/v1/memory/retrieve", json={
        "user_id": user_id, "tiers": ["tier_3_session"], "time_range_hours": 10**9})
    assert (response.status_code, len(response.json()["records"])) == (200, 1)


@pytest.mark.parametrize(("query", "limit", "candidates"), [
    (None, 5, 5), ("sister", 5, 100), ("sister", 40, 200)])
async def test_mvp_283_a_query_ranks_more_candidates_than_it_returns(query, limit, candidates) -> None:
    repo = _RecordingRepo(records=[_row(content=f"my sister {i}") for i in range(60)])
    result = await MemoryService(settings=SETTINGS, postgres_repo=repo).retrieve_memories(
        **_retrieve(tiers=["tier_3_session", "tier_4_episodic"], query=query, limit=limit))
    assert [call["limit"] for call in repo.calls + repo.summary_calls] == [candidates] * 3
    assert len(result.records) == limit


# --- the service: a search index holds text only while it is searched -----------------------------


class _WatchedIndexes:
    """Sees every index the service builds and every text put in one, and keeps none of them alive."""

    def __init__(self, monkeypatch) -> None:
        self._seen: list[weakref.ref] = []
        self._searches = 0
        self.texts_alive: list[int] = []  # at each search; the service catches an assert made there
        watch = self

        class _Index(hybrid_search.BM25Index):
            def __init__(self, **options) -> None:
                super().__init__(**options)
                watch._seen.append(weakref.ref(self))

            def add_document(self, doc) -> None:
                watch._seen.append(weakref.ref(doc))
                super().add_document(doc)

            def search(self, query, limit=20):
                watch._searches += 1
                watch.texts_alive.append(
                    sum(isinstance(seen, hybrid_search.SearchDocument) for seen in _index_text(watch)))
                return super().search(query, limit)

        self.index_class = _Index
        monkeypatch.setattr(hybrid_search, "BM25Index", _Index)

    def get_statistics(self) -> dict[str, int]:
        return {"searches": self._searches}


def _index_text(engine: _WatchedIndexes) -> list:
    """Every index and every indexed text that is still in the process."""
    return [seen() for seen in engine._seen if seen() is not None]


def _searching_service(monkeypatch, repo=None) -> tuple[MemoryService, _WatchedIndexes]:
    return MemoryService(settings=SETTINGS, postgres_repo=repo), _WatchedIndexes(monkeypatch)


# "sister" is ranked, "absent" matches nothing
@pytest.mark.parametrize(("query", "found"), [("sister", 20), ("absent", 0)])
@pytest.mark.parametrize("durable", [True, False], ids=["store", "process"])
async def test_mvp_061_no_text_stays_in_the_search_index(monkeypatch, durable, query, found) -> None:
    user_id = uuid4()
    texts = [f"synthetic note {i} about my sister" for i in range(30)]
    service, engine = _searching_service(
        monkeypatch, _RecordingRepo(records=[_row(content=t) for t in texts]) if durable else None)
    for text in () if durable else texts:
        service._store_to_tier(MemoryRecord(user_id=user_id, tier="tier_3_session", content=text), "tier_3_session")
    result = await service.retrieve_memories(**_retrieve(user_id, query=query))
    assert len(result.records) == found
    assert engine.get_statistics()["searches"] == 1  # the index was used
    assert engine.texts_alive == [30]  # and the watch saw every text in it
    assert _index_text(engine) == []


@pytest.mark.parametrize("broken", ["add_document", "search"])
async def test_mvp_061_no_text_stays_when_the_search_fails(monkeypatch, broken) -> None:
    service, engine = _searching_service(
        monkeypatch, _RecordingRepo(records=[_row(content=f"sister {MARKER}") for _ in range(2)]))
    real_index, indexed = engine.index_class.add_document, []

    def _index(self, doc):
        if broken == "add_document" and indexed:
            raise RuntimeError(f"index failed: {MARKER}")
        indexed.append(doc.doc_id)
        real_index(self, doc)

    def _search(self, query, limit):
        raise RuntimeError(f"search failed: {MARKER}")

    monkeypatch.setattr(engine.index_class, "add_document", _index)
    monkeypatch.setattr(engine.index_class, "search", _search)
    with capture_logs() as logs:
        result = await service.retrieve_memories(**_retrieve(query="sister"))
    assert len(result.records) == 2 and indexed  # the substring match answers
    assert _index_text(engine) == []
    assert MARKER not in repr(logs)
    assert [e["error_type"] for e in logs if e["event"] == "hybrid_search_failed_using_fallback"] == ["RuntimeError"]


async def test_mvp_061_a_read_in_flight_leaves_no_text_behind_an_erasure(monkeypatch) -> None:
    reading, erased = asyncio.Event(), asyncio.Event()

    class _SlowRepo(_RecordingRepo):
        async def get_user_records(self, user_id, **kwargs):
            reading.set()
            await erased.wait()
            return await super().get_user_records(user_id, **kwargs)

        async def delete_user_data(self, user_id):
            return {}

    user_id = uuid4()
    service, engine = _searching_service(monkeypatch, _SlowRepo(records=[_row(content="my sister")]))
    read = asyncio.create_task(service.retrieve_memories(**_retrieve(user_id, query="sister")))
    await reading.wait()
    await service.delete_user_data(user_id)
    erased.set()
    await read
    assert engine.get_statistics()["searches"] == 1
    assert engine.texts_alive == [1]
    assert _index_text(engine) == []


# --- the service: tier 4 is the stored records and the session summaries ------------------------


async def test_mvp_149_tier_4_is_read_from_records_and_summaries() -> None:
    old, new = NOW - timedelta(days=2), NOW + timedelta(days=1)
    row = _row(tier="tier_4_episodic", content="synthetic episode", importance_score=0.8, created_at=NOW)
    summaries = [_summary(summary_text="synthetic newest", session_date=new, retention_strength=0.5),
                 _summary(summary_text="synthetic oldest", session_date=old)]
    repo = _RecordingRepo(records=[row], summaries=summaries)
    result = await MemoryService(settings=SETTINGS, postgres_repo=repo).retrieve_memories(
        **_retrieve(tiers=["tier_4_episodic"]))
    assert [r.content for r in result.records] == ["synthetic newest", "synthetic episode", "synthetic oldest"]
    first = result.records[0]
    assert (first.record_id, first.user_id, first.session_id) == tuple(
        summaries[0][name] for name in ("id", "user_id", "session_id"))
    assert (first.tier, first.content_type) == ("tier_4_episodic", "session_summary")
    assert (first.created_at, first.accessed_at) == (new, new)  # the date of the session, not of the row
    assert (first.importance_score, first.retention_category, first.retention_strength) == (
        Decimal("0.8"), "long_term", Decimal("0.5"))


async def test_mvp_149_the_filters_apply_to_summaries_too() -> None:
    repo = _RecordingRepo()
    session_id = uuid4()
    await MemoryService(settings=SETTINGS, postgres_repo=repo).retrieve_memories(**_retrieve(
        tiers=["tier_4_episodic"], session_id=session_id, min_importance=Decimal("0.8"), time_range_hours=48))
    [call], [records_call] = repo.summary_calls, repo.calls
    assert call["session_id"] == session_id
    assert call["since"] == records_call["since"] is not None


async def test_mvp_149_a_summary_is_left_out_above_its_importance() -> None:
    repo = _RecordingRepo(records=[_row(tier="tier_4_episodic", importance_score=0.9)], summaries=[_summary()])
    result = await MemoryService(settings=SETTINGS, postgres_repo=repo).retrieve_memories(**_retrieve(
        tiers=["tier_4_episodic"], min_importance=Decimal("0.81")))
    assert [r.content_type for r in result.records] == ["message"]


@pytest.mark.parametrize("tier", ["tier_3_session", "tier_5_semantic"])
async def test_mvp_149_other_tiers_hold_no_summaries(tier) -> None:
    repo = _RecordingRepo(summaries=[_summary()])
    result = await MemoryService(settings=SETTINGS, postgres_repo=repo).retrieve_memories(**_retrieve(tiers=[tier]))
    assert result.records == [] and repo.summary_calls == []


# --- the service: a failed or empty durable read is never answered from the process -------------


async def test_mvp_061_read_failure_is_not_masked_by_the_process_cache() -> None:
    class _BrokenRepo:
        async def get_user_records(self, user_id, **kwargs):
            raise RuntimeError("read failed")

    service = MemoryService(settings=SETTINGS, postgres_repo=_BrokenRepo())
    with pytest.raises(Exception) as exc_info:
        await service.retrieve_memories(user_id=uuid4(), session_id=None, tiers=["tier_3_session"], query=None,
                                        limit=5, min_importance=Decimal("0"), time_range_hours=None)
    assert type(exc_info.value).__name__ == "MemoryPersistenceError"


def _cached_service(repo, user_id) -> MemoryService:
    """A service whose process caches hold what a read could be answered from by mistake."""
    service = MemoryService(settings=SETTINGS, postgres_repo=repo)
    for tier, content_type in (("tier_3_session", "message"), ("tier_4_episodic", "session_summary"),
                               ("tier_5_semantic", "fact")):
        service._store_to_tier(MemoryRecord(user_id=user_id, tier=tier, content="cached",
                                            content_type=content_type), tier)
    return service


async def _start(service, user_id):
    return await service.start_session(user_id, "therapeutic", {})


async def _profile(service, user_id):
    return await service.get_user_profile(user_id, include_knowledge_graph=True, include_session_history=True,
                                          session_limit=10)


async def _retrieve_all(service, user_id):
    return await service.retrieve_memories(**_retrieve(user_id, tiers=None))


READS = [(_retrieve_all, "get_user_records"), (_retrieve_all, "get_user_summaries"),
         (_start, "get_max_session_number"), (_start, "get_user_summaries"),
         (_profile, "get_user_summaries"), (_profile, "get_user_facts")]


@pytest.mark.parametrize(("read", "failing"), READS, ids=[f"{r.__name__[1:]}-{f}" for r, f in READS])
async def test_mvp_061_every_failed_read_is_raised_without_its_text(read, failing) -> None:
    repo, user_id = _RecordingRepo(), uuid4()
    repo.fail_on = failing
    service = _cached_service(repo, user_id)
    with capture_logs() as logs, pytest.raises(RuntimeError) as exc_info:
        await read(service, user_id)
    assert type(exc_info.value).__name__ == "MemoryPersistenceError"
    assert MARKER not in str(exc_info.value) + repr(logs)
    [error] = [entry for entry in logs if entry["log_level"] == "error"]
    assert (error["event"], error["error_type"]) == ("memory_read_failed", "RuntimeError")


async def test_mvp_061_a_row_that_cannot_be_converted_is_a_failed_read() -> None:
    row = _row()
    del row["is_safety_critical"]
    with pytest.raises(Exception) as exc_info:
        await MemoryService(settings=SETTINGS, postgres_repo=_RecordingRepo(records=[row])).retrieve_memories(
            **_retrieve())
    assert type(exc_info.value).__name__ == "MemoryPersistenceError"


async def test_mvp_061_an_empty_store_is_answered_as_empty() -> None:
    user_id = uuid4()
    service = _cached_service(_RecordingRepo(), user_id)
    assert (await _retrieve_all(service, user_id)).records == []
    assert (await _start(service, user_id)).previous_session_summary is None
    profile = await _profile(service, user_id)
    assert (profile.recent_sessions, profile.knowledge_graph) == ([], {"nodes": 0, "facts": []})


@pytest.mark.parametrize("failing", ["get_max_session_number", "get_user_summaries"])
async def test_mvp_061_a_failed_start_changes_nothing_and_can_be_repeated(failing) -> None:
    repo, user_id = _RecordingRepo(summaries=[_summary()], max_session_number=7), uuid4()
    service = MemoryService(settings=SETTINGS, postgres_repo=repo)
    service._tier_2_working[user_id] = kept = [MemoryRecord(user_id=user_id, tier="tier_2_working")]
    repo.fail_on = failing
    with pytest.raises(Exception) as exc_info:
        await _start(service, user_id)
    assert type(exc_info.value).__name__ == "MemoryPersistenceError"
    assert service._active_sessions == {} and service._user_session_counts == {}
    assert service._tier_2_working[user_id] is kept

    repo.fail_on = None
    started = await _start(service, user_id)
    assert (started.session_number, started.previous_session_summary) == (8, "synthetic recap")
    assert list(service._active_sessions) == [started.session_id]


async def test_mvp_061_the_profile_takes_its_facts_from_the_records() -> None:
    summaries = [_summary(session_date=NOW), _summary(session_date=NOW - timedelta(days=3))]
    repo = _RecordingRepo(summaries=summaries, facts=[_row(content="synthetic fact", content_type="fact")])
    profile = await _profile(MemoryService(settings=SETTINGS, postgres_repo=repo), uuid4())
    assert profile.knowledge_graph == {"nodes": 1, "facts": ["synthetic fact"]}
    assert (profile.first_session_date, profile.last_session_date) == (NOW - timedelta(days=3), NOW)
    assert [s["summary"] for s in profile.recent_sessions] == ["synthetic recap"] * 2


@pytest.mark.parametrize(("failing", "verb", "path", "body"), [
    ("get_user_records", "POST", "/retrieve", {}), ("get_user_summaries", "POST", "/retrieve", {}),
    ("get_max_session_number", "POST", "/session/start", {}), ("get_user_summaries", "POST", "/session/start", {}),
    ("get_user_summaries", "GET", "/profile/{user_id}", None),
    ("get_user_facts", "GET", "/profile/{user_id}?include_knowledge_graph=true", None)])
def test_mvp_061_every_reading_route_answers_503_when_the_repository_fails(
        memory_api, memory_service_inmem, failing, verb, path, body) -> None:
    memory_service_inmem._postgres_repo = repo = _RecordingRepo()
    repo.fail_on = failing
    user_id = str(uuid4())
    response = memory_api(user_id).request(
        verb, "/api/v1/memory" + path.format(user_id=user_id),
        json=None if body is None else {"user_id": user_id, **body})
    assert (response.status_code, response.json()) == (503, {"detail": "Memory store unavailable"})


# --- the repository: filters in SQL, PHI columns opened with the codec ---------------------------


def _sealed_record(codec, meta_text: str | None = None, **overrides) -> dict:
    """A ``memory_records`` row as Postgres returns it."""
    row = _row(**overrides)
    meta_text = json.dumps(row["record_metadata"]) if meta_text is None else meta_text
    row["content"] = codec.encrypt(row["content"], field="memory_records.content", owner_id=row["user_id"])
    row["record_metadata"] = codec.encrypt(meta_text, field="memory_records.record_metadata",
                                           owner_id=row["user_id"])
    return row


def _sealed_summary(codec, **overrides) -> dict:
    row = _summary(**overrides)
    row["summary_text"] = codec.encrypt(row["summary_text"], field="session_summaries.summary_text",
                                        owner_id=row["user_id"])
    return row


RECORD_READS = [("get_user_records", "user_id"), ("get_session_records", "session_id"),
                ("get_user_facts", "user_id")]


@pytest.mark.parametrize(("method", "key"), RECORD_READS)
async def test_mvp_061_every_record_read_returns_clear_rows(recording_cpm, fake_codec, method, key) -> None:
    row = _sealed_record(fake_codec, content="synthetic note", session_id=uuid4(),
                         record_metadata={"role": "user", "seen": 2})
    recording_cpm.connection.rows = [row]
    [read] = await getattr(PostgresRepository(codec=fake_codec), method)(row[key])
    assert read == {**row, "content": "synthetic note", "record_metadata": {"role": "user", "seen": 2}}


async def test_mvp_061_a_single_record_is_read_clear(recording_cpm, fake_codec) -> None:
    row = _sealed_record(fake_codec, content="synthetic note")
    recording_cpm.connection.rows = [row]
    read = await PostgresRepository(codec=fake_codec).get_memory_record(row["id"])
    assert (read["content"], read["record_metadata"]) == ("synthetic note", {"role": "user"})


async def test_mvp_061_a_summary_is_read_clear(recording_cpm, fake_codec) -> None:
    row = _sealed_summary(fake_codec)
    recording_cpm.connection.rows = [row]
    [read] = await PostgresRepository(codec=fake_codec).get_user_summaries(row["user_id"])
    assert read == {**row, "summary_text": "synthetic recap"}


@pytest.mark.parametrize("damage", [
    "another user's envelope", "server default", "no value", "metadata is not JSON", "metadata is not an object"])
async def test_mvp_061_a_row_that_cannot_be_read_raises_and_names_only_its_id(
        recording_cpm, fake_codec, damage) -> None:
    good, bad = _sealed_record(fake_codec), _sealed_record(fake_codec)
    if damage == "another user's envelope":
        bad["content"] = good["content"]
    elif damage == "server default":
        bad["record_metadata"] = {}
    elif damage == "no value":
        bad["content"] = None
    else:
        text = MARKER if damage == "metadata is not JSON" else json.dumps([MARKER])
        bad = _sealed_record(fake_codec, text)
    recording_cpm.connection.rows = [good, bad]
    with capture_logs() as logs, pytest.raises(Exception) as exc_info:
        await PostgresRepository(codec=fake_codec).get_user_records(good["user_id"])
    error = exc_info.value
    # The stand-in codec refuses another owner with a ValueError
    assert type(error).__name__ == ("ValueError" if damage == "another user's envelope" else "PHIDecryptError")
    assert logs == [{"event": "memory_row_unreadable", "log_level": "error", "table": "memory_records",
                     "row_id": str(bad["id"]), "error_type": type(error).__name__}]
    # A JSONDecodeError keeps the whole document, so it must not be in the chain either.
    chain = [error, error.__cause__, error.__context__]
    assert not any(MARKER in repr(e) + repr(vars(e)) for e in chain if e is not None)


async def test_mvp_283_every_filter_of_the_records_is_in_the_query(recording_cpm, fake_codec) -> None:
    user_id, session_id = uuid4(), uuid4()
    await PostgresRepository(codec=fake_codec).get_user_records(
        user_id, tier="tier_3_session", session_id=session_id, since=NOW, min_importance=Decimal("0.2"),
        limit=7, offset=3)
    [(sql, args)] = recording_cpm.connection.fetched
    where = sql.split("WHERE", 1)[1]
    for condition in ("user_id = $", "is_archived = false", "tier = $", "session_id = $", "created_at >= $",
                      "importance_score >= $"):
        assert f"memory_records.{condition}" in where
    assert "ORDER BY memory_records.created_at DESC, memory_records.id DESC" in where
    assert args == (user_id, "tier_3_session", session_id, NOW, 0.2, 7, 3)


async def test_mvp_283_a_filter_that_is_not_given_is_not_in_the_query(recording_cpm, fake_codec) -> None:
    user_id = uuid4()
    await PostgresRepository(codec=fake_codec).get_user_records(user_id)
    [(sql, args)] = recording_cpm.connection.fetched
    assert args == (user_id, 50, 0)
    assert ">=" not in sql


async def test_mvp_149_every_filter_of_the_summaries_is_in_the_query(recording_cpm, fake_codec) -> None:
    user_id, session_id, excluded = uuid4(), uuid4(), uuid4()
    await PostgresRepository(codec=fake_codec).get_user_summaries(
        user_id, limit=7, exclude_session_id=excluded, session_id=session_id, since=NOW)
    [(sql, args)] = recording_cpm.connection.fetched
    where = sql.split("WHERE", 1)[1]
    for condition in ("user_id = $", "session_id != $", "session_id = $", "session_date >= $"):
        assert f"session_summaries.{condition}" in where
    assert "ORDER BY session_summaries.session_date DESC, session_summaries.id DESC" in where
    assert sorted(map(str, args)) == sorted(map(str, (user_id, excluded, session_id, NOW, 7)))
