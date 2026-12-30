"""MVP-060: memory writes reach the migrated schema, encrypted, or fail loudly (WS-17.5)."""
from __future__ import annotations

import ast
import asyncio
import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from structlog.testing import capture_logs

from services.memory_service.src import main as memory_main
from services.memory_service.src.domain.consolidation import ConsolidationPipeline
from services.memory_service.src.domain.models import MemoryRecord, MemoryServiceSettings
from services.memory_service.src.domain.service import MemoryService
from services.memory_service.src.infrastructure import postgres_repo
from services.memory_service.src.infrastructure.postgres_repo import PostgresRepository
from solace_common.request_context import acting_as_user
from solace_infrastructure.gdpr import ErasureIncomplete
from solace_infrastructure.runtime import StartupDependencyError

MARKER = "SYNTHETIC-PHI-MARKER"
STORE_ERROR = f"write rejected: {MARKER}"
WRITES = ("store_memory_record", "store_session_summary", "store_user_fact", "apply_batch_decay",
          "delete_user_data")


class _FailingRepo:
    async def initialize(self) -> None: ...
    async def close(self) -> None: ...
    async def store_memory_record(self, record) -> None:
        raise RuntimeError(STORE_ERROR)


class _RecordingRepo:
    """Records every write; the write named by ``fail_on`` raises instead."""

    def __init__(self) -> None:
        self.fail_on: str | None = None
        self.written: dict[str, list] = {name: [] for name in WRITES}

    def _write(self, name: str, value) -> None:
        if name == self.fail_on:
            raise RuntimeError(STORE_ERROR)
        self.written[name].append(value)

    async def get_max_session_number(self, user_id) -> int | None:
        return None

    async def get_user_summaries(self, user_id, limit=10) -> list:
        return []

    async def get_session_records(self, session_id, limit=500) -> list:
        return []

    async def store_memory_record(self, record) -> None:
        self._write("store_memory_record", record)

    async def store_session_summary(self, summary) -> None:
        self._write("store_session_summary", summary)

    async def store_user_fact(self, fact) -> None:
        self._write("store_user_fact", fact)

    async def apply_batch_decay(self, user_id, decay_factor, exclude_permanent=True) -> int:
        self._write("apply_batch_decay", user_id)
        return 0

    async def delete_user_data(self, user_id) -> tuple[int, int, int, int]:
        self._write("delete_user_data", user_id)
        return 0, 0, 0, 0


class _RecordingRedis:
    def __init__(self) -> None:
        self.working: list = []

    async def set_working_memory(self, working_memory) -> None:
        self.working.append(working_memory)

    async def get_working_memory(self, user_id, session_id):
        return SimpleNamespace(items=[])

    async def set_session_state(self, state) -> None: ...


class _GatedStores:
    """Postgres, Redis and Weaviate in one: what each holds, and one call that waits at ``gate``.

    A gated write waits before it stores; a gated erasure waits after its rows are gone.
    """

    def __init__(self, gated: str) -> None:
        self.gated = gated
        self.entered, self.gate = asyncio.Event(), asyncio.Event()
        self.held: list[tuple[object, str]] = []
        self.erasure_fails = False

    async def _pass(self, name: str) -> None:
        if name == self.gated and not self.gate.is_set():
            self.entered.set()
            await self.gate.wait()

    async def _store(self, name: str, user_id) -> None:
        await self._pass(name)
        self.held.append((user_id, name))

    async def _erase(self, name: str, user_id) -> None:
        if self.erasure_fails:
            await self._pass(name)
            raise RuntimeError(STORE_ERROR)
        self.held = [entry for entry in self.held if entry[0] != user_id]
        await self._pass(name)

    async def get_max_session_number(self, user_id) -> int | None:
        await self._pass("get_max_session_number")
        return 7

    async def get_user_summaries(self, user_id, limit=10) -> list:
        await self._pass("get_user_summaries")
        return []

    async def get_session_records(self, session_id, limit=500) -> list:
        return []

    async def store_memory_record(self, record) -> None:
        await self._store("store_memory_record", record.user_id)

    async def store_session_summary(self, summary) -> None:
        await self._store("store_session_summary", summary["user_id"])

    async def store_user_fact(self, fact) -> None:
        await self._store("store_user_fact", fact["user_id"])

    async def apply_batch_decay(self, user_id, decay_factor, exclude_permanent=True) -> int:
        await self._pass("apply_batch_decay")
        return 0

    async def set_working_memory(self, working_memory) -> None:
        if working_memory.items:
            await self._store("set_working_memory", working_memory.user_id)

    async def get_working_memory(self, user_id, session_id):
        return SimpleNamespace(items=[])

    async def set_session_state(self, state) -> None: ...

    def is_initialized(self) -> bool:
        return True

    async def store_vector(self, record) -> None:
        await self._store("store_vector", record.user_id)

    async def delete_user_data(self, user_id):
        await self._erase("delete_user_data", user_id)
        return _Counts((0, 0, 0, 0))

    async def delete_user_cache(self, user_id) -> int:
        await self._erase("delete_user_cache", user_id)
        return 0


class _Counts(tuple):
    """The four counts of the repository, and also the one count of the vector store."""

    def __int__(self) -> int:
        return sum(self)


def _settings(**overrides) -> MemoryServiceSettings:
    return MemoryServiceSettings(**{"enable_auto_consolidation": False, "enable_decay": False, **overrides})


def _store_kwargs(user_id):
    return {"user_id": user_id, "session_id": None, "content": "synthetic", "content_type": "message",
            "tier": "tier_3_session", "retention_category": "medium_term",
            "importance_score": Decimal("0.5"), "metadata": {}}


def _message_kwargs(user_id, session_id, content="i enjoy synthetic gardening"):
    return {"user_id": user_id, "session_id": session_id, "role": "user", "content": content,
            "emotion_detected": None, "importance_override": None, "metadata": {}}


async def _session_with_messages(repo) -> tuple[MemoryService, dict]:
    """A consolidating service with one session of four messages, one of which yields facts."""
    service = MemoryService(settings=_settings(enable_auto_consolidation=True, enable_decay=True),
                            consolidation_pipeline=ConsolidationPipeline(), postgres_repo=repo)
    user_id = uuid4()
    session_id = (await service.start_session(user_id, "therapeutic", {})).session_id
    for text in ("i enjoy synthetic gardening", "synthetic two", "synthetic three", "synthetic four"):
        await service.add_message(**_message_kwargs(user_id, session_id, text))
    return service, {"user_id": user_id, "session_id": session_id}


async def _gated_session(monkeypatch, gated: str) -> tuple[MemoryService, _GatedStores, dict]:
    """The same session, on stores of which one call waits from now on."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)  # no embedding call
    stores = _GatedStores("")
    service, session = await _session_with_messages(stores)
    service._redis, service._weaviate_repo = stores, stores
    stores.gated = gated
    return service, stores, session


def _start(service: MemoryService, method: str, session: dict) -> asyncio.Task:
    """Start one of the writing operations of ``service`` on ``session``."""
    kwargs = {
        "add_message": _message_kwargs(session["user_id"], session["session_id"]),
        "store_memory": {**_store_kwargs(session["user_id"]), "session_id": session["session_id"]},
        "start_session": {"user_id": session["user_id"], "session_type": MARKER, "initial_context": {"note": MARKER}},
        "consolidate": {**session, "extract_facts": True, "generate_summary": True,
                        "update_knowledge_graph": False, "apply_decay": True},
        "end_session": {**session, "trigger_consolidation": True, "include_summary": False},
    }[method]
    return asyncio.create_task(getattr(service, method)(**kwargs))


def _kept_in_process(service: MemoryService, user_id) -> dict[str, list]:
    """Everything the process still holds for the user, by tier."""
    kept = {name: getattr(service, name).get(user_id, []) for name in (
        "_tier_2_working", "_tier_3_session", "_tier_4_episodic", "_tier_5_semantic")}
    kept["sessions"] = [s for s in service._active_sessions.values() if s.user_id == user_id]
    return {name: held for name, held in kept.items() if held}


async def _settle() -> None:
    """Let every task that can run do so."""
    for _ in range(50):
        await asyncio.sleep(0)


# --- the service: durable first, and a failure is raised -------------------------------------


async def test_mvp_060_write_failure_is_raised_and_not_cached() -> None:
    service = MemoryService(settings=_settings(), postgres_repo=_FailingRepo())
    user_id = uuid4()
    with pytest.raises(Exception) as exc_info:
        await service.store_memory(**_store_kwargs(user_id))
    assert type(exc_info.value).__name__ == "MemoryPersistenceError"
    assert service._tier_3_session.get(user_id, []) == []


async def test_mvp_060_the_failure_and_its_log_line_carry_no_store_text() -> None:
    service = MemoryService(settings=_settings(), postgres_repo=_FailingRepo())
    with capture_logs() as logs, pytest.raises(RuntimeError) as exc_info:
        await service.store_memory(**_store_kwargs(uuid4()))
    assert type(exc_info.value).__name__ == "MemoryPersistenceError"
    assert MARKER not in str(exc_info.value)
    assert str(exc_info.value.__cause__) == STORE_ERROR
    assert [entry for entry in logs if entry["log_level"] == "error"] == [
        {"event": "memory_persist_failed", "log_level": "error",
         "tier": "tier_3_session", "error_type": "RuntimeError"}]
    assert MARKER not in repr(logs)


async def test_mvp_060_a_message_that_was_not_stored_reaches_no_cache() -> None:
    repo, redis = _RecordingRepo(), _RecordingRedis()
    service = MemoryService(settings=_settings(), postgres_repo=repo, redis_cache=redis)
    user_id = uuid4()
    session_id = (await service.start_session(user_id, "therapeutic", {})).session_id
    repo.fail_on = "store_memory_record"
    with pytest.raises(Exception) as exc_info:
        await service.add_message(**_message_kwargs(user_id, session_id))
    assert type(exc_info.value).__name__ == "MemoryPersistenceError"
    assert service._tier_3_session[user_id] == []
    assert service._tier_2_working[user_id] == []
    assert service._active_sessions[session_id].messages == []
    assert redis.working == []

    repo.fail_on = None
    result = await service.add_message(**_message_kwargs(user_id, session_id))
    assert [r.record_id for r in repo.written["store_memory_record"]] == [result.message_id]
    assert [r.record_id for r in service._tier_3_session[user_id]] == [result.message_id]
    assert [r.record_id for r in service._active_sessions[session_id].messages] == [result.message_id]
    assert len(redis.working[0].items) == 1


@pytest.mark.parametrize("failing", ["store_session_summary", "store_user_fact", "apply_batch_decay"])
async def test_mvp_060_a_failed_consolidation_write_is_raised_and_can_be_repeated(failing) -> None:
    repo = _RecordingRepo()
    service, session = await _session_with_messages(repo)
    end = {**session, "trigger_consolidation": True, "include_summary": False}
    repo.fail_on = failing
    with capture_logs() as logs, pytest.raises(Exception) as exc_info:
        await service.end_session(**end)
    assert type(exc_info.value).__name__ == "MemoryPersistenceError"
    assert MARKER not in repr(logs)
    assert session["session_id"] in service._active_sessions  # still open: the caller can repeat the call
    assert service._tier_4_episodic.get(session["user_id"], []) == []
    assert service._tier_5_semantic.get(session["user_id"], []) == []

    repo.fail_on = None
    assert (await service.end_session(**end)).consolidation_triggered is True
    assert session["session_id"] not in service._active_sessions
    # The repeat multiplied nothing: each fact is stored and cached once.
    facts = [f["content"] for f in repo.written["store_user_fact"]]
    assert facts and len(facts) == len(set(facts))
    assert [r.content for r in service._tier_5_semantic[session["user_id"]]] == facts
    assert len(service._tier_4_episodic[session["user_id"]]) == 1


async def test_mvp_060_consolidation_stores_the_facts_it_caches(monkeypatch) -> None:
    repo = _RecordingRepo()
    service, session = await _session_with_messages(repo)
    # The pipeline gives its facts no metadata yet, so the test adds some.
    pipeline, as_dict = service._consolidation_pipeline, service._consolidation_pipeline._fact_to_dict
    monkeypatch.setattr(pipeline, "_fact_to_dict", lambda fact: {
        **as_dict(fact), "importance": 0.65, "metadata": {"seen": 2}})
    service._active_sessions[session["session_id"]].started_at -= timedelta(minutes=45, seconds=30)
    await service.consolidate(**session, extract_facts=True, generate_summary=True,
                              update_knowledge_graph=False, apply_decay=False)
    [summary] = repo.written["store_session_summary"]
    assert (summary["session_number"], summary["message_count"], summary["duration_minutes"]) == (1, 4, 45)
    assert [summary["summary_text"]] == [r.content for r in service._tier_4_episodic[session["user_id"]]]
    facts = repo.written["store_user_fact"]
    cached = service._tier_5_semantic[session["user_id"]]
    assert facts and [f["fact_id"] for f in facts] == [r.record_id for r in cached]
    assert "general" not in {f["category"] for f in facts}  # the pipeline's fact_type
    assert [f["retention"] for f in facts] == [r.retention_category for r in cached]
    assert {f["source_session_id"] for f in facts} == {session["session_id"]}
    assert [(f["content"], f["importance"], f["metadata"]) for f in facts] == [
        (r.content, r.importance_score, r.metadata) for r in cached]
    assert any("synthetic gardening" in f["content"] for f in facts)
    assert {(f["importance"], f["metadata"]["seen"]) for f in facts} == {(Decimal("0.65"), 2)}


async def test_mvp_060_a_summary_without_a_session_state_has_no_duration() -> None:
    repo = _RecordingRepo()
    service, session = await _session_with_messages(repo)
    del service._active_sessions[session["session_id"]]
    await service.consolidate(**session, extract_facts=False, generate_summary=True,
                              update_knowledge_graph=False, apply_decay=False)
    assert [s["duration_minutes"] for s in repo.written["store_session_summary"]] == [0]


# --- the service: a write and an erasure of the same user --------------------------------------


@pytest.mark.parametrize(("method", "gated"), [
    ("add_message", "store_memory_record"), ("add_message", "set_working_memory"),
    ("store_memory", "store_memory_record"), ("store_memory", "store_vector"),
    ("consolidate", "apply_batch_decay"), ("consolidate", "store_session_summary"),
    ("consolidate", "store_user_fact"), ("end_session", "store_user_fact"),
    ("start_session", "get_max_session_number"), ("start_session", "get_user_summaries")])
async def test_mvp_060_an_erasure_leaves_nothing_of_a_write_in_flight(monkeypatch, method, gated) -> None:
    service, stores, session = await _gated_session(monkeypatch, gated)
    user_id = session["user_id"]
    service._user_session_counts.clear()  # start_session asks the store again
    writer = _start(service, method, session)
    await asyncio.wait_for(stores.entered.wait(), 5)
    erasure = asyncio.create_task(service.delete_user_data(user_id))
    await _settle()
    stores.gate.set()
    await asyncio.wait_for(asyncio.gather(writer, erasure), 5)
    assert stores.held == []
    assert _kept_in_process(service, user_id) == {}
    assert user_id not in service._user_session_counts
    assert user_id not in service._user_profiles


@pytest.mark.parametrize("method", ["add_message", "store_memory", "consolidate", "end_session", "start_session"])
async def test_mvp_060_a_write_that_was_waiting_for_an_erasure_stores_nothing(monkeypatch, method) -> None:
    """Its text was sent before the erasure completed, so it is erased with the rest."""
    service, stores, session = await _gated_session(monkeypatch, "delete_user_cache")
    erasure = asyncio.create_task(service.delete_user_data(session["user_id"]))
    await asyncio.wait_for(stores.entered.wait(), 5)
    writer = _start(service, method, session)
    await _settle()
    stores.gate.set()
    await asyncio.wait_for(asyncio.gather(writer, erasure), 5)
    assert stores.held == []
    result = writer.result()
    kept = _kept_in_process(service, session["user_id"])
    # The one thing left is the session that a start has to open; it holds nothing the caller sent.
    opened = [(result.session_id, "therapeutic", {}, [])] if method == "start_session" else []
    assert [(s.session_id, s.session_type, s.metadata, s.messages) for s in kept.pop("sessions", [])] == opened
    assert kept == {}
    assert getattr(result, "stored", False) is False
    assert getattr(result, "working_memory_updated", False) is False


async def test_mvp_060_a_write_that_was_waiting_for_a_failed_erasure_is_stored(monkeypatch) -> None:
    service, stores, session = await _gated_session(monkeypatch, "delete_user_cache")
    stores.erasure_fails = True
    erasure = asyncio.create_task(service.delete_user_data(session["user_id"]))
    await asyncio.wait_for(stores.entered.wait(), 5)
    writer, starter = _start(service, "add_message", session), _start(service, "start_session", session)
    await _settle()
    stores.gate.set()
    with pytest.raises(ErasureIncomplete):
        await erasure
    result, started = await asyncio.wait_for(asyncio.gather(writer, starter), 5)
    opened = service._active_sessions[started.session_id]
    assert (opened.session_type, opened.metadata) == (MARKER, {"note": MARKER})
    assert result.working_memory_updated is True
    assert service._tier_3_session[session["user_id"]][-1].record_id == result.message_id


async def test_mvp_060_an_erasure_holds_up_nobody_else_and_not_the_next_write(monkeypatch) -> None:
    service, stores, session = await _gated_session(monkeypatch, "delete_user_cache")
    other = {"user_id": uuid4(), "session_id": uuid4()}
    erasure = asyncio.create_task(service.delete_user_data(session["user_id"]))
    await asyncio.wait_for(stores.entered.wait(), 5)
    await asyncio.wait_for(_start(service, "add_message", other), 5)  # the erasure is still waiting
    assert not erasure.done()
    stores.gate.set()
    await asyncio.wait_for(erasure, 5)
    assert list(_kept_in_process(service, other["user_id"])) == ["_tier_2_working", "_tier_3_session"]
    result = await _start(service, "add_message", session)  # sent after the erasure: new data
    assert [r.record_id for r in service._tier_3_session[session["user_id"]]] == [result.message_id]
    assert len(service._user_gates) == 0  # nothing about the users outlives the calls


# --- the API: 503 on every route ---------------------------------------------------------------


def test_mvp_060_api_returns_503_on_a_failed_durable_write(memory_api, memory_service_inmem) -> None:
    memory_service_inmem._postgres_repo = _FailingRepo()
    user_id = str(uuid4())
    response = memory_api(user_id).post("/api/v1/memory/store", json={"user_id": user_id, "content": "synthetic"})
    assert response.status_code == 503
    assert response.json() == {"detail": "Memory store unavailable"}


ROUTES = [
    ("store_memory", "POST", "/store", {"content": "synthetic"}),
    ("retrieve_memories", "POST", "/retrieve", {}),
    ("assemble_context", "POST", "/context", {}),
    ("start_session", "POST", "/session/start", {}),
    ("end_session", "POST", "/session/end", {"session_id": str(uuid4())}),
    ("add_message", "POST", "/session/message",
     {"session_id": str(uuid4()), "role": "user", "content": "synthetic"}),
    ("consolidate", "POST", "/consolidate", {"session_id": str(uuid4())}),
    ("get_user_profile", "GET", "/profile/{user_id}", None),
]


@pytest.mark.parametrize(("method", "verb", "path", "body"), ROUTES, ids=[r[0] for r in ROUTES])
def test_mvp_060_every_user_route_maps_the_failure_to_503(
        memory_api, memory_service_inmem, monkeypatch, method, verb, path, body) -> None:
    from services.memory_service.src.domain.models import MemoryPersistenceError

    async def _unavailable(**_kwargs):
        raise MemoryPersistenceError from RuntimeError(STORE_ERROR)

    monkeypatch.setattr(memory_service_inmem, method, _unavailable)
    user_id = str(uuid4())
    response = memory_api(user_id).request(
        verb, "/api/v1/memory" + path.format(user_id=user_id),
        json=None if body is None else {"user_id": user_id, **body})
    assert (response.status_code, response.json()) == (503, {"detail": "Memory store unavailable"})


@pytest.mark.parametrize(("failing", "verb", "path", "body"), [
    ("store_memory_record", "POST", "/session/message", {"role": "user", "content": "synthetic"}),
    ("store_user_fact", "POST", "/session/end", {}),
    ("store_session_summary", "POST", "/consolidate", {}),
    ("apply_batch_decay", "POST", "/consolidate", {}),
    ("delete_user_data", "DELETE", "/user/{user_id}", None),
])
def test_mvp_060_every_writing_route_answers_503_when_the_repository_fails(
        memory_api, memory_service_inmem, failing, verb, path, body) -> None:
    """The real service method, not a stub: the failure it raises is one the route knows."""
    repo = _RecordingRepo()
    memory_service_inmem._postgres_repo = repo
    memory_service_inmem._consolidation_pipeline = ConsolidationPipeline()
    memory_service_inmem._settings = _settings(enable_auto_consolidation=True, enable_decay=True)
    user_id = str(uuid4())
    client = memory_api(user_id)
    base = "/api/v1/memory"
    session_id = client.post(f"{base}/session/start", json={"user_id": user_id}).json()["session_id"]
    for text in ("i enjoy synthetic gardening", "synthetic two", "synthetic three", "synthetic four"):
        assert client.post(f"{base}/session/message", json={
            "user_id": user_id, "session_id": session_id, "role": "user", "content": text}).status_code == 201
    repo.fail_on = failing
    response = client.request(
        verb, base + path.format(user_id=user_id),
        json=None if body is None else {"user_id": user_id, "session_id": session_id, **body})
    assert (response.status_code, response.json()) == (503, {"detail": "Memory store unavailable"})


def test_mvp_060_a_content_type_longer_than_its_column_is_a_client_error(memory_api) -> None:
    user_id = str(uuid4())
    client = memory_api(user_id)

    def _store(content_type: str) -> int:
        return client.post("/api/v1/memory/store", json={
            "user_id": user_id, "content": "synthetic", "content_type": content_type}).status_code

    assert (_store("x" * 30), _store("x" * 31)) == (201, 422)


# --- the repository: the migrated columns, through the codec -----------------------------------


def _insert_values(sql: str, args: tuple) -> dict:
    columns = [c.strip() for c in sql.split("(", 1)[1].split(")", 1)[0].split(",")]
    return dict(zip(columns, args, strict=True))


def _metadata(codec, values: dict, user_id) -> dict:
    assert isinstance(values["record_metadata"], str)  # the pool's JSONB codec makes it a JSON string
    return json.loads(codec.decrypt(values["record_metadata"], field="memory_records.record_metadata",
                                    owner_id=user_id))


async def test_mvp_060_insert_uses_migrated_columns_and_the_codec(recording_cpm, fake_codec) -> None:
    user_id = uuid4()
    record = MemoryRecord(user_id=user_id, session_id=uuid4(), content="synthetic sadness note",
                          metadata={"role": "user"})
    await PostgresRepository(codec=fake_codec).store_memory_record(record)
    values = _insert_values(*recording_cpm.connection.executed[0])
    assert "metadata" not in values
    assert values["encryption_key_id"] == "fake-k1"
    assert {"updated_at", "accessed_at", "is_safety_critical"} <= set(values)
    assert fake_codec.decrypt(values["content"], field="memory_records.content", owner_id=user_id) == "synthetic sadness note"
    assert _metadata(fake_codec, values, user_id) == {"role": "user"}


@pytest.mark.parametrize("safety_critical", [False, True])
async def test_mvp_060_insert_keeps_every_attribute_of_the_record(
        recording_cpm, fake_codec, safety_critical) -> None:
    record = MemoryRecord(
        user_id=uuid4(), session_id=uuid4(), tier="tier_4_episodic", content="synthetic", content_type="note",
        retention_category="permanent", importance_score=Decimal("0.9"), emotional_valence=Decimal("-0.25"),
        metadata={"at": datetime(2026, 1, 1, tzinfo=UTC)}, retention_strength=Decimal("0.75"),
        is_safety_critical=safety_critical)
    await PostgresRepository(codec=fake_codec).store_memory_record(record)
    values = _insert_values(*recording_cpm.connection.executed[0])
    assert _metadata(fake_codec, values, record.user_id) == {"at": "2026-01-01 00:00:00+00:00"}
    expected = {
        "id": record.record_id, "user_id": record.user_id, "session_id": record.session_id,
        "tier": "tier_4_episodic", "content_type": "note", "retention_category": "permanent",
        "importance_score": 0.9, "emotional_valence": -0.25, "retention_strength": 0.75,
        "is_safety_critical": safety_critical, "created_at": record.created_at,
        "accessed_at": record.accessed_at, "encryption_key_id": "fake-k1"}
    assert {name: values[name] for name in expected} == expected


async def test_mvp_060_summary_is_an_encrypted_upsert_on_the_session(recording_cpm, fake_codec) -> None:
    user_id, session_id = uuid4(), uuid4()
    session_date = datetime(2026, 1, 2, 3, 4, tzinfo=UTC)
    await PostgresRepository(codec=fake_codec).store_session_summary({
        "session_id": session_id, "user_id": user_id, "session_number": 3, "message_count": 4,
        "duration_minutes": 45, "session_date": session_date,
        "summary_text": "synthetic summary", "key_topics": [MARKER]})
    sql, args = recording_cpm.connection.executed[0]
    values = _insert_values(sql, args)
    assert fake_codec.decrypt(values["summary_text"], field="session_summaries.summary_text",
                              owner_id=user_id) == "synthetic summary"
    assert (values["session_id"], values["session_number"], values["message_count"]) == (session_id, 3, 4)
    assert values["encryption_key_id"] == "fake-k1"
    assert values["key_topics"] == [] and MARKER not in repr(args)  # nothing reads them, so none are kept
    assert (values["duration_minutes"], values["session_date"]) == (45, session_date)
    assert values["retention_strength"] == 1.0
    assert None not in (values["created_at"], values["updated_at"])
    assert sql.startswith("INSERT INTO session_summaries")
    updated = sql.split("ON CONFLICT (user_id, session_id) DO UPDATE SET ", 1)[1]
    # Every column of the new summary replaces the old one; the row keeps its identity.
    replaced = set(values) - {"id", "user_id", "session_id", "created_at"}
    assert {part.strip() for part in updated.split(",")} == {f"{name} = excluded.{name}" for name in replaced}
    assert set(values) == set(postgres_repo.session_summaries.c.keys())


async def test_mvp_060_a_summary_without_a_date_is_dated_now(recording_cpm, fake_codec) -> None:
    before = datetime.now(UTC)
    await PostgresRepository(codec=fake_codec).store_session_summary({
        "session_id": uuid4(), "user_id": uuid4(), "session_number": 1, "summary_text": "synthetic"})
    assert before <= _insert_values(*recording_cpm.connection.executed[0])["session_date"] <= datetime.now(UTC)


@pytest.mark.parametrize(("extra", "retention"), [({}, "long_term"), ({"retention": "permanent"}, "permanent")])
async def test_mvp_060_a_fact_is_an_encrypted_memory_record(recording_cpm, fake_codec, extra, retention) -> None:
    user_id, session_id, fact_id = uuid4(), uuid4(), uuid4()
    stored = await PostgresRepository(codec=fake_codec).store_user_fact({
        "fact_id": fact_id, "user_id": user_id, "category": MARKER, "content": f"{MARKER} fact",
        "importance": Decimal("0.7"), "source_session_id": session_id, "metadata": {"seen": 2}, **extra})
    sql, args = recording_cpm.connection.executed[0]
    values = _insert_values(sql, args)
    assert sql.startswith("INSERT INTO memory_records")
    assert (stored, values["id"]) == (fact_id, fact_id)
    assert (values["tier"], values["content_type"]) == ("tier_5_semantic", "fact")
    assert (values["retention_category"], values["importance_score"]) == (retention, 0.7)
    assert fake_codec.decrypt(values["content"], field="memory_records.content", owner_id=user_id) == f"{MARKER} fact"
    assert _metadata(fake_codec, values, user_id) == {
        "seen": 2, "category": MARKER, "source_session_id": str(session_id)}
    assert MARKER not in repr(args)


async def test_mvp_060_therapeutic_events_are_refused_before_any_sql(recording_cpm, fake_codec) -> None:
    with pytest.raises(NotImplementedError):
        await PostgresRepository(codec=fake_codec).store_therapeutic_event({"user_id": uuid4(), "title": MARKER})
    assert recording_cpm.connection.executed == []


async def test_mvp_060_erasure_covers_the_tables_that_exist(recording_cpm, fake_codec, monkeypatch) -> None:
    user_id = uuid4()
    record, statuses = recording_cpm.connection.execute, iter(["DELETE 5", "DELETE 2", "DELETE 1", "DELETE 3"])

    async def _execute(sql, *args) -> str:
        await record(sql, *args)
        return next(statuses)

    monkeypatch.setattr(recording_cpm.connection, "execute", _execute)
    with acting_as_user(user_id):  # refused otherwise (WS-17.11)
        counts = await PostgresRepository(codec=fake_codec).delete_user_data(user_id)
    executed = recording_cpm.connection.executed
    assert [sql.split(" WHERE ")[0].strip() for sql, _ in executed] == [
        "DELETE FROM memory_records", "DELETE FROM session_summaries",
        "DELETE FROM memory_user_profiles", "DELETE FROM therapeutic_events"]
    assert [args for _, args in executed] == [(user_id,)] * 4
    assert counts == (5, 2, 1, 3)  # what the erasure audit reports


@pytest.mark.parametrize("table", ["memory_records", "session_summaries"])
def test_mvp_060_the_tables_set_no_value_by_themselves(table) -> None:
    columns = getattr(postgres_repo, table).c
    assert [c.name for c in columns if c.default is not None] == []


LEGACY = {"configure_phi_encryption", "get_phi_encryptor", "FieldEncryptor", "create_field_encryptor"}


def test_cr10_repository_adopts_the_if13_codec_and_no_legacy_encryptor() -> None:
    src = Path(__file__).resolve().parents[1] / "src"
    repo_tree = ast.parse((src / "infrastructure" / "postgres_repo.py").read_text(encoding="utf-8"))
    assert "solace_security.phi_codec" in {n.module for n in ast.walk(repo_tree) if isinstance(n, ast.ImportFrom)}
    offenders = []
    for path in src.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
        names |= {getattr(n.func, "id", None) or getattr(n.func, "attr", None) for n in ast.walk(tree) if isinstance(n, ast.Call)}
        if names & LEGACY:
            offenders.append(path.name)
    assert offenders == []


# --- the composition: no durable storage is a refusal in strict, a warning elsewhere ------------


def _build(environment: str, *, pg_pool=None, phi_codec=None) -> MemoryService:
    runtime = SimpleNamespace(pg_pool=pg_pool, redis=None, phi_codec=phi_codec, event_plane=None)
    return memory_main.build_memory_service(
        runtime, memory_main.SETTINGS.model_copy(update={"environment": environment}))


def test_mvp_060_strict_build_without_the_codec_fails_instead_of_dropping_durability() -> None:
    with pytest.raises(StartupDependencyError):
        _build("staging", pg_pool=object())


@pytest.mark.parametrize(("own", "bare"), [("staging", "test"), ("production", "test"), ("development", "staging")])
@pytest.mark.parametrize("missing", ["postgres", "phi_codec"])
def test_mvp_060_strict_names_the_missing_component(monkeypatch, fake_codec, own, bare, missing) -> None:
    monkeypatch.setenv("ENVIRONMENT", bare)
    parts = {"pg_pool": None if missing == "postgres" else object(),
             "phi_codec": None if missing == "phi_codec" else fake_codec}
    with pytest.raises(StartupDependencyError) as exc_info:
        _build(own, **parts)
    assert exc_info.value.component == missing


@pytest.mark.parametrize("missing", ["postgres", "phi_codec"])
def test_mvp_060_dev_without_a_component_runs_in_memory_and_says_so(fake_codec, missing) -> None:
    parts = {"pg_pool": None if missing == "postgres" else object(),
             "phi_codec": None if missing == "phi_codec" else fake_codec}
    with capture_logs() as logs:
        service = _build("development", **parts)
    assert service._postgres_repo is None
    assert [e for e in logs if e["event"] == "memory_persistence_disabled"] == [
        {"event": "memory_persistence_disabled", "log_level": "warning", "missing": [missing]}]


@pytest.mark.parametrize("environment", ["development", "staging"])
def test_mvp_060_the_repository_gets_the_runtime_codec(fake_codec, environment) -> None:
    with capture_logs() as logs:
        service = _build(environment, pg_pool=object(), phi_codec=fake_codec)
    assert service._postgres_repo._codec is fake_codec
    assert "memory_persistence_disabled" not in {e["event"] for e in logs}
