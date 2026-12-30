"""MVP-062: memory erasure can complete, leaves nothing in process and runs from user.deleted (WS-17.11)."""
from __future__ import annotations

import asyncio
import json
import logging
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
import structlog
from fakeredis import FakeServer
from fakeredis.aioredis import FakeRedis
from fastapi import FastAPI
from fastapi.testclient import TestClient
from structlog.testing import capture_logs

from services.memory_service.src import main as memory_main
from services.memory_service.src.domain.models import MemoryServiceSettings
from services.memory_service.src.domain.service import MemoryService
from services.memory_service.src.infrastructure import postgres_repo
from services.memory_service.src.infrastructure.redis_cache import RedisCache, RedisSettings
from services.memory_service.src.infrastructure.weaviate_repo import (
    CollectionName,
    VectorRecord,
    WeaviateRepository,
    WeaviateSettings,
)
from solace_clinical.lexicon import load_lexicon
from solace_common.request_context import acting_as_user, get_current_user_id
from solace_events.errors import RetryableEventError
from solace_events.schemas import EventMetadata, UserDeletedKafkaEvent
from solace_infrastructure.gdpr import ErasureIncomplete
from solace_testing.contracts import load_event_contracts, verify_event_producer

EVENTS = Path(__file__).resolve().parents[3] / "tests" / "contracts" / "events"
SETTINGS = MemoryServiceSettings(enable_auto_consolidation=False, enable_decay=False)
MARKER = "SYNTHETIC-PHI-MARKER"
TIERS = ("_tier_2_working", "_tier_3_session", "_tier_4_episodic", "_tier_5_semantic")


class _RaisingPostgres:
    async def delete_user_data(self, user_id):
        raise RuntimeError("db unavailable")


class _FakePostgres:
    async def delete_user_data(self, user_id):
        return (1, 0, 0, 0)


class _FakeRedis:
    async def delete_user_cache(self, user_id):
        return 2


class _Rows:
    """A Postgres stand-in that holds rows. The method named ``held`` waits for ``gate`` before it does its work."""

    def __init__(self, held: str = "") -> None:
        self.rows: list[tuple[UUID, str]] = []
        self.held, self.entered, self.gate = held, asyncio.Event(), asyncio.Event()

    async def _pass(self, name: str) -> None:
        if name == self.held:
            self.entered.set()
            await self.gate.wait()

    async def store_memory_record(self, record) -> None:
        await self._pass("store_memory_record")
        self.rows.append((record.user_id, record.content))

    async def delete_user_data(self, user_id):
        await self._pass("delete_user_data")
        kept = [row for row in self.rows if row[0] != user_id]
        count, self.rows = len(self.rows) - len(kept), kept
        return (count, 0, 0, 0)


class _Plane:
    """An event plane that records the subscription and the published events."""

    def __init__(self) -> None:
        self.handler, self.published = None, []

    def subscribe(self, topic, event_types, handler, *, group_id, max_attempts=5) -> None:
        assert (topic, list(event_types), group_id) == (
            "solace.users", ["user.deleted"], "solace-group-erasure-memory-service")
        self.handler = handler

    async def publish(self, event, *, conn=None) -> None:
        self.published.append(event)


@pytest.fixture(scope="module", autouse=True)
def _lexicon() -> None:
    """The first load takes many seconds of CPU: here, not inside a test that waits a few seconds."""
    load_lexicon()


@pytest.fixture
def lifespan_app() -> Iterator[FastAPI]:
    """The app of the service. Its lifespan replaces the process's logging set-up; later tests get theirs back."""
    root, configured, config = logging.getLogger(), structlog.is_configured(), structlog.get_config()
    handlers, level = list(root.handlers), root.level
    yield memory_main.app
    root.handlers[:] = handlers
    root.setLevel(level)
    structlog.reset_defaults()
    if configured:
        structlog.configure(**config)


@pytest.fixture
def plane(monkeypatch) -> _Plane:
    async def _no_events(user_id) -> int:
        return 0

    async def _audit(event_type, **kwargs) -> None: ...

    monkeypatch.setattr("solace_infrastructure.gdpr.consumer.erase_user_events", _no_events)
    monkeypatch.setattr("solace_security.audit_runtime.audit", _audit)
    return _Plane()


@pytest.fixture
async def client() -> FakeRedis:
    return FakeRedis(server=FakeServer(), decode_responses=True)


@pytest.fixture
async def cache(client, fake_codec) -> RedisCache:
    cache = RedisCache(RedisSettings(key_prefix="solace:memory:"), client=client, codec=fake_codec)
    await cache.initialize()
    return cache


def _deleted(user_id: UUID) -> UserDeletedKafkaEvent:
    return UserDeletedKafkaEvent(user_id=user_id, reason="user_request",
                                 metadata=EventMetadata(correlation_id=uuid4(), source_service="user-service"))


async def _say(service: MemoryService, user_id: UUID, session_id: UUID, text: str = "synthetic note"):
    return await service.add_message(user_id=user_id, session_id=session_id, role="user", content=text,
                                     emotion_detected=None, importance_override=None, metadata={})


async def _session(service: MemoryService, user_id: UUID) -> UUID:
    """A session with one message, and something of the user in every place the process keeps it."""
    session_id = (await service.start_session(user_id, "therapy", {})).session_id
    await _say(service, user_id, session_id)
    for tier in ("tier_1_input", "tier_4_episodic", "tier_5_semantic"):
        service._store_to_tier(service._tier_2_working[user_id][0], tier)
    return session_id


def _in_process(service: MemoryService, user_id: UUID) -> list[str]:
    """The names of the process's own places that still hold something of the user."""
    places = ("_tier_1_input", *TIERS, "_user_session_counts", "_user_profiles")
    kept = [name for name in places if user_id in getattr(service, name)]
    return kept + [str(s.session_id) for s in service._active_sessions.values() if s.user_id == user_id]


async def _settle() -> None:
    for _ in range(50):
        await asyncio.sleep(0)


# --- what the process holds ----------------------------------------------------------------------------------------


async def test_mvp_062_in_process_state_is_purged_even_when_a_store_fails() -> None:
    service = MemoryService(settings=SETTINGS, postgres_repo=_RaisingPostgres())
    user_id = uuid4()
    service._tier_3_session[user_id] = ["seed"]
    service._user_profiles[user_id] = {"facts": {"k": "v"}}
    with pytest.raises(ErasureIncomplete):
        await service.delete_user_data(user_id=user_id)
    assert user_id not in service._tier_3_session and user_id not in service._user_profiles


async def test_mvp_062_the_purge_covers_every_place_of_one_user_and_can_be_repeated() -> None:
    service, user_id, other = MemoryService(settings=SETTINGS), uuid4(), uuid4()
    for each in (user_id, other):
        await _session(service, each)
    before = _in_process(service, other)
    assert len(before) == len(_in_process(service, user_id)) == 8
    await service.purge_user_state(user_id)
    await service.purge_user_state(user_id)
    assert (_in_process(service, user_id), _in_process(service, other)) == ([], before)


async def test_mvp_062_the_purge_waits_for_a_write_in_flight_but_drops_the_rest_at_once() -> None:
    rows = _Rows()
    service, user_id = MemoryService(settings=SETTINGS, postgres_repo=rows), uuid4()
    service._store_to_tier(SimpleNamespace(user_id=user_id, created_at=0), "tier_5_semantic")
    rows.held = "store_memory_record"
    writer = asyncio.create_task(_say(service, user_id, uuid4()))
    await asyncio.wait_for(rows.entered.wait(), 5)
    purge = asyncio.create_task(service.purge_user_state(user_id))
    await _settle()
    assert not purge.done() and _in_process(service, user_id) == []  # a store that hangs keeps no old text alive
    rows.gate.set()
    await asyncio.wait_for(asyncio.gather(writer, purge), 5)
    assert _in_process(service, user_id) == []


# --- user.deleted --------------------------------------------------------------------------------------------------


def test_mvp_062_lifespan_wiring_registers_the_erasure_consumer(monkeypatch) -> None:
    captured = {}

    def _capture(plane, *, service_name, erasure, purge_caches=None):
        captured.update(plane=plane, service_name=service_name, stores=erasure.store_names, purge=purge_caches)

    monkeypatch.setattr("solace_infrastructure.gdpr.consumer.register_user_erasure_consumer", _capture)
    service = MemoryService(settings=SETTINGS, postgres_repo=_FakePostgres(), redis_cache=_FakeRedis())
    plane = object()
    memory_main.register_memory_erasure(plane, service)
    assert captured["plane"] is plane and captured["service_name"] == "memory-service"
    assert captured["stores"] == ("memory_postgres", "memory_redis")
    assert captured["purge"] == service.purge_user_state


def test_mvp_062_the_lifespan_registers_the_consumer_and_then_watches_it(monkeypatch, lifespan_app) -> None:
    calls: list = []
    monkeypatch.delenv("WEAVIATE_ENABLED", raising=False)
    monkeypatch.setattr("solace_infrastructure.gdpr.consumer.register_user_erasure_consumer",
                        lambda plane, **kwargs: calls.append((plane, kwargs["service_name"])))
    monkeypatch.setattr("solace_infrastructure.gdpr.consumer.watch_late_consumer",
                        lambda runtime, group_id: calls.append((runtime, group_id)))
    with TestClient(lifespan_app):
        runtime = lifespan_app.state.runtime
        plane = runtime.event_plane
    assert plane is not None
    assert calls == [(plane, "memory-service"), (runtime, "solace-group-erasure-memory-service")]


async def test_mvp_062_user_deleted_erases_every_store_as_the_user_and_reports_the_counts(
        plane, cache, client) -> None:
    acted_as: list = []

    class _AsUser(_Rows):
        async def delete_user_data(self, user_id):
            acted_as.append(get_current_user_id())
            return await super().delete_user_data(user_id)

    rows = _AsUser()
    service = MemoryService(settings=SETTINGS, postgres_repo=rows, redis_cache=cache)
    service._get_previous_session_summary = _nothing
    rows.get_max_session_number = _nothing
    user_id, other = uuid4(), uuid4()
    for each in (user_id, other):
        await _session(service, each)
    theirs = [key for key in await client.keys("*") if str(other) in key]
    memory_main.register_memory_erasure(plane, service)
    await plane.handler(_deleted(user_id))
    assert acted_as == [str(user_id)]
    assert [owner for owner, _ in rows.rows] == [other] and _in_process(service, user_id) == []
    keys = await client.keys("*")
    assert [key for key in keys if str(user_id) in key] == [] and len(keys) == 3
    assert [key for key in keys if str(other) in key] == theirs != []
    [report] = plane.published
    assert (report.user_id, report.service_name) == (user_id, "memory-service")
    # The working memory, the session and the pointer to it.
    assert report.stores == {"memory_postgres": 1, "memory_redis": 3, "event_tables": 0}
    [contract] = load_event_contracts(EVENTS / "memory__user")  # MVP-357: what user-service is promised
    assert verify_event_producer(contract, report) == []
    assert set(report.stores) == set(contract.example["stores"])


async def _nothing(user_id) -> None: ...


async def test_mvp_062_a_failed_store_leaves_nothing_in_process_and_is_not_reported(plane, cache, client) -> None:
    class _Down(_Rows):
        async def delete_user_data(self, user_id):
            raise RuntimeError(MARKER)

    service, user_id = MemoryService(settings=SETTINGS, postgres_repo=_Down(), redis_cache=cache), uuid4()
    await _say(service, user_id, uuid4())
    memory_main.register_memory_erasure(plane, service)
    with capture_logs() as logs, pytest.raises(RetryableEventError, match="memory_postgres$"):
        await plane.handler(_deleted(user_id))
    assert plane.published == [] and _in_process(service, user_id) == [] and await client.keys("*") == []
    assert MARKER not in repr(logs)


@pytest.mark.parametrize(("down", "failed"), [
    (("redis",), ["memory_redis"]),
    (("pg_pool",), ["memory_postgres"]),
    (("phi_codec",), ["memory_postgres"]),
    (("pg_pool", "redis"), ["memory_postgres", "memory_redis"]),
], ids=["redis", "postgres", "phi_codec", "both"])
async def test_mvp_062_a_store_that_did_not_start_fails_the_erasure(
        plane, client, fake_codec, monkeypatch, down, failed) -> None:
    """Outside strict the service starts without it. It can hold data of an earlier run, so nothing is complete."""
    monkeypatch.delenv("WEAVIATE_ENABLED", raising=False)
    started = {"pg_pool": object(), "redis": client, "phi_codec": fake_codec} | dict.fromkeys(down)
    service = memory_main.build_memory_service(SimpleNamespace(**started), memory_main.SETTINGS)
    rows, user_id = _Rows(), uuid4()
    if service._postgres_repo is not None:
        service._postgres_repo = rows
    rows.rows.append((user_id, "synthetic note"))
    earlier = f"solace:memory:working:{user_id}:{uuid4()}"
    await client.set(earlier, "{}")
    await _say(service, user_id, uuid4())
    memory_main.register_memory_erasure(plane, service)
    with pytest.raises(RetryableEventError, match=f"incomplete in memory-service: {', '.join(failed)}$"):
        await plane.handler(_deleted(user_id))
    assert plane.published == [] and _in_process(service, user_id) == []
    # The store that did start is erased all the same.
    assert (await client.exists(earlier), len(rows.rows)) == (
        int("memory_redis" in failed), int("memory_postgres" in failed))
    with pytest.raises(ErasureIncomplete) as exc_info:
        await service.delete_user_data(user_id)
    assert exc_info.value.failed == dict.fromkeys(failed, "StoreNotStartedError")


def test_mvp_062_the_running_service_erases_or_fails_every_store_it_uses(monkeypatch, lifespan_app) -> None:
    """Whichever of them this machine has: a store that did not start is not left out."""
    monkeypatch.delenv("WEAVIATE_ENABLED", raising=False)
    with TestClient(lifespan_app):
        names = lifespan_app.state.memory_service.build_erasure().store_names
    assert sorted(names) == ["memory_postgres", "memory_redis"]


@pytest.mark.parametrize("direct", [False, True], ids=["user.deleted", "delete_route"])
async def test_mvp_062_a_message_sent_during_the_erasure_brings_nothing_back(plane, cache, client, direct) -> None:
    """The last 20 messages go back to Redis with each new one, so an old text must not wait in the process."""
    rows = _Rows()
    service, user_id, session_id = MemoryService(settings=SETTINGS, postgres_repo=rows, redis_cache=cache), uuid4(), uuid4()
    await _say(service, user_id, session_id, "text from before")
    rows.held = "delete_user_data"
    memory_main.register_memory_erasure(plane, service)
    erasure = asyncio.create_task(
        service.delete_user_data(user_id) if direct else plane.handler(_deleted(user_id)))
    await asyncio.wait_for(rows.entered.wait(), 5)
    writer = asyncio.create_task(_say(service, user_id, session_id, "text from during"))
    await _settle()
    assert not writer.done()
    rows.gate.set()
    await asyncio.wait_for(asyncio.gather(erasure, writer), 5)
    assert writer.result().working_memory_updated is False
    assert rows.rows == [] and _in_process(service, user_id) == [] and await client.keys("*") == []


async def test_mvp_062_a_store_that_hangs_does_not_keep_the_next_one_from_its_turn(
        plane, cache, client, monkeypatch) -> None:
    """The cleanup of a cancelled query hangs with its server: the erasure lets go of the user's gate all the same."""
    released = asyncio.Event()

    class _Hung(_Rows):
        async def delete_user_data(self, user_id):
            try:
                await released.wait()
            finally:
                await released.wait()

    monkeypatch.setattr("solace_infrastructure.gdpr.consumer.ERASE_BUDGET_SECONDS", 0.8)
    service, user_id = MemoryService(settings=SETTINGS, postgres_repo=_Hung(), redis_cache=cache), uuid4()
    await _say(service, user_id, uuid4())
    memory_main.register_memory_erasure(plane, service)
    try:
        with pytest.raises(RetryableEventError, match="incomplete in memory-service: memory_postgres$"):
            await plane.handler(_deleted(user_id))
        assert await client.keys("*") == [] and _in_process(service, user_id) == []
        await asyncio.wait_for(_say(service, user_id, uuid4()), 5)  # the gate is free
    finally:
        released.set()
        await _settle()


async def test_mvp_062_the_delete_route_does_not_wait_for_a_hung_store_for_ever(cache, client, monkeypatch) -> None:
    monkeypatch.setattr("services.memory_service.src.domain.erasure.STORE_TIMEOUT_SECONDS", 0.05)
    service, user_id = MemoryService(settings=SETTINGS, postgres_repo=_Rows("delete_user_data"), redis_cache=cache), uuid4()
    await _say(service, user_id, uuid4())
    with pytest.raises(ErasureIncomplete) as exc_info:
        await asyncio.wait_for(service.delete_user_data(user_id), 5)
    assert exc_info.value.failed == {"memory_postgres": "TimeoutError"}
    assert await client.keys("*") == []


async def test_mvp_062_two_erasures_of_one_user_run_one_after_the_other(cache) -> None:
    running = Counter()

    class _Counting(_Rows):
        async def delete_user_data(self, user_id):
            running["now"] += 1
            running["most"] = max(running["most"], running["now"])
            await _settle()
            running["now"] -= 1
            return (0, 0, 0, 0)

    service, user_id = MemoryService(settings=SETTINGS, postgres_repo=_Counting(), redis_cache=cache), uuid4()
    erasure = service.build_erasure()
    await asyncio.wait_for(asyncio.gather(
        erasure.erase(str(user_id)), erasure.erase(str(user_id)), service.delete_user_data(user_id)), 5)
    assert running["most"] == 1 and len(service._user_gates) == 0


# --- Postgres ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("acting", [None, str(uuid4())], ids=["nobody", "somebody_else"])
async def test_mvp_062_postgres_refuses_to_erase_in_another_users_name(recording_cpm, fake_codec, acting) -> None:
    """Row level security would hide the rows, so the DELETE would remove none and look like a success."""
    repo = postgres_repo.PostgresRepository(codec=fake_codec)
    with acting_as_user(acting), pytest.raises(RuntimeError, match="as that user"):
        await repo.delete_user_data(uuid4())
    assert recording_cpm.connection.executed == []


def test_mvp_062_no_table_object_names_a_table_that_does_not_exist() -> None:
    assert set(postgres_repo.metadata.tables) == {
        "memory_records", "session_summaries", "memory_user_profiles", "therapeutic_events"}


# --- Redis ---------------------------------------------------------------------------------------------------------


async def test_mvp_062_redis_erase_without_a_client_fails_loud() -> None:
    with pytest.raises(RuntimeError):
        await RedisCache(RedisSettings()).delete_user_cache(uuid4())


async def test_mvp_062_redis_erase_uses_a_client_that_was_never_pinged(client) -> None:
    user_id = uuid4()
    await client.set(f"solace:memory:session_count:{user_id}", "3")
    assert await RedisCache(RedisSettings(), client=client).delete_user_cache(user_id) == 1
    assert await client.keys("*") == []


@pytest.mark.parametrize("unreadable", ["user_session", "session"])
async def test_mvp_062_an_entry_that_cannot_be_read_fails_the_redis_erase(client, cache, monkeypatch, unreadable) -> None:
    """It may be the user's: to skip it would report an erasure that did not happen."""
    user_id = uuid4()
    await client.set(f"solace:memory:session:{uuid4()}", json.dumps({"user_id": str(user_id)}))
    read, read_many = client.get, client.mget

    async def _get(key):
        if key.startswith(f"solace:memory:{unreadable}:"):
            raise ConnectionError(MARKER)
        return await read(key)

    async def _mget(keys):  # the session entries are read in batches
        if any(key.startswith(f"solace:memory:{unreadable}:") for key in keys):
            raise ConnectionError(MARKER)
        return await read_many(keys)

    monkeypatch.setattr(client, "get", _get)
    monkeypatch.setattr(client, "mget", _mget)
    with capture_logs() as logs, pytest.raises(ConnectionError):
        await cache.delete_user_cache(user_id)
    assert MARKER not in repr(logs)


async def test_mvp_062_a_session_entry_that_is_not_json_does_not_stop_the_redis_erase(client, cache) -> None:
    user_id, session_id = uuid4(), uuid4()
    await client.set(f"solace:memory:session:{uuid4()}", "not json")
    await client.set(f"solace:memory:session:{session_id}", json.dumps({"user_id": str(user_id)}))
    assert await cache.delete_user_cache(user_id) == 1
    assert len(await client.keys("*")) == 1


# --- Weaviate ------------------------------------------------------------------------------------------------------


class _Collection:
    """A collection of the vector store: how many objects each user has. One DELETE removes ``limit`` at most."""

    def __init__(self, held: dict[str, int], *, limit: int = 10_000, undeletable: int = 0) -> None:
        self.data, self.held, self.limit, self.undeletable = self, held, limit, undeletable

    def delete_many(self, *, where):
        assert (where.target, str(where.operator.value)) == ("user_id", "Equal")
        found = self.held.get(where.value, 0)
        gone = max(0, min(found, self.limit) - self.undeletable)
        self.held[where.value] = found - gone
        return SimpleNamespace(matches=found, successful=gone, failed=min(found, self.limit) - gone)


class _WeaviateClient:
    def __init__(self, **collection) -> None:
        self.closed, self.collections = 0, self
        self.held = {name.value: Counter() for name in CollectionName}
        self._options = collection

    def exists(self, name: str) -> bool:
        return True

    def get(self, name: str) -> _Collection:
        return _Collection(self.held[name], **self._options)

    def close(self) -> None:
        self.closed += 1


def _connecting(monkeypatch, *answers) -> list:
    """``weaviate.connect_to_local`` gives these answers in turn; returns the list of its calls."""
    import weaviate

    calls, left = [], list(answers)

    def _connect(**kwargs):
        calls.append(kwargs)
        answer = left.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(weaviate, "connect_to_local", _connect)
    return calls


def _vectors() -> WeaviateRepository:
    return WeaviateRepository(WeaviateSettings(enabled=True, _env_file=None))


async def test_mvp_062_weaviate_initialize_failure_is_loud(monkeypatch) -> None:
    import weaviate

    def _refuse(**kwargs):
        raise ConnectionError("weaviate refused")

    monkeypatch.setattr(weaviate, "connect_to_local", _refuse)
    with pytest.raises(Exception) as exc_info:
        await WeaviateRepository(WeaviateSettings(enabled=True)).initialize()
    assert type(exc_info.value).__name__ == "WeaviateUnavailableError"


async def test_mvp_062_collections_that_cannot_be_prepared_fail_the_start_and_close_the_client(monkeypatch) -> None:
    client, repo = _WeaviateClient(), _vectors()

    def _no_answer(name):
        raise ConnectionError(MARKER)

    client.exists = _no_answer
    _connecting(monkeypatch, client)
    with capture_logs() as logs, pytest.raises(RuntimeError) as exc_info:
        await repo.initialize()
    assert (repo.is_initialized(), client.closed) == (False, 1)
    assert MARKER not in repr(logs) + str(exc_info.value)


async def test_mvp_062_the_vector_erase_connects_when_the_start_could_not(monkeypatch) -> None:
    client, repo, user_id = _WeaviateClient(), _vectors(), uuid4()
    client.held["ConversationMemory"][str(user_id)] = 2
    calls = _connecting(monkeypatch, ConnectionError(MARKER), ConnectionError(MARKER), client)
    with pytest.raises(RuntimeError):
        await repo.initialize()
    with capture_logs() as logs, pytest.raises(RuntimeError) as exc_info:
        await repo.delete_user_data(user_id)
    assert len(calls) == 2 and MARKER not in repr(logs) + str(exc_info.value)
    assert await repo.delete_user_data(user_id) == 2
    assert len(calls) == 3


async def test_mvp_062_two_vector_erasures_at_once_open_one_connection(monkeypatch) -> None:
    calls, repo = _connecting(monkeypatch, _WeaviateClient(), _WeaviateClient()), _vectors()
    await asyncio.gather(repo.delete_user_data(uuid4()), repo.delete_user_data(uuid4()))
    assert len(calls) == 1


async def test_mvp_062_the_vector_erase_goes_on_until_nothing_matches_and_counts_the_vectors(monkeypatch) -> None:
    """Weaviate removes a limited number of objects per DELETE (10000 by default) and reports it as a success."""
    client, repo, user_id, other = _WeaviateClient(limit=2), _vectors(), uuid4(), uuid4()
    client.held["ConversationMemory"].update({str(user_id): 5, str(other): 3})
    client.held["CrisisEvent"][str(user_id)] = 1
    _connecting(monkeypatch, client)
    assert await repo.delete_user_data(user_id) == 6
    assert sum(held[str(user_id)] for held in client.held.values()) == 0
    assert client.held["ConversationMemory"][str(other)] == 3


async def test_mvp_062_vectors_that_weaviate_could_not_delete_fail_the_erase(monkeypatch) -> None:
    client, repo, user_id = _WeaviateClient(undeletable=1), _vectors(), uuid4()
    client.held["SessionSummary"][str(user_id)] = 3
    client.held["UserFact"][str(user_id)] = 0
    _connecting(monkeypatch, client)
    with pytest.raises(RuntimeError, match="SessionSummary") as exc_info:
        await asyncio.wait_for(repo.delete_user_data(user_id), 5)
    assert "UserFact" not in str(exc_info.value)


async def test_mvp_062_a_failed_vector_erase_names_the_collection_and_not_the_error_text(monkeypatch) -> None:
    client, repo = _WeaviateClient(), _vectors()
    _connecting(monkeypatch, client)
    await repo.initialize()

    def _refuse(name):
        raise ConnectionError(MARKER)

    client.get = _refuse
    with capture_logs() as logs, pytest.raises(RuntimeError) as exc_info:
        await repo.delete_user_data(uuid4())
    assert "ConversationMemory: ConnectionError" in str(exc_info.value)
    assert MARKER not in repr(logs) + str(exc_info.value)


@pytest.mark.parametrize("bare", ["staging", "test"])
async def test_mvp_062_a_weaviate_that_is_down_stops_a_strict_start_and_logs_no_text(monkeypatch, bare) -> None:
    monkeypatch.setenv("ENVIRONMENT", bare)
    monkeypatch.delenv("MEMORY_ENVIRONMENT", raising=False)
    _connecting(monkeypatch, ConnectionError(MARKER))
    service = MemoryService(settings=SETTINGS, weaviate_repo=_vectors())
    with capture_logs() as logs:
        if bare == "staging":
            with pytest.raises(RuntimeError, match="Weaviate"):
                await service.initialize()
        else:
            await service.initialize()
    assert service._initialized is (bare == "test")
    assert "weaviate_init_failed" in repr(logs) and MARKER not in repr(logs)


async def test_mvp_062_no_text_is_sent_for_an_embedding_that_no_store_can_take(monkeypatch) -> None:
    """The repository stays registered for the erasure; no text goes to a store that is down."""
    embedded: list[str] = []
    service, repo = MemoryService(settings=SETTINGS), _vectors()
    service._weaviate_repo = repo

    async def _store(record: VectorRecord) -> None:
        embedded.append(record.content)

    monkeypatch.setattr(repo, "store_vector", _store)
    stored = {"user_id": uuid4(), "session_id": None, "content_type": "message", "tier": "tier_3_session",
              "retention_category": "medium_term", "importance_score": 0.5, "metadata": {}}
    await service.store_memory(content="while it is down", **stored)
    assert embedded == []
    _connecting(monkeypatch, _WeaviateClient())
    await repo.initialize()
    await service.store_memory(content="once it is back", **stored)
    assert embedded == ["once it is back"]


async def test_mvp_062_the_weaviate_check_asks_the_server(monkeypatch) -> None:
    client, repo = _WeaviateClient(), _vectors()
    assert await repo.health_check() is False
    _connecting(monkeypatch, client)
    await repo.initialize()
    assert await repo.health_check() is True

    def _gone(name):
        raise ConnectionError(MARKER)

    client.exists = _gone
    with capture_logs() as logs:
        assert await repo.health_check() is False
    assert MARKER not in repr(logs)


@pytest.mark.parametrize("up", [True, False])
def test_mvp_062_ready_shows_an_enabled_weaviate_that_cannot_be_erased(monkeypatch, lifespan_app, up) -> None:
    monkeypatch.setenv("WEAVIATE_ENABLED", "true")
    _connecting(monkeypatch, _WeaviateClient() if up else ConnectionError(MARKER))
    with TestClient(lifespan_app) as client:
        check = client.get("/ready").json()["checks"]["weaviate"]
        assert lifespan_app.state.memory_service.build_erasure().store_names[-1] == "memory_weaviate"
    assert (check["ok"], check["critical"]) == (up, True)


def test_mvp_062_a_vector_belongs_to_the_user_that_the_erase_looks_for() -> None:
    """``delete_user_data`` finds a vector by the property that ``store_vector`` writes."""
    record = VectorRecord()
    stored: dict = {}
    repo = _vectors()
    repo._initialized = True
    repo._collections[record.collection] = SimpleNamespace(
        data=SimpleNamespace(insert=lambda **kwargs: stored.update(kwargs["properties"])))
    asyncio.run(repo.store_vector(record))
    assert stored["user_id"] == str(record.user_id)
