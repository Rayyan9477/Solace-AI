"""MVP-071: after erasure no thread row or checkpoint row of the user remains; other users are untouched."""
from __future__ import annotations

import asyncio
import json
from uuid import UUID, uuid4

import pytest
import pytest_asyncio

from services.orchestrator_service.src.infrastructure.thread_registry import (
    PostgresThreadRegistry,
    build_orchestrator_erasure,
)
from services.orchestrator_service.src.langgraph import crisis_screen as cs
from services.orchestrator_service.src.langgraph import graph_builder as gb
from services.orchestrator_service.src.langgraph.checkpointer import create_checkpointer
from services.orchestrator_service.src.langgraph.graph_builder import (
    GraphBuilderSettings,
    OrchestratorGraphBuilder,
    TurnSettings,
)
from solace_common.request_context import acting_as_user, get_current_user_id
from solace_events.schemas import EventMetadata, UserDeletedKafkaEvent
from solace_events.service_plane import shutdown_service_event_plane, start_service_event_plane
from solace_infrastructure.database.connection_manager import ConnectionPoolManager
from solace_infrastructure.gdpr.consumer import erasure_group_id, register_user_erasure_consumer
from solace_security.phi_codec import get_phi_codec, reset_phi_codec

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]
SERVICE = "orchestrator-service"
TABLES = ("checkpoints", "checkpoint_blobs", "checkpoint_writes")


@pytest.fixture
def codec_env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # no .env file
    monkeypatch.setenv("ENCRYPTION_MASTER_KEY", "11" * 32)  # synthetic test key
    monkeypatch.setenv("ENCRYPTION_KEY_ID", "test-k1")
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", "22" * 16)
    reset_phi_codec()
    yield get_phi_codec()
    reset_phi_codec()


@pytest_asyncio.fixture(loop_scope="session")
async def graph(monkeypatch, pg_migrated, codec_env):
    """The graph on the durable checkpointer. ``graph.chat_started`` and ``graph.chat_may_end`` hold a turn in it."""
    cs.warm_up()

    async def chat(state):
        b.chat_started.set()
        await b.chat_may_end.wait()
        raise RuntimeError("synthetic")  # so that there are pending writes too

    async def noop(state):
        return {}

    async def memory(state):
        return {"conversation_context": "", "assembled_context": "", "memory_context": {}}

    nodes = {k: noop for k in ("diagnosis", "therapy", "personality", "safety", "assessment", "emotion")}
    monkeypatch.setattr(gb, "_import_agent_nodes", lambda: {**nodes, "chat": chat})
    monkeypatch.setattr(gb, "memory_retrieval_node", memory)
    monkeypatch.setattr(gb, "get_supervisor_llm_client", lambda: None)
    handle = await create_checkpointer(environment="production", conninfo=pg_migrated.dsn_app, codec=codec_env)
    b = OrchestratorGraphBuilder(GraphBuilderSettings(), checkpointer=handle.saver, turn_settings=TurnSettings())
    b.compile()
    b.chat_started, b.chat_may_end = asyncio.Event(), asyncio.Event()
    b.chat_may_end.set()
    yield b
    await handle.aclose()


@pytest_asyncio.fixture(loop_scope="session")
async def plane(pg_migrated, monkeypatch):
    """The event plane on the real outbox, with a broker in memory."""
    async def audit(event_type, **kwargs) -> None: ...  # its row has its own suite (WS-09.11)

    monkeypatch.setenv("EVENTS_ENABLED", "true")
    monkeypatch.setattr("solace_security.audit_runtime.audit", audit)
    async with ConnectionPoolManager.acquire() as conn:
        assert await conn.fetchval("SELECT current_user") == "solace_app"
    plane = await start_service_event_plane(SERVICE, pool=await ConnectionPoolManager.get_pool(), strict=False,
                                            use_mock=True)
    yield plane
    await shutdown_service_event_plane()


async def _turn(b, user, thread):
    await b.run_turn(user_id=user, thread_id=thread, session_id="s1", message="hello there friend", turn_id=uuid4(),
                     channel="rest")


async def _settled(b):
    async with asyncio.timeout(15):
        while b._steps or b._reply_saves:
            await asyncio.sleep(0.02)


async def _filled(b, registry, user, threads, without_row=()):
    for thread in threads:
        await registry.bind_or_verify(thread_id=thread, user_id=user, session_id="s1", channel="rest")
    for thread in (*threads, *without_row):
        await _turn(b, user, thread)
    await _settled(b)


async def _rows(pg, b, user, threads):
    """The rows of the user: in the registry, and in each checkpoint table."""
    keys = [b._key(user, thread) for thread in threads]
    counts = [await pg.superuser_fetch("SELECT count(*) AS n FROM orchestrator_threads WHERE user_id = $1", UUID(user))]
    counts += [await pg.superuser_fetch(f"SELECT count(*) AS n FROM {table} WHERE thread_id = ANY($1)", keys)  # noqa: S608
               for table in TABLES]
    return [row["n"] for [row] in counts]


async def _deliver(plane, user):
    event = UserDeletedKafkaEvent(user_id=UUID(user), metadata=EventMetadata(source_service="user-service"))
    consumer = plane._groups[erasure_group_id(SERVICE)].consumer
    await consumer._process_message("solace.users", 0, 0, json.dumps(event.to_dict()).encode())
    return event


async def _reports(pg, user):
    rows = await pg.superuser_fetch(
        "SELECT event_payload FROM event_outbox WHERE event_type = 'user.erasure.completed' AND "
        "event_payload->>'user_id' = $1 ORDER BY created_at", user)
    return [payload if isinstance(payload, dict) else json.loads(payload) for payload in (r["event_payload"] for r in rows)]


async def test_mvp_071_user_threads_and_checkpoints_are_gone(graph, plane, pg_migrated):
    registry = PostgresThreadRegistry()
    a, other, lost = str(uuid4()), str(uuid4()), str(uuid4())
    mine, theirs = [str(uuid4()), f"{a}:s1"], [str(uuid4())]
    await _filled(graph, registry, a, mine, without_row=[lost])  # the registry was down for that turn
    await _filled(graph, registry, other, theirs)
    before = await _rows(pg_migrated, graph, other, theirs)
    assert all(before) and all(await _rows(pg_migrated, graph, a, [lost]))
    register_user_erasure_consumer(
        plane, service_name=SERVICE, erasure=build_orchestrator_erasure(registry=registry, graph_builder=graph))
    event = await _deliver(plane, a)
    assert await _rows(pg_migrated, graph, a, [*mine, lost]) == [0, 0, 0, 0]
    assert await _rows(pg_migrated, graph, other, theirs) == before
    assert get_current_user_id() is None
    await _deliver(plane, a)  # WS-14.F3 publishes it again
    first, second = await _reports(pg_migrated, a)
    assert first["erasure_request_id"] == str(event.metadata.correlation_id)
    assert (first["stores"]["orchestrator_checkpoints"], first["stores"]["orchestrator_threads"]) == (3, 2)
    assert (second["stores"]["orchestrator_checkpoints"], second["stores"]["orchestrator_threads"]) == (0, 0)


async def test_mvp_071_a_failed_deletion_keeps_the_rows_and_the_next_attempt_finishes(
        graph, plane, pg_migrated, monkeypatch):
    registry, a, saver, tries = PostgresThreadRegistry(), str(uuid4()), graph.get_checkpointer(), []
    threads = [str(uuid4()) for _ in range(3)]
    await _filled(graph, registry, a, threads)
    delete, rows_kept = saver.adelete_thread, []

    async def fails_on_the_second(key):
        if len(tries) > 1:
            rows_kept.append((await _rows(pg_migrated, graph, a, threads))[0])
        tries.append(key)
        if len(tries) == 2:
            raise ConnectionError("synthetic")
        await delete(key)

    monkeypatch.setattr(saver, "adelete_thread", fails_on_the_second)
    register_user_erasure_consumer(
        plane, service_name=SERVICE, erasure=build_orchestrator_erasure(registry=registry, graph_builder=graph))
    await _deliver(plane, a)  # the consumer tries again by itself
    assert len(tries) == 4 and rows_kept == [3, 3]
    assert await _rows(pg_migrated, graph, a, threads) == [0, 0, 0, 0]
    [report] = await _reports(pg_migrated, a)
    assert (report["stores"]["orchestrator_checkpoints"], report["stores"]["orchestrator_threads"]) == (2, 3)


async def test_mvp_071_the_turn_that_runs_during_the_erasure_does_not_come_back(graph, pg_migrated):
    registry, a, running = PostgresThreadRegistry(), str(uuid4()), str(uuid4())
    threads = [str(uuid4()), running]
    await _filled(graph, registry, a, threads)
    graph.chat_started.clear()
    graph.chat_may_end.clear()
    turn = asyncio.create_task(_turn(graph, a, running))
    await asyncio.wait_for(graph.chat_started.wait(), 15)
    with acting_as_user(a):
        erasure = asyncio.create_task(
            build_orchestrator_erasure(registry=registry, graph_builder=graph).erase(a))
    await asyncio.sleep(0.2)
    assert not erasure.done()
    graph.chat_may_end.set()
    await turn
    assert (await erasure).deleted == {"orchestrator_checkpoints": 2, "orchestrator_threads": 2}
    await _settled(graph)
    assert await _rows(pg_migrated, graph, a, threads) == [0, 0, 0, 0]
