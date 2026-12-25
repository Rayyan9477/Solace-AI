"""MVP-071: the orchestrator erases a deleted user's threads and checkpoints, checkpoints first."""
from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from structlog.testing import capture_logs

from services.orchestrator_service.src import main
from services.orchestrator_service.src.agents import chat_agent
from services.orchestrator_service.src.events import (
    CrisisPublishRetrier,
    build_crisis_detected_event,
)
from services.orchestrator_service.src.infrastructure import thread_registry as tr
from services.orchestrator_service.src.infrastructure.thread_registry import (
    InMemoryThreadRegistry,
    build_orchestrator_erasure,
)
from services.orchestrator_service.src.langgraph import supervisor
from services.orchestrator_service.src.replay_buffer import InMemoryReplayBufferStore
from services.orchestrator_service.tests.test_ws10_f1_checkpoint_keys import _builder, _turn
from solace_events.schemas import EventMetadata, UserDeletedKafkaEvent
from solace_events.service_plane import shutdown_service_event_plane, start_service_event_plane
from solace_infrastructure.gdpr.consumer import erasure_group_id
from solace_infrastructure.gdpr.erasure import ErasureIncomplete
from solace_infrastructure.runtime.bootstrap import ServiceRuntime, stop_service_runtime
from solace_testing.contracts import load_event_contracts, verify_event_producer

USER, OTHER = "8a3f0d4e-0000-4000-8000-000000000001", "8a3f0d4e-0000-4000-8000-000000000002"
THREADS = ("7b4ead1d-0000-4000-8000-000000000001", f"{USER}:s1")
SERVICE = "orchestrator-service"
GROUP = erasure_group_id(SERVICE)
STORES = ("orchestrator_checkpoints", "orchestrator_threads")
EVENTS = Path(__file__).resolve().parents[3] / "tests" / "contracts" / "events"


class FakeBuilder:
    """Holds the checkpoints of ``threads`` by user, as the graph builder finds them: without a registry."""

    def __init__(self, threads=None, fail=False, log=None):
        self.threads, self.fail = dict(threads or {}), fail
        self.log = [] if log is None else log

    async def delete_user_checkpoints(self, user_id):
        self.log.append("delete")
        if self.fail:
            raise RuntimeError("db down")
        return len(self.threads.pop(str(user_id), ()))


class FakeSockets:
    """What ``WsLimiter.close_user`` does: the open sockets by user."""

    def __init__(self, log=None, error=None):
        self.open = {USER: 2, OTHER: 1}
        self.log, self.error = [] if log is None else log, error

    async def close_user(self, user_id):
        self.log.append("close")
        if self.error == "hangs":
            await asyncio.sleep(60)
        if self.error:
            raise RuntimeError("synthetic")
        return self.open.pop(user_id, 0)


async def _bound(*users) -> InMemoryThreadRegistry:
    registry = InMemoryThreadRegistry()
    for user in users:
        for thread in THREADS if user == USER else (f"{user}:s1",):
            await registry.bind_or_verify(thread_id=thread, user_id=user, session_id="s1", channel="rest")
    return registry


# --- the stores ---------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mvp_071_erasure_deletes_checkpoints_then_threads():
    registry = await _bound(USER, OTHER)
    # A turn that ran while the registry was down has a checkpoint and no row.
    builder = FakeBuilder({USER: [*THREADS, "no row"], OTHER: [f"{OTHER}:s1"]})
    erasure = build_orchestrator_erasure(registry=registry, graph_builder=builder)
    assert erasure.store_names == STORES
    report = await erasure.erase(USER)
    assert report.deleted == {"orchestrator_checkpoints": 3, "orchestrator_threads": 2}
    assert await registry.list_threads(USER) == [] and await registry.list_threads(OTHER) == [f"{OTHER}:s1"]
    assert list(builder.threads) == [OTHER]
    again = await erasure.erase(USER)  # safe to repeat
    assert again.complete and again.total_deleted == 0


@pytest.mark.asyncio
async def test_mvp_071_failed_checkpoint_delete_is_incomplete_and_retryable():
    registry, builder = await _bound(USER, OTHER), FakeBuilder({USER: THREADS}, fail=True)
    erasure = build_orchestrator_erasure(registry=registry, graph_builder=builder)
    for _ in range(2):
        with pytest.raises(ErasureIncomplete) as failure:
            await erasure.erase(USER)
        # The rows say whose the threads are, so they stay as long as a checkpoint may be left.
        assert set(failure.value.failed) == set(STORES) and await registry.list_threads(USER) == [*THREADS]
    builder.fail = False
    assert (await erasure.erase(OTHER)).deleted["orchestrator_threads"] == 1  # somebody else's failure is not theirs
    assert (await erasure.erase(USER)).deleted == dict.fromkeys(STORES, 2)
    assert await registry.list_threads(USER) == []


@pytest.mark.asyncio
async def test_mvp_071_the_users_sockets_are_closed_before_the_checkpoints_are_deleted():
    """An open socket keeps its thread without a new lookup, so its next message would bring the thread back."""
    log = []
    sockets = FakeSockets(log)
    erasure = build_orchestrator_erasure(registry=await _bound(USER), graph_builder=FakeBuilder(log=log),
                                         close_sockets=sockets.close_user)
    await erasure.erase(USER)
    assert log == ["close", "delete"] and sockets.open == {OTHER: 1}


@pytest.mark.asyncio
@pytest.mark.parametrize("error", ["raises", "hangs"])
async def test_mvp_071_a_socket_that_does_not_close_keeps_no_thread_alive(monkeypatch, error):
    monkeypatch.setattr(tr, "CLOSE_SOCKETS_SECONDS", 0.05)
    registry, builder = await _bound(USER), FakeBuilder({USER: THREADS})
    erasure = build_orchestrator_erasure(registry=registry, graph_builder=builder,
                                         close_sockets=FakeSockets(error=error).close_user)
    with capture_logs() as logs:
        report = await asyncio.wait_for(erasure.erase(USER), 5)
    assert report.deleted == dict.fromkeys(STORES, 2)
    [entry] = [e for e in logs if e["event"] == "erased_user_sockets_not_closed"]
    assert entry == {"event": "erased_user_sockets_not_closed", "log_level": "warning",
                     "error_type": "RuntimeError" if error == "raises" else "TimeoutError"}


@pytest.mark.asyncio
async def test_mvp_071_an_erasure_that_comes_before_the_graph_waits_for_it():
    """The consumer starts first (see ``main``). An attempt that is cut off meanwhile must not spoil the next one."""
    graph = asyncio.get_running_loop().create_future()
    registry, builder = await _bound(USER), FakeBuilder({USER: THREADS})
    erasure = build_orchestrator_erasure(registry=registry, graph_builder=graph)
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(erasure.erase(USER), 0.05)
    assert not graph.done() and await registry.list_threads(USER) == [*THREADS]
    attempt = asyncio.create_task(erasure.erase(USER))
    await asyncio.sleep(0.01)
    graph.set_result(builder)
    assert (await asyncio.wait_for(attempt, 5)).deleted == dict.fromkeys(STORES, 2)


@pytest.mark.asyncio
async def test_mvp_071_a_thread_with_a_running_turn_does_not_hold_up_the_others(monkeypatch, calm_screen):
    """A turn can hold its thread for 20 s, and the erasure is cut off before that."""
    b = _builder(monkeypatch)
    threads = [str(uuid4()) for _ in range(4)]
    for thread in threads:
        await _turn(b, user=USER, thread=thread)
    keys = sorted(b._key(USER, thread) for thread in threads)
    storage = b.get_checkpointer().storage

    def left():
        return sorted(key for key, checkpoints in storage.items() if checkpoints)

    assert left() == keys
    async with b._thread_lock(keys[0]):  # the first one that is found
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(b.delete_user_checkpoints(USER), 1)
        assert left() == [keys[0]]
    assert await b.delete_user_checkpoints(USER) == 1 and left() == []


# --- the service --------------------------------------------------------------------------------------------------


@pytest.fixture
async def plane(monkeypatch):
    async def audit(event_type, **kwargs) -> None: ...

    monkeypatch.setenv("EVENTS_ENABLED", "true")
    monkeypatch.setattr("solace_security.audit_runtime.audit", audit)
    plane = await start_service_event_plane(SERVICE, pool=None, strict=False, use_mock=True)
    yield plane
    await shutdown_service_event_plane()


@asynccontextmanager
async def _service(monkeypatch, event_plane):
    """The real lifespan in development, on ``event_plane`` and without a database, an LLM or a peer."""
    async def nothing(*args, **kwargs):
        return None

    async def bridge(**kwargs):
        return SimpleNamespace(stop=nothing)

    @asynccontextmanager
    async def runtime(app, spec):
        started = ServiceRuntime(spec)
        started.event_plane = event_plane
        app.state.test_runtime = started
        try:
            yield started
        finally:
            await stop_service_runtime(started)

    llm = SimpleNamespace(initialize=nothing, shutdown=nothing, readiness=nothing, is_available=False)
    monkeypatch.setattr(chat_agent, "_llm_client", None)
    monkeypatch.setattr(chat_agent, "_cached_chat_agent", None)
    monkeypatch.setattr(supervisor, "_supervisor_llm_client", None)
    monkeypatch.setattr(main, "service_runtime", runtime)
    monkeypatch.setattr(main, "initialize_event_bridge", bridge)
    monkeypatch.setattr(main, "UnifiedLLMClient", lambda settings: llm)
    monkeypatch.setenv("ORCHESTRATOR_ENABLE_WS_REPLAY", "true")
    app = FastAPI()
    async with main.lifespan(app):
        yield app


async def _deliver(plane, user_id=USER):
    event = UserDeletedKafkaEvent(user_id=UUID(user_id), metadata=EventMetadata(source_service="user-service"))
    consumer = plane._groups[GROUP].consumer
    await consumer._process_message("solace.users", 0, 0, json.dumps(event.to_dict()).encode())
    return event


def _sent(plane, event_type):
    return [record.event_payload for record in plane._outbox_store._records.values() if record.event_type == event_type]


@pytest.mark.asyncio
async def test_mvp_071_user_deleted_erases_the_user_in_the_running_service(monkeypatch, calm_screen, plane):
    async with _service(monkeypatch, plane) as app:
        registry, graph, replay = app.state.thread_registry, app.state.graph_builder, app.state.replay_buffer
        for user in (USER, OTHER):
            thread = f"{user}:s1"
            await registry.bind_or_verify(thread_id=thread, user_id=user, session_id="s1", channel="ws")
            await graph.run_turn(user_id=user, thread_id=thread, session_id="s1", message="hello there friend",
                                 turn_id=uuid4(), channel="ws")
            replay.append(thread, {"type": "chat.response", "response": "synthetic"})
        event = await _deliver(plane)
        assert plane._dlq_store._records == {}
        assert await registry.list_threads(USER) == [] and await registry.list_threads(OTHER) == [f"{OTHER}:s1"]
        assert await graph.delete_user_checkpoints(USER) == 0 and await graph.delete_user_checkpoints(OTHER) == 1
        assert (replay.latest_seq(f"{USER}:s1"), replay.latest_seq(f"{OTHER}:s1")) == (0, 1)

        [report] = _sent(plane, "user.erasure.completed")
        assert report["erasure_request_id"] == str(event.metadata.correlation_id) and report["user_id"] == USER
        assert (report["stores"]["orchestrator_checkpoints"], report["stores"]["orchestrator_threads"]) == (1, 1)
        [contract] = load_event_contracts(EVENTS / "orchestrator__user")  # MVP-357: what user-service is promised
        assert verify_event_producer(contract, report) == []
        assert set(report["stores"]) == set(contract.example["stores"])


@pytest.mark.asyncio
async def test_mvp_071_live_sees_a_dead_erasure_consumer(monkeypatch, calm_screen, plane):
    async with _service(monkeypatch, plane) as app:
        runtime = app.state.test_runtime
        assert runtime.dead_background_task() is None
        task = plane.long_running_tasks()[f"consumer:{GROUP}"]
        task.cancel()
        await asyncio.wait({task})
        assert runtime.dead_background_task() == f"consumer:{GROUP}"


@pytest.mark.asyncio
async def test_mvp_071_the_pages_that_wait_at_shutdown_are_sent_before_the_plane_stops(monkeypatch, calm_screen, plane):
    """Watching the consumer registers a stop of the whole event plane. Before the last pages, it would lose them."""
    page = build_crisis_detected_event(user_id=OTHER, session_id="s1", turn_id=uuid4(), level="HIGH",
                                       categories=["self_harm"], detection_layer=1, confidence=1.0)

    async def in_its_backoff(self, **kwargs):  # so only the last attempt at shutdown can send it
        await asyncio.Event().wait()

    monkeypatch.setattr(CrisisPublishRetrier, "run", in_its_backoff)
    async with _service(monkeypatch, plane) as app:
        retrier = app.state.graph_builder.publish_retrier

        async def fails_at_last():
            retrier.submit(page)

        app.state.test_runtime.register_shutdown("a page that failed", fails_at_last)
    assert retrier.pending() == 0 and [sent["user_id"] for sent in _sent(plane, "safety.crisis.detected")] == [OTHER]


@pytest.mark.asyncio
async def test_mvp_071_without_an_event_plane_development_starts_and_says_so(monkeypatch, calm_screen):
    with capture_logs() as logs:
        async with _service(monkeypatch, None) as app:
            assert app.state.graph_builder is not None
    assert [e["log_level"] for e in logs if e["event"] == "user_erasure_unavailable"] == ["warning"]


# --- what is left in the process ----------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mvp_071_the_purge_closes_the_sockets_again_and_then_drops_the_replay_buffers():
    app, buffer, sockets = FastAPI(), InMemoryReplayBufferStore(), FakeSockets()
    app.state.replay_buffer = buffer
    buffer.append(f"{OTHER}:s1", {"type": "chat.response"})

    async def close(user_id):  # a reply that is sent while the sockets close is buffered
        buffer.append(f"{USER}:s1", {"type": "chat.response"})
        return await sockets.close_user(user_id)

    await main._purge_user(app, close, UUID(USER))
    assert sockets.open == {OTHER: 1}
    assert (buffer.latest_seq(f"{USER}:s1"), buffer.latest_seq(f"{OTHER}:s1")) == (0, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(("error", "raised"), [("raises", RuntimeError), ("hangs", TimeoutError)])
async def test_mvp_071_a_socket_that_stays_open_fails_the_purge_and_the_buffers_are_dropped(monkeypatch, error, raised):
    """The socket can still write, so the event is tried again."""
    monkeypatch.setattr(tr, "CLOSE_SOCKETS_SECONDS", 0.05)
    app, buffer = FastAPI(), InMemoryReplayBufferStore()
    app.state.replay_buffer = buffer
    buffer.append(f"{USER}:s1", {"type": "chat.response"})
    async with asyncio.timeout(5) as guard:
        with pytest.raises(raised):
            await main._purge_user(app, FakeSockets(error=error).close_user, UUID(USER))
    assert not guard.expired() and buffer.latest_seq(f"{USER}:s1") == 0


@pytest.mark.asyncio
async def test_mvp_071_the_purge_works_without_replay_and_without_a_way_to_close_sockets():
    app = FastAPI()
    app.state.replay_buffer = None
    await main._purge_user(app, None, UUID(USER))


@pytest.mark.asyncio
async def test_mvp_071_the_service_passes_one_way_to_close_sockets_to_the_erasure_and_the_purge(
    monkeypatch, calm_screen, plane
):
    sockets = FakeSockets()
    register = main._register_erasure
    monkeypatch.setattr(main, "_register_erasure",
                        lambda *args, close_sockets: register(*args, close_sockets=sockets.close_user))
    async with _service(monkeypatch, plane):
        await _deliver(plane)
    assert sockets.log == ["close", "close"] and sockets.open == {OTHER: 1}
