"""MVP-065: each user and assistant turn is written to the memory service, and a write failure is visible."""
from __future__ import annotations

import asyncio
import json
import pathlib
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID, uuid4

import httpx
import pytest
import structlog
from fastapi import FastAPI
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY
from structlog.testing import capture_logs

from services.orchestrator_service.src import api
from services.orchestrator_service.src.api import router
from services.orchestrator_service.src.events import session_uuid
from services.orchestrator_service.src.infrastructure import clients as cl
from services.orchestrator_service.src.infrastructure.thread_registry import InMemoryThreadRegistry
from services.orchestrator_service.src.langgraph.graph_builder import TurnResult
from services.orchestrator_service.src.langgraph.memory_node import (
    MemoryRetrievalNode,
    MemoryTurnWriter,
)
from services.orchestrator_service.src.langgraph.state_schema import create_initial_state
from services.orchestrator_service.src.response.safety_copy import SAFE_FALLBACK_TEXT
from services.orchestrator_service.tests.conftest import token_ok
from solace_infrastructure.runtime.http import RequestContextMiddleware
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user
from solace_testing.contracts import ContractFile, assert_request_matches

USER = "8a3f0d4e-0000-4000-8000-000000000001"
BASE = "/api/v1/orchestrator"
REPLY = "I'm here with you."
CONTRACTS = pathlib.Path(__file__).resolve().parents[3] / "tests/contracts/orchestrator__memory"
FAILURES = "solace_orchestrator_memory_write_failures_total"


def _contract(name: str) -> ContractFile:
    return ContractFile.model_validate(json.loads((CONTRACTS / name).read_text(encoding="utf-8")))


def _failures() -> float:
    return REGISTRY.get_sample_value(FAILURES) or 0.0


class FakeBuilder:
    def __init__(self, reply: str = REPLY, *, degraded: list[str] | None = None, error: Exception | None = None):
        self.reply, self.degraded, self.error, self.turns = reply, degraded or [], error, []

    async def run_turn(self, **kw):
        self.turns.append(kw)
        if self.error:
            raise self.error
        return TurnResult(response_text=self.reply, crisis=None, degraded=list(self.degraded), agents=["chat"],
                          turn_id=kw["turn_id"], safety_flags={}, crisis_watch_until=None)

    async def crisis_for_refused_message(self, **kw):
        return None


@pytest.fixture(autouse=True)
def tokens(monkeypatch):
    """Instead of real service tokens: note whom each token was asked for, and the ids that were bound then."""
    asked = []

    async def headers(target, *, on_behalf_of=None):
        bound = dict(structlog.contextvars.get_contextvars())
        asked.append((target, on_behalf_of, bound))
        return {"Authorization": "Bearer obo", "X-Request-ID": bound.get("request_id", "r"),
                "X-Correlation-ID": bound.get("correlation_id", "c"), "X-Turn-ID": bound.get("turn_id", "none")}

    monkeypatch.setattr(cl, "service_auth_headers", headers, raising=False)
    return asked


def _writer(handler, timeout: float = 2.0) -> MemoryTurnWriter:
    return MemoryTurnWriter(cl.AgentHttpClient(service="memory-service", base_url="http://memory-service:8005",
                                               timeout_seconds=timeout, transport=httpx.MockTransport(handler)))


def _memory(log: list, status: int = 201):
    def handler(req):
        log.append(req)
        return httpx.Response(status, json={"session_id": str(session_uuid("s1")), "storage_time_ms": 1})
    return handler


def _app(builder, writer) -> FastAPI:
    app = FastAPI()
    app.include_router(router, prefix=BASE)
    app.state.graph_builder, app.state.thread_registry = builder, InMemoryThreadRegistry()
    app.state.active_connections, app.state.replay_buffer = {}, None
    if writer is not None:
        app.state.memory_writer = writer
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(user_id=USER, token_type=TokenType.ACCESS)
    return app


def _client(builder=None, status: int = 201, handler=None):
    log: list[httpx.Request] = []
    app = _app(builder or FakeBuilder(), _writer(handler or _memory(log, status)))
    return TestClient(app), log


def _bodies(log):
    return [json.loads(x.content) for x in log]


def _said(log):
    return [(b["role"], b["content"]) for b in _bodies(log)]


def _post(client, body):
    """POST /chat, then wait for the memory writes that go on after it: ``client`` ends its loop with the block."""
    with client:
        response = client.post(f"{BASE}/chat", json=body)
        client.portal.call(api.finish_memory_writes)
    return response


def _chat(client, message="hello there", **more):
    return _post(client, {"message": message, "session_id": "s1", **more})


# --- REST -------------------------------------------------------------------------------------------------------

def test_mvp_065_rest_turn_writes_user_and_assistant_messages(tokens):
    client, log = _client()
    r = _chat(client)
    assert r.status_code == 200
    bodies = _bodies(log)
    assert _said(log) == [("user", "hello there"), ("assistant", REPLY)]
    assert all(b["session_id"] == str(session_uuid("s1")) and b["user_id"] == USER for b in bodies)
    assert set(bodies[0]["metadata"]) == {"turn_id", "thread_id"}
    answer = r.json()
    assert all(b["metadata"] == {"turn_id": answer["turn_id"], "thread_id": answer["thread_id"]} for b in bodies)
    for request in log:
        assert_request_matches(_contract("session_message.json"), request)
    # Only the user, or a service that acts for them, may write role "user": the token is the on-behalf-of one.
    assert [(target, user) for target, user, _ in tokens] == [("memory-service", USER)] * 2
    # run_turn has unbound its turn id by now; the hop still carries it.
    assert [x.headers["X-Turn-ID"] for x in log] == [answer["turn_id"]] * 2


def test_mvp_065_memory_write_failure_is_counted_not_fatal():
    before = _failures()
    client, _ = _client(status=503)
    assert _chat(client).status_code == 200
    assert _failures() == before + 2


def test_mvp_065_a_transport_error_is_counted_the_reply_is_still_tried_and_nothing_is_quoted():
    before, tried = _failures(), []

    def handler(req):
        tried.append(json.loads(req.content)["role"])
        raise httpx.ConnectError("secret-exception-text")

    client, _ = _client(handler=handler)
    with capture_logs() as logs:
        assert _chat(client, "secret-message-text").status_code == 200
    assert tried == ["user", "assistant"] and _failures() == before + 2
    assert [e["error_type"] for e in logs if e["event"] == "memory_write_failed"] == ["ConnectError"] * 2
    assert "secret-exception-text" not in f"{logs}" and "secret-message-text" not in f"{logs}"


@pytest.mark.asyncio
async def test_mvp_065_record_turn_never_raises():
    class Broken:
        async def post_json(self, *args, **kwargs):
            raise RuntimeError("service auth is not initialized")

    before = _failures()
    await MemoryTurnWriter(Broken()).record_turn(user_id=USER, session_id="s1", thread_id="t", turn_id=uuid4(),
                                                 user_text="a", assistant_text="b")
    assert _failures() == before + 2


def test_mvp_065_long_texts_are_cut_and_an_empty_reply_is_not_sent():
    before = _failures()
    client, log = _client(FakeBuilder("x" * 10_001))
    assert _chat(client).status_code == 200
    assert [len(b["content"]) for b in _bodies(log)] == [11, 10_000]
    log.clear()
    client, log = _client(FakeBuilder(""))
    assert _chat(client).status_code == 200
    assert _said(log) == [("user", "hello there")] and _failures() == before


def test_mvp_065_a_failed_turn_is_written_with_the_text_the_user_was_shown():
    client, log = _client(FakeBuilder(error=RuntimeError("graph")))
    r = _chat(client)
    assert r.json()["degraded"] == ["internal_error"]
    assert _said(log) == [("user", "hello there"), ("assistant", SAFE_FALLBACK_TEXT)]


def test_mvp_065_a_refused_message_is_not_written():
    client, log = _client()
    assert _chat(client, thread_id="not-a-thread").status_code == 404
    assert _post(client, {"message": "hi", "thread_id": 5}).status_code == 422
    assert log == []


def test_mvp_065_without_a_writer_the_turn_is_answered_as_before():
    assert _chat(TestClient(_app(FakeBuilder(), None))).status_code == 200


async def _served_chat(handler, on_reply=lambda: None) -> list[dict]:
    """
    One POST /chat under the runtime's request middleware, as a server runs it. Returns when the request is over.

    TestClient cannot show when the reply is sent: it returns after the background tasks.
    """
    body = json.dumps({"message": "hello there", "session_id": "s1"}).encode()
    incoming = [{"type": "http.request", "body": body, "more_body": False}]
    sent: list[dict] = []

    async def receive():
        return incoming.pop() if incoming else {"type": "http.disconnect"}

    async def send(message):
        await asyncio.sleep(0.05)  # a slow client: a write that did not wait for the reply would come first
        sent.append(message)
        if message["type"] == "http.response.body" and not message.get("more_body"):
            on_reply()

    path = f"{BASE}/chat"
    app = RequestContextMiddleware(_app(FakeBuilder(), _writer(handler, 60.0)), service_name="orchestrator-service")
    await asyncio.wait_for(app({
        "type": "http", "http_version": "1.1", "method": "POST", "scheme": "http", "path": path,
        "raw_path": path.encode(), "query_string": b"", "root_path": "", "client": ("test", 1), "server": ("test", 80),
        "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())],
    }, receive, send), 10)
    assert sent[0]["status"] == 200
    return sent


@pytest.mark.asyncio
async def test_mvp_065_the_rest_reply_is_sent_before_its_turn_is_written():
    events = []

    async def memory(req):
        events.append(json.loads(req.content)["role"])
        return httpx.Response(201, json={})

    await _served_chat(memory, on_reply=lambda: events.append("reply"))
    await api.finish_memory_writes()
    assert events == ["reply", "user", "assistant"]


@pytest.mark.asyncio
async def test_mvp_065_a_hung_memory_holds_neither_the_rest_request_nor_a_stop(monkeypatch):
    """The server drains a request before it runs the closers, and its access line and its latency end with it."""
    monkeypatch.setattr(api, "MEMORY_DRAIN_SECONDS", 60.0)
    monkeypatch.setattr(api, "MEMORY_STOP_SECONDS", 0.2)
    released, written = asyncio.Event(), []

    async def memory(req):
        await released.wait()
        written.append(json.loads(req.content)["role"])
        return httpx.Response(201, json={})

    with capture_logs() as logs:
        await _served_chat(memory)  # a TimeoutError when the request waits for the write
        assert [e["status"] for e in logs if e["event"] == "http_request"] == [200]
        assert written == [] and len(api._memory_writes) == 1
        await api.finish_memory_writes()  # it is bounded for a REST turn too, and does not cancel the write
        assert [e["tasks"] for e in logs if e["event"] == "memory_writes_left_at_stop"] == [1]
    released.set()
    monkeypatch.setattr(api, "MEMORY_STOP_SECONDS", 10.0)
    await api.finish_memory_writes()
    assert written == ["user", "assistant"] and not api._memory_writes


# --- WebSocket --------------------------------------------------------------------------------------------------

@pytest.fixture
def signed_in():
    manager = MagicMock()
    manager.validate_access_token_async = AsyncMock(return_value=token_ok(USER))
    with patch("solace_security.middleware._get_jwt_manager", return_value=manager):
        yield


def _socket(builder, handler, timeout: float = 2.0):
    return TestClient(_app(builder, _writer(handler, timeout))).websocket_connect(f"{BASE}/ws/s1?token=t")


def _say(ws, text):
    ws.send_json({"type": "chat.message", "content": text})
    return ws.receive_json()


def test_mvp_065_ws_turn_is_written_with_the_ids_of_its_frame(signed_in, tokens):
    log: list[httpx.Request] = []
    with _socket(FakeBuilder(), _memory(log)) as ws:
        ws.receive_json()
        reply = _say(ws, "hello there")
    assert _said(log) == [("user", "hello there"), ("assistant", REPLY)]
    for body in _bodies(log):
        assert body["metadata"] == {"turn_id": reply["turn_id"], "thread_id": reply["thread_id"]}
        assert body["session_id"] == str(session_uuid("s1")) and body["user_id"] == USER
    for _, user, bound in tokens:
        assert user == USER and bound["turn_id"] == reply["turn_id"] and bound["request_id"] and bound["correlation_id"]


def test_mvp_065_a_hung_memory_does_not_hold_the_next_frame(signed_in):
    asked = []

    async def hangs(req):
        asked.append(req)
        await asyncio.sleep(60)

    started = time.monotonic()
    with _socket(FakeBuilder(), hangs, timeout=30.0) as ws:
        ws.receive_json()
        assert _say(ws, "first")["content"] == REPLY
        assert _say(ws, "second")["content"] == REPLY
        assert time.monotonic() - started < 1.5
    assert len(asked) == 1  # one write at a time for a connection


_WS_SCOPE = {"type": "websocket", "path": f"{BASE}/ws/s1", "raw_path": b"", "query_string": b"token=t", "headers": [],
             "subprotocols": [], "scheme": "ws", "client": ("test", 1), "server": ("test", 80), "root_path": ""}


async def _served_socket(handler, *texts, timeout: float = 30.0) -> float:
    """Run one socket to its end, the client gone after ``texts``. Returns the seconds after the last reply."""
    app = _app(FakeBuilder(), _writer(handler, timeout))
    incoming: asyncio.Queue = asyncio.Queue()
    sent: list[dict] = []
    replied = asyncio.Event()

    async def send(message):
        sent.append(message)
        if sum('"chat.response"' in m.get("text", "") for m in sent) == len(texts):
            replied.set()

    await incoming.put({"type": "websocket.connect"})
    for text in texts:
        await incoming.put({"type": "websocket.receive", "text": json.dumps({"type": "chat.message", "content": text})})
    socket = asyncio.create_task(app(dict(_WS_SCOPE), incoming.get, send))
    await asyncio.wait_for(replied.wait(), 5)
    gone = time.monotonic()
    await incoming.put({"type": "websocket.disconnect", "code": 1000})
    await asyncio.wait_for(socket, 10)
    return time.monotonic() - gone


@pytest.mark.asyncio
async def test_mvp_065_ws_writes_keep_their_order_and_the_end_of_a_socket_waits_for_them(signed_in):
    log: list[tuple[str, str]] = []

    async def slow_first(req):
        body = json.loads(req.content)
        if (body["role"], body["content"]) == ("user", "one"):
            await asyncio.sleep(0.5)
        log.append((body["role"], body["content"]))
        return httpx.Response(201, json={})

    await _served_socket(slow_first, "one", "two")
    assert log == [("user", "one"), ("assistant", REPLY), ("user", "two"), ("assistant", REPLY)]


@pytest.mark.asyncio
async def test_mvp_065_the_end_of_a_socket_waits_two_seconds_at_most_and_the_write_goes_on(signed_in):
    async def hangs(req):
        await asyncio.sleep(60)

    waited = await _served_socket(hangs, "one")
    assert 1.9 <= waited < 4.0
    [write] = api._memory_writes
    assert not write.done()  # not cancelled: it goes on
    write.cancel()


@pytest.mark.parametrize("foreign", [False, True], ids=["client-gone", "foreign-thread"])
@pytest.mark.asyncio
async def test_mvp_065_the_screen_of_a_message_left_behind_does_not_wait_for_a_hung_memory(
    signed_in, calm_screen, monkeypatch, foreign
):
    """However the socket ends: the client is gone after its first turn, or it names a thread of somebody else."""
    monkeypatch.setattr(api, "MEMORY_DRAIN_SECONDS", 60.0)
    screened = asyncio.Event()

    class Builder(FakeBuilder):
        async def crisis_for_refused_message(self, **kw):
            if kw["message"] == "left behind":
                screened.set()

    async def hangs(req):
        await asyncio.sleep(60)

    app, thread = _app(Builder(), _writer(hangs, 60.0)), str(uuid4())
    await app.state.thread_registry.bind_or_verify(thread_id=thread, user_id=str(uuid4()), session_id="s2",
                                                   channel="ws")
    frames = [{"content": "one"}, *([{"content": "two", "thread_id": thread}] if foreign else []),
              {"content": "left behind"}]
    incoming = [{"type": "websocket.connect"},
                *({"type": "websocket.receive", "text": json.dumps({"type": "chat.message", **f})} for f in frames)]

    async def receive():
        return incoming.pop(0) if incoming else {"type": "websocket.disconnect", "code": 1006}

    async def send(message):
        if not foreign and '"chat.response"' in message.get("text", ""):
            raise OSError("client disconnected")

    socket = asyncio.create_task(app(dict(_WS_SCOPE), receive, send))
    await asyncio.wait_for(screened.wait(), 15)
    await asyncio.sleep(0.5)
    assert not socket.done() and len(api._memory_writes) == 1  # it does wait for the write, after the screen
    for task in (socket, *api._memory_writes):
        task.cancel()


def test_mvp_065_a_failing_ws_turn_writes_what_the_user_said_and_a_refused_frame_nothing(signed_in):
    log: list[httpx.Request] = []
    with _socket(FakeBuilder(error=RuntimeError("graph")), _memory(log)) as ws:
        ws.receive_json()
        ws.send_json({"type": "bogus", "content": "not a message"})
        assert ws.receive_json()["type"] == "error"
        assert _say(ws, "hello there")["code"] == "INTERNAL"
    assert _said(log) == [("user", "hello there")]


@pytest.mark.asyncio
async def test_mvp_065_a_stop_waits_for_the_writes_of_open_sockets():
    done = []

    async def write():
        await asyncio.sleep(0.2)
        done.append(True)

    api._OrderedWrites().add(write)
    await api.finish_memory_writes()
    assert done == [True]


# --- The read path ----------------------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_mvp_065_the_context_request_follows_its_contract():
    log: list[httpx.Request] = []

    def handler(req):
        log.append(req)
        return httpx.Response(200, json={"assembled_context": "c"})

    cl.set_agent_runtime(cl.ServiceClientFactory(httpx.MockTransport(handler)))
    state = create_initial_state(user_id=UUID(USER), session_id=uuid4(), message="hello")
    with structlog.contextvars.bound_contextvars(request_id="r1", correlation_id="c1", turn_id="t1"):
        await MemoryRetrievalNode().process(state)
    [request] = log
    assert_request_matches(_contract("context.json"), request)


# --- The service wires it ---------------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_mvp_065_the_service_makes_the_writer_and_finishes_its_writes_before_it_closes_the_clients(
    monkeypatch, calm_screen
):
    from services.orchestrator_service.src import main
    from services.orchestrator_service.src.agents import chat_agent
    from services.orchestrator_service.src.langgraph import supervisor

    closers = []

    async def nothing(*args, **kwargs):
        return None

    async def bridge(**kwargs):
        return SimpleNamespace(stop=nothing)

    @asynccontextmanager
    async def runtime(app, spec):
        yield SimpleNamespace(spec=spec, pg_pool=object(), redis=None, event_plane=None, phi_codec=None,
                              register_shutdown=lambda name, closer: closers.append(name),
                              register_readiness_check=lambda name, check, critical=True: None)

    llm = SimpleNamespace(initialize=nothing, shutdown=nothing, readiness=nothing, is_available=False)
    monkeypatch.setattr(chat_agent, "_llm_client", None)
    monkeypatch.setattr(chat_agent, "_cached_chat_agent", None)
    monkeypatch.setattr(supervisor, "_supervisor_llm_client", None)
    monkeypatch.setattr(main, "service_runtime", runtime)
    monkeypatch.setattr(main, "initialize_event_bridge", bridge)
    monkeypatch.setattr(main, "UnifiedLLMClient", lambda settings: llm)
    app = FastAPI()
    async with main.lifespan(app):
        assert isinstance(app.state.memory_writer, MemoryTurnWriter)
        assert app.state.memory_writer._client is cl.agent_client("memory-service")
        # Closers run last-registered first.
        assert closers.index("agent_clients") < closers.index("memory_writes")
