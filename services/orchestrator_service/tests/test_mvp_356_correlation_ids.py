"""MVP-356: WS turns bind request, correlation and turn ids so every downstream hop can be traced."""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID, uuid4

import httpx
import pytest
import structlog
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr

from services.orchestrator_service.src import api
from services.orchestrator_service.src.api import router
from services.orchestrator_service.src.infrastructure.thread_registry import InMemoryThreadRegistry
from services.orchestrator_service.src.langgraph import graph_builder as gb
from services.orchestrator_service.src.langgraph.graph_builder import TurnResult
from services.orchestrator_service.tests.conftest import token_ok
from solace_infrastructure.runtime.http import RequestContextMiddleware
from solace_security import service_auth
from solace_security.auth import AuthSettings
from solace_security.service_auth import ServiceAuthSettings, ServiceTokenManager

USER = "8a3f0d4e-0000-4000-8000-000000000001"
THERAPY_SESSION = "7d2b9c1e-0000-4000-8000-000000000003"
BASE = "/api/v1/orchestrator"
IDS = ("request_id", "correlation_id", "turn_id")


class _Builder:
    """Notes what is bound during a turn, and during the screen of a frame that gets no turn."""

    def __init__(self):
        self.seen, self.refused = [], []

    async def run_turn(self, **kw):
        self.seen.append(dict(structlog.contextvars.get_contextvars()))
        return TurnResult(response_text="ok", crisis=None, degraded=[], agents=[], turn_id=kw["turn_id"],
                          safety_flags={}, crisis_watch_until=None)

    async def crisis_for_refused_message(self, **kw):
        self.refused.append((str(kw["turn_id"]), dict(structlog.contextvars.get_contextvars())))
        return None


def _socket(builder, *, middleware=False, headers=None):
    app = FastAPI()
    app.include_router(router, prefix=BASE)
    if middleware:
        app.add_middleware(RequestContextMiddleware, service_name="orchestrator-service")
    app.state.graph_builder, app.state.thread_registry, app.state.active_connections, app.state.replay_buffer = \
        builder, InMemoryThreadRegistry(), {}, None
    return TestClient(app).websocket_connect(f"{BASE}/ws/s1?token=t", headers=headers or {})


@pytest.fixture(autouse=True)
def signed_in():
    m = MagicMock()
    m.validate_access_token_async = AsyncMock(return_value=token_ok(USER))
    with patch("solace_security.middleware._get_jwt_manager", return_value=m):
        yield


def test_mvp_356_ws_frames_bind_ids():
    builder = _Builder()
    with _socket(builder) as ws:
        ws.receive_json()
        ws.send_json({"type": "chat.message", "content": "hi"})
        first = ws.receive_json()
        ws.send_json({"type": "chat.message", "content": "again"})
        second = ws.receive_json()
    seen = builder.seen
    assert seen[0]["turn_id"] == first["turn_id"] and seen[0]["request_id"] and seen[0]["correlation_id"]
    assert seen[1]["turn_id"] == second["turn_id"] != first["turn_id"]
    assert seen[0]["request_id"] != seen[1]["request_id"] and seen[0]["correlation_id"] == seen[1]["correlation_id"]


def test_mvp_356_the_ids_of_the_handshake_do_not_stay_on_every_frame():
    # The runtime binds one set of ids for the whole life of a socket.
    builder, inbound = _Builder(), {"X-Request-ID": "req-handshake", "X-Correlation-ID": "corr-client", "X-Turn-ID": "turn-client"}
    with _socket(builder, middleware=True, headers=inbound) as ws:
        ws.receive_json()
        for _ in range(2):
            ws.send_json({"type": "chat.message", "content": "hi"})
            ws.receive_json()
    assert {s["correlation_id"] for s in builder.seen} == {"corr-client"}
    assert "req-handshake" not in {s["request_id"] for s in builder.seen}
    assert "turn-client" not in {s["turn_id"] for s in builder.seen}


def test_mvp_356_two_sockets_have_two_correlation_ids():
    builder = _Builder()
    for _ in range(2):
        with _socket(builder) as ws:
            ws.receive_json()
            ws.send_json({"type": "chat.message", "content": "hi"})
            ws.receive_json()
    assert builder.seen[0]["correlation_id"] != builder.seen[1]["correlation_id"]


def test_mvp_356_the_screen_of_a_refused_frame_has_the_ids_too():
    builder = _Builder()
    with _socket(builder) as ws:
        ws.receive_json()
        ws.send_json({"type": "chat.message", "content": "hi", "thread_id": 7})  # no id: refused, but screened
        assert ws.receive_json()["type"] == "error"
    [(turn_id, bound)] = builder.refused
    assert all(bound.get(key) for key in IDS) and bound["turn_id"] == turn_id


def test_mvp_356_the_ids_come_from_the_runtime_that_keeps_clear_of_the_log_sanitizer(monkeypatch):
    minted = []

    def mint():
        minted.append(str(uuid4()))
        return minted[-1]
    monkeypatch.setattr(api, "mint_id", mint)
    builder = _Builder()
    with _socket(builder) as ws:
        ws.receive_json()
        ws.send_json({"type": "chat.message", "content": "hi"})
        ws.receive_json()
    assert {builder.seen[0][key] for key in IDS} <= set(minted)


@pytest.mark.asyncio
async def test_mvp_356_every_hop_of_a_turn_has_the_three_ids(monkeypatch, calm_screen):
    # From run_turn through the graph to the wire, with real tokens.
    hops = {}

    def handler(req):
        hops[req.url.path] = req.headers
        if req.url.path == "/api/v1/therapy/sessions/start":  # without a session, therapy never sends the message
            return httpx.Response(201, json={"session_id": THERAPY_SESSION})
        return httpx.Response(503)
    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **k: real(*a, **{**k, "transport": httpx.MockTransport(handler)}))
    monkeypatch.setattr(service_auth, "_service_token_manager", ServiceTokenManager(
        AuthSettings(secret_key=SecretStr("synthetic-test-key-of-48-characters-0123456789ab")),
        ServiceAuthSettings(service_name="orchestrator-service")))
    monkeypatch.setattr(gb, "get_supervisor_llm_client", lambda: None)
    builder = gb.OrchestratorGraphBuilder(gb.GraphBuilderSettings(enable_checkpointing=False))
    builder.compile()
    turn = UUID("4b6f1c2a-0000-4000-8000-000000000002")
    with structlog.contextvars.bound_contextvars(request_id="req-1", correlation_id="corr-1", turn_id="turn-of-the-client"):
        await builder.run_turn(user_id=USER, thread_id="t", session_id="s1", turn_id=turn, channel="rest",
                               message="I've been getting better since last week")
    assert {"/api/v1/memory/context", "/api/v1/personality/style",
            f"/api/v1/therapy/sessions/{THERAPY_SESSION}/message"} <= set(hops)
    assert any(path.startswith("/api/v1/therapy/sessions/") for path in hops)
    for headers in hops.values():
        assert (headers["X-Request-ID"], headers["X-Correlation-ID"], headers["X-Turn-ID"]) == ("req-1", "corr-1", str(turn))
        assert headers["Idempotency-Key"].startswith(f"{turn}:")
