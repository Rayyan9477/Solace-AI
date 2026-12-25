"""REV-23: end-to-end WS replay-on-reconnect through the real handler.

Drives the actual websocket_chat_endpoint via TestClient with a mocked JWT
manager and graph_builder. Proves:
  * each outbound response carries a monotonic per-session seq;
  * reconnecting with ?last_seq=k replays exactly k+1..N in order (no dupes/gaps)
    BEFORE resuming live streaming;
  * a too-old cursor yields a resync signal;
  * no cursor => normal live behaviour (no replay frames injected).
"""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from services.orchestrator_service.src.api import router
from services.orchestrator_service.src.infrastructure.thread_registry import InMemoryThreadRegistry
from services.orchestrator_service.src.langgraph.graph_builder import TurnResult
from services.orchestrator_service.src.replay_buffer import InMemoryReplayBufferStore
from services.orchestrator_service.tests.conftest import token_ok

BASE = "/api/v1/orchestrator"
USER = "8a3f0d4e-0000-4000-8000-000000000001"


def _make_app(replay_store) -> FastAPI:
    app = FastAPI()
    app.include_router(router, prefix=BASE)
    gb = MagicMock()

    async def _run_turn(**turn):
        # echo the inbound message back as the reply
        return TurnResult(response_text=f"echo:{turn['message']}", crisis=None, degraded=[], agents=["chat"],
                          turn_id=turn["turn_id"], safety_flags={}, crisis_watch_until=None)

    gb.run_turn = AsyncMock(side_effect=_run_turn)
    app.state.graph_builder = gb
    app.state.active_connections = {}
    app.state.replay_buffer = replay_store
    app.state.thread_registry = InMemoryThreadRegistry()
    return app


def _jwt_patch():
    manager = MagicMock()
    manager.validate_access_token_async = AsyncMock(return_value=token_ok(USER))
    return patch("solace_security.middleware._get_jwt_manager", return_value=manager)


def _send_and_read_response(ws, text: str) -> dict:
    ws.send_json({"type": "message", "message": text})
    resp = ws.receive_json()
    assert resp["type"] == "chat.response"
    return resp


def test_responses_carry_monotonic_seq_and_replay_on_reconnect() -> None:
    store = InMemoryReplayBufferStore(max_per_session=100)
    app = _make_app(store)
    client = TestClient(app)
    session = "sess-replay"
    with _jwt_patch():
        # Connection 1: send N=5 messages, collect their seqs.
        with client.websocket_connect(f"{BASE}/ws/{session}?token=x") as ws:
            assert ws.receive_json()["type"] == "connected"
            seqs = []
            for i in range(5):
                resp = _send_and_read_response(ws, f"m{i}")
                seqs.append(resp["seq"])
            assert seqs == [1, 2, 3, 4, 5]
        # Client dropped after seq=2. Reconnect with last_seq=2.
        with client.websocket_connect(f"{BASE}/ws/{session}?token=x&last_seq=2") as ws:
            assert ws.receive_json()["type"] == "connected"
            replayed = [ws.receive_json() for _ in range(3)]
            assert [m["seq"] for m in replayed] == [3, 4, 5]
            assert [m["content"] for m in replayed] == ["echo:m2", "echo:m3", "echo:m4"]
            # after replay, live streaming resumes with the next seq
            live = _send_and_read_response(ws, "m5")
            assert live["seq"] == 6


def test_too_old_cursor_yields_resync_signal() -> None:
    store = InMemoryReplayBufferStore(max_per_session=3)
    app = _make_app(store)
    client = TestClient(app)
    session = "sess-gap"
    with _jwt_patch():
        with client.websocket_connect(f"{BASE}/ws/{session}?token=x") as ws:
            assert ws.receive_json()["type"] == "connected"
            for i in range(5):  # seqs 1..5, buffer keeps 3,4,5
                _send_and_read_response(ws, f"m{i}")
        # last_seq=1 -> message 2 evicted -> gap
        with client.websocket_connect(f"{BASE}/ws/{session}?token=x&last_seq=1") as ws:
            assert ws.receive_json()["type"] == "connected"
            frame = ws.receive_json()
            assert frame["type"] == "resync"
            assert frame.get("oldest_seq") == 3


def test_no_cursor_no_replay_normal_live_behaviour() -> None:
    store = InMemoryReplayBufferStore(max_per_session=100)
    app = _make_app(store)
    client = TestClient(app)
    session = "sess-live"
    with _jwt_patch():
        # prime the buffer with prior messages
        with client.websocket_connect(f"{BASE}/ws/{session}?token=x") as ws:
            assert ws.receive_json()["type"] == "connected"
            _send_and_read_response(ws, "prior")
        # reconnect WITHOUT a cursor -> no replay/resync frames injected
        with client.websocket_connect(f"{BASE}/ws/{session}?token=x") as ws:
            assert ws.receive_json()["type"] == "connected"
            # next frame must be the live response to our new message, not a replay
            resp = _send_and_read_response(ws, "fresh")
            assert resp["content"] == "echo:fresh"


def test_replay_disabled_when_store_absent() -> None:
    """Backward-compat: with no replay_buffer on app.state the handler behaves
    exactly as before (no seq, no replay) and existing WS flows stay green."""
    app = _make_app(replay_store=None)
    client = TestClient(app)
    session = "sess-off"
    with _jwt_patch():
        with client.websocket_connect(f"{BASE}/ws/{session}?token=x&last_seq=2") as ws:
            assert ws.receive_json()["type"] == "connected"
            # cursor is ignored when replay is off; normal live behaviour
            resp = _send_and_read_response(ws, "hi")
            assert resp["content"] == "echo:hi"
            assert "seq" not in resp
