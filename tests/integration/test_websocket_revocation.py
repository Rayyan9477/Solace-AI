"""M1 gate finding (P0): revoked tokens must be rejected on the WebSocket path.

REV-06 routed HTTP auth through the async (Redis-aware) revocation check, but the
orchestrator WebSocket auth paths were left on the SYNC validator. Because
``RedisTokenBlacklist`` implements only the async ``is_blacklisted`` (the sync
``is_blacklisted_sync`` falls back to the base → returns False), a revoked /
logged-out token was still accepted on ``/ws/{session_id}`` in the multi-worker
(Redis blacklist) production config — defeating revocation on the real-time chat
surface.

These tests drive the live handler with a real ``JWTManager`` and a Redis-style
blacklist: a token that is revoked before the handshake is refused, and one that is
revoked while the socket is open ends the socket (MVP-163).
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from services.orchestrator_service.src import api
from services.orchestrator_service.src.infrastructure.thread_registry import InMemoryThreadRegistry
from services.orchestrator_service.src.langgraph import TurnResult
from solace_security.auth import AuthSettings, JWTManager, TokenBlacklist

USER = "8a3f0d4e-0000-4000-8000-000000000001"
BASE = "/api/v1/orchestrator"
SESSION = "0b6f8a52-1111-4000-8000-000000000001"

pytestmark = pytest.mark.timeout(20)


class _AsyncOnlyBlacklist(TokenBlacklist):
    """Simulates RedisTokenBlacklist: async check works, sync check does not."""

    def __init__(self) -> None:
        self._revoked: set[str] = set()

    async def add(self, jti: str, expires_at: datetime) -> None:
        self._revoked.add(jti)

    async def is_blacklisted(self, jti: str) -> bool:
        return jti in self._revoked

    # is_blacklisted_sync inherited from base → returns False (like Redis).


class _Builder:
    async def run_turn(self, **kw):
        return TurnResult(response_text="ok", crisis=None, degraded=[], agents=[], turn_id=kw["turn_id"], safety_flags={},
                          crisis_watch_until=None)

    async def crisis_for_refused_message(self, **_):
        return None


async def _revoke(manager: JWTManager, blacklist: _AsyncOnlyBlacklist, token: str) -> None:
    jti = manager.decode_token_sync(token).payload.jti
    await blacklist.add(jti, datetime.now(timezone.utc) + timedelta(hours=1))


@pytest.fixture
def signed():
    blacklist = _AsyncOnlyBlacklist()
    manager = JWTManager(AuthSettings(secret_key="test-secret-key-32-bytes-long!!!"), token_blacklist=blacklist)
    with patch("solace_security.middleware._get_jwt_manager", return_value=manager):
        yield manager, blacklist


def _socket(token: str):
    app = FastAPI()
    app.include_router(api.router, prefix=BASE)
    app.state.graph_builder, app.state.active_connections = _Builder(), {}
    app.state.thread_registry = InMemoryThreadRegistry()
    return TestClient(app).websocket_connect(f"{BASE}/ws/s1?token={token}")


async def test_websocket_auth_rejects_revoked_token(signed) -> None:
    manager, blacklist = signed
    token = manager.create_access_token(USER)

    # A valid (non-revoked) token still authenticates.
    with _socket(token) as ws:
        assert ws.receive_json()["type"] == "connected"

    # The revoked token must be rejected (was: accepted via sync validator).
    await _revoke(manager, blacklist, token)
    with pytest.raises(WebSocketDisconnect) as closed, _socket(token) as ws:
        ws.receive_json()
    assert closed.value.code == 4401


@pytest.mark.parametrize("idle", [False, True], ids=["next_frame", "idle"])
@pytest.mark.parametrize("what", ["token", "session"])
async def test_a_revocation_ends_an_open_socket(signed, monkeypatch, idle, what) -> None:
    """A logout, a withdrawn consent or an erasure revokes the session, with every token of it."""
    monkeypatch.setattr(api, "WS_TOKEN_RECHECK_SECONDS", 0.1 if idle else 60.0)
    manager, blacklist = signed
    token = manager.create_access_token(USER, session_id=SESSION)
    with _socket(token) as ws:
        ws.receive_json()
        ws.send_json({"type": "chat.message", "content": "hello there friend"})
        assert ws.receive_json()["type"] == "chat.response"
        if what == "token":
            await _revoke(manager, blacklist, token)
        else:
            await blacklist.revoke_session(SESSION, datetime.now(timezone.utc) + timedelta(hours=1))
        if not idle:
            ws.send_json({"type": "ping"})
        assert ws.receive_json()["code"] == "AUTH_EXPIRED"
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_json()
    assert closed.value.code == 4401
