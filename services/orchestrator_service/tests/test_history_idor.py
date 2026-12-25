"""REV-07 (Sprint A.5): conversation-history must enforce thread ownership.

GET /sessions/{id}/history took a thread_id and returned that thread's stored
messages with no check that the thread belongs to the caller: any authenticated
user could read any other user's conversation by supplying their thread_id
(IDOR). The owner is the one of the thread registry (MVP-070); a user_id in the
stored state is not trusted.
"""
from __future__ import annotations

import json

import pytest

from services.orchestrator_service.src.api import CHAT_HISTORY, _AuditRow, get_conversation_history
from services.orchestrator_service.src.infrastructure.thread_registry import InMemoryThreadRegistry
from solace_security.audit import AuditEventType
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser

OWNER = "8a3f0d4e-0000-4000-8000-000000000001"
ATTACKER = "9b4e1f5a-0000-4000-8000-000000000009"
THREAD = "11111111-0000-4000-8000-000000000001"


def _user(uid: str) -> AuthenticatedUser:
    return AuthenticatedUser(user_id=uid, token_type=TokenType.ACCESS)


class _Graph:
    """A stored thread whose state says that everybody may read it."""

    def __init__(self) -> None:
        self.read: list[str] = []

    async def get_thread_messages(self, thread_id: str, *, limit: int = 50) -> list[dict[str, str]]:
        self.read.append(thread_id)
        return [{"role": "user", "content": "hi"}]


async def _history(user: str, graph: _Graph):
    registry = InMemoryThreadRegistry()
    await registry.bind_or_verify(thread_id=THREAD, user_id=OWNER, session_id="s1", channel="rest")
    return await get_conversation_history(
        session_id="s1",
        thread_id=THREAD,
        limit=50,
        row=_AuditRow(AuditEventType.PHI_READ, CHAT_HISTORY),
        current_user=_user(user),
        graph_builder=graph,
        registry=registry,
    )


@pytest.mark.asyncio
async def test_history_owner_can_read() -> None:
    resp = await _history(OWNER, _Graph())
    assert resp.message_count == 1


@pytest.mark.asyncio
async def test_history_other_user_not_found() -> None:
    """IDOR: a different user must not read another user's thread history, or learn that it exists."""
    graph = _Graph()
    resp = await _history(ATTACKER, graph)
    assert resp.status_code == 404 and graph.read == []
    assert json.loads(resp.body)["error"]["code"] == "THREAD_NOT_FOUND"
