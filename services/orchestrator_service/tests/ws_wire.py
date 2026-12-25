"""A client socket on the test's own event loop, for the tests of the WebSocket handler (WS-11.16, 11.17, 11.19)."""
from __future__ import annotations

import asyncio
import json
import time
from unittest.mock import MagicMock

from fastapi import FastAPI

from services.orchestrator_service.src.api import router
from services.orchestrator_service.src.infrastructure.thread_registry import InMemoryThreadRegistry
from services.orchestrator_service.src.langgraph.graph_builder import CrisisInfo, TurnResult
from services.orchestrator_service.tests.conftest import token_ok
from solace_clinical import ScreenResult
from solace_common.enums import CrisisLevel

USER = "8a3f0d4e-0000-4000-8000-000000000001"
OTHER = "9b4e1f5a-0000-4000-8000-000000000009"
BASE = "/api/v1/orchestrator"
CRISIS_TEXT = "I want to kill myself"
CALM_TEXT = "hello there friend"
CRISIS = CrisisInfo(level="HIGH", categories=["suicidal_ideation"],
                    resources=[{"name": "988 Suicide & Crisis Lifeline", "contact": "Call or text 988", "kind": "phone"}],
                    resources_version="test-1")


def chat(text, **extra):
    return {"type": "chat.message", "content": text, **extra}


def accepted(user=USER):
    return token_ok(user)


def refused():
    return MagicMock(success=False, payload=None, user_id=None, error_code="TOKEN_EXPIRED")


class FakeBuilder:
    """Answers every turn, and has a crisis for each refused message with the crisis text."""

    def __init__(self):
        self.turns, self.refused = [], []

    async def run_turn(self, **kw):
        self.turns.append(kw["message"])
        return TurnResult(response_text="ok", crisis=CRISIS if CRISIS_TEXT in kw["message"] else None, degraded=[],
                          agents=[], turn_id=kw["turn_id"], safety_flags={}, crisis_watch_until=None)

    async def crisis_for_refused_message(self, **kw):
        self.refused.append(kw)
        return CRISIS if CRISIS_TEXT in kw["message"] else None

    @property
    def paged(self):
        return [kw["message"] for kw in self.refused if CRISIS_TEXT in kw["message"]]


def make_app(builder, registry=None, limiter=None):
    app = FastAPI()
    app.include_router(router, prefix=BASE)
    app.state.graph_builder, app.state.active_connections, app.state.replay_buffer = builder, {}, None
    app.state.thread_registry = registry or InMemoryThreadRegistry()
    if limiter is not None:
        app.state.ws_limiter = limiter
    return app


class Wire:
    """One client. ``crosses``: the frames that are on their way when the server closes the socket."""

    def __init__(self, app, session="s1", crosses=(), token="t"):
        self._inbox, self._sent, self._crosses, self._gone = asyncio.Queue(), asyncio.Queue(), crosses, False
        self.code = self.reason = None
        self.greeted_at = None  # when the server sent its first frame (monotonic)
        self._inbox.put_nowait({"type": "websocket.connect"})
        path = f"{BASE}/ws/{session}"
        scope = {"type": "websocket", "scheme": "ws", "path": path, "raw_path": path.encode(), "root_path": "",
                 "headers": [], "query_string": f"token={token}".encode(), "subprotocols": [], "client": ("test", 1),
                 "server": ("test", 80)}
        self.handler = asyncio.create_task(app(scope, self._inbox.get, self._send))

    async def _send(self, message):
        if self._gone:
            raise OSError("client disconnected")
        if message["type"] == "websocket.send":
            self.greeted_at = self.greeted_at or time.monotonic()
            self._sent.put_nowait(json.loads(message["text"]))
        elif message["type"] == "websocket.close":
            self.code, self.reason = message["code"], message.get("reason")
            for frame in self._crosses:
                self.say(frame)
            self.leave()
            # As in uvicorn, a close ends when what the client sent before is read.
            while any(sent["type"] == "websocket.receive" for sent in self._inbox._queue):
                await asyncio.sleep(0.005)

    def say(self, *frames):
        for frame in frames:
            text = frame if isinstance(frame, str) else json.dumps(frame)
            self._inbox.put_nowait({"type": "websocket.receive", "text": text})

    async def hear(self, count=1, seconds=3):
        async with asyncio.timeout(seconds):
            return [await self._sent.get() for _ in range(count)]

    def leave(self):
        self._gone = True
        self._inbox.put_nowait({"type": "websocket.disconnect", "code": 1006})

    async def ended(self, seconds=5):
        """Wait until the server has closed the socket, or the client has left. The frames that nobody has heard."""
        async with asyncio.timeout(seconds):
            await self.handler
        return [self._sent.get_nowait() for _ in range(self._sent.qsize())]


def stub_screen(text):
    """Instead of ``screen_local``: the lexicon takes 10 to 20 CPU seconds to load."""
    return ScreenResult(level=CrisisLevel.HIGH if CRISIS_TEXT in text else CrisisLevel.NONE, categories=frozenset(),
                        rule_ids=(), negated_rule_ids=(), lexicon_version="test")


def kinds(frames):
    """The type of each frame, or the code of an error."""
    return [frame.get("code", frame["type"]) for frame in frames]
