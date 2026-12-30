"""MVP-294: on reconnect the client learns the last completed turn and recovers it from durable history."""
from __future__ import annotations

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from services.orchestrator_service.src import api
from services.orchestrator_service.src.infrastructure.thread_registry import InMemoryThreadRegistry
from services.orchestrator_service.src.main import assert_replay_allowed
from services.orchestrator_service.tests.ws_wire import (
    BASE,
    CALM_TEXT,
    CRISIS_TEXT,
    OTHER,
    USER,
    FakeBuilder,
    Wire,
    accepted,
    chat,
    kinds,
    make_app,
    stub_screen,
)
from solace_infrastructure.runtime import StartupDependencyError

pytestmark = pytest.mark.timeout(20)

THREAD = "3f2c1b0a-0000-4000-8000-0000000000aa"


@pytest.fixture(autouse=True)
def signed_in(monkeypatch):
    monkeypatch.setattr(api, "UNREAD_FRAMES_SECONDS", 0.05)
    monkeypatch.setattr(api, "screen_local", stub_screen)
    m = MagicMock()
    m.validate_access_token_async = AsyncMock(side_effect=lambda token: accepted(OTHER if token == "other" else USER))
    with patch("solace_security.middleware._get_jwt_manager", return_value=m):
        yield


async def _hello(app, **kw):
    wire = Wire(app, **kw)
    [hello] = await wire.hear()
    assert hello["type"] == "connected"
    return wire, hello


async def _leave(wire):
    wire.leave()
    await wire.ended()


# --- the brief ------------------------------------------------------------------------------------------------------


def test_mvp_294_connected_frame_names_the_last_completed_turn():
    client = TestClient(make_app(FakeBuilder()))
    with client.websocket_connect(f"{BASE}/ws/s1?token=t") as ws:
        assert ws.receive_json()["last_turn_id"] is None
        ws.send_json({"type": "chat.message", "content": "hi"})
        turn = ws.receive_json()["turn_id"]
    with client.websocket_connect(f"{BASE}/ws/s1?token=t") as ws:
        hello = ws.receive_json()
    assert hello["last_turn_id"] == turn and hello["recovery"] == "history"


@pytest.mark.parametrize("environment", ["staging", "production"])
def test_mvp_294_strict_refuses_the_in_memory_replay_buffer(environment):
    with pytest.raises(StartupDependencyError):
        assert_replay_allowed(environment=environment, enable_ws_replay=True)
    assert assert_replay_allowed(environment=environment, enable_ws_replay=False) is None
    assert assert_replay_allowed(environment="development", enable_ws_replay=True) is None


def test_mvp_294_a_strict_bare_environment_refuses_it_too(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    with pytest.raises(StartupDependencyError):
        assert_replay_allowed(environment="development", enable_ws_replay=True)


# --- the first frame ------------------------------------------------------------------------------------------------


async def test_mvp_294_the_first_frame_has_the_documented_fields_only():
    """Nothing else of the binding goes out: it holds the sessions at the providers."""
    registry, own = InMemoryThreadRegistry(), f"{USER}:s1"
    await registry.bind_or_verify(thread_id=own, user_id=USER, session_id="s1", channel="ws")
    await registry.set_provider_session(own, USER, "therapy", uuid4())
    wire, hello = await _hello(make_app(FakeBuilder(), registry))
    assert hello == {"type": "connected", "session_id": "s1", "thread_id": own, "connection_id": hello["connection_id"],
                     "last_turn_id": None, "recovery": "history"}
    await _leave(wire)


async def test_mvp_294_a_turn_on_another_thread_does_not_count():
    registry = InMemoryThreadRegistry()
    app = make_app(FakeBuilder(), registry)
    wire, _ = await _hello(app)
    wire.say(chat(CALM_TEXT, thread_id=THREAD))
    await wire.hear()
    await _leave(wire)
    wire, hello = await _hello(app)
    assert hello["last_turn_id"] is None
    await _leave(wire)


class SlowRegistry(InMemoryThreadRegistry):
    """Waits before each call. ``gate`` holds a call until it is set."""

    def __init__(self, *, bind=None, note=None):
        super().__init__()
        self._bind, self._note, self.notes = bind, note, []

    async def bind_or_verify(self, **kw):
        if self._bind:
            await self._bind.wait()
        return await super().bind_or_verify(**kw)

    async def record_turn(self, thread_id, user_id, turn_id, **took):
        if self._note:
            await self._note.wait()
        self.notes.append(turn_id)
        return await super().record_turn(thread_id, user_id, turn_id, **took)


async def test_mvp_294_a_registry_that_hangs_holds_up_the_first_frame_for_a_moment_only(monkeypatch):
    assert api.LAST_TURN_SECONDS == 0.5
    b, app = FakeBuilder(), make_app(FakeBuilder(), SlowRegistry(bind=asyncio.Event()))
    app.state.graph_builder, started = b, time.monotonic()
    wire, hello = await _hello(app)
    assert hello["last_turn_id"] is None and time.monotonic() - started < 1.5
    wire.say(chat(CRISIS_TEXT))  # and the chat works
    assert kinds(await wire.hear(2)) == ["safety.alert", "chat.response"]
    await _leave(wire)


async def test_mvp_294_a_registry_that_fails_still_gives_the_first_frame():
    registry = InMemoryThreadRegistry()
    registry.bind_or_verify = AsyncMock(side_effect=OSError("synthetic"))
    wire, hello = await _hello(make_app(FakeBuilder(), registry))
    assert hello["last_turn_id"] is None
    await _leave(wire)


async def test_mvp_294_the_next_frame_waits_for_the_note_of_the_turn_before(monkeypatch):
    """Two notes at the same time could end in the wrong order, and the older turn would be the last one for good."""
    monkeypatch.setattr(api, "TURN_NOTE_SECONDS", 5.0)
    gate = asyncio.Event()
    b = FakeBuilder()
    wire, _ = await _hello(make_app(b, SlowRegistry(note=gate)))
    wire.say(chat("one"), chat("two"))
    assert kinds(await wire.hear()) == ["chat.response"]  # the reply itself does not wait
    await asyncio.sleep(0.1)
    assert b.turns == ["one"]
    gate.set()
    assert kinds(await wire.hear()) == ["chat.response"] and b.turns == ["one", "two"]
    await _leave(wire)


async def test_mvp_294_a_note_that_hangs_holds_up_the_next_frame_for_a_moment_only():
    assert api.TURN_NOTE_SECONDS <= 0.15
    b = FakeBuilder()
    wire, _ = await _hello(make_app(b, SlowRegistry(note=asyncio.Event())))
    started = time.monotonic()
    wire.say(chat(CALM_TEXT), chat(CRISIS_TEXT))
    assert kinds(await wire.hear(3)) == ["chat.response", "safety.alert", "chat.response"]
    assert time.monotonic() - started < 1.5
    await _leave(wire)
