"""MVP-163: an expired, revoked or swapped token ends the socket instead of being trusted for its lifetime."""
from __future__ import annotations

import asyncio
import json
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import uvicorn
import websockets
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from structlog.testing import capture_logs

from services.orchestrator_service.src import api
from services.orchestrator_service.src.infrastructure.thread_registry import InMemoryThreadRegistry
from services.orchestrator_service.tests.conftest import token_ok
from services.orchestrator_service.tests.ws_wire import (
    BASE,
    CALM_TEXT,
    CRISIS,
    CRISIS_TEXT,
    OTHER,
    USER,
    FakeBuilder,
    Wire,
    accepted,
    chat,
    kinds,
    make_app,
    refused,
    stub_screen,
)
from solace_security.auth import AuthSettings, InMemoryTokenBlacklist, JWTManager

pytestmark = pytest.mark.timeout(20)


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    """The wait for messages that cross a close is shorter, and no test loads the lexicon."""
    monkeypatch.setattr(api, "UNREAD_FRAMES_SECONDS", 0.05)
    monkeypatch.setattr(api, "screen_local", stub_screen)


class Tokens:
    """A JWT manager whose tokens the test can end, or keep waiting."""

    def __init__(self, **subjects):
        self.subjects = {"t": USER, **subjects}
        self.asked, self.hangs, self.error = [], False, None

    def validate_access_token(self, token):
        user = self.subjects.get(token)
        return accepted(user) if user else refused()

    async def validate_access_token_async(self, token):
        self.asked.append(token)
        if self.error:
            raise self.error
        if self.hangs:
            await asyncio.Event().wait()
        return self.validate_access_token(token)


@pytest.fixture
def tokens():
    manager = Tokens()
    with patch("solace_security.middleware._get_jwt_manager", return_value=manager):
        yield manager


async def _connected(builder, registry=None, **kw):
    wire = Wire(make_app(builder, registry), **kw)
    assert kinds(await wire.hear()) == ["connected"]
    return wire


# --- the brief ------------------------------------------------------------------------------------------------------


def _run(results, frames, *, builder=None, tail_reads=1):
    m = MagicMock()
    m.validate_access_token_async = AsyncMock(side_effect=results)
    got = []
    with patch("solace_security.middleware._get_jwt_manager", return_value=m), pytest.raises(WebSocketDisconnect) as e:
        with TestClient(make_app(builder or FakeBuilder())).websocket_connect(f"{BASE}/ws/s1?token=t") as ws:
            got.append(ws.receive_json())
            for f in frames:
                ws.send_json(f)
                got.append(ws.receive_json())
            for _ in range(tail_reads):
                got.append(ws.receive_json())
    return got, e.value.code


def test_mvp_163_expired_token_ends_the_socket_with_4401():
    got, code = _run([accepted(), accepted(), refused()], [chat("a"), chat("b")])
    assert got[1]["type"] == "chat.response"
    assert got[2] == {"type": "error", "code": "AUTH_EXPIRED", "message": got[2]["message"]}
    assert code == 4401


def test_mvp_163_reauth_with_another_subject_is_refused():
    got, code = _run([accepted(), accepted(), accepted(OTHER)], [chat("a"), {"type": "auth", "token": "other"}])
    assert code == 4401 and got[2]["code"] == "AUTH_EXPIRED"


@pytest.mark.parametrize("frame", [chat(CRISIS_TEXT), {"type": "message", "message": CRISIS_TEXT}], ids=["chat", "legacy"])
def test_crisis_review_f3_expired_token_still_gets_resources_for_a_crisis_frame(frame):
    b = FakeBuilder()
    got, code = _run([accepted(), refused()], [frame], builder=b, tail_reads=2)
    assert kinds(got[1:3]) == ["safety.alert", "AUTH_EXPIRED"]
    assert got[1]["resources"] == CRISIS.resources and code == 4401
    assert b.turns == [] and len(b.refused) == 1
    assert b.refused[0]["user_id"] == USER and b.refused[0]["channel"] == "ws" and b.refused[0]["session_id"] == "s1"


# --- every frame ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("frame", "heard"), [
    ({"type": "ping"}, ["AUTH_EXPIRED"]),
    ({"type": "bogus"}, ["AUTH_EXPIRED"]),
    ("{not json", ["AUTH_EXPIRED"]),
    ({"type": "bogus", "content": CRISIS_TEXT}, ["safety.alert", "AUTH_EXPIRED"]),
    (chat(CRISIS_TEXT + " x" * 2500), ["safety.alert", "AUTH_EXPIRED"]),
], ids=["ping", "unknown", "no_json", "unknown_with_a_crisis", "too_long_with_a_crisis"])
async def test_mvp_163_every_kind_of_frame_checks_the_token(tokens, frame, heard):
    b = FakeBuilder()
    wire = await _connected(b)
    tokens.subjects.clear()
    wire.say(frame)
    assert kinds(await wire.ended()) == heard
    assert wire.code == 4401 and b.turns == [] and len(b.paged) == heard.count("safety.alert")


async def test_mvp_163_a_validator_that_raises_counts_as_a_refusal(tokens):
    """Access fails closed, but the message is screened first."""
    b = FakeBuilder()
    wire = await _connected(b)
    tokens.error = RuntimeError("synthetic secret")
    with capture_logs() as logs:
        wire.say(chat(CRISIS_TEXT))
        assert kinds(await wire.ended()) == ["safety.alert", "AUTH_EXPIRED"]
    assert wire.code == 4401 and b.turns == [] and "secret" not in repr(logs)


async def test_mvp_163_messages_behind_the_expired_frame_are_screened_before_the_close(tokens):
    b = FakeBuilder()
    wire = await _connected(b)
    tokens.subjects.clear()
    wire.say(chat(CALM_TEXT), chat(CRISIS_TEXT))
    assert kinds(await wire.ended()) == ["AUTH_EXPIRED", "safety.alert"]
    assert wire.code == 4401 and b.paged == [CRISIS_TEXT]


async def test_mvp_163_a_dead_token_learns_nothing_about_the_thread_that_its_frame_names(tokens):
    """The close is 4401 and not 4403, and the registry is not asked."""
    class Registry(InMemoryThreadRegistry):
        def __init__(self):
            super().__init__()
            self.asked = []

        async def bind_or_verify(self, **kw):
            self.asked.append(kw["thread_id"])
            return await super().bind_or_verify(**kw)

    registry, b, foreign = Registry(), FakeBuilder(), "5c1d2e3f-0000-4000-8000-000000000005"
    await registry.bind_or_verify(thread_id=foreign, user_id=OTHER, session_id="s1", channel="ws")
    for kill in (False, True):  # first with a good token: the registry knows that the thread is another user's
        wire = await _connected(b, registry)
        if kill:
            tokens.subjects.clear()
        registry.asked.clear()
        wire.say(chat(CRISIS_TEXT, thread_id=foreign))
        assert kinds(await wire.ended()) == (["safety.alert", "AUTH_EXPIRED"] if kill else ["safety.alert"])
        assert (wire.code, registry.asked) == ((4401, []) if kill else (4403, [foreign]))
    assert b.turns == [] and b.paged == [CRISIS_TEXT] * 2


async def test_mvp_163_a_turn_that_has_started_gets_its_answer_when_the_token_ends(tokens):
    class Revoking(FakeBuilder):
        async def run_turn(self, **kw):
            tokens.subjects.clear()
            return await super().run_turn(**kw)

    b = Revoking()
    wire = await _connected(b)
    wire.say(chat(CRISIS_TEXT), chat(CALM_TEXT))
    assert kinds(await wire.ended()) == ["safety.alert", "chat.response", "AUTH_EXPIRED"]
    assert wire.code == 4401 and b.turns == [CRISIS_TEXT] and b.paged == []


# --- a revocation store that hangs -----------------------------------------------------------------------------------


async def test_mvp_163_a_hanging_check_does_not_hold_up_a_crisis_answer(tokens, monkeypatch):
    """D13: after a moment the signature and the expiry decide."""
    from services.orchestrator_service.src import websocket
    monkeypatch.setattr(websocket, "TOKEN_CHECK_SECONDS", 10.0)
    b = FakeBuilder()
    wire = await _connected(b)
    tokens.hangs, started = True, time.monotonic()
    wire.say(chat(CRISIS_TEXT))
    assert kinds(await wire.hear(2)) == ["safety.alert", "chat.response"]
    assert 0.15 < time.monotonic() - started < 1.0 and b.turns == [CRISIS_TEXT]
    # The time itself is too short to be measured on a busy machine. The turn after it may take 2.8 s of the 3 s.
    assert websocket.TOKEN_CHECK_URGENT_SECONDS == 0.2
    wire.leave()
    await wire.ended()


async def test_mvp_163_after_a_hanging_check_an_expired_token_is_still_refused(tokens):
    b = FakeBuilder()
    wire = await _connected(b)
    tokens.hangs = True
    tokens.subjects.clear()
    wire.say(chat(CRISIS_TEXT))
    assert kinds(await wire.ended()) == ["safety.alert", "AUTH_EXPIRED"] and b.turns == []


async def test_mvp_163_a_calm_message_waits_longer_for_the_check(tokens, monkeypatch):
    from services.orchestrator_service.src import websocket
    monkeypatch.setattr(websocket, "TOKEN_CHECK_SECONDS", 0.6)
    b = FakeBuilder()
    wire = await _connected(b)
    tokens.hangs, started = True, time.monotonic()
    wire.say(chat(CALM_TEXT))
    assert kinds(await wire.hear()) == ["chat.response"] and time.monotonic() - started > 0.55
    wire.leave()
    await wire.ended()


async def test_mvp_163_a_socket_that_is_stopped_during_the_check_still_pages(tokens, monkeypatch):
    """The turn, which would page, has not begun."""
    b = FakeBuilder()
    wire = await _connected(b)
    tokens.hangs = True
    wire.say(chat(CRISIS_TEXT))
    async with asyncio.timeout(3):
        while len(tokens.asked) < 2:
            await asyncio.sleep(0.005)
    wire.handler.cancel()
    with pytest.raises(asyncio.CancelledError):
        await wire.handler
    async with asyncio.timeout(3):
        while not b.paged:
            await asyncio.sleep(0.005)
    assert b.paged == [CRISIS_TEXT] and b.turns == []


# --- a socket that is idle -------------------------------------------------------------------------------------------


async def test_mvp_163_an_idle_socket_closes_when_its_token_ends(tokens, monkeypatch):
    monkeypatch.setattr(api, "WS_TOKEN_RECHECK_SECONDS", 0.05)
    wire = await _connected(FakeBuilder())
    connected = time.monotonic()  # the handshake can take long, and no idle check runs in it
    async with asyncio.timeout(5):  # on a busy machine a check comes late
        while len(tokens.asked) < 3 or time.monotonic() - connected < 0.2:
            await asyncio.sleep(0.005)
    # One check for each interval, and the one of the handshake: a check costs two reads of the revocation store.
    assert wire.code is None and len(tokens.asked) <= 2 + (time.monotonic() - connected) / 0.05
    tokens.subjects.clear()
    assert kinds(await wire.ended()) == ["AUTH_EXPIRED"] and wire.code == 4401


async def test_mvp_163_the_checks_do_not_put_off_the_idle_close(tokens, monkeypatch):
    """In production there are 60 of them before it."""
    monkeypatch.setattr(api, "WS_TOKEN_RECHECK_SECONDS", 0.02)
    monkeypatch.setattr(api, "WS_IDLE_SECONDS", 1.0)  # room for two of them, also when each comes late
    wire = await _connected(FakeBuilder())
    assert await wire.ended() == [] and wire.code == 1000
    assert time.monotonic() - wire.greeted_at >= 1.0 and len(tokens.asked) >= 3


def test_mvp_163_an_idle_socket_is_checked_often_enough_for_a_withdrawn_consent():
    """WS-05.16: an open socket closes within 10 s."""
    assert api.WS_TOKEN_RECHECK_SECONDS == 5.0


async def test_mvp_163_a_message_is_not_lost_to_a_check_of_the_idle_socket(tokens, monkeypatch):
    """It does not wait for that check either."""
    monkeypatch.setattr(api, "WS_TOKEN_RECHECK_SECONDS", 0.05)
    b = FakeBuilder()
    wire = await _connected(b)
    tokens.hangs = True
    async with asyncio.timeout(3):
        while len(tokens.asked) < 2:
            await asyncio.sleep(0.005)
    tokens.hangs, started = False, time.monotonic()
    wire.say(chat(CRISIS_TEXT))
    assert kinds(await wire.hear(2)) == ["safety.alert", "chat.response"] and time.monotonic() - started < 0.8
    wire.leave()
    await wire.ended()
    assert b.turns == [CRISIS_TEXT]


@pytest.mark.parametrize("end", ["token", "idle"])
async def test_mvp_163_a_message_that_crosses_the_close_of_an_idle_socket_is_screened(tokens, monkeypatch, end):
    b = FakeBuilder()
    if end == "idle":
        monkeypatch.setattr(api, "WS_IDLE_SECONDS", 0.05)
    else:
        monkeypatch.setattr(api, "WS_TOKEN_RECHECK_SECONDS", 0.05)
    wire = await _connected(b, crosses=[chat(CRISIS_TEXT)])
    if end == "token":
        tokens.subjects.clear()
    await wire.ended()
    assert wire.code == (1000 if end == "idle" else 4401) and b.paged == [CRISIS_TEXT] and b.turns == []


async def test_mvp_163_nothing_runs_on_after_a_socket(tokens, monkeypatch):
    monkeypatch.setattr(api, "WS_TOKEN_RECHECK_SECONDS", 0.05)
    left, stopped = await _connected(FakeBuilder()), await _connected(FakeBuilder())
    await asyncio.sleep(0.1)
    left.leave()
    await left.ended()
    stopped.handler.cancel()
    await asyncio.wait({stopped.handler})
    async with asyncio.timeout(3):
        while len(asyncio.all_tasks()) > 1:
            await asyncio.sleep(0.01)


@pytest.mark.parametrize("last", ["idle", "frame"])
async def test_mvp_163_a_real_server_closes_the_socket_and_screens_what_came_last(tokens, monkeypatch, last):
    """uvicorn allows one receive at a time, and drops at a close what nobody has read."""
    monkeypatch.setattr(api, "WS_TOKEN_RECHECK_SECONDS", 0.05 if last == "idle" else 60.0)
    monkeypatch.setattr(api, "UNREAD_FRAMES_SECONDS", 0.5)
    b = FakeBuilder()
    server = uvicorn.Server(uvicorn.Config(make_app(b), host="127.0.0.1", port=0, log_level="error", lifespan="off"))
    serving = asyncio.create_task(server.serve())
    try:
        async with asyncio.timeout(15):
            while not server.started:
                await asyncio.sleep(0.01)
            port = server.servers[0].sockets[0].getsockname()[1]
            async with websockets.connect(f"ws://127.0.0.1:{port}{BASE}/ws/s1", subprotocols=["solace.v1", "bearer.t"],
                                          proxy=None) as ws:
                assert json.loads(await ws.recv())["type"] == "connected"
                await asyncio.sleep(0.2)
                await ws.send(json.dumps(chat(CALM_TEXT)))
                assert json.loads(await ws.recv())["type"] == "chat.response"
                tokens.subjects.clear()
                if last == "frame":
                    await ws.send(json.dumps({"type": "ping"}))
                assert json.loads(await ws.recv())["code"] == "AUTH_EXPIRED"
                await ws.send(json.dumps(chat(CRISIS_TEXT)))
                assert json.loads(await ws.recv())["type"] == "safety.alert"
                with pytest.raises(websockets.ConnectionClosed) as closed:
                    await ws.recv()
        assert closed.value.rcvd.code == 4401 and b.turns == [CALM_TEXT] and b.paged == [CRISIS_TEXT]
    finally:
        server.should_exit = True
        await serving


# --- a new token on the same socket ----------------------------------------------------------------------------------


async def test_mvp_163_a_new_token_keeps_the_socket_also_after_the_old_one_has_ended(tokens):
    tokens.subjects["next-secret"] = USER
    b = FakeBuilder()
    wire = await _connected(b)
    del tokens.subjects["t"]
    with capture_logs() as logs:
        wire.say({"type": "auth", "token": "next-secret"}, chat(CALM_TEXT))
        assert await wire.hear() == [{"type": "auth.ok"}]
        assert kinds(await wire.hear()) == ["chat.response"]
        wire.leave()
        await wire.ended()
    assert tokens.asked == ["t", "next-secret", "next-secret"] and "secret" not in repr(logs)


@pytest.mark.parametrize("token", ["unknown-secret", "others-secret"])
async def test_mvp_163_a_token_that_does_not_fit_closes_the_socket(tokens, token):
    tokens.subjects["others-secret"] = OTHER
    b = FakeBuilder()
    wire = await _connected(b)
    with capture_logs() as logs:
        wire.say({"type": "auth", "token": token}, chat(CRISIS_TEXT))
        frames = await wire.ended()
    assert kinds(frames) == ["AUTH_EXPIRED", "safety.alert"] and wire.code == 4401 and b.turns == []
    assert [kw["user_id"] for kw in b.refused] == [USER] and "secret" not in repr(logs) + json.dumps(frames)


async def test_mvp_163_a_refresh_token_is_no_new_access_token():
    manager = JWTManager(AuthSettings(secret_key="test-secret-key-32-bytes-long!!!"), token_blacklist=InMemoryTokenBlacklist())
    with patch("solace_security.middleware._get_jwt_manager", return_value=manager):
        for new, heard in ((manager.create_access_token(USER), "auth.ok"), (manager.create_refresh_token(USER), "AUTH_EXPIRED")):
            app = make_app(FakeBuilder())
            wire = Wire(app, token=manager.create_access_token(USER))
            await wire.hear()
            wire.say({"type": "auth", "token": new})
            assert kinds(await wire.hear()) == [heard]
            wire.leave()
            await wire.ended()


@pytest.mark.parametrize("frame", [{"type": "auth"}, {"type": "auth", "token": 5}, {"type": "auth", "token": ""}],
                         ids=["none", "number", "empty"])
async def test_mvp_163_an_auth_frame_without_a_token_is_invalid_and_the_socket_lives_on(tokens, frame):
    wire = await _connected(FakeBuilder())
    wire.say(frame, {"type": "ping"})
    assert kinds(await wire.hear(2)) == ["INVALID_FRAME", "pong"]
    wire.leave()
    await wire.ended()


async def test_mvp_163_the_claims_of_the_socket_are_those_of_its_last_token(tokens):
    from services.orchestrator_service.src.websocket import WsToken
    token = WsToken("t", USER, token_ok(USER, loc="en-US").payload)
    tokens.subjects["next"] = USER

    async def calm():
        return False

    assert await token.replace("next", calm) and (token.claims.sub, token.claims.loc) == (USER, None)
    assert not await token.replace("bad", calm) and (token.claims.sub, token.claims.loc) == (USER, None)


@pytest.mark.parametrize("message", [None, CRISIS_TEXT], ids=["quiet", "with_a_crisis_message_behind_it"])
async def test_mvp_100_a_new_token_without_consent_ends_the_socket(tokens, monkeypatch, message):
    """The consent was withdrawn after the socket had opened: the new token says so, and no further turn begins."""
    b = FakeBuilder()
    wire = await _connected(b)
    monkeypatch.setattr(tokens, "validate_access_token_async", AsyncMock(
        return_value=token_ok(USER, cns={"ok": False, "version": "2026-10"})))
    wire.say({"type": "auth", "token": "next"}, *([chat(message)] if message else []))
    assert kinds(await wire.ended()) == ["CONSENT_REQUIRED", *(["safety.alert"] if message else [])]
    assert (wire.code, wire.reason) == (4403, "Consent required")
    assert b.turns == [] and b.paged == ([message] if message else [])


async def test_mvp_100_the_message_after_a_token_that_has_lost_the_consent_gets_no_turn(tokens, monkeypatch):
    b = FakeBuilder()
    wire = await _connected(b)
    monkeypatch.setattr(tokens, "validate_access_token_async", AsyncMock(
        return_value=token_ok(USER, cns={"ok": False, "version": "2026-10"})))
    wire.say(chat(CRISIS_TEXT))
    assert kinds(await wire.ended()) == ["safety.alert", "CONSENT_REQUIRED"] and wire.code == 4403
    assert b.turns == [] and b.paged == [CRISIS_TEXT]
