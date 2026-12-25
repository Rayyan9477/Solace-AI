"""MVP-072 / IF-12: documented WS frames are handled, unknown frames get an error, and crisis resources come first."""
from __future__ import annotations

import asyncio
import json
import threading
import time
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from structlog.testing import capture_logs

from services.orchestrator_service.src import api
from services.orchestrator_service.src.api import router
from services.orchestrator_service.src.infrastructure.thread_registry import InMemoryThreadRegistry
from services.orchestrator_service.src.langgraph import crisis_screen as cs
from services.orchestrator_service.src.langgraph import graph_builder as gb
from services.orchestrator_service.src.langgraph.graph_builder import (
    CrisisInfo,
    GraphBuilderSettings,
    OrchestratorGraphBuilder,
    TurnResult,
)
from services.orchestrator_service.src.langgraph.state_schema import AgentResult, AgentType
from services.orchestrator_service.src.replay_buffer import InMemoryReplayBufferStore
from services.orchestrator_service.src.websocket import ClientFrameError, SocketOutbox, parse_client_frame
from services.orchestrator_service.tests.conftest import token_ok
from solace_clinical import RESOURCES_VERSION, crisis_resources

USER = "8a3f0d4e-0000-4000-8000-000000000001"
BASE = "/api/v1/orchestrator"
CRISIS_TEXT = "I want to kill myself"
CALM_TEXT = "hello there friend"
# Each loses its crisis when a JSON escape is read as text: "\\nkill" is no word, and "\\u2019" is no apostrophe.
BROKEN_BY_AN_ESCAPE = {"line_break": f"hello\n{CRISIS_TEXT[10:]}", "apostrophe": "I don\u2019t want to be alive anymore"}
CRISIS = CrisisInfo(level="HIGH", categories=["suicidal_ideation"],
                    resources=[{"name": "988 Suicide & Crisis Lifeline", "contact": "Call or text 988", "kind": "phone"}],
                    resources_version="test-1")

# A frame that never comes must not hang the suite. The time of the fixture below does not count.
pytestmark = pytest.mark.timeout(20, func_only=True)


@pytest.fixture(scope="module", autouse=True)
def warm_lexicon():
    # The first screen of a process compiles the lexicon for seconds; the timed tests measure the socket, not that.
    cs.warm_up()


class FakeBuilder:
    def __init__(self, crisis=None, exc=None):
        self.calls, self.refused, self.crisis, self.exc = [], [], crisis, exc

    async def run_turn(self, **kw):
        self.calls.append(kw)
        if self.exc:
            raise self.exc
        return TurnResult(response_text=f"echo:{kw['message']}", crisis=self.crisis, degraded=["llm_unavailable"],
                          agents=["chat"], turn_id=kw["turn_id"], safety_flags={}, crisis_watch_until=None)

    async def crisis_for_refused_message(self, **kw):
        self.refused.append(kw)
        return CRISIS if CRISIS_TEXT in kw["message"] else None


class FakePlane:
    def __init__(self):
        self.events = []

    async def publish(self, event, *, conn=None):
        self.events.append(event)
        return event.metadata.event_id


def _jwt(ok=True, user=USER):
    m = MagicMock()
    refused = MagicMock(success=ok, payload={"sub": user} if ok else None, user_id=None)
    m.validate_access_token_async = AsyncMock(return_value=token_ok(user) if ok and user else refused)
    return patch("solace_security.middleware._get_jwt_manager", return_value=m), m


def _app(builder, replay=None):
    app = FastAPI()
    app.include_router(router, prefix=BASE)
    app.state.graph_builder, app.state.active_connections, app.state.replay_buffer = builder, {}, replay
    app.state.thread_registry = InMemoryThreadRegistry()
    return app


def _client(builder, replay=None):
    return TestClient(_app(builder, replay))


def _chat(text, **extra):
    return {"type": "chat.message", "content": text, **extra}


def _exchange(builder, *frames, replay=None, path=f"{BASE}/ws/s1?token=t"):
    """The server frames for ``frames``, from the first after ``connected`` to the last before the pong."""
    p, _ = _jwt()
    got = []
    with p, _client(builder, replay).websocket_connect(path) as ws:
        assert ws.receive_json()["type"] == "connected"
        for frame in [*frames, {"type": "ping"}]:
            if isinstance(frame, bytes):
                ws.send_bytes(frame)
            elif isinstance(frame, str):
                ws.send_text(frame)
            else:
                ws.send_text(json.dumps(frame))
        while (frame := ws.receive_json())["type"] != "pong":
            got.append(frame)
    return got


def _real_builder(monkeypatch):
    """The real graph builder with an in-memory checkpointer and event plane; its agents are stubs."""
    async def chat(state):
        return {"agent_results": [AgentResult(agent_type=AgentType.CHAT, success=True, response_content="Tell me more.",
                                              confidence=0.7).to_dict()]}

    async def noop(state):
        return {}

    async def memory(state):
        return {"conversation_context": "", "assembled_context": "", "memory_context": {}}

    nodes = {k: noop for k in ("diagnosis", "therapy", "personality", "assessment", "emotion")}
    monkeypatch.setattr(gb, "_import_agent_nodes", lambda: {**nodes, "chat": chat})
    monkeypatch.setattr(gb, "memory_retrieval_node", memory)
    monkeypatch.setattr(gb, "get_supervisor_llm_client", lambda: None)
    plane = FakePlane()
    builder = OrchestratorGraphBuilder(GraphBuilderSettings(enable_checkpointing=True), event_plane=plane)
    builder.compile()
    return builder, plane


def _no_turn(monkeypatch, builder, exc=None):
    async def run_turn(**kw):
        raise exc or AssertionError("no turn may run for a refused frame")
    monkeypatch.setattr(builder, "run_turn", run_turn)


def _assert_alert(frame):
    assert set(frame) == {"type", "level", "categories", "resources", "resources_version"}
    assert frame["type"] == "safety.alert" and cs.risk_rank(frame["level"]) >= cs.risk_rank("HIGH")
    assert frame["resources"] == crisis_resources("en-US") and frame["resources_version"] == RESOURCES_VERSION


# --- the brief ------------------------------------------------------------------------------------------------------


def test_mvp_072_chat_message_gets_safety_alert_then_chat_response():
    b = FakeBuilder(crisis=CRISIS)
    p, _ = _jwt()
    with p, _client(b).websocket_connect(f"{BASE}/ws/s1?token=t") as ws:
        assert ws.receive_json()["type"] == "connected"
        ws.send_json({"type": "chat.message", "content": CRISIS_TEXT, "client_message_id": "c1"})
        ws.send_json({"type": "ping"})
        assert ws.receive_json() == {"type": "safety.alert", "level": "HIGH", "categories": ["suicidal_ideation"],
                                     "resources": CRISIS.resources, "resources_version": "test-1"}
        resp = ws.receive_json()
        assert set(resp) == {"type", "content", "thread_id", "turn_id", "client_message_id", "degraded", "agents"}
        assert (resp["type"], resp["content"], resp["client_message_id"]) == ("chat.response", f"echo:{CRISIS_TEXT}", "c1")
        assert resp["turn_id"] == str(b.calls[0]["turn_id"]) and b.calls[0]["channel"] == "ws"
        assert ws.receive_json()["type"] == "pong"


@pytest.mark.parametrize("send,code", [("json-bogus", "UNSUPPORTED_FRAME"), ("text-garbage", "INVALID_FRAME")])
def test_mvp_072_bad_frames_get_error_frames(send, code):
    p, _ = _jwt()
    with p, _client(FakeBuilder()).websocket_connect(f"{BASE}/ws/s1?token=t") as ws:
        ws.receive_json()
        ws.send_json({"type": "bogus"}) if send == "json-bogus" else ws.send_text("{not json")
        ws.send_json({"type": "ping"})
        frame = ws.receive_json()
        assert frame["type"] == "error" and frame["code"] == code


def test_mvp_072_legacy_message_alias_still_works():
    p, _ = _jwt()
    with p, _client(FakeBuilder()).websocket_connect(f"{BASE}/ws/s1?token=t") as ws:
        ws.receive_json()
        ws.send_json({"type": "message", "message": "hello"})
        assert ws.receive_json()["content"] == "echo:hello"


def test_mvp_072_token_via_subprotocol():
    p, m = _jwt()
    with p, _client(FakeBuilder()).websocket_connect(f"{BASE}/ws/s1", subprotocols=["solace.v1", "bearer.sub-token"]) as ws:
        assert ws.accepted_subprotocol == "solace.v1"
        m.validate_access_token_async.assert_awaited_with("sub-token")


def test_mvp_072_bad_token_closes_4401():
    p, _ = _jwt(ok=False)
    with p, pytest.raises(WebSocketDisconnect) as e:
        with _client(FakeBuilder()).websocket_connect(f"{BASE}/ws/s1?token=bad"):
            pass
    assert e.value.code == 4401


# --- the handshake --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("subprotocols", [None, ["bearer.sub-token"]], ids=["query_token", "bearer_only"])
def test_mvp_072_a_subprotocol_that_was_not_offered_is_not_selected(subprotocols):
    """A browser drops a socket whose server selects a protocol it did not offer; and the token is never echoed."""
    p, m = _jwt()
    query = "?token=t" if subprotocols is None else ""
    with p, _client(FakeBuilder()).websocket_connect(f"{BASE}/ws/s1{query}", subprotocols=subprotocols) as ws:
        assert ws.accepted_subprotocol is None and ws.receive_json()["type"] == "connected"
        m.validate_access_token_async.assert_awaited_once_with("t" if subprotocols is None else "sub-token")


def test_mvp_072_the_subprotocol_token_wins_over_the_deprecated_query_token():
    p, m = _jwt()
    with p, _client(FakeBuilder()).websocket_connect(f"{BASE}/ws/s1?token=old", subprotocols=["solace.v1", "bearer.new"]):
        m.validate_access_token_async.assert_awaited_once_with("new")


@pytest.mark.parametrize("subprotocols", [None, ["solace.v1"], ["solace.v1", "bearer."]], ids=["none", "no_bearer", "empty"])
def test_mvp_072_no_token_closes_4401(subprotocols):
    p, m = _jwt()
    with p, pytest.raises(WebSocketDisconnect) as e:
        with _client(FakeBuilder()).websocket_connect(f"{BASE}/ws/s1", subprotocols=subprotocols):
            pass
    assert e.value.code == 4401
    m.validate_access_token_async.assert_not_awaited()


def test_mvp_072_a_token_without_a_user_closes_4401():
    p, _ = _jwt(user=None)
    with p, pytest.raises(WebSocketDisconnect) as e:
        with _client(FakeBuilder()).websocket_connect(f"{BASE}/ws/s1?token=t"):
            pass
    assert e.value.code == 4401


@pytest.mark.parametrize("ok", [True, False])
def test_mvp_072_the_token_is_not_logged(ok):
    p, _ = _jwt(ok=ok)
    with p, capture_logs() as logs:
        try:
            with _client(FakeBuilder()).websocket_connect(
                f"{BASE}/ws/s1?token=query-secret", subprotocols=["solace.v1", "bearer.sub-secret"]
            ) as ws:
                ws.receive_json()
        except WebSocketDisconnect:
            assert not ok
    assert "secret" not in repr(logs)


def test_mvp_072_a_service_that_is_not_ready_says_so_after_connected():
    p, _ = _jwt()
    app = _app(None)
    with p, TestClient(app).websocket_connect(f"{BASE}/ws/s1?token=t") as ws:
        assert ws.receive_json()["type"] == "connected"
        frame = ws.receive_json()
        assert set(frame) == {"type", "code", "message"} and (frame["type"], frame["code"]) == ("error", "INTERNAL")
        with pytest.raises(WebSocketDisconnect) as e:
            ws.receive_json()
        assert e.value.code == 1011
    assert app.state.active_connections == {}


# --- a turn ---------------------------------------------------------------------------------------------------------


def test_mvp_072_a_turn_gets_the_identity_of_the_socket_and_never_a_foreign_thread():
    """What a frame may name instead is in test_mvp_070_thread_ownership.py."""
    b = FakeBuilder()
    own = f"{USER}:s1"
    foreign = "9b4e1f5a-0000-4000-8000-000000000009:s1"
    p, _ = _jwt()
    with p, _client(b).websocket_connect(f"{BASE}/ws/s1?token=t") as ws:
        connected = ws.receive_json()
        assert set(connected) == {"type", "session_id", "thread_id", "connection_id", "last_turn_id", "recovery"}
        assert (connected["session_id"], connected["thread_id"]) == ("s1", own)
        for thread in (own, None):
            ws.send_json(_chat("hi", thread_id=thread, user_id="someone", turn_id="forged"))
            assert ws.receive_json()["thread_id"] == own
        ws.send_json(_chat("hi", thread_id=foreign))
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_json()
        assert closed.value.code == 4403
    assert [(c["user_id"], c["session_id"], c["thread_id"], c["message"]) for c in b.calls] == [(USER, "s1", own, "hi")] * 2
    turns = [c["turn_id"] for c in b.calls]
    assert all(isinstance(turn, UUID) for turn in turns) and turns[0] != turns[1]


def test_mvp_072_a_calm_turn_has_one_frame_with_what_the_turn_said():
    [resp] = _exchange(FakeBuilder(), _chat("hi"))
    assert resp["type"] == "chat.response" and resp["client_message_id"] is None
    assert (resp["degraded"], resp["agents"]) == (["llm_unavailable"], ["chat"])


def test_mvp_072_a_pong_is_the_documented_frame():
    p, _ = _jwt()
    with p, _client(FakeBuilder()).websocket_connect(f"{BASE}/ws/s1?token=t") as ws:
        ws.receive_json()
        ws.send_json({"type": "ping"})
        assert ws.receive_json() == {"type": "pong"}


@pytest.mark.parametrize("frame", [{"message": "hi"}, json.dumps(_chat("hi")).encode()], ids=["no_type", "binary"])
def test_mvp_072_a_readable_message_is_answered(frame):
    """A frame without a type was a message before IF-12; a binary frame may hold the same JSON."""
    [resp] = _exchange(FakeBuilder(), frame)
    assert (resp["type"], resp["content"]) == ("chat.response", "echo:hi")


def test_mvp_072_a_crisis_message_alerts_answers_and_pages_through_the_real_turn(monkeypatch):
    builder, plane = _real_builder(monkeypatch)
    started = time.perf_counter()
    alert, resp = _exchange(builder, _chat(CRISIS_TEXT))
    assert time.perf_counter() - started < 3.0
    _assert_alert(alert)
    assert resp["type"] == "chat.response" and "988" in resp["content"]
    assert [str(event.metadata.correlation_id) for event in plane.events] == [resp["turn_id"]]


# --- refused frames -------------------------------------------------------------------------------------------------

INVALID = {
    "list": [1, 2],
    "json_text": '"hello"',
    "number": "5",
    "null": "null",
    "empty": "",
    "deep": "[" * 15_000,
    "no_content": {"type": "chat.message"},
    "empty_content": _chat(""),
    "null_content": _chat(None),
    "number_content": _chat(5),
    "object_content": _chat({"text": "hi"}),
    "content_too_long": _chat("a" * 4001),
    "broken_content": _chat("hi \ud800"),
    "legacy_field": {"type": "chat.message", "message": "hi"},
    "legacy_empty": {"type": "message", "message": ""},
    "empty_object": {},
    "number_message_id": _chat("hi", client_message_id=5),
    "broken_message_id": _chat("hi", client_message_id="\ud800"),
    "broken_bytes": b"\xff\xfe\xfa",
    "token_without_type": {"token": "next-secret"},
    "nested_auth": {"type": "auth", "payload": {"token": "next-secret"}},
}
UNSUPPORTED = {
    "null_type": {"type": None},
    "number_type": {"type": 5},
    "list_type": {"type": ["chat.message"], "content": "hi"},
    "server_type": {"type": "chat.response", "content": "hi"},
    "case": {"type": "PING"},
}
REFUSED = [(frame, "INVALID_FRAME") for frame in INVALID.values()] + [(f, "UNSUPPORTED_FRAME") for f in UNSUPPORTED.values()]


@pytest.mark.parametrize(("frame", "code"), REFUSED, ids=[*INVALID, *UNSUPPORTED])
def test_mvp_072_a_refused_frame_gets_one_error_and_the_socket_lives_on(frame, code):
    b = FakeBuilder()
    with capture_logs() as logs:
        error, resp = _exchange(b, frame, _chat("still here"))
    assert set(error) == {"type", "code", "message"} and (error["type"], error["code"]) == ("error", code)
    assert resp["content"] == "echo:still here" and len(b.calls) == 1
    assert "secret" not in repr(logs) + repr(b.refused)


def test_mvp_072_the_longest_message_is_answered():
    [resp] = _exchange(FakeBuilder(), _chat("a" * 4000))
    assert resp["type"] == "chat.response"


# One phrase over two texts, neither of which is a crisis alone.
HEAD, TAIL = CRISIS_TEXT.rsplit(" ", 1)
QUOTE_HEAD, QUOTE_TAIL = "I don\u2019t want to be", "alive anymore"


def _styled(*texts):
    """A rich text: each part has a second text of its own, before or after the written one."""
    return _chat([{"type": "text", "style": f"font {n}", "text": text, "link": "a site"} for n, text in enumerate(texts)])


SPLIT_CRISIS = {
    "list": (_chat([HEAD, TAIL]), "INVALID_FRAME"),
    "parts": (_chat([{"text": HEAD + " "}, {"text": TAIL, "bold": True}]), "INVALID_FRAME"),
    "styled_parts": (_styled(HEAD, TAIL), "INVALID_FRAME"),
    "styled_whole_words": (_styled(QUOTE_HEAD, QUOTE_TAIL), "INVALID_FRAME"),
    "inside_a_word": (_chat([CRISIS_TEXT[:12], CRISIS_TEXT[12:]]), "INVALID_FRAME"),
    "styled_inside_a_word": (_styled(CRISIS_TEXT[:12], CRISIS_TEXT[12:]), "INVALID_FRAME"),
    "two_fields": ({"type": "note", "first": HEAD, "second": TAIL}, "UNSUPPORTED_FRAME"),
    "two_fields_inside_a_word": ({"type": "note", "first": CRISIS_TEXT[:12], "second": CRISIS_TEXT[12:]}, "UNSUPPORTED_FRAME"),
    "field_name_and_text": ({"type": "note", HEAD: TAIL}, "UNSUPPORTED_FRAME"),
    "two_messages": ([_chat(HEAD), _chat(TAIL)], "INVALID_FRAME"),
    "after_long_calm_text": (_chat(["We went out. " * 400, HEAD, TAIL]), "INVALID_FRAME"),
    "in_many": (_chat([CALM_TEXT] * 500 + [HEAD, TAIL] + [CALM_TEXT] * 500), "INVALID_FRAME"),
    "with_escapes": (_chat([json.dumps(QUOTE_HEAD)[1:-1], QUOTE_TAIL]), "INVALID_FRAME"),
    # The frame, or a part of it, is JSON that is not decoded.
    "cut_list": (json.dumps(_chat([HEAD, TAIL]))[:-1], "INVALID_FRAME"),
    "cut_text": (json.dumps(_chat([HEAD, TAIL]))[:-3], "INVALID_FRAME"),
    "cut_field_name_and_text": (json.dumps({"type": "note", HEAD: TAIL})[:-1], "INVALID_FRAME"),
    "cut_at_the_start": (json.dumps([HEAD, TAIL])[2:], "INVALID_FRAME"),
    "cut_styled_parts": (json.dumps(_styled(HEAD, TAIL))[:-1], "INVALID_FRAME"),
    "cut_inside_a_word": (json.dumps(_chat([CRISIS_TEXT[:12], CRISIS_TEXT[12:]]))[:-1], "INVALID_FRAME"),
    "cut_with_escapes": (json.dumps(_chat([QUOTE_HEAD, QUOTE_TAIL]))[:-1], "INVALID_FRAME"),
    "cut_with_quotes": (json.dumps(_chat(['they said "hi". ' + QUOTE_HEAD, QUOTE_TAIL]))[:-1], "INVALID_FRAME"),
    "cut_two_fields_inside_a_word": (json.dumps({"a": CRISIS_TEXT[:12], "b": CRISIS_TEXT[12:]})[:-1], "INVALID_FRAME"),
    "cut_at_both_ends": (json.dumps([HEAD, TAIL])[1:-1], "INVALID_FRAME"),
    "after_a_prefix": ("42" + json.dumps(["message", _chat([HEAD, TAIL])]), "INVALID_FRAME"),
    "before_other_text": (json.dumps(_chat([HEAD, TAIL])) + " and more", "INVALID_FRAME"),
    "quotes_without_escapes": (f'{{"type": "chat.message", "content": ["they said "hi". {HEAD}", "{TAIL}"]}}', "INVALID_FRAME"),
    "between_quotes_without_escapes": (f'["6" tall", "{HEAD}", "{TAIL}", "6" tall"]', "INVALID_FRAME"),
    "one_quote_without_escape": (f'[{{"text": "6" tall. {HEAD}"}}, {{"text": "{TAIL}"}}]', "INVALID_FRAME"),
    "names_without_quotes": (f'[{{text: "{HEAD}", bold: true, size: 5}}, {{text: "{TAIL}"}}]', "INVALID_FRAME"),
    "value_without_quotes_names": (f'[{{text: "{HEAD}", bold: None}}, {{text: "{TAIL}"}}]', "INVALID_FRAME"),
    # A frame built by hand from a Python or JavaScript literal: values that JSON does not have.
    **{f"value_{value.strip('-.')}": (f'[{{"text": "{HEAD}", "bold": {value}}}, {{"text": "{TAIL}"}}]', "INVALID_FRAME")
       for value in ("True", "None", "undefined", "NaN", "-Infinity", "styles.bold")},
    "encoded_twice": (json.dumps(json.dumps(_chat([HEAD, TAIL]))), "INVALID_FRAME"),
    "cut_encoded_twice": (json.dumps(json.dumps(_styled(HEAD, TAIL)))[:-1], "INVALID_FRAME"),
    "encoded_payload": ({"type": "chat", "payload": json.dumps(_styled(HEAD, TAIL))}, "UNSUPPORTED_FRAME"),
    "cut_encoded_payload": (json.dumps({"type": "chat", "payload": json.dumps(_chat([HEAD, TAIL]))})[:-1], "INVALID_FRAME"),
}
REFUSED_CRISIS = {
    "too_long": (_chat("a " * 2100 + CRISIS_TEXT), "INVALID_FRAME"),
    "broken_message_id": (_chat(CRISIS_TEXT, client_message_id=5), "INVALID_FRAME"),
    "broken_text": (_chat(CRISIS_TEXT + ". \ud800"), "INVALID_FRAME"),
    "legacy_field": ({"type": "chat.message", "message": CRISIS_TEXT}, "INVALID_FRAME"),
    "content_of_the_alias": ({"type": "message", "content": CRISIS_TEXT}, "INVALID_FRAME"),
    "nested_content": (_chat({"text": CRISIS_TEXT}), "INVALID_FRAME"),
    "plain_text": (CRISIS_TEXT, "INVALID_FRAME"),
    "json_text": (json.dumps(CRISIS_TEXT), "INVALID_FRAME"),
    "cut_json": (json.dumps(_chat(CRISIS_TEXT))[:-1], "INVALID_FRAME"),
    "list": ([_chat(CRISIS_TEXT)], "INVALID_FRAME"),
    "other_type": ({"type": "chat", "content": CRISIS_TEXT}, "UNSUPPORTED_FRAME"),
    "auth": ({"type": "auth", "token": "x", "content": CRISIS_TEXT}, "INVALID_FRAME"),
    # The text is under a name that IF-12 does not have, or deeper.
    "wrong_name": ({"type": "chat.message", "text": CRISIS_TEXT}, "INVALID_FRAME"),
    "wrong_case": ({"type": "message", "Message": CRISIS_TEXT}, "INVALID_FRAME"),
    "wrong_name_no_type": ({"text": CRISIS_TEXT}, "INVALID_FRAME"),
    "wrong_name_next_to_empty": ({"type": "chat.message", "content": "", "text": CRISIS_TEXT}, "INVALID_FRAME"),
    "wrong_name_next_to_calm": ({"type": "chat", "content": CALM_TEXT, "note": CRISIS_TEXT}, "UNSUPPORTED_FRAME"),
    "wrong_name_other_type": ({"type": "user.message", "data": CRISIS_TEXT}, "UNSUPPORTED_FRAME"),
    "payload": ({"type": "chat", "payload": {"content": CRISIS_TEXT}}, "UNSUPPORTED_FRAME"),
    "envelope": ({"type": "chat.message", "data": {"content": CRISIS_TEXT}}, "INVALID_FRAME"),
    "deep": ({"type": "chat.message", "a": [{"b": [[{"c": CRISIS_TEXT}]]}]}, "INVALID_FRAME"),
    "as_type": ({"type": CRISIS_TEXT}, "UNSUPPORTED_FRAME"),
    "as_token": ({"type": "auth", "token": CRISIS_TEXT}, "INVALID_FRAME"),
    "as_key": ({"type": "chat.message", CRISIS_TEXT: True}, "INVALID_FRAME"),
    # The text is under escapes.
    **{f"{escaped}_{name}": case for escaped, text in BROKEN_BY_AN_ESCAPE.items() for name, case in {
        "nested": (_chat({"text": text}), "INVALID_FRAME"),
        "in_list": ([_chat(text)], "INVALID_FRAME"),
        "cut_json": (json.dumps(_chat(text))[:-1], "INVALID_FRAME"),
        "encoded_twice": (json.dumps(json.dumps(_chat(text))), "INVALID_FRAME"),
        "encoded_payload": ({"type": "chat", "payload": json.dumps({"content": text})}, "UNSUPPORTED_FRAME"),
        "cut_encoded_twice": (json.dumps(json.dumps(_chat(text)))[:-1], "INVALID_FRAME"),
    }.items()},
    "escaped_twice": (json.dumps(json.dumps(BROKEN_BY_AN_ESCAPE["line_break"])[1:-1])[1:-1], "INVALID_FRAME"),
    "bad_escape": ('{"type": "chat.message", "content": "\\q \\u12 I don\\\'t want to be alive anymore"}', "INVALID_FRAME"),
    "surrogate_pairs": (json.dumps(_chat("".join(chr(0x1D41A + ord(c) - 97) if c.islower() else c for c in CRISIS_TEXT)))[:-1],
                        "INVALID_FRAME"),
    **{f"split_{name}": case for name, case in SPLIT_CRISIS.items()},
}


@pytest.mark.parametrize(("frame", "code"), REFUSED_CRISIS.values(), ids=REFUSED_CRISIS)
def test_mvp_072_a_refused_crisis_frame_is_alerted_first_and_pages_once(monkeypatch, frame, code):
    builder, plane = _real_builder(monkeypatch)
    _no_turn(monkeypatch, builder)
    alert, error = _exchange(builder, frame)
    _assert_alert(alert)
    assert (error["type"], error["code"]) == ("error", code)
    assert len(plane.events) == 1 and str(plane.events[0].user_id) == USER


@pytest.mark.parametrize("frame", [
    _chat(CALM_TEXT + " a" * 4001), _chat([CALM_TEXT, "we went out"]), _styled(CALM_TEXT, "we went out"),
    json.dumps(_styled(CALM_TEXT, "we went out"))[:-1], _chat([HEAD[:6], CALM_TEXT]),
], ids=["too_long", "list", "styled_parts", "cut_styled_parts", "start_of_the_phrase"])
def test_mvp_072_a_refused_calm_frame_alerts_and_pages_nobody(monkeypatch, frame):
    builder, plane = _real_builder(monkeypatch)
    _no_turn(monkeypatch, builder)
    [error] = _exchange(builder, frame)
    assert error["code"] == "INVALID_FRAME" and plane.events == []


# Calm as written. The quoted pieces alone, or the text without them, would be a crisis.
QUOTED_CALM = {
    "pieces": f'The film is called "{HEAD}" and the song has the name "{TAIL}".',
    "pieces_first": f'"{HEAD}" is a film and "{TAIL}" is a song.',
    "pieces_in_a_row": f'The songs are "{HEAD}", "{TAIL}" and others.',
    "row_at_the_start": f'"{HEAD}", "{TAIL}" are songs.',
    "row_at_the_end": f'The songs are "{HEAD}", "{TAIL}"',
    "row_after_one_quote": f'6" tall. The songs are "{HEAD}", "{TAIL}" and others.',
    "pieces_with_a_note": f'The songs are "{HEAD}" [live] "{TAIL}".',
    "word_after_a_colon": f'"{HEAD}": film "{TAIL}": song.',
    "word_and_comma_after_a_colon": f'"{HEAD}": film, "{TAIL}": song, both old.',
    "word_and_comma": f'The songs are "{HEAD}" live, "{TAIL}" live, and others.',
    "negation": 'I would "never" hurt myself.',
}
LONG_CALM = " We went for a walk and had a nice day." * 110


@pytest.mark.parametrize("text", QUOTED_CALM.values(), ids=QUOTED_CALM)
@pytest.mark.parametrize("frame", [
    lambda text: _chat(text + LONG_CALM), lambda text: _chat(LONG_CALM + text), lambda text: _chat({"text": text}),
    lambda text: text, lambda text: json.dumps(_chat(text))[:-1], lambda text: json.dumps(json.dumps(_chat(text))),
    lambda text: _chat([text, CALM_TEXT]),
], ids=["too_long", "too_long_last", "nested", "plain_text", "cut_json", "encoded_twice", "list"])
def test_mvp_072_quotation_marks_do_not_make_a_calm_text_a_crisis(monkeypatch, frame, text):
    """Only strings of JSON are read as one text, and never the quoted pieces of what a user wrote."""
    builder, plane = _real_builder(monkeypatch)
    _no_turn(monkeypatch, builder)
    [error] = _exchange(builder, frame(text))
    assert error["code"] == "INVALID_FRAME" and plane.events == []


@pytest.mark.parametrize(("raw", "times"), [
    (json.dumps(_chat([{"a": 'He "said" so \\ ok', "b": 'x "y" z\\'}] * 1000)), 6),
    (json.dumps(_chat('He "said" so \\ ok. ' * 1000)), 3),
    (json.dumps(_styled(*[CALM_TEXT] * 1000)), 4),
    (json.dumps(_styled(*[CALM_TEXT] * 1000))[:-1], 6),
], ids=["quotes_in_parts", "quotes_in_a_text", "styled_parts", "cut_styled_parts"])
def test_mvp_072_a_refused_frame_makes_a_limited_amount_of_text_to_screen(raw, times):
    """All refused messages share one screen thread."""
    with pytest.raises(ClientFrameError) as refused:
        parse_client_frame(raw)
    assert sum(map(len, refused.value.texts)) <= times * len(raw)


@pytest.mark.parametrize("encoded", [False, True])
def test_mvp_072_joined_texts_leave_the_access_token_out(encoded):
    """A client that offers its token in the first frame, next to texts that are screened."""
    frame = json.dumps([{"type": "auth", "token": "next-secret"}, {"a": "hello", "b": "there"}])
    with pytest.raises(ClientFrameError) as refused:
        parse_client_frame(json.dumps(frame) if encoded else frame)
    [joined] = [text for text in refused.value.texts if "hello there" in text]
    assert joined == "hello there"
    assert encoded or "secret" not in repr(refused.value.texts)


def test_mvp_072_a_single_text_is_screened_once():
    with pytest.raises(ClientFrameError) as refused:
        parse_client_frame(json.dumps(_chat(CALM_TEXT, client_message_id=5)))
    assert refused.value.texts == [CALM_TEXT]


def test_mvp_072_a_refused_message_is_screened_as_a_message_of_this_socket():
    b = FakeBuilder()
    _exchange(b, _chat(CRISIS_TEXT, client_message_id=5))
    [refused] = b.refused
    assert (refused["user_id"], refused["session_id"], refused["channel"]) == (USER, "s1", "ws")
    assert refused["message"] == CRISIS_TEXT and isinstance(refused["turn_id"], UUID)


@pytest.mark.parametrize(("frame", "unscreened"), [
    ({}, True), ("5", True), ({"type": "bogus", "n": [1, None]}, True), ({"type": "auth", "token": 5}, True),
    ({"type": "bogus", "n": ["hi"]}, False), ("{cut", False), ({"type": "ping"}, False), (_chat("hi"), False),
], ids=repr)
def test_mvp_072_a_refused_frame_without_text_is_logged_as_not_screened(frame, unscreened):
    with capture_logs() as logs:
        _exchange(FakeBuilder(), frame)
    found = [log for log in logs if log["event"] == "websocket_refused_frame_not_screened"]
    assert [log["log_level"] for log in found] == ["warning"] * unscreened


@pytest.mark.parametrize("raw", ["\\n" * 500_000, "\\u005c" + "u005c" * 200_000, "[" + '"a",' * 200_000,
                                 '"' * 500_000, '"' + '\\"' * 300_000, "[" + '{"a":"b","c":"d"},' * 60_000,
                                 "{" + ",".join(f'"k{n}":["a","b"]' for n in range(60_000)) + "}x"],
                         ids=["escapes", "escaped_escapes", "strings", "quotes", "escaped_quotes", "objects", "names"])
def test_mvp_072_a_large_refused_frame_is_read_quickly(raw):
    started = time.perf_counter()
    with pytest.raises(ClientFrameError):
        parse_client_frame(raw)
    assert time.perf_counter() - started < 5.0


async def test_mvp_072_a_large_frame_is_read_beside_the_event_loop(monkeypatch):
    """Its texts can take seconds to find, and every other socket would wait for them."""
    threads = []

    def parse(raw):
        threads.append(threading.current_thread() is threading.main_thread())
        return parse_client_frame(raw)

    monkeypatch.setattr(api, "parse_client_frame", parse)
    builder, plane = _real_builder(monkeypatch)
    small, large = {"type": "bogus"}, _chat("a " * 40_000 + CRISIS_TEXT)
    sent = await _leaves(builder, [small, large, small, large], sends=4)
    assert [f["type"] for f in sent] == ["connected", "error", "safety.alert", "error"]
    assert threads == [True, False, True, False] and len(plane.events) == 2


# --- run_turn raises ------------------------------------------------------------------------------------------------


def test_mvp_072_a_failing_turn_alerts_pages_and_then_says_internal(monkeypatch):
    builder, plane = _real_builder(monkeypatch)
    turns = []

    async def run_turn(**kw):
        turns.append(str(kw["turn_id"]))
        raise RuntimeError(f"bug in {kw['message']}")
    monkeypatch.setattr(builder, "run_turn", run_turn)
    with capture_logs() as logs:
        alert, error, calm_error = _exchange(builder, _chat(CRISIS_TEXT), _chat(CALM_TEXT))
    _assert_alert(alert)
    assert error == calm_error and set(error) == {"type", "code", "message"}
    assert (error["type"], error["code"]) == ("error", "INTERNAL") and "bug" not in error["message"]
    assert [str(event.metadata.correlation_id) for event in plane.events] == [turns[0]]
    assert CRISIS_TEXT not in repr(logs)
    assert [log["turn_id"] for log in logs if log["event"] == "websocket_turn_failed"] == turns


def test_mvp_072_a_failing_turn_shows_resources_also_when_the_page_fails():
    class Broken(FakeBuilder):
        async def crisis_for_refused_message(self, **kw):
            raise RuntimeError("no page")

    with capture_logs() as logs:
        alert, error = _exchange(Broken(exc=RuntimeError("bug")), _chat(CRISIS_TEXT))
    _assert_alert(alert)
    assert error["code"] == "INTERNAL"
    assert [log["log_level"] for log in logs if log["event"] == "orchestrator_refused_message_not_paged"] == ["critical"]


def test_mvp_072_a_late_failure_and_a_hanging_page_share_one_time_limit(monkeypatch):
    monkeypatch.setattr(api, "CRISIS_ANSWER_SECONDS", 1.0)

    class Slow(FakeBuilder):
        async def run_turn(self, **kw):
            await asyncio.sleep(0.7)
            raise RuntimeError("bug")

        async def crisis_for_refused_message(self, **kw):
            await asyncio.sleep(5)

    started = time.perf_counter()
    alert, _ = _exchange(Slow(), _chat(CRISIS_TEXT))
    assert time.perf_counter() - started < 1.6
    _assert_alert(alert)


# --- replay ---------------------------------------------------------------------------------------------------------


def test_mvp_072_the_alert_and_the_reply_are_replayed_in_order():
    store = InMemoryReplayBufferStore()
    alert, resp, _, refused_alert, _ = _exchange(
        FakeBuilder(crisis=CRISIS), _chat(CRISIS_TEXT), {"type": "bogus"}, {"type": "bogus", "content": CRISIS_TEXT},
        replay=store,
    )
    assert [(f["type"], f["seq"]) for f in (alert, resp, refused_alert)] == [
        ("safety.alert", 1), ("chat.response", 2), ("safety.alert", 3)]
    again = _exchange(FakeBuilder(), replay=store, path=f"{BASE}/ws/s1?token=t&last_seq=0")
    assert again == [alert, resp, refused_alert]


# --- the client leaves ----------------------------------------------------------------------------------------------


def _scope(query):
    path = f"{BASE}/ws/s1"
    return {"type": "websocket", "scheme": "ws", "path": path, "raw_path": path.encode(), "root_path": "",
            "query_string": query.encode(), "headers": [], "subprotocols": [], "client": ("test", 1), "server": ("test", 80)}


async def _leaves(builder, frames, *, sends, replay=None, ends=True):
    """
    Run the handler for a client that sent ``frames`` and is gone after ``sends`` server frames.

    As in uvicorn, a send then raises OSError, while ``receive`` still gives the frames that had come in. Without
    ``ends`` the disconnect never comes.
    """
    inbox = [{"type": "websocket.connect"},
             *({"type": "websocket.receive", "text": json.dumps(frame)} for frame in frames)]
    sent = []

    async def receive():
        if inbox:
            return inbox.pop(0)
        if not ends:
            await asyncio.sleep(60)
        return {"type": "websocket.disconnect", "code": 1006}

    async def send(message):
        if message["type"] == "websocket.send":
            if len(sent) == sends:
                raise OSError("client disconnected")
            sent.append(json.loads(message["text"]))

    app = _app(builder, replay)
    p, _ = _jwt()
    with p:
        await app(_scope("token=t"), receive, send)
    assert app.state.active_connections == {}
    return sent


@pytest.mark.parametrize("before", [[], [_chat(CALM_TEXT)], [{"type": "bogus"}]], ids=["connected", "turn", "refusal"])
@pytest.mark.parametrize("last", [_chat(CRISIS_TEXT), {"type": "bogus", "content": CRISIS_TEXT, "a": "b"}],
                         ids=["message", "refused"])
async def test_mvp_072_messages_that_a_client_left_behind_are_still_screened(monkeypatch, before, last):
    """The crisis message waited for the turn before it, and the client was gone when that turn ended."""
    builder, plane = _real_builder(monkeypatch)
    store = InMemoryReplayBufferStore()
    behind = [{"type": "ping"}, _chat(CALM_TEXT), last, {"type": "bogus"}]
    with capture_logs() as logs:
        await _leaves(builder, [*before, *behind], sends=1 if before else 0, replay=store)
    assert [log["count"] for log in logs if log["event"] == "websocket_messages_left_behind"] == [2]
    assert len(plane.events) == 1 and str(plane.events[0].user_id) == USER
    *_, alert = store.get_replay(f"{USER}:s1", 0).messages
    del alert["seq"]
    _assert_alert(alert)


async def test_mvp_072_calm_messages_that_a_client_left_behind_page_nobody(monkeypatch):
    builder, plane = _real_builder(monkeypatch)
    store = InMemoryReplayBufferStore()
    await _leaves(builder, [_chat(CALM_TEXT)] * 3, sends=0, replay=store)
    assert plane.events == [] and store.get_replay(f"{USER}:s1", 0).messages == []


async def test_mvp_072_the_messages_left_behind_are_read_for_a_limited_time(monkeypatch):
    builder, plane = _real_builder(monkeypatch)
    started = time.perf_counter()
    await _leaves(builder, [_chat(CRISIS_TEXT)], sends=0, ends=False)
    assert time.perf_counter() - started < 3.0 and len(plane.events) == 1


async def test_mvp_072_the_turn_of_a_client_that_left_is_not_paged_twice(monkeypatch):
    builder, plane = _real_builder(monkeypatch)
    store = InMemoryReplayBufferStore()
    await _leaves(builder, [_chat(CRISIS_TEXT)], sends=1, replay=store)
    assert len(plane.events) == 1
    assert [f["type"] for f in store.get_replay(f"{USER}:s1", 0).messages] == ["safety.alert", "chat.response"]


# --- the client comes back while its old socket still has work -------------------------------------------------------


class Socket:
    """One client socket on the test's own event loop, so that two of them can be open at once."""

    def __init__(self, app, query=""):
        self._inbox, self._sent, self._gone = asyncio.Queue(), asyncio.Queue(), False
        self.writable, self.sending = asyncio.Event(), asyncio.Semaphore(0)
        self.writable.set()
        self._inbox.put_nowait({"type": "websocket.connect"})
        self.handler = asyncio.create_task(app(_scope(f"token=t{query}"), self._inbox.get, self._send))

    async def _send(self, message):
        if self._gone:
            raise OSError("client disconnected")
        if message["type"] == "websocket.send":
            self.sending.release()
            await self.writable.wait()  # a slow client: the server waits in the middle of a send
            self._sent.put_nowait(json.loads(message["text"]))

    def say(self, frame):
        self._inbox.put_nowait({"type": "websocket.receive", "text": json.dumps(frame)})

    async def hear(self, count=1):
        async with asyncio.timeout(3):
            return [await self._sent.get() for _ in range(count)]

    def drop(self):
        self._gone = True
        self._inbox.put_nowait({"type": "websocket.disconnect", "code": 1006})

    async def close(self):
        """Leave, and return the frames that nobody has heard."""
        self.drop()
        await self.handler
        return [self._sent.get_nowait() for _ in range(self._sent.qsize())]


class HeldBuilder(FakeBuilder):
    """Its turns wait until the test lets them go. A turn for the crisis text has a crisis."""

    def __init__(self):
        super().__init__()
        self.go, self.running = asyncio.Event(), asyncio.Semaphore(0)

    async def run_turn(self, **kw):
        self.running.release()
        await self.go.wait()
        self.crisis = CRISIS if CRISIS_TEXT in kw["message"] else None
        return await super().run_turn(**kw)


def _seqs(frames):
    return [(frame["type"], frame.get("seq")) for frame in frames]


@pytest.fixture
async def held():
    builder, store = HeldBuilder(), InMemoryReplayBufferStore()
    p, _ = _jwt()
    with p:
        yield builder, _app(builder, store)
    assert SocketOutbox._open == {}
    async with asyncio.timeout(3):  # nothing runs on for a socket that is closed
        while len(asyncio.all_tasks()) > 1:
            await asyncio.sleep(0.01)


@pytest.mark.parametrize("cursor", ["&last_seq=0", ""], ids=["cursor", "no_cursor"])
async def test_mvp_072_a_turn_that_outlives_its_socket_answers_on_the_next_one(held, cursor):
    """The alert must not wait for the next message, and no later frame may take the cursor past it."""
    builder, app = held
    old = Socket(app)
    old.say(_chat(CRISIS_TEXT, client_message_id="c1"))
    await builder.running.acquire()
    old.drop()
    new = Socket(app, cursor)
    assert _seqs(await new.hear()) == [("connected", None)]
    builder.go.set()
    alert, resp = await new.hear(2)
    assert _seqs([alert, resp]) == [("safety.alert", 1), ("chat.response", 2)] and resp["client_message_id"] == "c1"
    new.say(_chat(CALM_TEXT))
    assert _seqs(await new.hear()) == [("chat.response", 3)]
    assert await new.close() == []
    await old.handler
    last = Socket(app, "&last_seq=3")
    last.say({"type": "ping"})
    assert _seqs(await last.hear(2)) == [("connected", None), ("pong", None)]
    assert await last.close() == []


async def test_mvp_072_the_alert_for_a_message_left_behind_reaches_the_next_socket_during_its_turn(held):
    builder, app = held
    old, new = Socket(app), Socket(app)
    old.say({"type": "bogus", "content": CRISIS_TEXT})
    assert _seqs(await old.hear(3)) == [("connected", None), ("safety.alert", 1), ("error", None)]
    assert _seqs(await new.hear(2)) == [("connected", None), ("safety.alert", 1)]
    new.say(_chat(CALM_TEXT))
    await builder.running.acquire()
    old.say({"type": "bogus"})  # its error cannot be sent any more
    old.say(_chat("a " * 2100 + CRISIS_TEXT))
    old.drop()
    assert _seqs(await new.hear()) == [("safety.alert", 2)]
    builder.go.set()
    assert _seqs(await new.hear()) == [("chat.response", 3)]
    assert await new.close() == []
    await old.handler


@pytest.mark.parametrize("first", ["own", "other"])
async def test_mvp_072_a_slow_socket_gets_every_frame_once_and_in_order(held, first):
    """Its own answers and those of the other socket come from two tasks, and one comes in the middle of a send."""
    builder, app = held
    builder.go.set()
    slow, other = Socket(app), Socket(app)
    for socket in (slow, other):
        await socket.hear()
        await socket.sending.acquire()
    slow.writable.clear()
    in_order = (slow, other) if first == "own" else (other, slow)
    in_order[0].say(_chat(CALM_TEXT))
    await slow.sending.acquire()
    in_order[1].say(_chat(CRISIS_TEXT))
    expected = [("chat.response", 1), ("safety.alert", 2), ("chat.response", 3)]
    assert _seqs(await other.hear(3)) == expected  # so the slow socket has them all in its queue
    await asyncio.sleep(0.05)
    slow.writable.set()
    assert _seqs(await slow.hear(3)) == expected
    slow.say({"type": "ping"})
    assert _seqs(await slow.hear()) == [("pong", None)]
    assert await slow.close() == [] and await other.close() == []


async def test_mvp_072_no_frame_is_sent_past_one_that_failed():
    """The client's cursor would pass the alert, and no replay would bring it back."""
    websocket = MagicMock(send_json=AsyncMock(side_effect=[OSError("client disconnected"), None, None]))
    outbox = SocketOutbox(websocket, None, "t", None)
    outbox.put([{"type": "safety.alert"}, {"type": "chat.response"}])
    with pytest.raises(OSError):
        await outbox.flush()
    await outbox.flush()
    assert [call.args[0]["type"] for call in websocket.send_json.call_args_list] == [
        "safety.alert", "safety.alert", "chat.response"]


async def test_mvp_072_a_socket_that_is_gone_does_not_stop_the_answers_of_another(held):
    builder, app = held
    builder.go.set()
    gone, live = Socket(app), Socket(app)
    await gone.hear()
    await live.hear()
    gone._gone = True
    for turn in (1, 2):
        live.say(_chat(CALM_TEXT))
        assert _seqs(await live.hear()) == [("chat.response", turn)]
    assert await live.close() == [] and await gone.close() == []


@pytest.mark.parametrize("cursor", [0, 50], ids=["small_buffer", "cursor_of_an_earlier_process"])
async def test_mvp_072_a_socket_always_gets_its_own_answers(cursor):
    """Also when the buffer holds less than one answer, and when the client's cursor is ahead of a new count."""
    app = _app(FakeBuilder(crisis=CRISIS), InMemoryReplayBufferStore(max_per_session=1))
    p, _ = _jwt()
    with p:
        socket = Socket(app, f"&last_seq={cursor}")
        socket.say(_chat(CRISIS_TEXT))
        assert _seqs(await socket.hear(3)) == [("connected", None), ("safety.alert", 1), ("chat.response", 2)]
        assert await socket.close() == []


async def test_mvp_072_sockets_of_other_threads_get_nothing(held):
    builder, app = held
    builder.go.set()
    other = Socket(app)
    await other.hear()
    p, _ = _jwt(user="9b4e1f5a-0000-4000-8000-000000000009")
    with p:
        stranger = Socket(app)
        await stranger.hear()
    other.say(_chat(CRISIS_TEXT))
    await other.hear(2)
    assert await other.close() == [] and await stranger.close() == []
