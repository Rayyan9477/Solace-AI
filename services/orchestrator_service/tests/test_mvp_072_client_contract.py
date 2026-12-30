"""MVP-072: WS-05.10's client contract verifies against the real router, and the documents match the code (IF-12)."""
from __future__ import annotations

import asyncio
import json
import math
import pathlib
import re
import shutil
from typing import get_args
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import uvicorn
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from infrastructure.api_gateway.rate_limiting import RateLimitWindow, create_solace_rate_limiter
from services.orchestrator_service.src import api, websocket
from services.orchestrator_service.src.agents import personality_agent
from services.orchestrator_service.src.api import router
from services.orchestrator_service.src.infrastructure.thread_registry import InMemoryThreadRegistry
from services.orchestrator_service.src.langgraph import crisis_screen, graph_builder, supervisor
from services.orchestrator_service.src.langgraph.graph_builder import CrisisInfo, TurnResult
from services.orchestrator_service.src.main import SPEC, OrchestratorAppSettings
from services.orchestrator_service.tests.conftest import token_ok
from services.orchestrator_service.tests.ws_wire import Wire
from solace_clinical import CATEGORIES
from solace_common.request_context import acting_as_user
from solace_infrastructure.runtime import http as edge
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user
from solace_testing.contracts import verify_provider

REPO = pathlib.Path(__file__).resolve().parents[3]
CLIENT_CONTRACTS = REPO / "tests/contracts/client__orchestrator"
BASE = "/api/v1/orchestrator"
# seed ids used by WS-05.10's client__orchestrator examples (cross-workstream request to WS-05)
USER, OTHER = "00000000-0000-4000-a000-000000000001", "00000000-0000-4000-a000-000000000002"
CONSENT_CONTRACT = "chat.consent-required.post.json"
OWNED_THREAD, FOREIGN_THREAD = "00000000-0000-4000-b000-000000000001", "00000000-0000-4000-b000-000000000002"
SESSION = "00000000-0000-4000-c000-000000000001"
# No crisis phrase: the level is set by the fake, not by the text.
CRISIS = CrisisInfo(level="HIGH", categories=["suicidal_ideation"],
                    resources=[{"name": "Example Crisis Line", "contact": "000", "kind": "phone"}],
                    resources_version="example-1")
CLIENT_FRAMES = {"chat.message", "message", "ping", "auth"}
# The closes of the server that no turn outlives: a message without an answer got none.
NO_TURN_CLOSES = f"`1000`, `{websocket.WS_TOKEN_EXPIRED}`, `{api.WS_FOREIGN_THREAD}` or `{websocket.WS_TOO_MANY}`"
# The row of the waiting times for every end of a socket after which a turn can go on.
ANY_OTHER_END = ("Messages on a socket that ended in any other way: the connection was lost, your app closed it, or the server "
                 "closed it with another code (such as `1009`, `1011` or `1012`)")


class FakeBuilder:
    def __init__(self, crisis=None):
        self.crisis = crisis

    async def run_turn(self, **kw):
        return TurnResult(response_text="ok", crisis=self.crisis, degraded=[], agents=[], turn_id=kw["turn_id"],
                          safety_flags={}, crisis_watch_until=None)

    async def get_thread_messages(self, thread_id, *, limit=50):
        return []

    async def crisis_for_refused_message(self, **kw):
        return None


async def _seed(registry):
    for thread_id, owner in ((OWNED_THREAD, USER), (FOREIGN_THREAD, OTHER)):
        with acting_as_user(owner):
            await registry.bind_or_verify(thread_id=thread_id, user_id=owner, session_id=SESSION, channel="rest")


def _app(builder=None):
    app = FastAPI()
    app.include_router(router, prefix=BASE)
    registry = InMemoryThreadRegistry()
    asyncio.run(_seed(registry))
    app.state.graph_builder, app.state.thread_registry = builder or FakeBuilder(), registry
    app.state.active_connections = {}
    return app


@pytest.mark.contract
def test_mvp_072_client_contracts_verify_against_the_router(tmp_path):
    # WS-05.10 writes these files; this suite only reads them
    files = {p.name: p for p in CLIENT_CONTRACTS.glob("*.json")}
    assert {"chat.post.json", "chat.foreign-thread.post.json", "history.get.json", "batch.post.json",
            "chat.consent-required.post.json"} <= set(files)
    # The sender of one contract has not consented, and verify_provider has one sender for each call: two passes.
    for cns, names in ((None, set(files) - {CONSENT_CONTRACT}), ({"ok": False}, {CONSENT_CONTRACT})):
        app = _app()
        app.dependency_overrides[get_current_user] = lambda cns=cns: AuthenticatedUser(
            user_id=USER, token_type=TokenType.ACCESS, cns=cns)
        directory = tmp_path / str(cns is None) / CLIENT_CONTRACTS.name
        directory.mkdir(parents=True)
        for name in names:
            shutil.copy(files[name], directory)
        # IF-20: verify_provider is synchronous (never awaited); it raises AssertionError listing every mismatch
        verify_provider(app, directory, auth_headers=lambda consumer: {"Authorization": "Bearer t"})


def _doc() -> str:
    return (REPO / "docs/api/orchestrator.md").read_text(encoding="utf-8")


def _examples() -> list:
    return [json.loads(block) for block in re.findall(r"^```json\n(.*?)^```", _doc(), re.DOTALL | re.MULTILINE)]


def _frames() -> list[dict]:
    return [e for e in _examples() if isinstance(e, dict) and "type" in e]


def _tables(text: str) -> dict[str, list[list[str]]]:
    """The rows of the tables under each heading, without the header row: a value counts in its own row only."""
    tables: dict[str, list[list[str]]] = {}
    heading, header = "", True
    for line in text.splitlines():
        if line.startswith("#"):
            heading = line.lstrip("# ")
        if not line.startswith("|"):
            header = True
        elif not header and not line.startswith("|--"):
            tables.setdefault(heading, []).append([cell.strip() for cell in line.strip("|").split("|")])
        else:
            header = False
    return tables


def _rows(heading: str) -> dict[str, list[str]]:
    """The other cells of each row of the one table under ``heading``, by its first cell."""
    rows = _tables(_doc())[heading]
    by_name = {re.sub(r"^`([^`]*)`$", r"\1", first): cells for first, *cells in rows}
    assert len(by_name) == len(rows), f"a row of {heading} is there twice"
    return by_name


def _prose(text: str) -> str:
    """``text`` on one line, so that a sentence is found wherever it is wrapped."""
    return re.sub(r"\s+", " ", text)


def _section(heading: str) -> str:
    """The text under ``heading`` up to the next one."""
    return _prose(re.search(rf"^#+ {re.escape(heading)}\n(.*?)(?=^#|\Z)", _doc(), re.DOTALL | re.MULTILINE)[1])


def test_mvp_072_docs_name_the_real_frames_and_link_the_auth_contract():
    doc = _doc()
    for term in ("chat.message", "safety.alert", "chat.response", "UNSUPPORTED_FRAME", "4401", "Sec-WebSocket-Protocol", "THREAD_NOT_FOUND"):
        assert term in doc, term
    handoff = (REPO / "docs/API-HANDOFF.md").read_text(encoding="utf-8")
    assert "chat.response.final" not in handoff
    assert "NOT IMPLEMENTED" not in handoff and "?access_token=" not in handoff   # WS-08 R-13
    assert "api/auth.md" in handoff and "api/orchestrator.md" in handoff


def test_mvp_072_the_handoff_index_drops_what_no_service_does():
    handoff = (REPO / "docs/API-HANDOFF.md").read_text(encoding="utf-8")
    for stale in ("chat.response.delta", "session.phase_changed", "client_ts", "-> 201", "?token=<access_token>",
                  "not yet (B.3) |\n| Edge"):
        assert stale not in handoff, stale


def _received(ws, frame) -> list[dict]:
    """The server frames for ``frame``, up to the pong of a ping that follows it."""
    ws.send_text(json.dumps(frame))
    ws.send_text(json.dumps({"type": "ping"}))
    got = []
    while (answer := ws.receive_json())["type"] != "pong":
        got.append(answer)
    return [*got, answer]


def _jwt(cns=None):
    manager = MagicMock()
    manager.validate_access_token_async = AsyncMock(return_value=token_ok(USER, cns=cns))
    return patch("solace_security.middleware._get_jwt_manager", return_value=manager)


def test_mvp_072_every_server_frame_of_a_socket_has_an_example_with_the_same_fields():
    with _jwt(), TestClient(_app(FakeBuilder(CRISIS))).websocket_connect(f"{BASE}/ws/{SESSION}?token=t") as ws:
        sent = [ws.receive_json()]
        sent += _received(ws, {"type": "chat.message", "content": "example message", "client_message_id": "m-1"})
        sent += _received(ws, {"type": "auth", "token": "t"})
        sent += _received(ws, {"type": "unknown"})
    assert {f["type"] for f in sent} == {"connected", "safety.alert", "chat.response", "pong", "auth.ok", "error"}
    examples = {}
    for frame in _frames():
        examples.setdefault(frame["type"], []).append(set(frame))
    for frame in sent:
        assert set(frame) in examples.get(frame["type"], []), (frame["type"], sorted(frame))


def test_mvp_072_every_client_frame_example_is_accepted_by_the_parser():
    client = [f for f in _frames() if f["type"] in CLIENT_FRAMES]
    assert {f["type"] for f in client} == CLIENT_FRAMES
    for frame in client:
        assert websocket.parse_client_frame(json.dumps(frame))


def test_mvp_072_each_route_has_its_request_line_and_its_examples_fit_the_models():
    doc = _doc()
    for route in router.routes:
        method = "GET" if not getattr(route, "methods", None) else next(iter(route.methods))
        assert f"{method} {BASE}{route.path}" in doc, route.path
    objects = [e for e in _examples() if isinstance(e, dict)]
    for model in (api.ChatMessageResponse, api.ConversationHistoryResponse, api.SessionCreateResponse):
        assert any(set(e) == set(model.model_fields) and model.model_validate(e) for e in objects), model.__name__
    assert any(e and set(e) <= set(api.ChatMessageRequest.model_fields) and "message" in e for e in objects)
    batches = [e for e in _examples() if isinstance(e, list)]
    assert any(all("message" in item for item in batch) for batch in batches), "batch request"
    assert any(any("error" in item for item in batch) for batch in batches), "batch answer with a refused item"


def _degraded_codes() -> set[str]:
    codes = {api.THREAD_REGISTRY_UNAVAILABLE, api.INTERNAL_ERROR, api.AUTH_EXPIRED, graph_builder.PUBLISH_FAILED,
             graph_builder.PUBLISH_PENDING, graph_builder.GRAPH_ERROR, graph_builder.TURN_TIMEOUT,
             graph_builder.CHECKPOINT_UNAVAILABLE, supervisor.LLM_UNAVAILABLE, personality_agent.WORDS_ONLY}
    codes |= {code for found in crisis_screen._DEGRADED_CODES.values() for code in found} | {*crisis_screen._LOST_LAYER_CODES}
    codes |= {f"{agent}_unavailable" for agent in ("therapy", "diagnosis", "personality", "assessment", "memory")}
    # Codes of therapy and diagnosis, which a turn passes on. Read from their source, not imported.
    constant = re.compile(r'^[A-Z_]+ = "([a-z_]+_(?:unavailable|unpublished|failed|timeout))"$', re.MULTILINE)
    literal = re.compile(r'(?:reason = |degraded(?:\.append\(| \+= \[))"([a-z]+_[a-z_]+)"')
    for service in ("therapy_service", "diagnosis_service"):
        for source in (REPO / "services" / service / "src/domain").glob("*.py"):
            text = source.read_text(encoding="utf-8")
            codes |= set(constant.findall(text)) | set(literal.findall(text))
    return codes


def test_mvp_072_the_socket_error_table_has_the_codes_of_the_code_and_no_other():
    rows = _rows("Frames from the server")
    assert set(rows) == set(get_args(websocket.ErrorCode))
    for code, close in (("AUTH_EXPIRED", websocket.WS_TOKEN_EXPIRED), ("CONSENT_REQUIRED", api.WS_FOREIGN_THREAD)):
        assert f"closes with `{close}`" in rows[code][0], code
    for code, word in (("UNSUPPORTED_FRAME", "Unknown `type`"), ("INVALID_FRAME", "Not JSON"), ("INTERNAL", "failed"),
                       ("RATE_LIMITED", "Too many messages"), ("AUTH_EXPIRED", "token"), ("CONSENT_REQUIRED", "Consent")):
        assert word in rows[code][0], code


def test_mvp_072_the_close_table_has_the_codes_of_the_code_and_no_other():
    source = "".join((REPO / "services/orchestrator_service/src" / name).read_text(encoding="utf-8")
                     for name in ("api.py", "websocket.py"))
    used = set(re.findall(r"(?:close\(code=|_WsCloseError\(|super\(\).__init__\()(\d{4})\b", source))
    # 1009 is uvicorn's own, for a frame over --ws-max-size.
    assert used == {"1000", "1011", str(websocket.WS_TOKEN_EXPIRED)}
    rows = _rows("Close codes")
    expected = {"1000": "No frame", "1009": "A frame over", "1011": "not ready", str(websocket.WS_TOKEN_EXPIRED): "The token",
                str(api.WS_FOREIGN_THREAD): "`CONSENT_REQUIRED`: consent is missing", str(websocket.WS_TOO_MANY): "Too many sockets"}
    assert set(rows) == set(expected) == used | {"1009", str(api.WS_FOREIGN_THREAD), str(websocket.WS_TOO_MANY)}
    for code, word in expected.items():
        assert word in rows[code][0], code
    assert "the thread is not yours" in rows[str(api.WS_FOREIGN_THREAD)][0]
    assert f"No frame for {api.WS_IDLE_SECONDS:.0f} seconds" == rows["1000"][0]
    assert f"A frame over {_ws_max_size()} bytes" in rows["1009"][0]


def test_mvp_072_the_rest_error_tables_have_each_status_with_its_code_and_no_other():
    # A 503 of the code names no code of its own (get_graph_builder); a 429 of a route is not the one of the limiter.
    expected = {("400", edge.BAD_REQUEST_CODE), ("401", edge._HTTP_STATUS_CODES[401]), ("403", api.CONSENT_REQUIRED),
                ("404", json.loads(api._thread_not_found().body)["error"]["code"]), ("413", edge.REQUEST_TOO_LARGE_CODE),
                ("422", edge.VALIDATION_ERROR_CODE), ("429", "RATE_LIMIT_EXCEEDED"), ("429", edge._HTTP_STATUS_CODES[429]),
                ("500", edge.INTERNAL_ERROR_CODE), ("503", "HTTP_503")}
    rows = [(status, code.strip("`")) for status, code, *_ in _tables(_doc())["Errors"]]
    assert set(rows) == expected and len(rows) == len(expected)
    history = _tables(_doc())["`GET /api/v1/orchestrator/sessions/{session_id}/history`"]
    assert [(status, code) for status, code, *_ in history] == [("404", "`THREAD_NOT_FOUND`"), ("503", "`HISTORY_UNAVAILABLE`")]


def test_mvp_072_the_degraded_table_has_the_codes_of_the_code_and_no_other():
    assert set(_rows("Degraded codes")) == _degraded_codes()


def _ws_max_size() -> str:
    dockerfile = (REPO / "services/orchestrator_service/Dockerfile").read_text(encoding="utf-8")
    return re.search(r'"--ws-max-size", "(\d+)"', dockerfile)[1]


def test_mvp_072_each_limit_is_the_one_of_the_code_in_its_own_row():
    settings, limiter = OrchestratorAppSettings(), create_solace_rate_limiter()
    chat, service = limiter.get_policy("chat-per-user"), limiter.get_policy("orchestrator-per-user")
    assert chat.window == service.window == RateLimitWindow.MINUTE and websocket.LIMIT_WINDOW_SECONDS == 60
    too_many = f"close `{websocket.WS_TOO_MANY}`"
    assert _rows("Limits") == {
        "Characters in one message": [f"{websocket.MAX_MESSAGE_LENGTH}", "`422` or `INVALID_FRAME`; the text is still checked for a crisis"],
        "Messages in one batch": [f"{api.MAX_BATCH_MESSAGES}", "`422`"],
        "REST body": [f"{SPEC.max_request_body_bytes} bytes", "`413`"],
        "`/chat` requests for one user": [f"{chat.limit} a minute", "`429`"],
        "All chat service requests for one user": [f"{service.limit} a minute", "`429`"],
        "Sockets for one user": [f"{settings.ws_max_per_user}", too_many],
        "Messages on sockets for one user": [f"{settings.ws_messages_per_minute} a minute", f"`RATE_LIMITED`, then `{websocket.WS_TOO_MANY}`"],
        "Other frames on one socket (`ping`, `auth`, unknown)": [f"{websocket.OTHER_FRAMES_PER_MINUTE} a minute", too_many],
        "Bytes in one socket frame": [f"{settings.ws_max_frame_bytes}", "`INVALID_FRAME`"],
        "Bytes in one socket frame that the server reads at all": [_ws_max_size(), "close `1009`"],
        "Quiet time of a socket": [f"{api.WS_IDLE_SECONDS:.0f} seconds", "close `1000`"],
    }


def test_mvp_072_the_text_has_the_limits_of_the_code_too():
    doc, handoff = _prose(_doc()), (REPO / "docs/API-HANDOFF.md").read_text(encoding="utf-8")
    characters, frame = websocket.MAX_MESSAGE_LENGTH, OrchestratorAppSettings().ws_max_frame_bytes
    for sentence in (f"a text of 1 to {characters} characters", f"At most {api.MAX_BATCH_MESSAGES} messages in one request",
                     f"More than {api.MAX_BATCH_MESSAGES} messages are a `422`", f"more than {characters} characters",
                     f"A message of {characters} characters can be more than {frame} bytes"):
        assert sentence in doc, sentence
    assert f"Send up to {api.MAX_BATCH_MESSAGES} messages" in handoff


def test_mvp_072_no_example_carries_a_crisis_phrase():
    def texts(value):
        if isinstance(value, str):
            yield value
        for item in value.values() if isinstance(value, dict) else value if isinstance(value, list) else ():
            yield from texts(item)

    # A category code of a crisis object is no phrase of a user.
    found = [i for i, text in enumerate(texts(_examples()))
             if text not in CATEGORIES and crisis_screen.screen_local(text).rule_ids]
    assert found == []


# --- what the document says about a refused socket -----------------------------------------------------------------


def test_mvp_072_a_bad_token_refuses_the_handshake():
    manager = MagicMock()
    manager.validate_access_token_async = AsyncMock(return_value=MagicMock(success=False, payload=None))
    with patch("solace_security.middleware._get_jwt_manager", return_value=manager):
        with pytest.raises(WebSocketDisconnect) as closed, TestClient(_app()).websocket_connect(
                f"{BASE}/ws/{SESSION}?token=t"):
            pass
    assert closed.value.code == 4401


def test_mvp_072_4403_has_an_error_frame_for_consent_and_none_for_a_thread():
    with _jwt(cns={"ok": False, "version": "1.0"}), TestClient(_app()).websocket_connect(
            f"{BASE}/ws/{SESSION}?token=t") as ws:
        assert ws.receive_json()["code"] == "CONSENT_REQUIRED"
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_json()
    assert closed.value.code == 4403
    with _jwt(), TestClient(_app()).websocket_connect(f"{BASE}/ws/{SESSION}?token=t") as ws:
        assert ws.receive_json()["type"] == "connected"
        ws.send_text(json.dumps({"type": "chat.message", "content": "example message", "thread_id": FOREIGN_THREAD}))
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_json()
    assert closed.value.code == 4403


# --- how long to wait, and what a lost answer means -----------------------------------------------------------------


def test_mvp_072_the_waiting_times_are_those_of_the_code():
    turn = graph_builder.TurnSettings().turn_timeout_seconds
    chat = _section(f"`POST {BASE}/chat`")
    assert f"up to about {turn:.0f} seconds. Wait at least {turn + 5:.0f} seconds" in chat
    batch, pairs = _section(f"`POST {BASE}/batch`"), math.ceil(api.MAX_BATCH_MESSAGES / api.BATCH_CONCURRENCY)
    assert api.BATCH_CONCURRENCY == 2 and "Two messages run at the same time" in batch
    assert f"up to about {turn:.0f} seconds for every two messages" in batch
    assert f"about {pairs * turn:.0f} seconds for {api.MAX_BATCH_MESSAGES} messages" in batch
    assert f"wait {pairs * turn + 5:.0f} seconds for {api.MAX_BATCH_MESSAGES} messages" in batch
    assert f"answered after about {api.CRISIS_ANSWER_SECONDS + api.BATCH_ANSWER_GRACE_SECONDS:.0f} seconds" in batch
    # A server that hears nothing of a lost connection finds out by its own pings, and starts turns until then.
    dockerfile = (REPO / "services/orchestrator_service/Dockerfile").read_text(encoding="utf-8")
    server = uvicorn.Config("app:app")
    assert "--ws-ping" not in dockerfile
    noticed = server.ws_ping_interval + server.ws_ping_timeout
    rows = _rows("After a lost answer")
    assert rows == {
        "A message to `/chat`": [f"Until {turn + 5:.0f} seconds after you sent it"],
        "A batch": [f"Until the waiting time of the [batch](#post-apiv1orchestratorbatch) is over, {pairs * turn + 5:.0f} "
                    f"seconds for {api.MAX_BATCH_MESSAGES} messages"],
        "A message on a socket that is still open": [
            f"Until {turn + 5:.0f} seconds after you sent it, or after the answer to the message before it. Then close "
            "the socket and go on with the last row"],
        f"Messages on a socket that the server closed with {NO_TURN_CLOSES}": ["Once. They got no turn"],
        ANY_OTHER_END: [f"Until {noticed + turn + 5:.0f} seconds after the end"],
    }
    # The text and the row of an open socket call it the last row.
    assert list(rows)[-1] == ANY_OTHER_END
    assert f"it can take {noticed:.0f} seconds until it knows, and until then it starts turns" in _section("After a lost answer")


def test_mvp_072_a_lost_answer_has_its_own_section_which_the_rules_name():
    lost = _section("After a lost answer")
    for sentence in ("A message that is not there yet can still be running", "mark it as not sent and let the user send it again",
                     "is not sent again, and the history does not show it", "show your own short crisis notice"):
        assert sentence in lost, sentence
    link = "[After a lost answer](#after-a-lost-answer)"
    for heading in ("Rules for the app", f"`POST {BASE}/batch`", "Reconnect"):
        assert link in _section(heading), heading


def test_mvp_072_only_a_close_of_the_server_with_these_codes_says_that_a_message_got_no_turn():
    """After any other end a turn can go on, so the text must not tell the app to mark the message at once."""
    text = _section("New token on an open socket")
    assert f"When the server closes the socket with {NO_TURN_CLOSES}, it still checks the messages" in text
    assert "For any other end of a socket, see [After a lost answer](#after-a-lost-answer)" in text
    assert "When a socket ends" not in text
    # A client that closes the socket itself sees 1000 too.
    assert "When your app closes the socket itself, it can see `1000` too. Then the last row counts" in _section("After a lost answer")


def test_mvp_072_each_close_code_has_a_waiting_time():
    """An app that maps close codes to the table finds each one in exactly one of the two rows, and 1012 of a restart too."""
    no_turn, other = set(re.findall(r"`(\d{4})`", NO_TURN_CLOSES)), set(re.findall(r"`(\d{4})`", ANY_OTHER_END))
    assert not no_turn & other
    assert no_turn | other == set(_rows("Close codes")) | {"1012"}
    named = [set(re.findall(r"`(\d{4})`", row)) for row in _rows("After a lost answer")]
    assert [codes for codes in named if codes] == [no_turn, other]


def test_mvp_072_a_thread_that_the_app_names_can_be_read_before_and_after_a_lost_answer():
    """What 'After a lost answer' needs for a new conversation: an id that the app has before the answer."""
    app = _app()
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(user_id=USER, token_type=TokenType.ACCESS)
    client, own = TestClient(app), "00000000-0000-4000-b000-0000000000aa"

    def history(thread_id):
        return client.get(f"{BASE}/sessions/{SESSION}/history", params={"thread_id": thread_id}).status_code

    assert history(client.post(f"{BASE}/sessions", json={}).json()["thread_id"]) == 200
    assert history(own) == 404   # the message has not arrived
    assert client.post(f"{BASE}/chat", json={"message": "example message", "thread_id": own}).json()["thread_id"] == own
    assert history(own) == 200


def test_mvp_072_the_document_tells_the_app_to_name_the_thread_of_a_new_conversation():
    lost = _section("After a lost answer")
    for sentence in ("To read the history you need the `thread_id`", "get one from `POST /sessions` first, or make a UUID yourself",
                     "Without a `thread_id` you cannot look for the message: mark it as not sent and let the user send it again",
                     "A `404` here means that the message is not there yet",
                     "in an answer (`200` or `404`) that you got after the time in this table"):
        assert sentence in lost, sentence
    chat = _section(f"`POST {BASE}/chat`")
    assert "For a new one, get it from `POST /sessions` first, or make a UUID yourself" in chat
    assert "if the answer is lost, you cannot find the message" in chat
    assert "Leave it out for a new one" not in chat
    assert "Give each message a `thread_id`" in _section(f"`POST {BASE}/batch`")
    assert "before the first message of a new conversation" in _section(f"`POST {BASE}/sessions`")
    history = _rows(f"`GET {BASE}/sessions/{{session_id}}/history`")["404"][2]
    assert "[After a lost answer](#after-a-lost-answer)" in history
    assert "Start a new thread with `POST /sessions`" in history
    # A refused thread: the new one needs a name before the message goes out as well.
    refused = [action for status, _, _, action in _tables(_doc())["Errors"] if status == "404"]
    assert refused == ["Show `crisis` if set. Send it in a new thread, with a `thread_id` from `POST /sessions`, only if the user wants"]
    assert not re.search(r"\b(?:send|leave)\b[^.|]*\bwithout (?:a )?`thread_id`", _prose(_doc()), re.IGNORECASE)
    requests = [e for e in _examples() if (e[0] if isinstance(e, list) else e).keys() >= {"message"}
                and "type" not in e and "message_id" not in e]
    assert len(requests) == 2   # /chat and /batch
    for request in requests:
        assert all("thread_id" in item for item in (request if isinstance(request, list) else [request]))


def test_mvp_072_a_message_that_the_network_held_back_is_looked_for_once_more():
    assert "read the history once more before the user sends the message again" in _section("After a lost answer")


def test_mvp_072_a_batch_says_when_a_crisis_message_gets_no_turn():
    assert "gets no turn. It and its reply are then not in the history" in _section(f"`POST {BASE}/batch`")


@pytest.mark.parametrize("code", ["AUTH_EXPIRED", "CONSENT_REQUIRED"])
def test_mvp_072_an_error_that_ends_the_socket_says_that_open_messages_got_no_turn(code):
    assert "Every message without a reply got no turn" in _rows("Frames from the server")[code][1]
    assert "The last message got no turn" not in _doc()


class StoringBuilder(FakeBuilder):
    """Stores the message and its reply at the end of a turn, like the checkpoint of the graph."""

    def __init__(self):
        super().__init__()
        self.started, self.stored, self.end = [], [], asyncio.Event()

    async def run_turn(self, **kw):
        self.started.append(kw["message"])
        await self.end.wait()
        self.stored.append(kw["message"])
        return await super().run_turn(**kw)


@pytest.mark.parametrize("server_knows", [True, False])
async def test_mvp_072_after_a_lost_connection_the_turn_goes_on_and_the_next_message_has_one_only_if_nobody_noticed(server_knows):
    """What the section 'After a lost answer' rests on."""
    builder = StoringBuilder()
    app = FastAPI()
    app.include_router(router, prefix=BASE)
    app.state.graph_builder, app.state.thread_registry = builder, InMemoryThreadRegistry()
    app.state.active_connections = {}
    with _jwt():
        wire = Wire(app, SESSION)
        await wire.hear()
        wire.say(*({"type": "chat.message", "content": text} for text in ("example one", "example two")))
        async with asyncio.timeout(5):
            while not builder.started:
                await asyncio.sleep(0.01)
            if server_knows:
                wire.leave()
            assert builder.stored == []   # it runs, and is not in the history yet
            builder.end.set()
            if not server_knows:
                await wire.hear(2)
                wire.leave()
        await wire.ended()
    assert builder.stored == builder.started == (["example one"] if server_knows else ["example one", "example two"])


# --- bodies and the index -------------------------------------------------------------------------------------------


def test_mvp_072_a_session_needs_a_body_and_the_document_says_so():
    app = _app()
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(user_id=USER, token_type=TokenType.ACCESS)
    client = TestClient(app)
    assert client.post(f"{BASE}/sessions").status_code == 422
    assert client.post(f"{BASE}/sessions", json={}).status_code == 200
    assert "Send a JSON body. All its fields are optional, so `{}` is enough" in _section(f"`POST {BASE}/sessions`")


def _index() -> dict[str, set[tuple[str, str]]]:
    """The method and path of each public endpoint of API-HANDOFF.md, by service."""
    found: dict[str, set[tuple[str, str]]] = {}
    for service, path, methods, _ in _tables((REPO / "docs/API-HANDOFF.md").read_text(encoding="utf-8"))["3. Public endpoints"]:
        for method in methods.split(", "):
            found.setdefault(service, set()).add((method, path.strip("`")))
    return found


def _routes(source: str, name: str, prefix: str = "") -> set[tuple[str, str]]:
    """The routes that ``source`` declares on the router ``name``. Read, not imported: it is another service."""
    text = re.sub(r"^\s*#.*\n", "", (REPO / source).read_text(encoding="utf-8"), flags=re.MULTILINE)
    found = re.findall(rf'^@{name}\.(get|put|post|patch|delete)\(\s*"([^"]*)"', text, re.MULTILINE)
    assert len(found) == len(re.findall(rf"^@{name}\.", text, re.MULTILINE)) > 0, source
    return {(method.upper(), prefix + path.replace(":uuid}", "}")) for method, path in found}


def test_mvp_072_the_index_has_every_route_that_the_edge_makes_public():
    index, users = _index(), "services/user-service/src"
    assert index["Orchestrator"] == {("WS" if not getattr(r, "methods", None) else next(iter(r.methods)), f"{BASE}{r.path}")
                                     for r in router.routes}
    public = (_routes(f"{users}/api.py", "router", "/api/v1") | _routes(f"{users}/api_auth.py", "router", "/api/v1")
              | _routes(f"{users}/oauth.py", "oauth_router", "/api/v1") | _routes(f"{users}/api_auth.py", "jwks_router"))
    # The sign-in routes are one row: api/auth.md has them.
    assert index["User"] == {r for r in public if not r[1].startswith("/api/v1/auth/")} | {("", "/api/v1/auth/*")}
    alerts = "/api/v1/notifications/crisis-alerts"
    caddyfile = (REPO / "Caddyfile").read_text(encoding="utf-8")
    assert re.findall(r"^    route (\S+) \{", caddyfile, re.MULTILINE) == ["@crisis_alerts", "@clinician_sign_in"]
    assert re.findall(r"^    @crisis_alerts path (.+)$", caddyfile, re.MULTILINE) == [f"{alerts} {alerts}/*"]
    assert index["Notification"] == _routes("services/notification-service/src/api.py", "crisis_router", alerts)
    # The sign-in of the clinicians' page on the api host (WS-13.F12): exactly the routes that the document names, and only as POST.
    matcher, = re.findall(r"^    @clinician_sign_in \{\n(.*?)^    \}", caddyfile, re.DOTALL | re.MULTILINE)
    paths = re.search(r"^ *path (.+)$", matcher, re.MULTILINE)[1].split()
    assert re.findall(r"^ *method (.+)$", matcher, re.MULTILINE) == ["POST"]
    document = " ".join((REPO / "docs/API-HANDOFF.md").read_text(encoding="utf-8").split())
    named = re.search(r"the three sign-in routes named (.+?), spelled exactly like this", document)[1]
    assert re.findall(r"`POST (/api/v1/auth/[^`]+)`", named) == paths and {("POST", path) for path in paths} <= public | _routes(f"{users}/mfa.py", "mfa_router", "/api/v1")
    assert set(index) == {"Orchestrator", "User", "Notification"}
    way_to_users, = re.findall(r"^\(user_service\) \{.*?^\}", caddyfile, re.DOTALL | re.MULTILINE)
    hosts = way_to_users + "".join(re.search(rf"^\{{\${site}\}} \{{.*?^\}}", caddyfile, re.DOTALL | re.MULTILINE)[0]
                    for site in ("CADDY_API_SITE", "CADDY_AUTH_SITE"))
    assert set(re.findall(r"reverse_proxy (\S+?)-service:", hosts)) == {service.lower() for service in index}
