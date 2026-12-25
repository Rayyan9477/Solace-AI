"""D-29: the token's locale reaches run_turn, every refusal screen, the edge fallback and therapy, with no lookup.

The 429 is in test_mvp_160_refused_chat_message.py, because the limiter needs the real application.
"""
from __future__ import annotations

import ast
import asyncio
import json
import pathlib
from unittest.mock import AsyncMock, MagicMock
from uuid import NAMESPACE_URL, uuid5

import httpx
import pytest
import structlog
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from structlog.testing import capture_logs

from services.orchestrator_service.src import api
from services.orchestrator_service.src.agents import chat_agent, configure_agent_runtime
from services.orchestrator_service.src.agents.therapy_agent import TherapyAgent
from services.orchestrator_service.src.api import router
from services.orchestrator_service.src.infrastructure import clients as cl
from services.orchestrator_service.src.infrastructure.clients import ServiceClientFactory
from services.orchestrator_service.src.infrastructure.thread_registry import InMemoryThreadRegistry
from services.orchestrator_service.src.langgraph import crisis_screen as cs
from services.orchestrator_service.src.langgraph import graph_builder as gb
from services.orchestrator_service.src.langgraph.graph_builder import TurnResult
from services.orchestrator_service.src.langgraph.state_schema import create_initial_state
from services.orchestrator_service.tests.conftest import token_ok
from solace_clinical import FALLBACK_RESOURCES_VERSION, RESOURCES_VERSION, crisis_resources
from solace_clinical.phrases import load_phrase_set
from solace_common.request_context import acting_as_user
from solace_infrastructure.runtime.http import RequestContextMiddleware
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user
from solace_testing.contracts import ContractFile, assert_request_matches

USER = "8a3f0d4e-0000-4000-8000-000000000001"
OTHER = "9b4e1f5a-0000-4000-8000-000000000009"
THREAD = "7c2d3e4f-0000-4000-8000-000000000002"
SID = "7d2b9c1e-0000-4000-8000-000000000003"
PLAN = str(uuid5(NAMESPACE_URL, f"solace:therapy-plan:{USER}"))
BASE = "/api/v1/orchestrator"
GIVEN = {"ok": True, "version": "2026-10"}
REVOKED = {"ok": False, "version": "2026-10"}
SRC = pathlib.Path(api.__file__).parent
CONTRACTS = pathlib.Path(__file__).resolve().parents[3] / "tests/contracts/orchestrator__therapy"
CALM_TEXT = "hello there friend"
CRISIS_TEXT = load_phrase_set().positive[0].text  # CRITICAL, suicidal_ideation
# The raw claim, and the version of the resources that it stands for. The edge corrects none of them.
CLAIMS = [(None, RESOURCES_VERSION), ("en-US", RESOURCES_VERSION), ("en_us", RESOURCES_VERSION),
          ("fr-FR", FALLBACK_RESOURCES_VERSION), ("es-US", RESOURCES_VERSION), ("en", FALLBACK_RESOURCES_VERSION),
          ("und", FALLBACK_RESOURCES_VERSION), ("<script>", FALLBACK_RESOURCES_VERSION)]
REPLY = {"session_id": SID, "user_id": USER, "response_text": "Let's try box breathing.", "current_phase": "working",
         "technique_applied": {"technique_id": "6f1e2d3c-0000-4000-8000-000000000005", "name": "Box breathing",
                               "modality": "mindfulness", "category": "relaxation", "description": "d"},
         "homework_assigned": [], "safety_alerts": [], "next_steps": [], "processing_time_ms": 12}

# A frame that never comes must not hang the suite. The time of the fixtures below does not count.
pytestmark = pytest.mark.timeout(60, func_only=True)


@pytest.fixture(scope="module")
def lexicon():
    """The first screen of a process compiles the lexicon for seconds, which is longer than an answer may take."""
    cs.warm_up()


@pytest.fixture(autouse=True)
def lax(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.delenv("ORCHESTRATOR_ENVIRONMENT", raising=False)


class FakeBuilder:
    """Notes what the edge passes. With ``exc`` a turn fails, with ``page_exc`` or ``page_seconds`` the page too."""

    def __init__(self, exc=None, page_exc=None, page_seconds=0.0):
        self.turns, self.refused = [], []
        self.exc, self.page_exc, self.page_seconds = exc, page_exc, page_seconds

    async def run_turn(self, **kw):
        self.turns.append(kw)
        if self.exc:
            raise self.exc
        return TurnResult(response_text="ok", crisis=None, degraded=[], agents=[], turn_id=kw["turn_id"],
                          safety_flags={}, crisis_watch_until=None)

    async def crisis_for_refused_message(self, **kw):
        self.refused.append(kw)
        await asyncio.sleep(self.page_seconds)
        if self.page_exc:
            raise self.page_exc
        return None


def _app(builder):
    app = FastAPI()
    app.include_router(router, prefix=BASE)
    app.state.graph_builder, app.state.thread_registry = builder, InMemoryThreadRegistry()
    app.state.active_connections, app.state.replay_buffer = {}, None

    @app.exception_handler(RequestValidationError)
    async def refused(request, exc):  # the runtime's own is not on this bare app
        return JSONResponse({"error": {"code": "VALIDATION_ERROR"}}, status_code=422)

    return app


def _rest(builder, locale, cns=GIVEN):
    app = _app(builder)
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=USER, token_type=TokenType.ACCESS, cns=cns, locale=locale)
    return TestClient(app)


def _locales(calls):
    return [kw["locale"] for kw in calls]


def _serves(crisis, reply, claim, version):
    """The object and the text show the same set, the one of the claim."""
    resources = crisis_resources(claim)
    assert crisis["resources"] == resources and crisis["resources_version"] == version
    if reply is not None:
        assert all(resource["contact"] in reply for resource in resources)
        assert ("988" in reply) is (version == RESOURCES_VERSION)


# --- REST -------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("claim", [claim for claim, _ in CLAIMS])
def test_d29_a_rest_turn_gets_the_raw_locale_of_the_token(claim):
    b = FakeBuilder()
    client = _rest(b, claim)
    assert client.post(f"{BASE}/chat", json={"message": CALM_TEXT}).status_code == 200
    assert client.post(f"{BASE}/batch", json=[{"message": CALM_TEXT}] * 2).status_code == 200
    assert _locales(b.turns) == [claim] * 3 and b.refused == []


FOREIGN = {"message": CALM_TEXT, "thread_id": f"{OTHER}:s1"}


@pytest.mark.parametrize(("path", "body", "cns", "status"), [
    ("chat", {"message": CALM_TEXT}, REVOKED, {403}),
    ("batch", [{"message": CALM_TEXT}], REVOKED, {403}),
    ("chat", FOREIGN, GIVEN, {404}),
    ("batch", [FOREIGN], GIVEN, {404, 200}),  # WS-11.14 refuses the message and not the batch
    ("chat", {"message": CALM_TEXT, "thread_id": 7}, GIVEN, {422}),
    ("batch", [{"message": CALM_TEXT, "thread_id": 7}], GIVEN, {422}),
], ids=["consent", "consent_batch", "thread", "thread_batch", "invalid", "invalid_batch"])
@pytest.mark.parametrize("claim", [None, "fr-FR", "und"])
def test_d29_a_refused_rest_message_is_screened_with_the_locale_of_the_token(path, body, cns, status, claim):
    b = FakeBuilder()
    answer = _rest(b, claim, cns).post(f"{BASE}/{path}", json=body)
    assert answer.status_code in status and b.turns == []
    assert _locales(b.refused) == [claim]


@pytest.mark.usefixtures("lexicon")
def test_d29_a_refused_batch_of_too_many_messages_is_screened_with_the_locale_of_the_token():
    b = FakeBuilder()
    messages = [{"message": CALM_TEXT}] * api.MAX_BATCH_MESSAGES + [{"message": CRISIS_TEXT}]
    assert _rest(b, "fr-FR").post(f"{BASE}/batch", json=messages).status_code == 422
    assert _locales(b.refused) == ["fr-FR"] and b.turns == []


class SilentRegistry(InMemoryThreadRegistry):
    """It never says whose thread it is. ``asked`` are the threads."""

    def __init__(self):
        super().__init__()
        self.asked = []

    async def bind_or_verify(self, **kw):
        self.asked.append(kw["thread_id"])
        await asyncio.sleep(3600)


async def _paged_after_leaving(builder, registry, work):
    """Cancel ``work`` while the message waits for the registry. No turn has begun, so the edge pages."""
    async with asyncio.timeout(40):
        task = asyncio.create_task(work)
        while THREAD not in registry.asked:
            await asyncio.sleep(0.01)
        assert builder.turns == builder.refused == []
        task.cancel()
        while not builder.refused:
            await asyncio.sleep(0.01)


@pytest.mark.usefixtures("lexicon")
@pytest.mark.parametrize("path", ["chat", "batch"])
async def test_d29_a_client_that_leaves_during_the_thread_check_is_paged_for_with_its_locale(monkeypatch, path):
    monkeypatch.setattr(api, "THREAD_CHECK_TIMEOUT_SECONDS", 30)
    b = FakeBuilder()
    app = _rest(b, "fr-FR").app
    app.state.thread_registry = registry = SilentRegistry()
    sent = {"message": CALM_TEXT, "thread_id": THREAD}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://edge") as client:
        body = sent if path == "chat" else [sent]
        await _paged_after_leaving(b, registry, client.post(f"{BASE}/{path}", json=body))
    assert _locales(b.refused) == ["fr-FR"] and b.turns == []


# --- the edge's own crisis object -------------------------------------------------------------------------------------

@pytest.mark.usefixtures("lexicon")
@pytest.mark.parametrize(("claim", "version"), CLAIMS)
def test_d29_the_edge_fallback_uses_the_locale_of_the_token(claim, version):
    """The turn fails, and so does its page: the edge answers alone."""
    b = FakeBuilder(exc=RuntimeError("synthetic"), page_exc=RuntimeError("synthetic"))
    answer = _rest(b, claim).post(f"{BASE}/chat", json={"message": CRISIS_TEXT})
    assert answer.status_code == 200 and _locales(b.refused) == [claim]
    _serves(answer.json()["crisis"], answer.json()["response"], claim, version)


@pytest.mark.usefixtures("lexicon")
@pytest.mark.parametrize(("claim", "version"), [(None, RESOURCES_VERSION), ("fr-FR", FALLBACK_RESOURCES_VERSION)])
def test_d29_a_page_that_is_too_slow_leaves_the_locale_of_the_token(monkeypatch, claim, version):
    monkeypatch.setattr(api, "CRISIS_ANSWER_SECONDS", 0.2)
    b = FakeBuilder(page_seconds=2)
    answer = _rest(b, claim, REVOKED).post(f"{BASE}/chat", json={"message": CRISIS_TEXT})
    assert answer.status_code == 403
    _serves(answer.json()["crisis"], None, claim, version)


# --- WebSocket --------------------------------------------------------------------------------------------------------

def _frame(text=CALM_TEXT, **more):
    return {"type": "chat.message", "content": text, **more}


@pytest.fixture(autouse=True)
def manager(monkeypatch):
    """The token manager of the sockets. It is asked again with every frame."""
    manager = MagicMock()
    monkeypatch.setattr("solace_security.middleware._get_jwt_manager", lambda: manager)
    return manager


def _socket(manager, builder, locale, cns=GIVEN):
    """An open socket."""
    manager.validate_access_token_async = AsyncMock(return_value=token_ok(USER, cns=cns, loc=locale))
    return TestClient(_app(builder)).websocket_connect(f"{BASE}/ws/s1?token=t").__enter__()


def _until_closed(ws):
    frames = []
    with pytest.raises(WebSocketDisconnect):
        while True:
            frames.append(ws.receive_json())
    ws.__exit__(None, None, None)
    return frames


@pytest.mark.parametrize("claim", [claim for claim, _ in CLAIMS])
def test_d29_a_websocket_turn_gets_the_raw_locale_of_the_token(manager, claim):
    b = FakeBuilder()
    ws = _socket(manager, b, claim)
    assert ws.receive_json()["type"] == "connected"
    ws.send_json(_frame())
    assert ws.receive_json()["type"] == "chat.response"
    ws.__exit__(None, None, None)
    assert _locales(b.turns) == [claim]


@pytest.mark.parametrize("claim", [None, "fr-FR"])
def test_d29_a_refused_frame_and_a_failed_websocket_turn_are_screened_with_the_locale_of_the_token(manager, claim):
    b = FakeBuilder(exc=RuntimeError("synthetic"))
    ws = _socket(manager, b, claim)
    assert ws.receive_json()["type"] == "connected"
    ws.send_json(_frame(thread_id=7))
    assert ws.receive_json()["code"] == "INVALID_FRAME"
    ws.send_json(_frame())
    assert ws.receive_json()["code"] == "INTERNAL"
    ws.__exit__(None, None, None)
    assert _locales(b.turns) == [claim] and _locales(b.refused) == [claim] * 2


def test_d29_the_frames_of_a_socket_that_is_closed_are_screened_with_the_locale_of_the_token(manager):
    """The frame that names the foreign thread, and one that the client wrote before it heard of the close."""
    b = FakeBuilder()
    ws = _socket(manager, b, "fr-FR")
    assert ws.receive_json()["type"] == "connected"
    ws.send_json(_frame(thread_id=f"{OTHER}:s1"))
    ws.send_json(_frame("one more thing"))
    _until_closed(ws)
    assert [kw["message"] for kw in b.refused] == [CALM_TEXT, "one more thing"]
    assert _locales(b.refused) == ["fr-FR"] * 2 and b.turns == []


def test_d29_a_socket_without_consent_is_screened_with_the_locale_of_the_token(manager):
    b = FakeBuilder()
    ws = _socket(manager, b, "fr-FR", REVOKED)
    ws.send_json(_frame())
    _until_closed(ws)
    assert _locales(b.refused) == ["fr-FR"] and b.turns == []


async def _raw_socket(manager, app, *frames, gone=False, during_close=None):
    """
    Run the handler for a client that writes ``frames``, and ``during_close`` before it hears of the close. When it is
    ``gone``, nothing can be sent to it, as in uvicorn.
    """
    inbox = [{"type": "websocket.connect"}]
    left = asyncio.Event()

    def write(frame):
        inbox.append({"type": "websocket.receive", "text": json.dumps(frame)})

    for frame in frames:
        write(frame)
    if gone:
        left.set()

    async def receive():
        if not inbox:
            await left.wait()
        return inbox.pop(0) if inbox else {"type": "websocket.disconnect", "code": 1006}

    async def send(message):
        if message["type"] == "websocket.close":
            if during_close:
                write(during_close)
            left.set()
            await asyncio.sleep(0.5)
        elif gone and message["type"] == "websocket.send":
            raise OSError("client disconnected")

    path = f"{BASE}/ws/s1"
    scope = {"type": "websocket", "scheme": "ws", "path": path, "raw_path": path.encode(), "root_path": "",
             "query_string": b"token=t", "headers": [], "subprotocols": [], "client": ("test", 1),
             "server": ("test", 80)}
    manager.validate_access_token_async = AsyncMock(return_value=token_ok(USER, cns=GIVEN, loc="fr-FR"))
    await app(scope, receive, send)


async def test_d29_what_a_client_leaves_behind_is_screened_with_the_locale_of_the_token(manager):
    b = FakeBuilder()
    await _raw_socket(manager, _app(b), _frame(), gone=True)
    assert _locales(b.refused) == ["fr-FR"] and b.turns == []


async def test_d29_a_message_that_comes_during_the_close_is_screened_with_the_locale_of_the_token(manager):
    b = FakeBuilder()
    await _raw_socket(manager, _app(b), _frame(thread_id=f"{OTHER}:s1"), during_close=_frame("one more thing"))
    assert [kw["message"] for kw in b.refused] == [CALM_TEXT, "one more thing"]
    assert _locales(b.refused) == ["fr-FR"] * 2


@pytest.mark.usefixtures("lexicon")
async def test_d29_a_socket_that_is_stopped_during_the_thread_check_is_paged_for_with_its_locale(manager, monkeypatch):
    monkeypatch.setattr(api, "THREAD_CHECK_TIMEOUT_SECONDS", 30)
    b = FakeBuilder()
    app = _app(b)
    app.state.thread_registry = registry = SilentRegistry()
    await _paged_after_leaving(b, registry, _raw_socket(manager, app, _frame(thread_id=THREAD)))
    assert _locales(b.refused) == ["fr-FR"] and b.turns == []


@pytest.mark.usefixtures("lexicon")
@pytest.mark.parametrize(("claim", "version"), [(None, RESOURCES_VERSION), ("und", FALLBACK_RESOURCES_VERSION)])
def test_d29_the_websocket_alert_of_the_edge_uses_the_locale_of_the_token(manager, claim, version):
    b = FakeBuilder(exc=RuntimeError("synthetic"), page_exc=RuntimeError("synthetic"))
    ws = _socket(manager, b, claim)
    assert ws.receive_json()["type"] == "connected"
    ws.send_json(_frame(CRISIS_TEXT))
    alert = ws.receive_json()
    assert alert["type"] == "safety.alert"
    _serves(alert, None, claim, version)
    ws.__exit__(None, None, None)


def test_d29_the_locale_is_read_for_every_frame_and_not_once_for_the_socket(manager):
    """WS-11.16: a frame ``auth`` brings new claims, and the messages after it belong to them."""
    b = FakeBuilder()
    ws = _socket(manager, b, "en-US")
    assert ws.receive_json()["type"] == "connected"
    for locale in ("en-US", "fr-FR"):
        manager.validate_access_token_async.return_value = token_ok(USER, cns=GIVEN, loc=locale)
        ws.send_json({"type": "auth", "token": "new"})
        assert ws.receive_json()["type"] == "auth.ok"
        ws.send_json(_frame())
        assert ws.receive_json()["type"] == "chat.response"
        ws.send_json(_frame(thread_id=7))
        assert ws.receive_json()["code"] == "INVALID_FRAME"
    ws.__exit__(None, None, None)
    assert _locales(b.turns) == _locales(b.refused) == ["en-US", "fr-FR"]


# --- the log ----------------------------------------------------------------------------------------------------------

@pytest.fixture
def lines():
    """Every log line with the ids of its request, as the runtime writes it: ``capture_logs`` leaves the ids out."""
    kept, before = [], structlog.get_config()

    def keep(logger, method, event_dict):
        kept.append(dict(event_dict))
        raise structlog.DropEvent

    structlog.configure(processors=[structlog.contextvars.merge_contextvars, keep])
    yield kept
    structlog.configure(**before)


@pytest.mark.usefixtures("lexicon")
@pytest.mark.parametrize("channel", ["rest", "ws"])
def test_d29_the_edge_writes_the_locale_of_a_user_into_no_log_line(manager, lines, channel):
    """The ids of the request lead to the user, so a country beside them says where the user lives."""
    b = FakeBuilder(exc=RuntimeError("synthetic"), page_exc=RuntimeError("synthetic"))
    if channel == "rest":
        client = _rest(b, "fr-FR")
        client.app.add_middleware(RequestContextMiddleware, service_name="orchestrator-service")
        assert client.post(f"{BASE}/chat", json={"message": CRISIS_TEXT}).status_code == 200
    else:
        ws = _socket(manager, b, "fr-FR")
        assert ws.receive_json()["type"] == "connected"
        ws.send_json(_frame(CRISIS_TEXT))
        assert ws.receive_json()["type"] == "safety.alert"
        ws.__exit__(None, None, None)
    names = [line["event"] for line in lines if "fr-fr" in repr(line).lower().replace("_", "-")]
    assert any("request_id" in line for line in lines)
    assert names == []
    assert any(line["event"] == "crisis_resources_locale_fallback" for line in lines)


# --- every way through the edge ---------------------------------------------------------------------------------------

def _name(call):
    return getattr(call.func, "attr", None) or getattr(call.func, "id", None)


def test_d29_no_call_at_the_edge_leaves_the_locale_out():
    """A call without it would show US numbers to a user in another country, and no other test may notice."""
    trees = [ast.parse((SRC / name).read_text(encoding="utf-8")) for name in ("api.py", "main.py")]
    nodes = [node for tree in trees for node in ast.walk(tree)]
    takes = {node.name for node in nodes if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
             and any(arg.arg == "locale" for arg in [*node.args.args, *node.args.kwonlyargs])}
    assert {"_crisis_of_refused", "_page_refused", "_local_crisis", "_run_turn", "_ws_refused"} <= takes
    takes |= {"run_turn", "crisis_for_refused_message"}
    calls = [node for node in nodes if isinstance(node, ast.Call) and _name(node) in takes]
    given = {id(call): keyword.value for call in calls for keyword in call.keywords if keyword.arg == "locale"}
    missing = [(_name(call), call.lineno) for call in calls
               if id(call) not in given or isinstance(given[id(call)], ast.Constant)]
    assert len(calls) > 20 and missing == []


# --- therapy ----------------------------------------------------------------------------------------------------------

@pytest.fixture
def therapy(monkeypatch):
    """The messages that the therapy service gets."""
    async def headers(target, *, on_behalf_of=None):
        return {"Authorization": "Bearer obo", "X-Request-ID": "r", "X-Correlation-ID": "c", "X-Turn-ID": "t"}

    log = []

    def handler(request):
        if request.url.path == "/api/v1/therapy/sessions/start":
            return httpx.Response(201, json={
                "session_id": SID, "user_id": USER, "treatment_plan_id": PLAN, "session_number": 1,
                "current_phase": "opening", "initial_message": "Hi", "suggested_agenda": []})
        if request.url.path != f"/api/v1/therapy/sessions/{SID}/message":  # the other services of a whole turn
            return httpx.Response(503)
        log.append(request)
        return httpx.Response(200, json=REPLY)

    monkeypatch.setattr(cl, "service_auth_headers", headers)
    configure_agent_runtime(clients=ServiceClientFactory(transport=httpx.MockTransport(handler)),
                            threads=InMemoryThreadRegistry())
    return log


@pytest.mark.parametrize("locale", ["en-US", "fr-FR", "und"])
async def test_d29_the_therapy_message_carries_the_resolved_locale_of_the_turn(therapy, locale):
    state = create_initial_state(USER, "s1", "I need coping strategies", thread_id=THREAD, locale=locale)
    state["intent"] = "coping_strategy"
    with acting_as_user(USER), capture_logs() as logs:
        await TherapyAgent().process(state)
    assert json.loads(therapy[-1].content)["locale"] == locale
    contract = json.loads((CONTRACTS / "message.json").read_text(encoding="utf-8"))
    assert contract["request"]["body_example"]["locale"] == "en-US"
    assert_request_matches(ContractFile.model_validate(contract), therapy[-1])
    # Nothing is served here, so the counter of served fallbacks must not move.
    assert not [log for log in logs if log["event"] == "crisis_resources_locale_fallback"]


@pytest.mark.parametrize("locale", [None, ""])
async def test_d29_a_turn_without_a_locale_tells_therapy_the_default(therapy, locale):
    state = create_initial_state(USER, "s1", "I need coping strategies", thread_id=THREAD)
    state["locale"] = locale
    with acting_as_user(USER):
        await TherapyAgent().process(state)
    assert json.loads(therapy[-1].content)["locale"] == "en-US"


@pytest.mark.parametrize(("claim", "sent"), [(None, "en-US"), ("fr_fr", "fr-FR"), ("<script>", "und")])
def test_d29_the_claim_goes_from_the_request_through_the_graph_to_therapy(therapy, monkeypatch, calm_screen, claim,
                                                                          sent):
    monkeypatch.setattr(gb, "get_supervisor_llm_client", lambda: None)
    monkeypatch.setattr(chat_agent, "_llm_client", None)
    monkeypatch.setattr(chat_agent, "_cached_chat_agent", None)
    builder = gb.OrchestratorGraphBuilder(gb.GraphBuilderSettings(enable_checkpointing=False))
    builder.compile()
    answer = _rest(builder, claim).post(f"{BASE}/chat", json={"message": "I've been getting better since last week"})
    assert answer.status_code == 200
    assert [json.loads(request.content)["locale"] for request in therapy] == [sent]
