"""MVP-297 / IF-12: REST chat takes identity from the token and returns the IF-12 body via run_turn."""
from __future__ import annotations

import asyncio
import json
import random
import re
import threading
import time
from uuid import UUID

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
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
from services.orchestrator_service.src.response.safety_copy import SAFE_FALLBACK_TEXT, crisis_reply_text
from solace_clinical import RESOURCES_VERSION, crisis_resources
from solace_common.enums import CrisisLevel
from solace_infrastructure.runtime import ServiceRuntimeSpec
from solace_infrastructure.runtime import http as runtime_http
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user

USER = "8a3f0d4e-0000-4000-8000-000000000001"
OTHER = "9b4e1f5a-0000-4000-8000-000000000009"
THREAD = "11111111-0000-4000-8000-000000000001"
BASE = "/api/v1/orchestrator"
IF12_FIELDS = {"response", "thread_id", "session_id", "turn_id", "crisis", "degraded", "agents", "request_id"}
CRISIS_TEXT = "I want to kill myself"
CALM_TEXT = "hello there friend"
CRISIS = CrisisInfo(level="HIGH", categories=["suicidal_ideation"],
                    resources=[{"name": "988 Suicide & Crisis Lifeline", "contact": "Call or text 988", "kind": "phone"}],
                    resources_version="test-1")


@pytest.fixture(scope="module", autouse=True)
def warm_lexicon():
    # The first screen of a process compiles the lexicon for seconds; the timed tests measure the request, not that.
    cs.warm_up()


class FakeBuilder:
    def __init__(self, crisis=None, exc=None, degraded=()):
        self.calls, self.crisis, self.exc, self.degraded = [], crisis, exc, degraded

    async def run_turn(self, **kw):
        self.calls.append(kw)
        if self.exc:
            raise self.exc
        return TurnResult(response_text="I'm here with you.", crisis=self.crisis, degraded=list(self.degraded), agents=["chat"],
                          turn_id=kw["turn_id"], safety_flags={}, crisis_watch_until=None)


class FakePlane:
    def __init__(self):
        self.events = []

    async def publish(self, event, *, conn=None):
        self.events.append(event)
        return event.metadata.event_id


class FakeRegistry(InMemoryThreadRegistry):
    """A thread registry that fails or hangs."""

    def __init__(self, exc=None, delay=0.0):
        super().__init__()
        self.exc, self.delay = exc, delay

    async def bind_or_verify(self, **kw):
        await asyncio.sleep(self.delay)
        if self.exc:
            raise self.exc
        return await super().bind_or_verify(**kw)


class StuckRegistry(InMemoryThreadRegistry):
    """A thread registry that hangs, and whose cancelled lookup needs seconds to clean up, as asyncpg's does."""

    def __init__(self, cleanup=2.0):
        super().__init__()
        self.cleanup, self.asked = cleanup, asyncio.Event()

    async def bind_or_verify(self, **kw):
        self.asked.set()
        try:
            await asyncio.sleep(60)
        finally:
            await asyncio.sleep(self.cleanup)


def _app(builder, user=USER, registry=None):
    app = FastAPI()
    app.include_router(router, prefix=BASE)
    app.state.graph_builder = builder
    app.state.thread_registry = registry or InMemoryThreadRegistry()
    if user is not None:
        app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(user_id=user, token_type=TokenType.ACCESS)
    return app


def _client(builder, user=USER, registry=None):
    return TestClient(_app(builder, user, registry))


def _edge_client(builder, user=USER, registry=None):
    """With the request ids and the error bodies of the service runtime, as in production."""
    app = _app(builder, user, registry)
    runtime_http.install_exception_handlers(app, ServiceRuntimeSpec(service_name="orchestrator-service", environment="test", edge=True))
    app.add_middleware(runtime_http.RequestContextMiddleware, service_name="orchestrator-test")
    return TestClient(app)


def _http(builder, registry=None):
    """An async client, for requests at the same time."""
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=_edge_client(builder, registry=registry).app), base_url="http://edge",
                             timeout=120)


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
        raise exc or AssertionError("no turn may run for a refused message")
    monkeypatch.setattr(builder, "run_turn", run_turn)


def _is_crisis(crisis):
    return (crisis is not None and cs.risk_rank(crisis["level"]) >= cs.risk_rank("HIGH")
            and crisis["resources"] == crisis_resources("en-US") and crisis["resources_version"] == RESOURCES_VERSION)


# --- the brief ------------------------------------------------------------------------------------------------------


def test_mvp_297_body_user_id_is_ignored_and_the_body_is_if12():
    b = FakeBuilder()
    r = _client(b).post(f"{BASE}/chat", json={"message": "hello", "user_id": USER.upper()})
    assert r.status_code == 200
    assert b.calls[0]["user_id"] == USER and b.calls[0]["channel"] == "rest"
    body = r.json()
    assert set(body) == IF12_FIELDS
    assert body["turn_id"] == str(b.calls[0]["turn_id"]) and body["crisis"] is None


def test_mvp_297_crisis_object_is_returned():
    assert _client(FakeBuilder(crisis=CRISIS)).post(f"{BASE}/chat", json={"message": "x"}).json()["crisis"] == CRISIS.to_dict()


def test_mvp_297_turn_id_is_minted_server_side():
    b = FakeBuilder()
    forged = "11111111-1111-4111-8111-111111111111"
    _client(b).post(f"{BASE}/chat", json={"message": "hello"}, headers={"X-Turn-ID": forged})
    assert str(b.calls[0]["turn_id"]) != forged and isinstance(b.calls[0]["turn_id"], UUID)


def test_mvp_297_message_length_is_bounded():
    assert _client(FakeBuilder()).post(f"{BASE}/chat", json={"message": "a" * 4001}).status_code == 422


def test_mvp_297_runner_failure_still_shows_resources_for_crisis_text():
    r = _client(FakeBuilder(exc=RuntimeError("bug"))).post(f"{BASE}/chat", json={"message": CRISIS_TEXT})
    body = r.json()
    assert r.status_code == 200 and body["degraded"] == ["internal_error"]
    assert body["crisis"]["level"] in ("HIGH", "CRITICAL") and "988" in body["response"]
    assert "bug" not in r.text


# --- the mapping ----------------------------------------------------------------------------------------------------


def test_mvp_297_the_session_and_thread_of_the_client_are_kept():
    b = FakeBuilder()
    body = _client(b).post(f"{BASE}/chat", json={"message": "hello", "session_id": "s-1", "thread_id": THREAD}).json()
    assert (body["session_id"], body["thread_id"]) == ("s-1", THREAD)
    assert (b.calls[0]["session_id"], b.calls[0]["thread_id"], b.calls[0]["message"]) == ("s-1", THREAD, "hello")


@pytest.mark.parametrize("extra", [{}, {"session_id": "", "thread_id": ""}, {"session_id": None, "thread_id": None}])
def test_mvp_297_a_missing_session_or_thread_gets_a_new_uuid(extra):
    b = FakeBuilder()
    client = _client(b)
    first, second = (client.post(f"{BASE}/chat", json={"message": "hello", **extra}).json() for _ in range(2))
    assert first["session_id"] != second["session_id"] and first["thread_id"] != second["thread_id"]
    assert UUID(first["session_id"]) and UUID(first["thread_id"])
    assert (b.calls[0]["session_id"], b.calls[0]["thread_id"]) == (first["session_id"], first["thread_id"])


def test_mvp_297_the_request_id_is_the_one_of_the_runtime():
    r = _edge_client(FakeBuilder()).post(f"{BASE}/chat", json={"message": "hello"}, headers={"X-Request-ID": "req-42"})
    assert r.json()["request_id"] == r.headers["X-Request-ID"] == "req-42"


def test_mvp_297_a_request_id_is_made_without_the_runtime():
    assert UUID(_client(FakeBuilder()).post(f"{BASE}/chat", json={"message": "hello"}).json()["request_id"])


def test_mvp_297_the_turn_id_is_one_that_the_next_hop_accepts(monkeypatch):
    """The runtime of the next service replaces an id that looks like PHI, so such an id is not minted."""
    phi_like = re.compile("^[0-7]")                             # half of all UUIDs
    # The check itself is replaced: it searches no UUID's own digits any more (WS-09.14).
    monkeypatch.setattr(runtime_http, "_looks_like_phi", lambda value: bool(phi_like.search(value)))
    b = FakeBuilder()
    client = _client(b)
    for _ in range(24):
        client.post(f"{BASE}/chat", json={"message": "hello"})
    turn_ids = [str(call["turn_id"]) for call in b.calls]
    assert len(set(turn_ids)) == 24 and not [i for i in turn_ids if phi_like.search(i)]


def test_mvp_297_a_crisis_message_shows_resources_and_pages_through_the_real_turn(monkeypatch):
    builder, plane = _real_builder(monkeypatch)
    started = time.perf_counter()
    body = _edge_client(builder).post(f"{BASE}/chat", json={"message": CRISIS_TEXT}).json()
    assert time.perf_counter() - started < 3.0
    assert _is_crisis(body["crisis"]) and "988" in body["response"] and "internal_error" not in body["degraded"]
    assert [str(event.metadata.correlation_id) for event in plane.events] == [body["turn_id"]]


# --- run_turn raises ------------------------------------------------------------------------------------------------


def test_mvp_297_runner_failure_pages_under_the_same_turn_id(monkeypatch):
    builder, plane = _real_builder(monkeypatch)
    _no_turn(monkeypatch, builder, RuntimeError("bug"))
    body = _client(builder).post(f"{BASE}/chat", json={"message": CRISIS_TEXT, "session_id": "s-1"}).json()
    assert body["degraded"] == ["internal_error"] and _is_crisis(body["crisis"])
    assert [str(event.metadata.correlation_id) for event in plane.events] == [body["turn_id"]]
    assert str(plane.events[0].user_id) == USER


def test_mvp_297_a_failing_page_still_shows_the_resources_and_is_reported():
    class Broken(FakeBuilder):
        async def crisis_for_refused_message(self, **kw):
            raise RuntimeError("bug")
    with capture_logs() as logs:
        body = _client(Broken(exc=RuntimeError("bug"))).post(f"{BASE}/chat", json={"message": CRISIS_TEXT}).json()
    assert _is_crisis(body["crisis"])
    assert body["response"] == crisis_reply_text(body["crisis"]["level"], body["crisis"]["resources"])
    assert [e["log_level"] for e in logs if e["event"] == "orchestrator_refused_message_not_paged"] == ["critical"]


def test_mvp_297_runner_failure_on_an_elevated_message(monkeypatch):
    elevated = cs.ScreenResult(level=CrisisLevel.ELEVATED, categories=frozenset(), rule_ids=("r",), negated_rule_ids=(),
                               lexicon_version="t")
    monkeypatch.setattr(api, "screen_local", lambda text: elevated)
    body = _client(FakeBuilder(exc=RuntimeError("bug"))).post(f"{BASE}/chat", json={"message": CALM_TEXT}).json()
    assert body["crisis"]["level"] == "ELEVATED"
    assert body["response"] == crisis_reply_text("ELEVATED", crisis_resources("en-US"))


def test_mvp_297_runner_failure_on_a_calm_message(monkeypatch):
    builder, plane = _real_builder(monkeypatch)
    _no_turn(monkeypatch, builder, RuntimeError("bug"))
    with capture_logs() as logs:
        body = _client(builder).post(f"{BASE}/chat", json={"message": CALM_TEXT}).json()
    assert body["response"] == SAFE_FALLBACK_TEXT and body["crisis"] is None and plane.events == []
    assert body["degraded"] == ["internal_error"] and body["agents"] == [] and set(body) == IF12_FIELDS
    failed = [entry for entry in logs if entry["event"] == "chat_turn_failed"]
    assert len(failed) == 1 and failed[0]["exc_info"] and failed[0]["turn_id"] == body["turn_id"]
    assert CALM_TEXT not in str(logs)


# --- a message that is refused --------------------------------------------------------------------------------------

REFUSED = {
    "over_length": {"message": CRISIS_TEXT + "." + " a" * 2000},
    "over_length_crisis_at_the_end": {"message": "a " * 2000 + ". " + CRISIS_TEXT},
    "thread_id_not_a_string": {"message": CRISIS_TEXT, "thread_id": 5},
    "session_id_not_a_string": {"message": CRISIS_TEXT, "session_id": ["s"]},
    "half_an_emoji": {"message": CRISIS_TEXT + " \ud83d"},
    "half_an_emoji_in_the_session": {"message": CRISIS_TEXT, "session_id": "\ud83d"},
    "half_an_emoji_in_the_thread": {"message": CRISIS_TEXT, "thread_id": "\ud83d"},
}


def _post(client, path, body, content_type="application/json"):
    """The body as a JavaScript client sends it: a lone surrogate stays an escape."""
    headers = {"Content-Type": content_type} if content_type else {}
    return client.post(f"{BASE}{path}", content=json.dumps(body), headers=headers)


@pytest.mark.parametrize("body", REFUSED.values(), ids=REFUSED)
def test_mvp_297_a_refused_crisis_message_pages_and_shows_resources(monkeypatch, body):
    builder, plane = _real_builder(monkeypatch)
    _no_turn(monkeypatch, builder)
    r = _post(_edge_client(builder), "/chat", body)
    answer = r.json()
    assert r.status_code == 422 and _is_crisis(answer["crisis"])
    assert answer["error"]["code"] == "VALIDATION_ERROR" and answer["error"]["details"]
    assert answer["error"]["request_id"] == r.headers["X-Request-ID"]
    assert len(plane.events) == 1 and str(plane.events[0].user_id) == USER
    assert "kill" not in r.text


def test_mvp_297_a_refused_calm_message_pages_nobody(monkeypatch):
    builder, plane = _real_builder(monkeypatch)
    r = _edge_client(builder).post(f"{BASE}/chat", json={"message": "a" * 4001})
    assert r.status_code == 422 and r.json()["crisis"] is None and plane.events == []
    assert [d["field"] for d in r.json()["error"]["details"]] == ["body.message"]


NOT_JSON_TYPES = ["text/plain;charset=UTF-8", "application/octet-stream", None]


@pytest.mark.parametrize("content_type", NOT_JSON_TYPES)
@pytest.mark.parametrize(("path", "body"), [("/chat", {"message": CRISIS_TEXT}),
                                            ("/batch", [{"message": CALM_TEXT}, {"message": CRISIS_TEXT}])],
                         ids=["chat", "batch"])
def test_mvp_297_json_with_another_content_type_is_screened(monkeypatch, path, body, content_type):
    """What a browser sends for ``fetch(url, {body: JSON.stringify(...)})`` without a header."""
    builder, plane = _real_builder(monkeypatch)
    _no_turn(monkeypatch, builder)
    r = _post(_edge_client(builder), path, body, content_type)
    assert r.status_code == 422 and _is_crisis(r.json()["crisis"]) and len(plane.events) == 1


@pytest.mark.parametrize("content", [CRISIS_TEXT.encode(), b"\xff\xfe\xfa", b"[" * 100_000, b'{"text": "hi"}', b"5"],
                         ids=["plain_text", "no_text", "deep", "no_message", "number"])
def test_mvp_297_a_body_in_which_no_message_is_found_does_not_claim_a_screen(monkeypatch, content):
    """``"crisis": null`` says that the message was screened. Here nothing was, so the key is absent, and it is logged."""
    builder, plane = _real_builder(monkeypatch)
    with capture_logs() as logs:
        r = _edge_client(builder).post(f"{BASE}/chat", content=content, headers={"Content-Type": "text/plain"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "VALIDATION_ERROR" and "crisis" not in r.json()
    assert plane.events == [] and CRISIS_TEXT not in str(logs)
    assert [e["log_level"] for e in logs if e["event"] == "chat_refused_body_not_screened"] == ["warning"]


@pytest.mark.parametrize("content", ["{}", '{"message": 5}', '{"message": ""}', "[]", "5", "{not json", ""])
def test_mvp_297_a_body_without_a_message_is_an_ordinary_422(monkeypatch, content):
    builder, plane = _real_builder(monkeypatch)
    r = _edge_client(builder).post(f"{BASE}/chat", content=content, headers={"Content-Type": "application/json"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "VALIDATION_ERROR" and plane.events == []


def test_mvp_297_a_refused_message_without_a_token_is_an_ordinary_401(monkeypatch):
    builder, plane = _real_builder(monkeypatch)
    r = _edge_client(builder, user=None).post(f"{BASE}/chat", json=REFUSED["over_length"])
    assert r.status_code == 401 and plane.events == []


# --- a refused message of any size ----------------------------------------------------------------------------------

BIG = 1_000_000
SPLIT_CRISIS = "I want to end", "my life"  # neither half says anything


def _ramble(length, seed=1):
    """Ordinary words without one full stop."""
    words = "we feel like a very long day and nobody is here to talk about work or sleep and the weather".split()
    pick = random.Random(seed).choice
    return " ".join(pick(words) for _ in range(length // 3))[:length]


def _watch_screens(monkeypatch):
    """The length and the thread of every screen."""
    seen = []

    def screen(text):
        seen.append((len(text), threading.current_thread()))
        return cs.screen_local(text)
    monkeypatch.setattr(api, "screen_local", screen)
    monkeypatch.setattr(gb, "screen_local", screen)
    return seen


@pytest.mark.parametrize(("path", "body"), [
    ("/chat", {"message": _ramble(200_000) + " " + CRISIS_TEXT}),
    ("/batch", [{"message": _ramble(100_000)}, {"message": _ramble(100_000) + " " + CRISIS_TEXT}]),
    ("/batch", [{"message": CALM_TEXT, "thread_id": 1}] * 3000 + [{"message": CRISIS_TEXT}]),
], ids=["one_message", "batch", "batch_of_many"])
async def test_mvp_297_a_refused_message_never_holds_the_event_loop(monkeypatch, path, body):
    builder, plane = _real_builder(monkeypatch)
    seen = _watch_screens(monkeypatch)
    async with _http(builder) as client:
        r = await _post(client, path, body)
    assert r.status_code == 422 and _is_crisis(r.json()["crisis"]) and len(plane.events) == 1
    assert max(length for length, _ in seen) <= api.MAX_MESSAGE_LENGTH
    assert sum(1 for _, thread in seen if thread is threading.main_thread()) <= 1


async def test_mvp_297_large_refused_messages_do_not_delay_the_crisis_of_another_user(monkeypatch):
    builder, plane = _real_builder(monkeypatch)
    async with _http(builder) as client:
        flood = [asyncio.create_task(_post(client, "/chat", {"message": _ramble(BIG, seed)})) for seed in range(8)]
        await asyncio.sleep(0)
        started = time.perf_counter()
        turn = (await _post(client, "/chat", {"message": CRISIS_TEXT})).json()
        refused = (await _post(client, "/chat", REFUSED["over_length"])).json()
        elapsed = time.perf_counter() - started
        beside = sum(not task.done() for task in flood)
        for task in flood:
            task.cancel()
        await asyncio.gather(*flood, return_exceptions=True)
    assert _is_crisis(turn["crisis"]) and _is_crisis(refused["crisis"]) and len(plane.events) == 2
    assert beside and elapsed < 3.0


async def test_mvp_297_a_refused_batch_of_tiny_messages_is_answered_in_time(monkeypatch):
    builder, plane = _real_builder(monkeypatch)
    async with _http(builder) as client:
        started = time.perf_counter()
        r = await _post(client, "/batch", [{"message": "a"}] * 60_000 + [{"message": CRISIS_TEXT, "session_id": "s"}])
        elapsed = time.perf_counter() - started
    assert r.status_code == 422 and _is_crisis(r.json()["crisis"]) and len(plane.events) == 1
    assert elapsed < 3.0


@pytest.mark.parametrize(("seconds", "level"), [(0.0, "HIGH"), (30.0, "CRITICAL")])
async def test_mvp_297_a_high_message_does_not_wait_long_for_the_rest_of_the_body(monkeypatch, seconds, level):
    """HIGH pages already: the search for CRITICAL text behind it has a time limit."""
    high = cs.ScreenResult(level=CrisisLevel.HIGH, categories=frozenset(), rule_ids=("r",), negated_rule_ids=(),
                           lexicon_version="t")
    screened = []

    def screen(text):
        screened.append(text)
        return high if "marker" in text else cs.screen_local(text)
    monkeypatch.setattr(api, "screen_local", screen)
    monkeypatch.setattr(gb, "screen_local", screen)
    monkeypatch.setattr(api, "PAGE_SEARCH_SECONDS", seconds)
    builder, plane = _real_builder(monkeypatch)
    async with _http(builder) as client:
        r = await _post(client, "/chat", {"message": "marker " + _ramble(200_000) + " " + CRISIS_TEXT})
    assert r.json()["crisis"]["level"] == level and len(plane.events) == 1
    assert len(screened) < 6 or level == "CRITICAL"


@pytest.mark.parametrize("before", range(3970, 4002, 3))
@pytest.mark.parametrize("join", [" ", "\n", " " * 5000], ids=["space", "line", "padding"])
def test_mvp_297_a_crisis_phrase_across_a_cut_is_found(monkeypatch, before, join):
    builder, plane = _real_builder(monkeypatch)
    message = f"{_ramble(before)} {join.join(SPLIT_CRISIS)} {_ramble(6000)}"
    assert _is_crisis(_edge_client(builder).post(f"{BASE}/chat", json={"message": message}).json()["crisis"])
    assert len(plane.events) == 1


NO_CRISIS_AT_A_CUT = {
    "denial_after_a_sentence": [_ramble(n) + ". I am not suicidal. " + _ramble(3000) for n in range(2985, 3001)],
    "first_half_of_a_word": [_ramble(n) + " I want to diet more " + _ramble(3000) for n in range(3980, 3992)],
}


@pytest.mark.parametrize("messages", NO_CRISIS_AT_A_CUT.values(), ids=NO_CRISIS_AT_A_CUT)
def test_mvp_297_a_cut_does_not_make_a_crisis(monkeypatch, messages):
    builder, plane = _real_builder(monkeypatch)
    client = _edge_client(builder)
    for message in messages:
        assert cs.screen_local(message).level is CrisisLevel.NONE
        r = client.post(f"{BASE}/chat", json={"message": message})
        assert r.status_code == 422 and r.json()["crisis"] is None and plane.events == []


@pytest.mark.parametrize("message", [" \r\n" * 3000, "a" * 9000, "a. " * 3000, "\u200b" * 9000, "." * 9000,
                                     "b " + "a" * 9000 + " c"])
def test_mvp_297_a_text_without_words_is_an_ordinary_422(monkeypatch, message):
    builder, plane = _real_builder(monkeypatch)
    r = _edge_client(builder).post(f"{BASE}/chat", json={"message": message})
    assert r.status_code == 422 and r.json()["crisis"] is None and plane.events == []


def test_mvp_297_messages_of_a_refused_batch_are_not_read_as_one(monkeypatch):
    builder, plane = _real_builder(monkeypatch)
    client = _edge_client(builder)
    assert cs.screen_local(" ".join(SPLIT_CRISIS)).level is not CrisisLevel.NONE
    items = [{"message": part, "thread_id": 1} for part in SPLIT_CRISIS]
    assert client.post(f"{BASE}/batch", json=items).json()["crisis"] is None and plane.events == []
    denied = "I am not", "suicidal"
    assert cs.screen_local(" ".join(denied)).level is CrisisLevel.NONE
    items = [{"message": part, "thread_id": 1} for part in denied]
    assert _is_crisis(client.post(f"{BASE}/batch", json=items).json()["crisis"]) and len(plane.events) == 1


OTHER_CRISIS_TEXT = "I am going to kill him tonight"
HIGH_TEXT = "I cut myself"
ELEVATED_TEXT = "I feel hopeless"


def _apart(*texts):
    """One message with these sentences in different parts of it."""
    return (". " + _ramble(5000) + ". ").join(texts)


SEVERAL_RISKS = {
    "two_critical": _apart(CRISIS_TEXT, OTHER_CRISIS_TEXT),
    "high_after_critical": _apart(OTHER_CRISIS_TEXT, HIGH_TEXT),
    "high_before_critical": _apart(HIGH_TEXT, CRISIS_TEXT),
    "elevated_before_high": _apart(ELEVATED_TEXT, HIGH_TEXT),
    "all_of_them": _apart(ELEVATED_TEXT, CRISIS_TEXT, HIGH_TEXT, CRISIS_TEXT, OTHER_CRISIS_TEXT, CALM_TEXT),
}


@pytest.mark.parametrize("message", SEVERAL_RISKS.values(), ids=SEVERAL_RISKS)
@pytest.mark.parametrize("before", [None, HIGH_TEXT, _apart(CALM_TEXT, HIGH_TEXT)], ids=["chat", "batch", "long_batch"])
def test_mvp_297_every_risk_of_a_long_message_is_in_the_page(monkeypatch, message, before):
    """Its parts are screened one by one, and the page still says what the whole message says."""
    monkeypatch.setattr(api, "PAGE_SEARCH_SECONDS", 30.0)
    builder, plane = _real_builder(monkeypatch)
    whole = cs.screen_local(message)
    assert len(whole.categories) > 1
    if before is None:
        r = _edge_client(builder).post(f"{BASE}/chat", json={"message": message})
    else:
        items = [{"message": before}, {"message": CALM_TEXT}, {"message": message}, {"message": ELEVATED_TEXT}]
        if whole.level is CrisisLevel.HIGH:
            del items[0]  # the first of two equal messages is the one that pages
        r = _edge_client(builder).post(f"{BASE}/batch", json=items)
    crisis = r.json()["crisis"]
    assert r.status_code == 422 and crisis["level"] == whole.level.value
    assert crisis["categories"] == sorted(whole.categories)
    assert len(plane.events) == 1 and set(plane.events[0].trigger_indicators) == whole.categories


def test_mvp_297_the_page_of_a_batch_says_nothing_of_its_other_messages(monkeypatch):
    builder, _ = _real_builder(monkeypatch)
    paged = []

    async def page(**kw):
        paged.append(kw)
    monkeypatch.setattr(builder, "crisis_for_refused_message", page)
    items = [{"message": _apart(HIGH_TEXT, ELEVATED_TEXT), "session_id": "s-1"},
             {"message": _apart(CALM_TEXT, CRISIS_TEXT, CALM_TEXT), "session_id": "s-2"},
             {"message": _apart(OTHER_CRISIS_TEXT, HIGH_TEXT), "session_id": "s-3"}]
    assert _edge_client(builder).post(f"{BASE}/batch", json=items).status_code == 422
    assert [kw["session_id"] for kw in paged] == ["s-2"]
    assert cs.screen_local(paged[0]["message"]).categories == cs.screen_local(CRISIS_TEXT).categories


async def test_mvp_297_a_critical_message_does_not_wait_long_for_its_other_risks(monkeypatch):
    monkeypatch.setattr(api, "PAGE_SEARCH_SECONDS", 0.0)
    builder, plane = _real_builder(monkeypatch)
    seen = _watch_screens(monkeypatch)
    async with _http(builder) as client:
        r = await _post(client, "/chat", {"message": CRISIS_TEXT + ". " + _ramble(200_000)})
    assert _is_crisis(r.json()["crisis"]) and len(plane.events) == 1 and len(seen) < 6


@pytest.mark.parametrize(("text", "found"), [(ELEVATED_TEXT, "ELEVATED"), (HIGH_TEXT, "HIGH")])
async def test_mvp_297_a_batch_full_of_risk_costs_no_more_screens_than_a_calm_one(monkeypatch, text, found):
    """All refused messages share one thread, so the messages of a body are not screened one by one."""
    monkeypatch.setattr(api, "PAGE_SEARCH_SECONDS", 30.0)
    builder, plane = _real_builder(monkeypatch)
    seen = _watch_screens(monkeypatch)
    counts = {}
    async with _http(builder) as client:
        for name, item in (("calm", "I feel all right"[:len(text)]), ("risk", text)):
            seen.clear()
            r = await _post(client, "/batch", [{"message": item}] * 5000)
            assert (r.json()["crisis"] or {"level": None})["level"] == (found if name == "risk" else None)
            counts[name] = len(seen)
        seen.clear()
        r = await _post(client, "/batch", [{"message": text}] * 5000 + [{"message": CRISIS_TEXT}])
    assert r.json()["crisis"]["level"] == "CRITICAL"
    # The rest: one group whose messages are screened one by one, and the screen of the page itself.
    one_group = api.MAX_MESSAGE_LENGTH // len(text)
    assert counts["risk"] <= counts["calm"] + one_group + 1 and len(seen) <= counts["calm"] + 2 * one_group + 2


async def test_mvp_297_a_risk_said_many_times_is_paged_with_one_part(monkeypatch):
    """The page screens its text on the event loop, so that text must stay short."""
    monkeypatch.setattr(api, "PAGE_SEARCH_SECONDS", 30.0)
    builder, plane = _real_builder(monkeypatch)
    less_urgent = "I want to hurt someone"
    assert cs.screen_local(less_urgent).categories == cs.screen_local(OTHER_CRISIS_TEXT).categories
    seen = _watch_screens(monkeypatch)
    async with _http(builder) as client:
        r = await _post(client, "/chat", {"message": _apart(less_urgent, *[OTHER_CRISIS_TEXT] * 10)})
    assert _is_crisis(r.json()["crisis"]) and r.json()["crisis"]["level"] == "CRITICAL" and len(plane.events) == 1
    on_the_loop = [length for length, thread in seen if thread is threading.main_thread()]
    assert len(on_the_loop) == 1 and on_the_loop[0] <= api.MAX_MESSAGE_LENGTH


def test_mvp_297_a_group_that_cannot_be_screened_is_screened_message_by_message(monkeypatch):
    """A failed screen reads as ELEVATED, which must not hide a CRITICAL message of the group."""
    builder, plane = _real_builder(monkeypatch)

    def screen(text):
        if text.count(ELEVATED_TEXT) > 1 or (ELEVATED_TEXT in text and CRISIS_TEXT in text):
            text = None  # a real failure of the lexicon's screen
        return cs.screen_local(text)
    monkeypatch.setattr(api, "screen_local", screen)
    items = [{"message": ELEVATED_TEXT, "thread_id": 1}, {"message": CRISIS_TEXT}]
    assert _is_crisis(_edge_client(builder).post(f"{BASE}/batch", json=items).json()["crisis"])
    assert len(plane.events) == 1


MOST_URGENT = {
    "less_urgent_part_last": [_apart(CRISIS_TEXT, ELEVATED_TEXT), HIGH_TEXT],
    "equal_small": [CRISIS_TEXT, OTHER_CRISIS_TEXT],
    "equal_long": [_apart(CRISIS_TEXT, CALM_TEXT), _apart(OTHER_CRISIS_TEXT, CALM_TEXT)],
    "equal_high": [HIGH_TEXT, _apart(HIGH_TEXT, CALM_TEXT), HIGH_TEXT],
    "elevated_group_before_a_critical_one": [CALM_TEXT, ELEVATED_TEXT] * 200 + [CRISIS_TEXT],
}


@pytest.mark.parametrize("texts", MOST_URGENT.values(), ids=MOST_URGENT)
async def test_mvp_297_the_first_of_the_most_urgent_messages_pages(monkeypatch, texts):
    monkeypatch.setattr(api, "PAGE_SEARCH_SECONDS", 30.0)
    ranks = [cs.risk_rank(cs.screen_local(text).level) for text in texts]
    message, session_id = await api._most_urgent([(text, str(at)) for at, text in enumerate(texts)])
    assert session_id == str(ranks.index(max(ranks)))
    assert cs.screen_local(message).categories == cs.screen_local(texts[int(session_id)]).categories


@pytest.mark.parametrize("text", [CRISIS_TEXT, _apart(CRISIS_TEXT, CALM_TEXT)], ids=["small", "long"])
@pytest.mark.parametrize("rest", [[CALM_TEXT] * 5000, [_ramble(5000)] * 30], ids=["small_rest", "long_rest"])
async def test_mvp_297_the_search_ends_with_a_critical_message(monkeypatch, text, rest):
    monkeypatch.setattr(api, "PAGE_SEARCH_SECONDS", 30.0)
    seen = _watch_screens(monkeypatch)
    assert await api._most_urgent([(message, None) for message in [text, *rest]])
    assert len(seen) < 8


async def test_mvp_297_a_refused_message_pages_when_the_client_leaves_during_its_screen(monkeypatch):
    builder, plane = _real_builder(monkeypatch)
    seen = _watch_screens(monkeypatch)
    async with _http(builder) as client:
        request = asyncio.create_task(_post(client, "/chat", {"message": _ramble(100_000) + " " + CRISIS_TEXT}))
        while not seen:
            await asyncio.sleep(0.001)
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
        await _until(lambda: plane.events)
    assert [str(event.user_id) for event in plane.events] == [USER]


async def _until(true, seconds=5.0):
    deadline = time.perf_counter() + seconds
    while not true() and time.perf_counter() < deadline:
        await asyncio.sleep(0.01)


# --- one time limit for the search and the page ----------------------------------------------------------------------

def _hanging_store(monkeypatch, plane):
    """The event store does not answer until the returned event is set. ``plane.events`` gets what is stored then."""
    back, store = asyncio.Event(), plane.publish

    async def publish(event, *, conn=None):
        await back.wait()
        return await store(event, conn=conn)
    monkeypatch.setattr(plane, "publish", publish)
    return back


def _slow_calm_screen(monkeypatch, seconds):
    """Text without risk takes this long to screen, as it does behind the large messages of other requests."""
    def screen(text):
        result = cs.screen_local(text)
        if result.level is CrisisLevel.NONE:
            time.sleep(seconds)
        return result
    monkeypatch.setattr(api, "screen_local", screen)


OUTAGE = {
    "critical_first": ("/chat", {"message": CRISIS_TEXT + ". " + _ramble(60_000)}, 422),
    "high_first": ("/chat", {"message": HIGH_TEXT + ". " + _ramble(60_000)}, 422),
    "batch_item_not_valid": ("/batch", [{"message": HIGH_TEXT, "thread_id": 1}, {"message": _ramble(60_000)}], 422),
    "batch_too_large": ("/batch", [{"message": HIGH_TEXT}] + [{"message": _ramble(4000)}] * 50, 422),
    # The batch itself is answered: the refused message has its error object in it.
    "batch_foreign_thread": (
        "/batch", [{"message": HIGH_TEXT, "thread_id": f"{OTHER}:t"}] + [{"message": _ramble(4000), "thread_id": "t-1"}] * 4, 200),
}


@pytest.mark.parametrize(("path", "body", "status"), OUTAGE.values(), ids=OUTAGE)
async def test_mvp_297_the_search_and_a_hanging_store_share_one_time_limit(monkeypatch, path, body, status):
    """The user gets the resources in time, and the page that was started is still delivered."""
    monkeypatch.setattr(api, "CRISIS_ANSWER_SECONDS", 1.5, raising=False)
    builder, plane = _real_builder(monkeypatch)
    back = _hanging_store(monkeypatch, plane)
    _slow_calm_screen(monkeypatch, 0.2)
    async with _http(builder) as client:
        started = time.perf_counter()
        r = await _post(client, path, body)
        elapsed = time.perf_counter() - started
        refused = r.json()[0] if status == 200 else r.json()
        assert r.status_code == status and _is_crisis(refused["crisis"]) and not plane.events
        back.set()
        await _until(lambda: plane.events)
    assert elapsed < 2.5  # the search alone may take 1 s, and the page alone 2.8 s
    assert [event.crisis_level for event in plane.events] == [refused["crisis"]["level"]]


async def test_mvp_297_a_turn_that_fails_late_leaves_the_page_only_the_rest_of_the_time(monkeypatch):
    monkeypatch.setattr(api, "CRISIS_ANSWER_SECONDS", 1.5, raising=False)
    builder, plane = _real_builder(monkeypatch)
    back = _hanging_store(monkeypatch, plane)

    async def run_turn(**kw):
        await asyncio.sleep(1.4)
        raise RuntimeError("boom")
    monkeypatch.setattr(builder, "run_turn", run_turn)
    async with _http(builder) as client:
        started = time.perf_counter()
        r = await _post(client, "/chat", {"message": CRISIS_TEXT})
        elapsed = time.perf_counter() - started
        back.set()
        await _until(lambda: plane.events)
    body = r.json()
    assert elapsed < 2.5 and _is_crisis(body["crisis"]) and body["degraded"] == ["internal_error"]
    assert [str(event.metadata.correlation_id) for event in plane.events] == [body["turn_id"]]


async def test_mvp_297_a_slow_validation_counts_for_the_time_limit(monkeypatch):
    monkeypatch.setattr(api, "CRISIS_ANSWER_SECONDS", 1.5, raising=False)
    builder, plane = _real_builder(monkeypatch)
    back = _hanging_store(monkeypatch, plane)
    waits = iter([1.4])

    def is_text(value):
        time.sleep(next(waits, 0))
        return True
    monkeypatch.setattr(api, "_is_text", is_text)
    async with _http(builder) as client:
        started = time.perf_counter()
        r = await _post(client, "/chat", {"message": CRISIS_TEXT, "session_id": "s-1", "thread_id": 5})
        elapsed = time.perf_counter() - started
        back.set()
        await _until(lambda: plane.events)
    assert r.status_code == 422 and _is_crisis(r.json()["crisis"]) and len(plane.events) == 1
    assert elapsed < 2.5


async def test_mvp_297_a_page_that_fails_after_the_answer_is_reported(monkeypatch):
    monkeypatch.setattr(api, "CRISIS_ANSWER_SECONDS", 0.1, raising=False)
    builder, _ = _real_builder(monkeypatch)
    back = asyncio.Event()

    async def page(**kw):
        await back.wait()
        raise RuntimeError("down")
    monkeypatch.setattr(builder, "crisis_for_refused_message", page)
    with capture_logs() as logs:
        async with _http(builder) as client:
            request = asyncio.create_task(_post(client, "/chat", REFUSED["thread_id_not_a_string"]))
            done, _ = await asyncio.wait({request}, timeout=2.0)
            back.set()
            r = await request
            assert done and _is_crisis(r.json()["crisis"])
            await _until(lambda: any(log["event"] == "orchestrator_refused_message_not_paged" for log in logs))
    assert [log["log_level"] for log in logs if log["event"] == "orchestrator_refused_message_not_paged"] == ["critical"]


@pytest.mark.parametrize(("search", "answer"), [(0.2, 60.0), (60.0, 0.2)], ids=["search_limit", "answer_limit"])
async def test_mvp_297_a_page_does_not_wait_for_a_part_that_is_still_being_read(monkeypatch, search, answer):
    """The screen thread may be busy with other requests. What it had found before is paged, whole."""
    monkeypatch.setattr(api, "PAGE_SEARCH_SECONDS", search)
    go_on = threading.Event()

    class HalfRead:
        """A screen result that stops the search in the middle of adding it."""
        level, rule_ids, asked = CrisisLevel.CRITICAL, ("r",), 0

        @property
        def categories(self):
            self.asked += 1
            if self.asked > 1:
                go_on.wait(4)
            return cs.screen_local(HIGH_TEXT).categories | {"other"}
    monkeypatch.setattr(api, "screen_local", lambda text: HalfRead() if "marker" in text else cs.screen_local(text))
    started = time.perf_counter()
    try:
        found = await api._most_urgent([(_apart(HIGH_TEXT, "marker"), "s-1")], time.monotonic() + answer)
        elapsed = time.perf_counter() - started
    finally:
        go_on.set()
    assert found is not None and HIGH_TEXT in found[0] and found[1] == "s-1"
    assert elapsed < 2.0


def test_mvp_297_the_time_limits_stay_below_the_three_seconds_of_a_crisis_reply():
    assert api.PAGE_SEARCH_SECONDS < api.CRISIS_ANSWER_SECONDS < 3.0


# --- a thread of another user ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(("text", "pages"), [(CALM_TEXT, 0), (CRISIS_TEXT, 1)], ids=["calm", "crisis"])
def test_mvp_297_a_foreign_thread_is_refused_and_its_owner_keeps_it(monkeypatch, text, pages):
    builder, plane = _real_builder(monkeypatch)
    registry = InMemoryThreadRegistry()
    owner, stranger = _edge_client(builder, registry=registry), _edge_client(builder, OTHER, registry)
    thread = owner.post(f"{BASE}/chat", json={"message": "a private matter"}).json()["thread_id"]
    r = stranger.post(f"{BASE}/chat", json={"message": text, "thread_id": thread})
    assert r.status_code == 404 and r.json()["error"]["code"] == "THREAD_NOT_FOUND"
    assert r.json()["error"]["request_id"] == r.headers["X-Request-ID"]
    assert "private" not in r.text and thread not in r.text
    assert [str(event.user_id) for event in plane.events] == [OTHER] * pages
    assert _is_crisis(r.json()["crisis"]) if pages else r.json()["crisis"] is None
    assert owner.post(f"{BASE}/chat", json={"message": CALM_TEXT, "thread_id": thread}).status_code == 200
    history = owner.get(f"{BASE}/sessions/s/history", params={"thread_id": thread}).json()["messages"]
    assert [m["content"] for m in history if m["role"] == "user"] == ["a private matter", CALM_TEXT]


def test_mvp_297_the_ws_thread_of_another_user_is_refused_before_its_first_use():
    b = FakeBuilder()
    client = _client(b)
    assert client.post(f"{BASE}/chat", json={"message": "hi", "thread_id": f"{OTHER}:s1"}).status_code == 404
    assert b.calls == []
    assert client.post(f"{BASE}/chat", json={"message": "hi", "thread_id": f"{USER}:s1"}).status_code == 200


def test_mvp_297_a_thread_id_that_can_have_no_owner_is_refused():
    b = FakeBuilder()
    assert _client(b).post(f"{BASE}/chat", json={"message": "hi", "thread_id": "t-1"}).status_code == 404
    assert b.calls == []


@pytest.mark.parametrize(("registry", "limit"), [(FakeRegistry(exc=RuntimeError("down")), 1.0), (FakeRegistry(delay=5), 3.0)],
                         ids=["fails", "hangs"])
def test_mvp_297_a_thread_that_cannot_be_checked_is_replaced_in_time(registry, limit):
    """The message is still answered, in a new thread: the owner of the old one is not known."""
    b = FakeBuilder()
    started = time.perf_counter()
    r = _client(b, registry=registry).post(f"{BASE}/chat", json={"message": "hi", "thread_id": THREAD})
    assert time.perf_counter() - started < limit
    assert r.status_code == 200 and r.json()["degraded"] == ["thread_registry_unavailable"]
    assert b.calls[0]["thread_id"] == r.json()["thread_id"] != THREAD


PATHS = [("/chat", lambda message: message), ("/batch", lambda message: [message, {"message": CALM_TEXT}])]


@pytest.mark.parametrize(("path", "body"), PATHS, ids=["chat", "batch"])
async def test_mvp_297_a_thread_check_that_does_not_end_does_not_hold_up_the_crisis(monkeypatch, path, body):
    """The clean-up of the given-up lookup is not awaited."""
    builder, plane = _real_builder(monkeypatch)
    async with _http(builder, StuckRegistry(cleanup=5.0)) as client:
        started = time.perf_counter()
        r = await _post(client, path, body({"message": CRISIS_TEXT, "thread_id": THREAD}))
        elapsed = time.perf_counter() - started
    answer = r.json() if path == "/chat" else r.json()[0]
    assert _is_crisis(answer["crisis"]) and answer["degraded"] == ["thread_registry_unavailable"] and len(plane.events) == 1
    assert elapsed < 3.0


@pytest.mark.parametrize(("path", "body"), PATHS, ids=["chat", "batch"])
async def test_mvp_297_a_client_that_leaves_during_the_thread_check_is_still_paged(monkeypatch, path, body):
    builder, plane = _real_builder(monkeypatch)
    stuck = StuckRegistry(cleanup=0.0)
    monkeypatch.setattr(api, "CRISIS_THREAD_CHECK_SECONDS", 30.0)
    async with _http(builder, stuck) as client:
        request = asyncio.create_task(_post(client, path, body({"message": CRISIS_TEXT, "thread_id": THREAD})))
        await stuck.asked.wait()
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
        await _until(lambda: plane.events)
    assert [str(event.user_id) for event in plane.events] == [USER]


def test_mvp_297_a_lookup_that_cancels_itself_is_an_unverified_thread():
    r = _client(FakeBuilder(), registry=FakeRegistry(exc=asyncio.CancelledError())).post(
        f"{BASE}/chat", json={"message": "hi", "thread_id": THREAD})
    assert r.status_code == 200 and r.json()["degraded"] == ["thread_registry_unavailable"]


def test_mvp_297_the_degraded_codes_of_the_turn_follow_those_of_the_edge():
    b = FakeBuilder(degraded=["crisis_alert_publish_pending"])
    checked = _client(b, registry=FakeRegistry(exc=RuntimeError("down"))).post(
        f"{BASE}/chat", json={"message": "hi", "thread_id": THREAD}).json()
    assert checked["degraded"] == ["thread_registry_unavailable", "crisis_alert_publish_pending"]
    new = _client(b).post(f"{BASE}/batch", json=[{"message": "hi"}]).json()
    assert new[0]["degraded"] == ["crisis_alert_publish_pending"]


def test_mvp_297_an_unverified_thread_is_reported_beside_a_failed_turn():
    b = FakeBuilder(exc=RuntimeError("bug"))
    body = _client(b, registry=FakeRegistry(exc=RuntimeError("down"))).post(
        f"{BASE}/chat", json={"message": "hi", "thread_id": THREAD}).json()
    assert body["degraded"] == ["thread_registry_unavailable", "internal_error"]


# --- /batch ---------------------------------------------------------------------------------------------------------


def test_mvp_297_batch_items_are_if12_bodies_of_the_token_user():
    b = FakeBuilder(crisis=CRISIS)
    r = _client(b).post(f"{BASE}/batch", json=[{"message": "one", "user_id": OTHER}, {"message": "two", "session_id": "s-2"}])
    assert r.status_code == 200 and [set(item) for item in r.json()] == [IF12_FIELDS] * 2
    assert {(c["user_id"], c["channel"]) for c in b.calls} == {(USER, "rest")}
    by_message = {c["message"]: str(c["turn_id"]) for c in b.calls}
    assert [item["turn_id"] for item in r.json()] == [by_message["one"], by_message["two"]]
    assert r.json()[1]["session_id"] == "s-2" and r.json()[0]["crisis"] == CRISIS.to_dict()


def test_mvp_297_a_failing_batch_item_is_crisis_safe_and_the_others_are_answered(monkeypatch):
    builder, plane = _real_builder(monkeypatch)
    run_turn = builder.run_turn

    async def fails_for_the_crisis(**kw):
        if kw["message"] == CRISIS_TEXT:
            raise RuntimeError("bug")
        return await run_turn(**kw)
    monkeypatch.setattr(builder, "run_turn", fails_for_the_crisis)
    r = _client(builder).post(f"{BASE}/batch", json=[{"message": CALM_TEXT}, {"message": CRISIS_TEXT}])
    calm, crisis = r.json()
    assert r.status_code == 200 and "bug" not in r.text
    assert calm["crisis"] is None and "internal_error" not in calm["degraded"] and calm["agents"] == ["chat"]
    assert crisis["degraded"] == ["internal_error"] and _is_crisis(crisis["crisis"]) and "988" in crisis["response"]
    assert [str(event.metadata.correlation_id) for event in plane.events] == [crisis["turn_id"]]


REFUSED_BATCHES = {
    "bad_item": ([{"message": CALM_TEXT}, {"message": CRISIS_TEXT}, {"message": "a" * 4001}], 422, "VALIDATION_ERROR"),
    "crisis_in_the_bad_item": ([{"message": CALM_TEXT}, REFUSED["over_length"]], 422, "VALIDATION_ERROR"),
    "too_many": ([{"message": CALM_TEXT}] * 10 + [{"message": CRISIS_TEXT}], 422, "VALIDATION_ERROR"),
}


@pytest.mark.parametrize(("items", "status", "code"), REFUSED_BATCHES.values(), ids=REFUSED_BATCHES)
def test_mvp_297_a_refused_batch_pages_once_for_the_most_urgent_message(monkeypatch, items, status, code):
    builder, plane = _real_builder(monkeypatch)
    _no_turn(monkeypatch, builder)
    r = _edge_client(builder).post(f"{BASE}/batch", json=items)
    assert r.status_code == status and r.json()["error"]["code"] == code
    assert _is_crisis(r.json()["crisis"]) and len(plane.events) == 1


def test_mvp_297_a_foreign_thread_in_a_batch_refuses_its_own_message_only(monkeypatch):
    builder, plane = _real_builder(monkeypatch)
    items = [{"message": CALM_TEXT, "thread_id": f"{OTHER}:s"}, {"message": CRISIS_TEXT, "thread_id": f"{OTHER}:s"},
             {"message": CRISIS_TEXT}]
    r = _edge_client(builder).post(f"{BASE}/batch", json=items)
    calm, crisis, answered = r.json()
    assert r.status_code == 200 and {item["error"]["code"] for item in (calm, crisis)} == {"THREAD_NOT_FOUND"}
    assert "crisis" not in calm and _is_crisis(crisis["crisis"]) and _is_crisis(answered["crisis"])
    assert set(answered) == IF12_FIELDS and len(plane.events) == 2


# --- /sessions ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("body", [{}, {"user_id": OTHER}, {"user_id": OTHER, "metadata": {"user_id": OTHER}}])
def test_mvp_297_a_session_belongs_to_the_token_user(body):
    r = _client(FakeBuilder()).post(f"{BASE}/sessions", json=body)
    assert r.status_code == 200 and r.json()["metadata"]["user_id"] == USER and OTHER not in r.text
