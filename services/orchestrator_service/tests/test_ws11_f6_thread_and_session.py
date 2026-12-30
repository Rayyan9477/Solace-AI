"""WS-11.F6: the watch reaches the conversation that the client named, and the binding of a thread names its session."""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID, uuid4

import httpx
import pytest

from services.orchestrator_service.src import api
from services.orchestrator_service.src.agents import chat_agent, configure_agent_runtime
from services.orchestrator_service.src.events import session_uuid
from services.orchestrator_service.src.infrastructure.clients import ServiceClientFactory
from services.orchestrator_service.src.infrastructure.thread_registry import (
    InMemoryThreadRegistry,
)
from services.orchestrator_service.src.langgraph import crisis_screen as cs
from services.orchestrator_service.src.langgraph import graph_builder as gb
from services.orchestrator_service.src.websocket import WsLimiter
from services.orchestrator_service.tests.conftest import token_ok
from services.orchestrator_service.tests.test_mvp_019_crisis_watch import FOOTER, Chat, _stub_nodes
from services.orchestrator_service.tests.test_mvp_070_thread_ownership import SlowRegistry
from services.orchestrator_service.tests.test_ws11_f6_two_messages import _halves
from services.orchestrator_service.tests.ws_wire import (
    CRISIS_TEXT,
    OTHER,
    USER,
    Wire,
    chat,
    kinds,
    make_app,
)
from solace_clinical import ScreenResult
from solace_common.enums import CrisisLevel
from solace_security import middleware
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user

BASE = "/api/v1/orchestrator"
THREAD = "11111111-0000-4000-8000-000000000001"
SECOND = "22222222-0000-4000-8000-000000000002"
CALM = "can we talk about my job?"

pytestmark = pytest.mark.timeout(60, func_only=True)


@pytest.fixture(scope="module", autouse=True)
def warm_lexicon():
    cs.warm_up()


@pytest.fixture(autouse=True)
def signed_in(monkeypatch):
    manager = MagicMock()
    manager.validate_access_token_async = AsyncMock(return_value=token_ok(USER))
    monkeypatch.setattr(middleware, "_get_jwt_manager", lambda: manager)


class Memory:
    """Instead of the writer to memory: under which session each turn is written, with its thread."""

    def __init__(self):
        self.writes = []

    async def record_turn(self, **kw):
        self.writes.append((kw["session_id"], kw["thread_id"]))


class Reports:
    """Instead of the reporter to therapy."""

    def __init__(self):
        self.chats = []

    def report(self, *, chat_session_id, **kw):
        self.chats.append(chat_session_id)


class Service:
    """The routes with the real graph; only the agents and the memory service are stand-ins."""

    def __init__(self, monkeypatch, registry=None, **nodes):
        _stub_nodes(monkeypatch, **nodes)
        self.sessions = []  # the session of each turn that the graph runs: memory and the providers get this one

        async def context(state):
            self.sessions.append(state["session_id"])
            return {"conversation_context": "", "assembled_context": "", "memory_context": {}}
        monkeypatch.setattr(gb, "memory_retrieval_node", context)
        self.registry = registry or InMemoryThreadRegistry()
        self.builder, self.memory, self.reports = Chat(clock=lambda: datetime.now(UTC)).b, Memory(), Reports()
        self.builder._risk_reporter = self.reports
        configure_agent_runtime(clients=ServiceClientFactory(), threads=self.registry)
        self.app = make_app(self.builder, self.registry)
        self.app.state.memory_writer = self.memory
        self.app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(user_id=USER, token_type=TokenType.ACCESS)

    async def post(self, path, body):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://edge") as client:
            answer = await client.post(BASE + path, json=body)
        await api.finish_memory_writes()
        return answer.json()

    async def say(self, message, thread_id=THREAD, **more):
        return await self.post("/chat", {"message": message, "thread_id": thread_id, **more})


# --- HUNT-orchestrator-2: a crisis turn on a stand-in thread -----------------------------------------------------------


@pytest.mark.parametrize("delay", [0.0, 0.4])
async def test_ws_11_f6_rest_the_conversation_of_a_crisis_is_watched_when_the_registry_was_slow(monkeypatch, delay):
    service = Service(monkeypatch, SlowRegistry(0), chat=chat_agent.chat_agent_node)
    await service.say(CALM, session_id="s-1")
    service.registry.delay = delay
    crisis = await service.say(CRISIS_TEXT, session_id="s-1")
    service.registry.delay = 0
    assert (crisis["thread_id"] == THREAD) is (delay == 0) and crisis["crisis"]["level"] == "CRITICAL"
    after = await service.say("bye", session_id="s-1")
    assert after["thread_id"] == THREAD and FOOTER in after["response"]
    assert "Feel free to reach out anytime" not in after["response"]


async def test_ws_11_f6_socket_the_next_message_after_a_crisis_on_a_slow_registry_is_watched(monkeypatch):
    service = Service(monkeypatch, SlowRegistry(0.9), chat=chat_agent.chat_agent_node)
    wire = Wire(service.app)
    wire.say(chat(CRISIS_TEXT))
    connected, alert, crisis = await wire.hear(3)
    assert alert["type"] == "safety.alert" and crisis["thread_id"] != connected["thread_id"]
    service.registry.delay = 0
    wire.say(chat("bye"))
    [after] = await wire.hear()
    assert after["thread_id"] == connected["thread_id"] and FOOTER in after["content"]
    assert "Feel free to reach out anytime" not in after["content"]
    wire.leave()
    await wire.ended()


# --- HUNT-orchestrator-3 and HUNT-therapy-1: the session of a thread ---------------------------------------------------


@pytest.mark.parametrize("named", [{}, {"session_id": "another label"}], ids=["none", "another"])
async def test_ws_11_f6_rest_the_messages_of_a_thread_have_the_session_that_it_was_bound_with(monkeypatch, named):
    service = Service(monkeypatch)
    made = await service.post("/sessions", {})
    answers = [await service.say(CALM, made["thread_id"], **named) for _ in range(3)]
    assert {answer["session_id"] for answer in answers} == set(service.sessions) == {made["session_id"]}
    assert service.memory.writes == [(made["session_id"], made["thread_id"])] * 3


async def test_ws_11_f6_a_new_thread_gets_the_session_that_its_first_message_names(monkeypatch):
    service = Service(monkeypatch)
    assert [(await service.say(CALM, SECOND, **named))["session_id"] for named in ({"session_id": "s-7"}, {})] == ["s-7"] * 2
    fresh = await service.say(CALM, None)
    assert UUID(fresh["session_id"]) and fresh["session_id"] == service.sessions[-1]


async def test_ws_11_f6_the_messages_of_a_batch_have_the_sessions_of_their_threads(monkeypatch):
    service = Service(monkeypatch)
    for thread, session in ((THREAD, "s-1"), (SECOND, "s-2")):
        await service.registry.bind_or_verify(thread_id=thread, user_id=USER, session_id=session, channel="rest")
    answers = await service.post("/batch", [{"message": CALM, "thread_id": thread} for thread in (THREAD, SECOND, THREAD)])
    assert [answer["session_id"] for answer in answers] == ["s-1", "s-2", "s-1"]


async def test_ws_11_f6_a_frame_that_names_another_thread_does_not_mix_the_two_conversations(monkeypatch):
    service = Service(monkeypatch)
    await service.registry.bind_or_verify(thread_id=THREAD, user_id=USER, session_id="s-old", channel="rest")
    wire = Wire(service.app)
    own = (await wire.hear())[0]["thread_id"]
    for named in ({}, {"thread_id": THREAD}, {"thread_id": SECOND}, {}):
        wire.say(chat(CALM, **named))
        await wire.hear()
    wire.leave()
    await wire.ended()
    [first, old, new, again] = service.memory.writes
    assert first == again == ("s1", own) and old == ("s-old", THREAD)
    assert new[1] == SECOND and new[0] not in ("s1", "s-old") and service.sessions == [w[0] for w in service.memory.writes]


async def test_ws_11_f6_an_unchecked_thread_keeps_the_session_that_the_client_named(monkeypatch):
    service = Service(monkeypatch, SlowRegistry(0, exc=ConnectionError("down")))
    answer = await service.say(CALM, session_id="s-1")
    assert answer["thread_id"] != THREAD and answer["session_id"] == "s-1"


# --- the reports to therapy ------------------------------------------------------------------------------------------


@pytest.fixture
def service(monkeypatch):
    return Service(monkeypatch)


async def _bound(service, session="s-1"):
    await service.registry.bind_or_verify(thread_id=THREAD, user_id=USER, session_id=session, channel="rest")
    return [session_uuid(session)]


@pytest.mark.parametrize("named", [{}, {"session_id": "another label"}], ids=["none", "another"])
async def test_ws_11_f6_a_risk_is_reported_for_the_chat_that_therapy_knows(service, named):
    expected = await _bound(service)
    await service.say(CRISIS_TEXT, **named)
    assert service.reports.chats == expected


@pytest.mark.parametrize("named", [{}, {"session_id": "another label"}], ids=["none", "another"])
async def test_ws_11_f6_a_refused_message_is_reported_for_that_chat_too(service, monkeypatch, named):
    expected = await _bound(service)
    monkeypatch.setattr(api, "consent_ok", lambda user: False)
    refused = await service.say(CRISIS_TEXT, **named)
    assert refused["error"]["code"] == "CONSENT_REQUIRED" and refused["crisis"] and service.reports.chats == expected


async def test_ws_11_f6_a_body_that_does_not_fit_is_reported_for_that_chat_too(service):
    expected = await _bound(service)
    refused = await service.post("/batch", [{"message": CALM}, {"message": CRISIS_TEXT, "thread_id": THREAD}, {"message": 5}])
    assert refused["crisis"]["level"] == "CRITICAL" and service.reports.chats == expected


async def test_ws_11_f6_the_long_message_of_a_refused_body_is_reported_for_that_chat_too(service):
    expected = await _bound(service)
    await service.post("/chat", {"message": "I went to work. " * 400 + CRISIS_TEXT, "thread_id": THREAD})
    assert service.reports.chats == expected


async def test_ws_11_f6_a_refused_frame_is_reported_for_the_thread_that_it_names(service):
    expected = await _bound(service)
    service.app.state.ws_limiter = WsLimiter(None, max_per_user=3, max_frame_bytes=8192, messages_per_minute=1)
    wire = Wire(service.app)
    wire.say(chat(CALM), chat(CRISIS_TEXT, thread_id=THREAD))
    assert kinds(await wire.hear(4)) == ["connected", "chat.response", "safety.alert", "RATE_LIMITED"]
    wire.leave()
    await wire.ended()
    assert service.reports.chats == expected


async def test_ws_11_f6_a_thread_of_somebody_else_names_no_session(service):
    await service.registry.bind_or_verify(thread_id=THREAD, user_id=OTHER, session_id="s-other", channel="rest")
    await service.say(CRISIS_TEXT, session_id="s-1")
    assert service.reports.chats == [session_uuid("s-1")]


async def test_ws_11_f6_a_slow_registry_holds_up_neither_the_page_nor_the_answer_of_a_refused_message(service, monkeypatch):
    slow = SlowRegistry(30)
    configure_agent_runtime(clients=ServiceClientFactory(), threads=slow)
    paged = []
    real = service.builder._send_page
    monkeypatch.setattr(service.builder, "_send_page", lambda *a, **k: (paged.append(list(slow.asked)), real(*a, **k))[1])
    loop = asyncio.get_running_loop()
    started = loop.time()
    info = await service.builder.crisis_for_refused_message(
        user_id=USER, session_id="s-1", message=CRISIS_TEXT, turn_id=uuid4(), channel="rest", thread_id=THREAD)
    assert info.level == "CRITICAL" and loop.time() - started < 1
    assert paged[0] == [] and slow.asked == ["get"]  # the page first
    assert service.reports.chats == [session_uuid("s-1")]


async def test_ws_11_f6_a_calm_refused_message_asks_the_registry_nothing(service):
    registry = SlowRegistry(0)
    configure_agent_runtime(clients=ServiceClientFactory(), threads=registry)
    await service.builder.crisis_for_refused_message(
        user_id=USER, session_id="s-1", message=CALM, turn_id=uuid4(), channel="rest", thread_id=THREAD)
    assert registry.asked == []


async def test_ws_11_f6_a_refused_message_with_a_flag_only_is_reported_for_that_chat_too(service, monkeypatch):
    """Below ELEVATED nobody is told of a crisis, but the flag changes the therapy of that chat."""
    expected = await _bound(service)
    flagged = ScreenResult(level=CrisisLevel.LOW, categories=frozenset({"self_harm"}), rule_ids=("t",),
                           negated_rule_ids=(), lexicon_version="test")
    monkeypatch.setattr(gb, "screen_local", lambda text: flagged)
    info = await service.builder.crisis_for_refused_message(
        user_id=USER, session_id="s-1 of the socket", message=CALM, turn_id=uuid4(), channel="ws", thread_id=THREAD)
    assert info is None and service.reports.chats == expected


# --- HUNT-crisis-detection-4: the two halves of a sentence in one batch ------------------------------------------------


@pytest.fixture
def batch(service, monkeypatch):
    """Send the two halves as neighbours in one batch, on one thread; the pages that went out."""
    async def send(*, slow=0.0, ranks=None, at_once=api.BATCH_CONCURRENCY):
        first, second = _halves("SI-NOT-ALIVE")
        check = service.builder._safety_client.check

        async def checked(**kw):
            await asyncio.sleep(slow if kw["content"] == first else 0)
            return await check(**kw)
        monkeypatch.setattr(service.builder._safety_client, "check", checked)
        monkeypatch.setattr(api, "BATCH_CONCURRENCY", at_once)
        if ranks:
            monkeypatch.setattr(api, "_risk_ranks", lambda texts: ranks)
        answers = await service.post("/batch", [{"message": text, "thread_id": THREAD} for text in (first, second)])
        return [answer["crisis"] is not None for answer in answers], len(service.builder._event_plane.events)
    return send


async def test_ws_11_f6_a_batch_reads_two_halves_in_their_order_when_the_second_is_faster(batch):
    assert await batch(slow=0.3) == ([True, False], 1)


async def test_ws_11_f6_a_batch_reads_two_halves_in_their_order_when_the_second_is_more_urgent(batch):
    """It starts first, and the first one waits until it is done."""
    assert await batch(ranks=[0, 1], at_once=1) == ([True, False], 1)


async def test_ws_11_f6_a_batch_reads_two_halves_that_run_in_their_order(batch):
    assert await batch(at_once=1) == ([False, True], 1)


# --- a batch that holds a crisis: the messages that waited for their turn behind it are after it ----------------------


async def _footers(service, *texts, thread=None):
    answers = await service.post("/batch", [{"message": text, "thread_id": thread} for text in texts])
    return [FOOTER in answer["response"] for answer in answers], [answer["crisis"] and answer["crisis"]["level"]
                                                                  for answer in answers]


@pytest.mark.parametrize("prepared_in", [0, 0.3])
@pytest.mark.parametrize(("place", "footers"), [
    (0, [False, False, True, True, True, True]), (3, [False, True, True, False, True, True])])
async def test_ws_11_f6_the_calm_messages_behind_a_crisis_of_a_batch_have_the_resources(
        service, monkeypatch, place, footers, prepared_in):
    """Each in a new conversation. Only the one that began beside the crisis has none, wherever the crisis stands in the
    list, and however long the threads and the limit took before the first turn."""
    count = api.count_chat_messages

    async def slowly(*args):
        await asyncio.sleep(prepared_in)
        return await count(*args)
    monkeypatch.setattr(api, "count_chat_messages", slowly)
    texts = [CALM] * 5
    texts.insert(place, CRISIS_TEXT)
    shown, levels = await _footers(service, *texts)
    assert shown == footers and [level is not None for level in levels] == [item == place for item in range(6)]


async def test_ws_11_f6_a_low_message_behind_a_crisis_of_a_batch_counts_as_elevated(service, monkeypatch):
    screen, flat = cs.screen_local, "a bit flat today"
    low = ScreenResult(level=CrisisLevel.LOW, categories=frozenset(), rule_ids=("t",), negated_rule_ids=(),
                       lexicon_version="test")
    monkeypatch.setattr(cs, "screen_local", lambda text: low if text == flat else screen(text))
    monkeypatch.setattr(api, "_risk_ranks", lambda texts: [3, 0, 0])
    _, levels = await _footers(service, CRISIS_TEXT, CALM, flat)
    assert levels[1:] == [None, "ELEVATED"]


async def test_ws_11_f6_the_calm_messages_behind_a_crisis_of_a_batch_count_down_its_watch(service):
    shown, _ = await _footers(service, CRISIS_TEXT, *[CALM] * 3, thread=THREAD)
    [person] = service.builder._person_watches.values()
    graph, key = service.builder.get_compiled_graph(), service.builder._key(USER, THREAD)
    stored = (await graph.aget_state(gb.checkpoint_config(key))).values["crisis_watch"]
    # The one that began beside the crisis has the footer of its thread, and is no turn after it.
    assert shown == [False, True, True, True] and (stored["turns_remaining"], person["turns_remaining"]) == (1, 1)
