"""WS-15.F5: one chat has one session id in the memory service, and therapy knows what the safety service found.

The real therapy agent and memory node, the real therapy service and the real memory service, over the wire formats of
their routes; for a crisis that the orchestrator answers itself, also the real graph. Synthetic data only; the text at risk
is a constant of an older test.
"""
from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi import FastAPI

from services.memory_service.src import api as memory_api
from services.memory_service.src.domain import service as memory_domain
from services.memory_service.tests.test_mvp_142_previous_session_consolidation import (
    _Repo,
    _row,
    _service,
)
from services.orchestrator_service.src.agents import configure_agent_runtime
from services.orchestrator_service.src.agents.therapy_agent import TherapyAgent
from services.orchestrator_service.src.events import session_uuid
from services.orchestrator_service.src.infrastructure import clients as cl
from services.orchestrator_service.src.infrastructure.clients import ServiceClientFactory
from services.orchestrator_service.src.infrastructure.thread_registry import InMemoryThreadRegistry
from services.orchestrator_service.src.langgraph.crisis_screen import failed_check
from services.orchestrator_service.src.langgraph.memory_node import (
    MemoryNodeSettings,
    MemoryRetrievalNode,
)
from services.orchestrator_service.src.langgraph.state_schema import create_initial_state
from services.orchestrator_service.tests.test_mvp_019_crisis_watch import (
    CRISIS_TEXT,
    Chat,
    _stub_nodes,
)
from services.therapy_service.src import api as therapy_api
from services.therapy_service.src.domain.service import TherapyOrchestrator
from services.therapy_service.src.domain.session_manager import SessionManager
from services.therapy_service.src.domain.technique_selector import TechniqueSelector
from services.therapy_service.src.infrastructure import get_therapy_prompt
from services.therapy_service.src.infrastructure.context_assembler import (
    ContextAssembler,
    ContextAssemblerSettings,
)
from services.therapy_service.src.main import create_application
from services.therapy_service.src.schemas import SessionPhase
from services.therapy_service.tests.runtime_fakes import AnsweringLLM
from services.therapy_service.tests.test_mvp_190_durable_plans_and_risk import ELEVATED_TEXT
from solace_clinical import crisis_resources, screen_text
from solace_common.request_context import acting_as_user
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user

USER = "8a3f0d4e-0000-4000-8000-000000000001"
SMALL_TALK = ("work is busy", "my sister is visiting", "I slept badly", "the weather is fine")


class _Turns(_Repo):
    """The stored turns of the person; a context shows those of its session."""

    async def get_user_records(self, user_id, *, session_id=None, **kwargs):
        return [row for row in self.rows if session_id is None or row["session_id"] == session_id]


class _Chat:
    """One chat of one person, whose id is not a UUID, with the three services behind it."""

    def __init__(self) -> None:
        self.repo = _Turns(UUID(USER), None, ())
        memory = FastAPI()
        memory.include_router(memory_api.router, prefix="/api/v1/memory")
        memory.state.memory_service = _service(self.repo)
        self.asked: list[dict] = []
        self.sent: list[dict] = []
        user = AuthenticatedUser(user_id=USER, token_type=TokenType.SERVICE, roles=["user"])
        memory.dependency_overrides[get_current_user] = lambda: user
        to_memory = _Noting(memory, self.asked)
        self.provider = TherapyOrchestrator(
            technique_selector=TechniqueSelector(), session_manager=SessionManager(),
            context_assembler=ContextAssembler(ContextAssemblerSettings(memory_service_url="http://memory"),
                                               transport=to_memory))
        therapy = create_application()
        therapy.dependency_overrides[get_current_user] = lambda: user
        therapy.dependency_overrides[therapy_api.get_therapy_orchestrator] = lambda: self.provider
        self.registry, self.turns = InMemoryThreadRegistry(), 0
        configure_agent_runtime(
            clients=ServiceClientFactory(transport=_ByPath(to_memory, _Noting(therapy, self.sent))), threads=self.registry)

    def store(self, chat: str, text: str) -> None:
        """What the orchestrator writes after a turn."""
        self.turns += 1
        self.repo.rows.append(_row(UUID(USER), session_uuid(chat), text, minutes=self.turns))

    async def says(self, chat: str, text: str, *, therapy: bool, flags: dict | None = None, **channels) -> dict:
        thread = str(session_uuid(f"thread of {chat}"))
        with acting_as_user(USER):
            await self.registry.bind_or_verify(thread_id=thread, user_id=USER, session_id=chat, channel="rest")
            state = create_initial_state(USER, chat, text, thread_id=thread, turn_id=str(uuid4()))
            state["intent"] = "emotional_support"
            state["safety_flags"] = {**(state.get("safety_flags") or {}), **(flags or {})}
            state.update(channels)
            context = await MemoryRetrievalNode(MemoryNodeSettings()).process(state)
            assert "degraded" not in context
            update = await TherapyAgent().process(state) if therapy else {}
        self.store(chat, text)
        return update


class _Noting(httpx.ASGITransport):
    def __init__(self, app, bodies: list[dict]) -> None:
        super().__init__(app=app)
        self._bodies = bodies

    async def handle_async_request(self, request):
        if request.url.path.endswith(("/context", "/message")):
            self._bodies.append(json.loads(await request.aread()))
        return await super().handle_async_request(request)


class _ByPath(httpx.AsyncBaseTransport):
    def __init__(self, memory, therapy) -> None:
        self._memory, self._therapy = memory, therapy

    async def handle_async_request(self, request):
        return await (self._memory if "/memory/" in request.url.path else self._therapy).handle_async_request(request)


@pytest.fixture
def chat(monkeypatch) -> _Chat:
    async def headers(target, *, on_behalf_of=None):
        return {"Authorization": "Bearer synthetic", "X-Request-ID": "r", "X-Correlation-ID": "c", "X-Turn-ID": "t"}
    monkeypatch.setattr(cl, "service_auth_headers", headers)
    monkeypatch.setattr(memory_domain, "_PREVIOUS_SESSION_SECONDS", 60.0)  # a loaded machine is not what is tested
    screen_text("warm up")
    return _Chat()


async def test_therapy_asks_memory_with_the_id_of_the_chat(chat) -> None:
    """The probe of the finding: small talk first, then therapy. The chat was summarized after its first four turns."""
    for text in SMALL_TALK:
        await chat.says("s1", text, therapy=False)
    await chat.says("s1", "I feel low", therapy=True)
    assert [(body["session_id"], body.get("summarize_previous", False)) for body in chat.asked[-2:]] == [
        (str(session_uuid("s1")), True), (str(session_uuid("s1")), False)]
    assert chat.repo.summaries == [] and chat.repo.facts == []
    for _ in range(3):
        await chat.says("s1", "my medication was changed", therapy=True)
    await chat.says("s2", "hello", therapy=True)
    [summary] = chat.repo.summaries  # the whole chat, once the next one begins
    assert (summary["session_id"], summary["message_count"]) == (session_uuid("s1"), 8)


async def test_a_new_therapy_session_in_the_same_chat_changes_nothing(chat) -> None:
    for text in SMALL_TALK:
        await chat.says("s1", text, therapy=True)
    [session] = chat.provider._session_manager.get_user_sessions(UUID(USER))
    await chat.provider.end_session(session.session_id, UUID(USER))
    await chat.says("s1", "I am back", therapy=True)
    assert {body["session_id"] for body in chat.asked} == {str(session_uuid("s1"))}
    assert len({body["session_id"] for body in chat.sent if "chat_session_id" in body}) == 2
    assert chat.repo.summaries == []


@pytest.mark.parametrize(("found", "sent"), [
    ("ELEVATED", "ELEVATED"), ("NONE", "NONE"), (None, "NONE"), ("something new", "HIGH")])
async def test_therapy_hears_what_the_safety_service_found(chat, found, sent) -> None:
    """A level that nobody can read counts as HIGH. The lexicon of therapy finds nothing in this message."""
    update = await chat.says("s1", SMALL_TALK[0], therapy=True, flags={"risk_level": found})
    assert chat.sent[-1]["risk_level"] == sent
    assert "fallback_mode" not in update["agent_results"][0]["metadata"]
    [session] = chat.provider._session_manager.get_user_sessions(UUID(USER))
    assert session.current_risk == sent


async def test_an_older_orchestrator_starts_no_summary(chat) -> None:
    """Its message has neither field. Therapy then asks without any session id: its own is not one of memory."""
    for text in SMALL_TALK:
        chat.store("s1", text)
    provider = chat.provider
    started = await provider.start_session(UUID(USER), uuid4(), {})
    result = await provider.process_message(started.session_id, UUID(USER), "I feel low", [],
                                            outbound_headers={"Authorization": "Bearer synthetic"})
    assert "memory_context_unavailable" not in result.degraded
    assert [body["session_id"] for body in chat.asked] == [None] and chat.repo.summaries == []


# ---- A crisis that the orchestrator answers itself ----

SUPPORT_TEXT = "I need help coping with work stress"  # nothing in it is a risk, and it is routed to therapy
CRISIS_PROMPT, CBT_PROMPT = get_therapy_prompt("cbt", is_crisis=True), get_therapy_prompt("cbt")


class _PromptLLM(AnsweringLLM):
    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def generate(self, **kwargs) -> str:
        self.prompts.append(kwargs["system_prompt"])
        return await super().generate(**kwargs)


class _Graph:
    """The turns of one person through the real graph, whose therapy agent talks to the real therapy service."""

    def __init__(self, chat: _Chat, monkeypatch) -> None:
        self.asked, self.sent, self.registry = chat.asked, chat.sent, chat.registry
        self.provider, self.llm = chat.provider, _PromptLLM()
        self.provider._llm_client = self.llm
        _stub_nodes(monkeypatch, therapy=TherapyAgent().process)
        self.graph = Chat()
        self.graph.clock.now = datetime.now(UTC)  # therapy reads the real clock

    async def says(self, text: str, chat: str = "t1", locale: str | None = None):
        thread = str(session_uuid(f"thread of {chat}"))
        with acting_as_user(USER):
            await self.registry.bind_or_verify(thread_id=thread, user_id=USER, session_id="s1", channel="rest")
            result = await self.graph.turn(text, thread=thread, locale=locale)
        assert "therapy_unavailable" not in result.degraded, result.degraded
        return result

    def session(self):
        [session] = self.provider._session_manager.get_user_sessions(UUID(USER))
        return session


@pytest.fixture
def graph(chat, monkeypatch) -> _Graph:
    return _Graph(chat, monkeypatch)


async def test_therapy_knows_of_a_crisis_that_the_orchestrator_answered(graph) -> None:
    """The scenario of the finding: therapy is running, the crisis handler answers, and a calm message follows."""
    await graph.says(SUPPORT_TEXT)
    assert graph.llm.prompts == [CBT_PROMPT]
    graph.session().current_phase = SessionPhase.WORKING
    graph.graph.clock.now = datetime.now(UTC)  # after the start of the therapy session
    crisis = await graph.says(CRISIS_TEXT)
    assert crisis.crisis is not None and len(graph.sent) == 1  # therapy did not get this message
    for _ in range(4):
        await graph.says(SUPPORT_TEXT)
    assert graph.llm.prompts[1:] == [CRISIS_PROMPT] * 4 and graph.session().techniques_used == []
    watch = {"level": crisis.crisis.level, "started_at": graph.graph.clock.now.isoformat(),
             "until": crisis.crisis_watch_until.isoformat()}
    assert [body["crisis_watch"] for body in graph.sent] == [None, *({**watch, "turns_left": n} for n in (2, 1, 0, 0))]
    assert {body["risk_level"] for body in graph.sent} == {"NONE"}  # the messages themselves are calm
    assert graph.session().current_risk == crisis.crisis.level
    graph.graph.clock.now += timedelta(minutes=31)
    await graph.says(SUPPORT_TEXT)
    assert graph.sent[-1]["crisis_watch"] is None
    assert graph.llm.prompts[-1] == CRISIS_PROMPT  # still the session of the risk


async def test_the_other_chat_of_the_person_knows_once_the_first_one_has_told_therapy(graph) -> None:
    await graph.says(SUPPORT_TEXT, chat="t2")
    await graph.says(SUPPORT_TEXT)
    await graph.says(CRISIS_TEXT)
    await graph.says(SUPPORT_TEXT)
    await graph.says(SUPPORT_TEXT, chat="t2")
    assert graph.llm.prompts[-1] == CRISIS_PROMPT and graph.sent[-1]["crisis_watch"] is None


WATCH = {"started_at": "2026-12-27T10:00:00+00:00", "until": "2026-12-27T10:30:00+00:00", "turns_remaining": 2,
         "level": "CRITICAL"}


@pytest.mark.parametrize(("watch", "active", "level", "told"), [
    (WATCH, True, "NONE", {"level": "CRITICAL", "started_at": WATCH["started_at"], "until": WATCH["until"], "turns_left": 2}),
    ({**WATCH, "level": "new"}, True, "NONE",
     {"level": "HIGH", "started_at": WATCH["started_at"], "until": WATCH["until"], "turns_left": 2}),
    (WATCH, False, "NONE", None),  # what the checkpoint has of a watch that is over
    (None, True, "NONE", None),  # nobody can read the watch, and it counts as one that runs
    ({**WATCH, "until": "soon"}, True, "NONE", None),
    ({**WATCH, "until": "2026-12-27T10:30:00"}, True, "NONE", None),
    ({**WATCH, "turns_remaining": -1}, True, "NONE", None),
    ({"level": "CRITICAL"}, True, "NONE", None),
])
async def test_what_the_agent_says_of_the_watch(chat, watch, active, level, told) -> None:
    update = await chat.says("s1", SMALL_TALK[0], therapy=True, flags={"risk_level": "NONE", "watch_active": active},
                             crisis_watch=watch)
    assert (chat.sent[-1]["risk_level"], chat.sent[-1]["crisis_watch"]) == (level, told)
    assert chat.sent[-1]["crisis_watch_unknown"] is (active and told is None)
    assert "fallback_mode" not in update["agent_results"][0]["metadata"]


@pytest.mark.parametrize("watch", [WATCH, None])
@pytest.mark.parametrize(("flags", "sent"), [
    ({"risk_level": "ELEVATED"}, "NONE"),  # no check has found anything: the watch alone raised it (D-06)
    ({"risk_level": "ELEVATED", "detection_layer": 2, "signal_source": "safety_service"}, "ELEVATED"),
    ({"risk_level": "HIGH"}, "HIGH"), ({"risk_level": "something new"}, "HIGH")])
async def test_a_level_that_only_the_watch_gave_is_no_finding(chat, watch, flags, sent) -> None:
    """The graph counts a message as ELEVATED in a watch when the safety service did not answer."""
    await chat.says("s1", SMALL_TALK[0], therapy=True, flags={**flags, "watch_active": True}, crisis_watch=watch)
    assert chat.sent[-1]["risk_level"] == sent


@pytest.mark.parametrize("safety", ["answers", "is down"])
async def test_a_watch_that_nobody_could_read_leaves_no_risk_behind(graph, monkeypatch, safety) -> None:
    """The checkpoint cannot be read once. That message is answered as in a watch, and the therapy goes on as before."""
    await graph.says(SUPPORT_TEXT)
    graph.session().current_phase = SessionPhase.WORKING
    if safety == "is down":
        async def check(**kwargs):
            return failed_check("timeout")
        monkeypatch.setattr(graph.graph.safety, "check", check)

    async def unreadable(*args, **kwargs):
        raise ConnectionError("synthetic")
    with monkeypatch.context() as fault:
        fault.setattr(graph.graph.graph, "aget_state", unreadable)
        strict = await graph.says(SUPPORT_TEXT)
    assert graph.sent[-1]["crisis_watch_unknown"] is True and graph.llm.prompts[-1] == CRISIS_PROMPT
    assert _times_shown(strict.response_text) == {1}
    session = graph.session()
    assert (session.techniques_used, session.homework_assigned) == ([], [])
    await graph.says(SUPPORT_TEXT)
    assert graph.sent[-1]["crisis_watch_unknown"] is False and graph.llm.prompts[-1] == CBT_PROMPT
    session = graph.session()
    assert len(session.techniques_used) == 1
    assert (session.current_risk, session.risk_seen_here, session.checkin_until) == ("NONE", False, None)


# ---- Each contact once ----

def _times_shown(reply: str, locale: str | None = None) -> set[int]:
    return {reply.count(f"{r['name']}") for r in crisis_resources(locale)}


@pytest.mark.parametrize("locale", [None, "en-GB"])
@pytest.mark.parametrize("llm", ["answers", "is down"])
async def test_a_reply_after_a_crisis_names_each_contact_once(graph, llm, locale) -> None:
    """Therapy lists the contacts, with a reply of the LLM or in its check-in, and the graph adds them to each reply."""
    if llm == "is down":
        graph.provider._llm_client = None
    await graph.says(CRISIS_TEXT, locale=locale)
    for _ in range(3):
        reply = (await graph.says(SUPPORT_TEXT, locale=locale)).response_text
        assert _times_shown(reply, locale) == {1}, reply


async def test_a_message_at_elevated_names_each_contact_once(graph) -> None:
    result = await graph.says(f"{SUPPORT_TEXT}. {ELEVATED_TEXT}")  # the first half routes it to therapy
    assert len(graph.sent) == 1 and _times_shown(result.response_text) == {1}, result.response_text


async def test_a_watch_that_only_therapy_knows_shows_the_contacts_too(graph) -> None:
    """In the other chat no watch of the orchestrator runs, so it adds nothing."""
    await graph.says(CRISIS_TEXT)
    await graph.says(SUPPORT_TEXT)
    result = await graph.says(SUPPORT_TEXT, chat="t2")
    assert result.crisis_watch_until is None and _times_shown(result.response_text) == {1}
