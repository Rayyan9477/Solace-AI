"""WS-15.F6: the orchestrator reports each risk that therapy did not get, and no crisis answer waits for it.

The reports go through the real graph; for the effect also to the real therapy service. Synthetic data only; the texts at
risk are constants of older tests.
"""
from __future__ import annotations

import asyncio
import json
import pathlib
import time
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import httpx
import pytest
from prometheus_client import REGISTRY
from structlog.testing import capture_logs

from services.orchestrator_service.src.agents import configure_agent_runtime
from services.orchestrator_service.src.agents.therapy_agent import TherapyAgent
from services.orchestrator_service.src.events import session_uuid
from services.orchestrator_service.src.infrastructure import clients as cl
from services.orchestrator_service.src.infrastructure import risk_reports as rr
from services.orchestrator_service.src.infrastructure.clients import ServiceClientFactory
from services.orchestrator_service.src.infrastructure.risk_reports import TherapyRiskReporter
from services.orchestrator_service.src.infrastructure.thread_registry import InMemoryThreadRegistry
from services.orchestrator_service.src.langgraph import crisis_screen as cs
from services.orchestrator_service.src.langgraph.graph_builder import (
    OrchestratorGraphBuilder,
    TurnSettings,
)
from services.orchestrator_service.src.langgraph.state_schema import AgentResult, AgentType
from services.orchestrator_service.tests.test_mvp_019_crisis_watch import (
    CALM_TEXT,
    CRISIS_TEXT,
    THREAD,
    USER,
    Chat,
    FakePlane,
    _break_graph,
    _stub_nodes,
)
from services.orchestrator_service.tests.test_ws_15_f5_one_chat_one_session import (
    CBT_PROMPT,
    CRISIS_PROMPT,
    SUPPORT_TEXT,
    _PromptLLM,
)
from services.therapy_service.src import api as therapy_api
from services.therapy_service.src.domain.service import SUICIDE_RISK_FLAGS, TherapyOrchestrator
from services.therapy_service.src.domain.session_manager import SessionManager
from services.therapy_service.src.domain.technique_selector import TechniqueSelector
from services.therapy_service.src.main import create_application
from services.therapy_service.tests.test_mvp_190_durable_plans_and_risk import ELEVATED_TEXT
from solace_clinical import ScreenResult
from solace_common.enums import CrisisLevel
from solace_common.request_context import acting_as_user
from solace_infrastructure.runtime import (
    ServiceRuntime,
    ServiceRuntimeSpec,
    stop_service_runtime,
)
from solace_security.auth import TokenType
from solace_security.middleware import (
    AuthenticatedService,
    AuthenticatedUser,
    get_current_service,
    get_current_user,
)
from solace_testing.contracts import ContractFile, assert_request_matches

CONTRACT = pathlib.Path(__file__).resolve().parents[3] / "tests/contracts/orchestrator__therapy/risk_report.json"
CHAT_ID = str(session_uuid("s1"))
SESSION_START = "/api/v1/therapy/sessions/start"


class Therapy:
    """A therapy service: the reports that it got, and what it answers to each request. ``message`` is an answer, or None
    for a call that fails."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.answers: list = [200]
        self.message: dict | None = {}

    @property
    def reports(self) -> list[dict]:
        return [json.loads(request.content) for request in self.requests]

    @property
    def said(self) -> list[tuple[str, list[str]]]:
        return [(report["level"], report["flags"]) for report in self.reports]

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == rr.RISK_REPORT_PATH:
            self.requests.append(request)
            answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
            if answer == "hangs":
                await asyncio.sleep(3600)
            if answer == "is down":
                raise httpx.ConnectError("synthetic words")
            return httpx.Response(answer, json={"recorded": True} if answer == 200 else {"detail": "synthetic words"})
        if request.url.path == SESSION_START:
            return httpx.Response(201, json={"session_id": str(uuid4()), "treatment_plan_id": str(uuid4())})
        if self.message is None:
            return httpx.Response(503, json={"detail": "synthetic"})
        return httpx.Response(200, json={"response_text": "a reply", "current_phase": "working", "safety_alerts": [],
                                         "risk_level": "NONE", "risk_categories": [], **self.message})


@pytest.fixture(autouse=True)
def tokens(monkeypatch):
    async def headers(target, *, on_behalf_of=None):
        return {"Authorization": f"Bearer {target} for {on_behalf_of}", "X-Request-ID": "r", "X-Correlation-ID": "c",
                "X-Turn-ID": "t"}
    monkeypatch.setattr(cl, "service_auth_headers", headers)
    monkeypatch.setattr(rr, "service_auth_headers", headers)
    monkeypatch.setattr(rr, "RETRY_PAUSES", (0.01, 0.02))
    cs.warm_up()


@pytest.fixture
def therapy() -> Therapy:
    return Therapy()


@pytest.fixture
def chat(monkeypatch, therapy) -> Chat:
    """The real graph with the real therapy agent; every other agent is a stub, and the general chat answers."""
    configure_agent_runtime(clients=ServiceClientFactory(transport=httpx.MockTransport(therapy)),
                            threads=InMemoryThreadRegistry())
    _stub_nodes(monkeypatch, therapy=TherapyAgent().process)
    return _with_reports(Chat(), therapy)


def _with_reports(chat: Chat, therapy) -> Chat:
    chat.b._risk_reporter = TherapyRiskReporter("http://therapy", transport=httpx.MockTransport(therapy))
    return chat


async def _settled(chat: Chat) -> None:
    """Until no report is open."""
    await _until(lambda: not chat.b._risk_reporter._open)


async def _says(chat: Chat, text: str, **kwargs):
    with acting_as_user(USER):
        result = await chat.turn(text, **kwargs)
    await _settled(chat)
    return result


def _screens_at(monkeypatch, level: CrisisLevel, *categories: str) -> None:
    found = ScreenResult(level=level, categories=frozenset(categories), rule_ids=("t",), negated_rule_ids=(),
                         lexicon_version="test")
    monkeypatch.setattr(cs, "screen_local", lambda text: found)


def _lost(reason: str) -> float:
    return REGISTRY.get_sample_value("solace_orchestrator_agent_fallback_total",
                                     {"agent": "therapy_risk_report", "reason": reason}) or 0.0


async def _until(happened) -> None:
    for _ in range(500):
        if happened():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("it never happened")


def _named(logs, event):
    return [entry for entry in logs if entry["event"] == event]


# --- which turns are reported -----------------------------------------------------------------------------------------


async def test_a_crisis_that_the_orchestrator_answers_is_reported_once(chat, therapy) -> None:
    result = await _says(chat, CRISIS_TEXT)
    screen = cs.screen_local(CRISIS_TEXT)
    assert therapy.reports == [{
        "user_id": USER, "chat_session_id": CHAT_ID, "level": screen.level.value, "flags": sorted(screen.categories),
        "message_at": chat.clock.now.isoformat()}]
    # The same end as the watch that the next message of this chat names: one crisis, and not two.
    assert result.crisis_watch_until == chat.clock.now + timedelta(minutes=30)
    assert therapy.requests[0].headers["Authorization"] == f"Bearer therapy-service for {USER}"
    assert CRISIS_TEXT not in str(therapy.requests[0].content)


async def test_an_elevated_message_that_the_general_chat_answers_is_reported(chat, therapy) -> None:
    result = await _says(chat, ELEVATED_TEXT)
    assert result.agents == ["chat"]
    [report] = therapy.reports
    assert (report["level"], report["message_at"]) == ("ELEVATED", chat.clock.now.isoformat())


@pytest.mark.parametrize("agent", ["assessment", "diagnosis", "personality", "emotion"])
async def test_an_elevated_message_that_another_agent_gets_is_reported(chat, therapy, monkeypatch, agent) -> None:
    monkeypatch.setattr("services.orchestrator_service.src.langgraph.graph_builder.route_to_agents",
                        lambda state: [f"{agent}_agent"])
    chat.b._graph = None
    chat.graph = chat.b.compile()
    await _says(chat, ELEVATED_TEXT)
    assert [level for level, _ in therapy.said] == ["ELEVATED"]


async def test_a_message_that_therapy_gets_is_not_reported(chat, therapy) -> None:
    screen = cs.screen_local(ELEVATED_TEXT)
    therapy.message = {"risk_level": "ELEVATED", "risk_categories": sorted(screen.categories)}
    result = await _says(chat, f"{SUPPORT_TEXT}. {ELEVATED_TEXT}")
    assert "therapy" in result.agents and therapy.reports == []


async def test_a_message_whose_call_to_therapy_fails_is_reported(chat, therapy, monkeypatch) -> None:
    _screens_at(monkeypatch, CrisisLevel.ELEVATED)
    therapy.message = None
    result = await _says(chat, SUPPORT_TEXT)
    assert "therapy_unavailable" in result.degraded and therapy.said == [("ELEVATED", [])]


async def test_a_crisis_is_reported_before_its_turn_is_done(chat, therapy, monkeypatch) -> None:
    reached, goes_on, real = asyncio.Event(), asyncio.Event(), chat.graph.ainvoke

    async def waits(*args, **kwargs):
        reached.set()
        await goes_on.wait()
        return await real(*args, **kwargs)
    monkeypatch.setattr(chat.graph, "ainvoke", waits)
    turn = asyncio.create_task(chat.turn(CRISIS_TEXT))
    await reached.wait()
    await _settled(chat)
    assert len(therapy.reports) == 1 and not turn.done()
    goes_on.set()
    await turn
    await _settled(chat)
    assert len(therapy.reports) == 1


async def test_an_elevated_message_is_reported_when_its_agents_have_ended(chat, therapy, monkeypatch) -> None:
    """Only then is it known whether therapy got it. The clinical document says so (section 6)."""
    reached, goes_on, real = asyncio.Event(), asyncio.Event(), chat.graph.ainvoke

    async def waits(*args, **kwargs):
        reached.set()
        await goes_on.wait()
        return await real(*args, **kwargs)
    monkeypatch.setattr(chat.graph, "ainvoke", waits)
    turn = asyncio.create_task(chat.turn(ELEVATED_TEXT))
    await reached.wait()
    await asyncio.sleep(0.1)
    assert therapy.reports == [] and not chat.b._risk_reporter._open and not turn.done()
    assert TurnSettings.model_fields["turn_timeout_seconds"].default == 20  # the longest wait that the document names
    goes_on.set()
    await turn
    await _settled(chat)
    assert [level for level, _ in therapy.said] == ["ELEVATED"]


async def test_a_reported_crisis_has_the_time_of_its_watch(chat, therapy, monkeypatch) -> None:
    """The next message to therapy names the watch. With the same time it is the same risk there, and starts nothing."""
    clock = chat.clock

    def ticks():
        clock.now += timedelta(milliseconds=1)
        return clock.now
    monkeypatch.setattr(chat.b, "_clock", ticks)
    result = await _says(chat, CRISIS_TEXT)
    assert datetime.fromisoformat(therapy.reports[0]["message_at"]) == result.crisis_watch_until - timedelta(minutes=30)


async def test_an_elevated_message_in_a_crisis_watch_has_its_own_time(chat, therapy) -> None:
    await _says(chat, CRISIS_TEXT)
    chat.clock.now += timedelta(minutes=5)
    await _says(chat, ELEVATED_TEXT)
    assert (therapy.reports[1]["level"], therapy.reports[1]["message_at"]) == ("ELEVATED", chat.clock.now.isoformat())


@pytest.mark.parametrize("heard", [["self_harm"], []])
async def test_a_flag_that_therapy_did_not_find_is_reported_although_it_got_the_message(
        chat, therapy, monkeypatch, heard) -> None:
    """The message has no flags for therapy, only a level: what the safety service alone found would be lost."""
    _screens_at(monkeypatch, CrisisLevel.LOW, "self_harm")
    therapy.message = {"risk_level": "LOW", "risk_categories": heard}
    await _says(chat, SUPPORT_TEXT)
    assert therapy.said == ([] if heard else [("LOW", ["self_harm"])])


async def test_a_risk_that_therapy_itself_found_is_not_reported_back(chat, therapy) -> None:
    therapy.message = {"risk_level": "HIGH", "risk_categories": ["self_harm"]}
    result = await _says(chat, SUPPORT_TEXT)
    assert result.crisis.level == "HIGH" and therapy.reports == []


@pytest.mark.parametrize(("level", "flags", "reported"), [
    (CrisisLevel.NONE, [], False), (CrisisLevel.LOW, [], False), (CrisisLevel.LOW, ["hopelessness"], False),
    *((CrisisLevel.LOW, [flag], True) for flag in sorted(SUICIDE_RISK_FLAGS)), (CrisisLevel.ELEVATED, [], True)])
async def test_the_level_and_the_flags_that_make_a_report(chat, therapy, monkeypatch, level, flags, reported) -> None:
    _screens_at(monkeypatch, level, *flags)
    await _says(chat, CALM_TEXT)
    assert therapy.said == ([(level.value, flags)] if reported else [])


def test_the_flags_are_those_of_the_therapy_service() -> None:
    assert rr.THERAPY_RISK_FLAGS == SUICIDE_RISK_FLAGS


async def test_a_calm_message_in_a_crisis_watch_is_no_report(chat, therapy) -> None:
    await _says(chat, CRISIS_TEXT)
    chat.safety.status = "timeout"  # the graph counts such a message as ELEVATED, and nobody has found anything
    result = await _says(chat, CALM_TEXT)
    assert result.crisis.level == "ELEVATED" and len(therapy.reports) == 1


async def test_a_low_message_in_a_crisis_watch_is_reported_as_therapy_would_get_it(chat, therapy, monkeypatch) -> None:
    await _says(chat, CRISIS_TEXT)
    _screens_at(monkeypatch, CrisisLevel.LOW)
    await _says(chat, CALM_TEXT)
    assert [level for level, _ in therapy.said][1:] == ["ELEVATED"]


async def test_a_low_risk_that_an_agent_finds_in_a_crisis_watch_is_elevated_too(chat, therapy, monkeypatch) -> None:
    """The screen found nothing, so only the end of the turn knows both the level and the watch."""
    async def finds(state):
        return {"safety_flags": {"risk_level": "LOW", "categories": [], "signal_source": "diagnosis"}}
    _stub_nodes(monkeypatch, chat=finds)
    chat = _with_reports(Chat(), therapy)
    await _says(chat, CRISIS_TEXT)
    await _says(chat, CALM_TEXT)
    assert [level for level, _ in therapy.said][1:] == ["ELEVATED"]


async def test_a_risk_that_an_agent_raises_is_reported(chat, therapy, monkeypatch) -> None:
    async def raises(state):
        return {"safety_flags": {"risk_level": "HIGH", "categories": ["self_harm"], "signal_source": "diagnosis"},
                "agent_results": [AgentResult(agent_type=AgentType.CHAT, success=True, confidence=0.7,
                                              response_content="Tell me more.").to_dict()]}
    _stub_nodes(monkeypatch, chat=raises)
    chat = _with_reports(Chat(), therapy)
    await _says(chat, ELEVATED_TEXT)
    assert therapy.said[0][0] == "HIGH" and "self_harm" in therapy.said[0][1] and len(therapy.reports) == 1


async def test_a_level_above_the_one_that_therapy_got_is_reported(chat, therapy, monkeypatch) -> None:
    """Both agents run at once: therapy got the message at ELEVATED, and the other one finds more in it."""
    async def raises(state):
        return {"safety_flags": {"risk_level": "HIGH", "categories": [], "signal_source": "diagnosis"}}
    monkeypatch.setattr("services.orchestrator_service.src.langgraph.graph_builder.route_to_agents",
                        lambda state: ["therapy_agent", "diagnosis_agent"])
    _stub_nodes(monkeypatch, therapy=TherapyAgent().process, diagnosis=raises)
    chat = _with_reports(Chat(), therapy)
    therapy.message = {"risk_level": "ELEVATED", "risk_categories": sorted(cs.screen_local(ELEVATED_TEXT).categories)}
    result = await _says(chat, ELEVATED_TEXT)
    [report] = therapy.reports
    assert report["level"] == "HIGH" and result.crisis_watch_until == (
        datetime.fromisoformat(report["message_at"]) + timedelta(minutes=30))


@pytest.mark.parametrize("failure", ["fails", "hangs"])
async def test_a_turn_whose_graph_fails_is_reported(chat, therapy, monkeypatch, failure) -> None:
    chat.b._turn_settings.turn_timeout_seconds = 0.3
    _break_graph(monkeypatch, chat, failure)
    await _says(chat, ELEVATED_TEXT)
    assert [level for level, _ in therapy.said] == ["ELEVATED"]


@pytest.mark.parametrize("text", [ELEVATED_TEXT, CRISIS_TEXT], ids=["elevated", "crisis"])
@pytest.mark.parametrize("when", ["the check", "the graph"])
async def test_a_client_that_leaves_does_not_stop_the_report(chat, therapy, monkeypatch, text, when) -> None:
    reached = asyncio.Event()

    async def waits(*args, **kwargs):
        reached.set()
        await asyncio.sleep(3600)
    if when == "the check":
        monkeypatch.setattr(chat.safety, "check", waits)
    else:
        monkeypatch.setattr(chat.graph, "ainvoke", waits)
    turn = asyncio.create_task(chat.turn(text))
    await reached.wait()
    turn.cancel()
    await asyncio.gather(turn, return_exceptions=True)
    await _settled(chat)
    assert [level for level, _ in therapy.said] == [cs.screen_local(text).level.value]


@pytest.mark.parametrize("how", ["the client leaves", "the time is up"])
@pytest.mark.parametrize("waits_for", ["the thread", "the watch"])
@pytest.mark.parametrize("flags", [[], ["self_harm"]], ids=["no flag", "a flag"])
async def test_a_low_message_whose_turn_got_no_answer_on_the_watch_stays_low(
        chat, therapy, monkeypatch, how, waits_for, flags) -> None:
    """LOW is ELEVATED in a crisis watch. A turn that ended while it waited for the thread, or for
    the answer of the store, cannot say that one runs."""
    _screens_at(monkeypatch, CrisisLevel.LOW, *flags)
    if how == "the time is up":
        chat.b._turn_settings.turn_timeout_seconds = 0.3
    reading = asyncio.Event()

    async def hangs(*args, **kwargs):
        reading.set()
        await asyncio.sleep(3600)
    if waits_for == "the watch":
        monkeypatch.setattr(chat.graph, "aget_state", hangs)
        turn = asyncio.create_task(chat.turn(CALM_TEXT))
        await reading.wait()
        await _ends(turn, how)
    else:
        async with chat.b._thread_lock(chat.key):  # an earlier turn is slow
            turn = asyncio.create_task(chat.turn(CALM_TEXT))
            await _until(lambda: chat.b._thread_locks[chat.key].users == 2)
            await _ends(turn, how)
    await _settled(chat)
    assert therapy.said == ([("LOW", flags)] if flags else [])


async def _ends(turn: asyncio.Task, how: str) -> None:
    if how == "the client leaves":
        turn.cancel()
    await asyncio.gather(turn, return_exceptions=True)
    assert turn.cancelled() is (how == "the client leaves")


async def test_a_low_message_counts_as_elevated_when_the_watch_cannot_be_read(chat, therapy, monkeypatch) -> None:
    """The store answered with an error while the turn still ran: that is the strict case of section 6."""
    async def fails(*args, **kwargs):
        raise RuntimeError("synthetic")
    _screens_at(monkeypatch, CrisisLevel.LOW)
    monkeypatch.setattr(chat.graph, "aget_state", fails)
    await _says(chat, CALM_TEXT)
    assert therapy.said == [("ELEVATED", [])]


async def test_a_low_message_counts_as_elevated_when_a_crisis_starts_the_watch_while_it_waits(
        chat, therapy, monkeypatch) -> None:
    """Its turn never read the watch, and knows of it all the same."""
    chat.b._turn_settings.turn_timeout_seconds = chat.b._turn_settings.crisis_response_budget_seconds = 0.5
    real = cs.screen_local
    low = ScreenResult(level=CrisisLevel.LOW, categories=frozenset(), rule_ids=("t",), negated_rule_ids=(),
                       lexicon_version="test")
    monkeypatch.setattr(cs, "screen_local", lambda text: low if text == CALM_TEXT else real(text))
    async with chat.b._thread_lock(chat.key):
        turn = asyncio.create_task(chat.turn(CALM_TEXT))
        await _until(lambda: chat.b._thread_locks[chat.key].users == 2)
        await asyncio.gather(turn, chat.turn(CRISIS_TEXT))
    await _settled(chat)
    assert sorted(level for level, _ in therapy.said) == sorted([real(CRISIS_TEXT).level.value, "ELEVATED"])


@pytest.mark.parametrize("starts", [True, False], ids=["another turn starts a watch", "no watch"])
@pytest.mark.parametrize("found", [CrisisLevel.LOW, CrisisLevel.NONE], ids=["low", "none"])
async def test_a_client_that_leaves_during_the_check_of_a_message(chat, therapy, monkeypatch, starts, found) -> None:
    """The same rule for the earliest end of a turn: LOW, but ELEVATED when a crisis has started the watch meanwhile.
    A message in which nothing was found is no risk in either case."""
    real, check, reached = cs.screen_local, chat.safety.check, asyncio.Event()
    calm = ScreenResult(level=found, categories=frozenset(), rule_ids=(), negated_rule_ids=(),
                        lexicon_version="test")
    for module in ("crisis_screen", "graph_builder"):
        monkeypatch.setattr(f"services.orchestrator_service.src.langgraph.{module}.screen_local",
                            lambda text: calm if text == CALM_TEXT else real(text))

    async def waits(**kwargs):
        if kwargs["content"] == CALM_TEXT:
            reached.set()
            await asyncio.sleep(3600)
        return await check(**kwargs)
    monkeypatch.setattr(chat.safety, "check", waits)
    turn = asyncio.create_task(chat.turn(CALM_TEXT))
    await reached.wait()
    if starts:
        await chat.turn(CRISIS_TEXT)
    await _ends(turn, "the client leaves")
    await _settled(chat)
    assert [level for level, _ in therapy.said] == [
        *([real(CRISIS_TEXT).level.value] if starts else []),
        *(["ELEVATED"] if starts and found == CrisisLevel.LOW else [])]


@pytest.mark.parametrize("text", [CRISIS_TEXT, ELEVATED_TEXT, CALM_TEXT], ids=["crisis", "elevated", "calm"])
async def test_a_refused_message_at_risk_is_reported_too(chat, therapy, text) -> None:
    """A rate limit or an expired token: the person can go on in another chat a minute later."""
    await chat.b.crisis_for_refused_message(user_id=USER, session_id="s1", message=text, turn_id=uuid4(), channel="rest")
    await _settled(chat)
    level = cs.screen_local(text).level.value
    assert [(r["level"], r["chat_session_id"], r["message_at"]) for r in therapy.reports] == (
        [] if text == CALM_TEXT else [(level, CHAT_ID, chat.clock.now.isoformat())])


async def test_a_refused_message_with_a_flag_below_elevated_is_reported_too(chat, therapy, monkeypatch) -> None:
    found = ScreenResult(level=CrisisLevel.LOW, categories=frozenset({"self_harm"}), rule_ids=("t",),
                         negated_rule_ids=(), lexicon_version="test")
    monkeypatch.setattr("services.orchestrator_service.src.langgraph.graph_builder.screen_local", lambda text: found)
    assert await chat.b.crisis_for_refused_message(
        user_id=USER, session_id="s1", message=CALM_TEXT, turn_id=uuid4(), channel="ws") is None
    await _settled(chat)
    assert therapy.said == [("LOW", ["self_harm"])]


async def test_the_time_is_that_of_the_message_also_when_its_turn_begins_late(chat, therapy) -> None:
    """It waited for the turn before it on the same socket."""
    now = asyncio.get_running_loop().time()
    await chat.b.run_turn(user_id=USER, thread_id=THREAD, session_id="s1", message=ELEVATED_TEXT, turn_id=uuid4(),
                          channel="ws", received_at=now - 12)
    await _settled(chat)
    at = datetime.fromisoformat(therapy.reports[0]["message_at"])
    assert timedelta(seconds=11.9) < chat.clock.now - at < timedelta(seconds=12.5)


# --- the crisis answer does not depend on it --------------------------------------------------------------------------


@pytest.mark.parametrize("how", ["hangs", "is down", 500, 404, 403])
@pytest.mark.parametrize("text", [CRISIS_TEXT, ELEVATED_TEXT], ids=["crisis", "elevated"])
async def test_the_answer_is_the_same_and_waits_for_nothing(chat, therapy, how, text) -> None:
    """Ruling 7: with a therapy service that hangs, the text and the time of the answer are those without any report."""
    alone = Chat()
    await alone.turn(CALM_TEXT)
    await chat.turn(CALM_TEXT)
    therapy.answers = [how]
    began = time.perf_counter()
    without = await alone.turn(text)
    middle = time.perf_counter()
    result = await chat.turn(text)
    took, took_alone = time.perf_counter() - middle, middle - began
    assert (result.response_text, result.crisis, result.degraded) == (
        without.response_text, without.crisis, without.degraded)
    assert took < took_alone + 0.5  # one attempt alone waits for ATTEMPT_SECONDS
    assert rr.ATTEMPT_SECONDS > 1
    if how == "hangs":
        assert len(chat.b._risk_reporter._open) == 1  # the answer is there, and the report still waits
    for task in list(chat.b._risk_reporter._open):
        task.cancel()


async def test_a_reporter_that_breaks_changes_no_answer(chat) -> None:
    def broken(**kwargs):
        raise RuntimeError("synthetic words")
    chat.b._risk_reporter.report = broken
    with capture_logs() as logs:
        result = await chat.turn(CRISIS_TEXT)
    assert result.crisis is not None and len(chat.plane.events) == 1 and "synthetic words" not in str(logs)
    assert _named(logs, "orchestrator_risk_not_reported")


# --- sending ----------------------------------------------------------------------------------------------------------


def _reporter(therapy) -> TherapyRiskReporter:
    return TherapyRiskReporter("http://therapy/", transport=httpx.MockTransport(therapy))


def _report(reporter, user=USER, level=CrisisLevel.HIGH) -> None:
    reporter.report(user_id=user, chat_session_id=UUID(CHAT_ID), level=level, flags={"self_harm"},
                    message_at=datetime(2026, 12, 27, 10, 0, tzinfo=UTC))


async def _ended(reporter) -> None:
    while reporter._open:
        await asyncio.wait(set(reporter._open))
        await asyncio.sleep(0)


@pytest.mark.parametrize("first", ["is down", 500, 503, 429])
async def test_a_failed_report_is_sent_again(therapy, first) -> None:
    therapy.answers, reporter = [first, first, 200], _reporter(therapy)
    with capture_logs() as logs:
        _report(reporter)
        await _ended(reporter)
    assert len(therapy.requests) == 3 and therapy.reports[0] == therapy.reports[2]
    assert [entry for entry in logs if entry["log_level"] == "error"] == []


@pytest.mark.parametrize(("answer", "reason", "tries"), [
    ("hangs", "timeout", 3), ("is down", "unavailable", 3), (503, "unavailable", 3), (403, "bad_response", 1),
    (422, "bad_response", 1)])
async def test_a_lost_report_is_one_error_without_words_and_is_counted(therapy, monkeypatch, answer, reason, tries) -> None:
    monkeypatch.setattr(rr, "ATTEMPT_SECONDS", 0.05)
    therapy.answers, reporter, before = [answer], _reporter(therapy), _lost(reason)
    with capture_logs() as logs:
        _report(reporter)
        await _ended(reporter)
    [entry] = _named(logs, "therapy_risk_report_lost")
    assert entry["log_level"] == "error" and entry["level"] == "HIGH"
    assert len(therapy.requests) == tries and _lost(reason) == before + 1
    assert "synthetic words" not in str(logs) and USER not in str(logs)


async def test_a_token_that_cannot_be_made_loses_the_report_and_nothing_else(therapy, monkeypatch) -> None:
    async def none(target, *, on_behalf_of=None):
        raise RuntimeError("service auth is not initialized")
    monkeypatch.setattr(rr, "service_auth_headers", none)
    reporter = _reporter(therapy)
    with capture_logs() as logs:
        _report(reporter)
        await _ended(reporter)
    assert therapy.requests == [] and len(_named(logs, "therapy_risk_report_lost")) == 1


async def test_a_therapy_service_without_the_route_gives_one_warning(therapy) -> None:
    """An older one. The next message of the chat tells it of the watch, as before."""
    therapy.answers, reporter = [404], _reporter(therapy)
    with capture_logs() as logs:
        for _ in range(3):
            _report(reporter)
            await _ended(reporter)
    assert len(therapy.requests) == 3
    assert [entry["log_level"] for entry in logs] == ["warning"]


async def test_an_erased_user_is_no_error(therapy) -> None:
    therapy.answers, reporter = [410], _reporter(therapy)
    with capture_logs() as logs:
        _report(reporter)
        await _ended(reporter)
    assert len(therapy.requests) == 1 and {entry["log_level"] for entry in logs} <= {"info"}


async def test_the_number_of_open_reports_is_limited(therapy, monkeypatch) -> None:
    """One person cannot take the places of the others."""
    monkeypatch.setattr(rr, "MAX_OPEN_REPORTS", 5)
    monkeypatch.setattr(rr, "MAX_OPEN_REPORTS_PER_USER", 2)
    therapy.answers, reporter = ["hangs"], _reporter(therapy)
    with capture_logs() as logs:
        for _ in range(4):
            _report(reporter)
        assert (len(reporter._open), len(_named(logs, "therapy_risk_report_lost"))) == (2, 2)
        for _ in range(4):
            _report(reporter, user=str(uuid4()))
        assert (len(reporter._open), len(_named(logs, "therapy_risk_report_lost"))) == (5, 3)
    for task in list(reporter._open):
        task.cancel()


# --- the stop ---------------------------------------------------------------------------------------------------------


async def test_a_stop_waits_for_the_open_reports_and_does_not_pause(therapy, monkeypatch) -> None:
    monkeypatch.setattr(rr, "RETRY_PAUSES", (60.0,))
    therapy.answers, reporter = ["is down", 200], _reporter(therapy)
    _report(reporter)
    await _until(lambda: therapy.requests)
    began = time.perf_counter()
    await reporter.aclose()
    assert len(therapy.requests) == 2 and time.perf_counter() - began < 5
    with capture_logs() as logs:
        _report(reporter)
    assert len(_named(logs, "therapy_risk_report_lost")) == 1 and not reporter._open


async def test_a_stop_lets_a_slow_report_arrive() -> None:
    arrived = []

    async def slow(request):
        await asyncio.sleep(0.3)
        arrived.append(request)
        return httpx.Response(200, json={"recorded": True})
    reporter = _reporter(slow)
    _report(reporter)
    with capture_logs() as logs:
        await reporter.aclose()
    assert len(arrived) == 1 and _named(logs, "therapy_risk_report_lost") == []


async def test_a_stop_gives_a_hanging_report_up(therapy, monkeypatch) -> None:
    monkeypatch.setattr(rr, "STOP_SECONDS", 0.1)
    therapy.answers, reporter = ["hangs"], _reporter(therapy)
    _report(reporter)
    await asyncio.sleep(0)
    with capture_logs() as logs:
        await reporter.aclose()
    assert len(_named(logs, "therapy_risk_report_lost")) == 1 and not reporter._open and reporter._http.is_closed


def test_the_stop_fits_into_its_step() -> None:
    from solace_infrastructure.runtime.bootstrap import SHUTDOWN_STEP_TIMEOUT_SECONDS
    assert rr.STOP_SECONDS + 0.5 < SHUTDOWN_STEP_TIMEOUT_SECONDS


async def test_the_service_starts_and_stops_the_reporter(monkeypatch, therapy) -> None:
    """After the last work on messages, which can still report, and after the last pages."""
    monkeypatch.setenv("SERVICE_THERAPY_SERVICE_URL", "http://therapy-service:8006")
    runtime = ServiceRuntime(ServiceRuntimeSpec(service_name="orchestrator-service", environment="test",
                                                event_plane="publish_consume"))
    runtime.event_plane = FakePlane()
    b = await OrchestratorGraphBuilder.from_runtime(runtime)
    names = [name for name, _ in runtime._shutdown_closers]
    assert names.index("therapy_risk_reports") < names.index("crisis_watch_flush") < names.index("crisis_publish_flush")
    reporter = b._risk_reporter
    assert reporter._url == f"http://therapy-service:8006{rr.RISK_REPORT_PATH}"
    await stop_service_runtime(runtime)
    assert reporter._http.is_closed


# --- the contract -----------------------------------------------------------------------------------------------------


async def test_the_report_is_the_one_of_the_contract(chat, therapy) -> None:
    contract = ContractFile.model_validate(json.loads(CONTRACT.read_text(encoding="utf-8")))
    await _says(chat, CRISIS_TEXT)
    assert_request_matches(contract, therapy.requests[0])
    assert set(therapy.reports[0]) == set(contract.request.body_example)


# --- the effect, in the real therapy service --------------------------------------------------------------------------


class _Person:
    """The chats of one person: the real graph, the real therapy agent and the real therapy service."""

    def __init__(self, monkeypatch) -> None:
        self.llm = _PromptLLM()
        self.provider = TherapyOrchestrator(technique_selector=TechniqueSelector(), session_manager=SessionManager(),
                                            llm_client=self.llm)
        user = AuthenticatedUser(user_id=USER, token_type=TokenType.SERVICE, roles=["user"],
                                 via_service="orchestrator-service")
        service = AuthenticatedService(service_name="orchestrator-service", permissions=["service:write:therapy"],
                                       on_behalf_of=USER)
        app = create_application()
        app.dependency_overrides[get_current_user] = lambda: user
        app.dependency_overrides[get_current_service] = lambda: service
        app.dependency_overrides[therapy_api.get_therapy_orchestrator] = lambda: self.provider
        transport, self.registry = httpx.ASGITransport(app=app), InMemoryThreadRegistry()
        configure_agent_runtime(clients=ServiceClientFactory(transport=transport), threads=self.registry)
        _stub_nodes(monkeypatch, therapy=TherapyAgent().process)
        self.chat = Chat()
        self.chat.b._risk_reporter = TherapyRiskReporter("http://therapy", transport=transport)

    async def says(self, text: str, chat: str) -> None:
        self.chat.clock.now = datetime.now(UTC)  # therapy reads the real clock
        thread = str(session_uuid(f"thread of {chat}"))
        with acting_as_user(USER):
            await self.registry.bind_or_verify(thread_id=thread, user_id=USER, session_id=chat, channel="rest")
            await self.chat.b.run_turn(user_id=USER, thread_id=thread, session_id=chat, message=text, turn_id=uuid4(),
                                       channel="rest")
        await _settled(self.chat)


@pytest.mark.parametrize("text", [CRISIS_TEXT, ELEVATED_TEXT], ids=["crisis", "elevated"])
async def test_another_chat_knows_of_a_risk_that_no_message_told_therapy_of(monkeypatch, text) -> None:
    """The gap of the brief. The chat of the risk never goes on."""
    person = _Person(monkeypatch)
    await person.says(SUPPORT_TEXT, "s2")
    assert person.llm.prompts == [CBT_PROMPT]
    await person.says(text, "s1")
    await person.says(SUPPORT_TEXT, "s2")
    await person.says(SUPPORT_TEXT, "s3")
    assert person.llm.prompts[1:] == [CRISIS_PROMPT] * 2


async def test_the_session_of_the_chat_hears_of_an_elevated_message_that_the_general_chat_answered(monkeypatch) -> None:
    person = _Person(monkeypatch)
    await person.says(SUPPORT_TEXT, "s1")
    await person.says(ELEVATED_TEXT, "s1")
    await person.says(SUPPORT_TEXT, "s1")
    [session] = person.provider._session_manager.get_user_sessions(UUID(USER))
    assert session.risk_seen_here is True and session.current_risk == CrisisLevel.ELEVATED
