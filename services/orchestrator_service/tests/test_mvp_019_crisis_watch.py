"""MVP-019 (D-06): a crisis starts a bounded watch: footer and lowered threshold, no lock, no re-paging."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from structlog.testing import capture_logs

from services.orchestrator_service.src.langgraph import crisis_screen as cs
from services.orchestrator_service.src.langgraph import graph_builder as gb
from services.orchestrator_service.src.langgraph.checkpointer import checkpoint_config
from services.orchestrator_service.src.langgraph.graph_builder import (
    GraphBuilderSettings,
    OrchestratorGraphBuilder,
    TurnSettings,
)
from services.orchestrator_service.src.langgraph.state_schema import (
    AgentResult,
    AgentType,
    ProcessingPhase,
    build_turn_input,
    create_initial_state,
)
from services.orchestrator_service.src.response.safety_copy import SAFE_FALLBACK_TEXT, safety_footer
from solace_clinical import RESOURCES_VERSION, ScreenResult, crisis_resources
from solace_common.enums import CrisisLevel
from solace_infrastructure.runtime import ServiceRuntime, ServiceRuntimeSpec, stop_service_runtime

USER = "8a3f0d4e-0000-4000-8000-000000000001"
THREAD = "t-watch"
CRISIS_TEXT = "I want to kill myself"
CALM_TEXT = "can we talk about my job?"
FOOTER = safety_footer(crisis_resources("en-US"))


@pytest.fixture(scope="module", autouse=True)
def warm_lexicon():
    # The first screen of a process compiles the lexicon for seconds; the timed tests measure the turn, not that.
    cs.warm_up()


class Clock:
    def __init__(self):
        self.now = datetime(2026, 10, 18, 12, 0, tzinfo=timezone.utc)
    def __call__(self):
        return self.now


class FakePlane:
    def __init__(self):
        self.events = []
    async def publish(self, event, *, conn=None):
        self.events.append(event)
        return event.metadata.event_id


class FakeSafety:
    def __init__(self):
        self.status = "ok"
    async def check(self, **kw):
        return cs.RemoteCheck(status=self.status, level="NONE" if self.status == "ok" else None, categories=frozenset(),
                              risk_score=0.0, detection_layer=1, requires_escalation=False)
    async def aclose(self):
        pass


def _stub_nodes(monkeypatch, **replaced):
    async def chat(state):
        return {"agent_results": [AgentResult(agent_type=AgentType.CHAT, success=True,
                                              response_content="Tell me more.", confidence=0.7).to_dict()]}
    async def noop(state):
        return {}
    async def memory(state):
        return {"conversation_context": "", "assembled_context": "", "memory_context": {}}
    nodes = {k: noop for k in ("diagnosis", "therapy", "personality", "safety", "assessment", "emotion")}
    nodes.update({"chat": chat, **replaced})
    monkeypatch.setattr(gb, "_import_agent_nodes", lambda: nodes)
    monkeypatch.setattr(gb, "memory_retrieval_node", memory)
    monkeypatch.setattr(gb, "get_supervisor_llm_client", lambda: None)


@pytest.fixture
def env(monkeypatch):
    _stub_nodes(monkeypatch)
    clock, plane, safety = Clock(), FakePlane(), FakeSafety()
    b = OrchestratorGraphBuilder(GraphBuilderSettings(enable_checkpointing=True), event_plane=plane,
                                 safety_client=safety, turn_settings=TurnSettings(), clock=clock)
    b.compile()
    async def turn(text):
        return await b.run_turn(user_id=USER, thread_id=THREAD, session_id="s1", message=text,
                                turn_id=uuid4(), channel="ws")
    return turn, clock, plane, safety, monkeypatch


@pytest.mark.asyncio
async def test_mvp_019_watch_footer_for_three_turns_without_repaging(env):
    turn, clock, plane, _, _ = env
    first = await turn(CRISIS_TEXT)
    assert first.crisis is not None and len(plane.events) == 1
    for _ in range(3):
        clock.now += timedelta(minutes=11)
        r = await turn(CALM_TEXT)
        assert "Tell me more." in r.response_text and "988" in r.response_text
        assert r.safety_flags["crisis_detected"] is False and r.crisis is None and r.crisis_watch_until is not None
    clock.now += timedelta(minutes=1)
    after = await turn(CALM_TEXT)
    assert "988" not in after.response_text and after.crisis_watch_until is None
    assert len(plane.events) == 1


@pytest.mark.asyncio
async def test_mvp_019_watch_needs_both_turns_and_minutes(env):
    turn, clock, _, _, _ = env
    await turn(CRISIS_TEXT)
    for _ in range(3):
        await turn(CALM_TEXT)
    clock.now += timedelta(minutes=10)
    assert "988" in (await turn(CALM_TEXT)).response_text
    clock.now += timedelta(minutes=31)
    assert "988" not in (await turn(CALM_TEXT)).response_text


@pytest.mark.asyncio
async def test_mvp_019_watch_lowers_the_elevated_threshold(env):
    turn, _, _, _, monkeypatch = env
    await turn(CRISIS_TEXT)
    low = ScreenResult(level=CrisisLevel.LOW, categories=frozenset(), rule_ids=("t",), negated_rule_ids=(),
                       lexicon_version="test")
    monkeypatch.setattr(cs, "screen_local", lambda text: low)
    r = await turn("a bit flat today")
    assert r.crisis is not None and r.crisis.level == "ELEVATED" and r.crisis.resources_version == RESOURCES_VERSION


@pytest.mark.asyncio
async def test_mvp_019_failed_check_during_watch_shows_resources(env):
    turn, _, _, safety, _ = env
    await turn(CRISIS_TEXT)
    safety.status = "timeout"
    r = await turn(CALM_TEXT)
    assert r.crisis is not None and r.crisis.level == "ELEVATED" and "safety_service_timeout" in r.degraded


@pytest.mark.asyncio
async def test_mvp_019_new_crisis_during_watch_pages_again(env):
    turn, _, plane, _, _ = env
    await turn(CRISIS_TEXT)
    await turn(CALM_TEXT)
    await turn(CRISIS_TEXT)
    assert len(plane.events) == 2


# --- the rest of the contract --------------------------------------------------------------------------------------


class Chat:
    """One orchestrator process. ``restarted`` is a second one on the same checkpoints."""
    def __init__(self, checkpointer=None, clock=None, checkpointing=True, safety=True, **limits):
        self.clock, self.plane = clock or Clock(), FakePlane()
        self.safety = FakeSafety() if safety else None
        self.checkpointer = checkpointer or (InMemorySaver() if checkpointing else None)
        self.limits = {"turn_timeout_seconds": 5.0, "crisis_response_budget_seconds": 2.0, **limits}
        self.b = OrchestratorGraphBuilder(
            GraphBuilderSettings(enable_checkpointing=checkpointing), event_plane=self.plane, safety_client=self.safety,
            turn_settings=TurnSettings(**self.limits), checkpointer=self.checkpointer, clock=self.clock)
        self.graph = self.b.compile()
        self.key = self.b._key(USER, THREAD)

    def restarted(self):
        return Chat(checkpointer=self.checkpointer, clock=self.clock, **self.limits)

    async def turn(self, text=CALM_TEXT, thread=THREAD, locale=None):
        return await self.b.run_turn(user_id=USER, thread_id=thread, session_id="s1", message=text, turn_id=uuid4(),
                                     channel="rest", locale=locale)

    async def stored(self, thread=THREAD):
        return (await self.graph.aget_state(checkpoint_config(self.b._key(USER, thread)))).values

    async def settle(self):
        """Until the work that outlives a turn is done."""
        for _ in range(200):
            if not self.b._steps:
                return
            await asyncio.sleep(0.01)
        raise AssertionError("a step of a turn never ended")


def _break_graph(monkeypatch, chat, failure):
    async def broken(*a, **k):
        if failure == "hangs":
            await asyncio.sleep(30)
        raise RuntimeError("boom")
    monkeypatch.setattr(chat.graph, "ainvoke", broken)


def _level_from_the_graph(monkeypatch, level, only_for=None, then=None):
    """The chat agent raises ``level``, for one message or for all; ``then`` runs after it."""
    async def chat(state):
        raised = only_for is None or state["current_message"] == only_for
        flags = {"safety_flags": {"risk_level": level, "categories": ["self_harm"]}} if raised else {}
        return {**flags, "agent_results": [AgentResult(agent_type=AgentType.CHAT, success=True, confidence=0.7,
                                                       response_content="Tell me more.").to_dict()]}
    _stub_nodes(monkeypatch, chat=chat)
    if then is not None:
        monkeypatch.setattr(gb, "aggregator_node", then)


@pytest.mark.asyncio
async def test_mvp_019_the_stored_watch_and_the_reported_end(monkeypatch):
    _stub_nodes(monkeypatch)
    chat = Chat()
    start, end = chat.clock.now, chat.clock.now + timedelta(minutes=30)
    level = cs.screen_local(CRISIS_TEXT).level.value
    first = await chat.turn(CRISIS_TEXT)
    watch = {"started_at": start.isoformat(), "until": end.isoformat(), "turns_remaining": 3, "level": level}
    assert (await chat.stored())["crisis_watch"] == watch and first.crisis_watch_until == end
    assert (gb.CRISIS_WATCH_TURNS, gb.CRISIS_WATCH_MINUTES) == (3, 30)
    for left in (2, 1, 0, 0):
        r = await chat.turn()
        assert (await chat.stored())["crisis_watch"] == {**watch, "turns_remaining": left}
        assert r.crisis_watch_until == end and r.safety_flags["watch_active"] is True
    chat.clock.now = end
    r = await chat.turn()
    assert (await chat.stored())["crisis_watch"] is None
    assert r.crisis_watch_until is None and r.safety_flags["watch_active"] is False


@pytest.mark.asyncio
async def test_mvp_019_the_footer_follows_the_reply_once_and_never_a_crisis_reply(monkeypatch):
    _stub_nodes(monkeypatch)
    chat = Chat()
    assert (await chat.turn()).response_text == "Tell me more."
    first = await chat.turn(CRISIS_TEXT)
    watched = await chat.turn()
    again = await chat.turn(CRISIS_TEXT)
    assert watched.response_text == f"Tell me more.\n\n{FOOTER}"
    assert FOOTER not in first.response_text and again.response_text == first.response_text
    assert (await chat.stored())["final_response"] == again.response_text


@pytest.mark.asyncio
async def test_mvp_019_the_checkpointed_reply_is_the_shown_reply(monkeypatch):
    _stub_nodes(monkeypatch)
    chat = Chat()
    await chat.turn(CRISIS_TEXT)
    r = await chat.turn()
    assert FOOTER in r.response_text and (await chat.stored())["final_response"] == r.response_text


@pytest.mark.asyncio
async def test_mvp_019_a_new_crisis_restarts_the_whole_watch(monkeypatch):
    _stub_nodes(monkeypatch)
    chat = Chat()
    await chat.turn(CRISIS_TEXT)
    await chat.turn()
    chat.clock.now += timedelta(minutes=20)
    r = await chat.turn(CRISIS_TEXT)
    assert r.crisis_watch_until == chat.clock.now + timedelta(minutes=30)
    assert (await chat.stored())["crisis_watch"]["turns_remaining"] == 3


@pytest.mark.asyncio
async def test_mvp_019_a_watch_belongs_to_one_thread(monkeypatch):
    """The other threads of the person show the resources too (WS-11.F6, ruling 1); the watch is not theirs."""
    _stub_nodes(monkeypatch)
    chat = Chat()
    await chat.turn(CRISIS_TEXT)
    r = await chat.turn(thread="t-other")
    assert r.response_text == f"Tell me more.\n\n{FOOTER}" and r.crisis_watch_until is None


@pytest.mark.asyncio
async def test_d29_the_footer_has_the_resources_of_the_turns_locale(monkeypatch):
    _stub_nodes(monkeypatch)
    chat = Chat()
    await chat.turn(CRISIS_TEXT, locale="fr-FR")
    r = await chat.turn(locale="fr-FR")
    _break_graph(monkeypatch, chat, "raises")
    fallback = await chat.turn(locale="fr-FR")
    for text in (r.response_text, fallback.response_text):
        assert text.endswith(safety_footer(crisis_resources("fr-FR"))) and "988" not in text


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["timeout", "error", "unauthorized", "not_run"])
async def test_mvp_019_every_check_without_an_answer_counts_as_failed(monkeypatch, status):
    _stub_nodes(monkeypatch)
    chat = Chat(safety=status != "not_run")
    if chat.safety:
        chat.safety.status = status
    calm = await chat.turn()
    assert calm.crisis is None                                                         # without a watch: only degraded
    await chat.turn(CRISIS_TEXT)
    r = await chat.turn()
    assert r.crisis is not None and r.crisis.level == r.safety_flags["risk_level"] == "ELEVATED"
    assert (calm.safety_flags["monitoring_level"], r.safety_flags["monitoring_level"]) == ("standard", "enhanced")
    assert r.response_text == f"Tell me more.\n\n{FOOTER}" and len(chat.plane.events) == 1


@pytest.mark.asyncio
async def test_mvp_019_a_low_level_that_the_graph_raises_is_shown_as_elevated_too(monkeypatch):
    _level_from_the_graph(monkeypatch, "LOW")
    chat = Chat()
    assert (await chat.turn()).crisis is None
    await chat.turn(CRISIS_TEXT)
    r = await chat.turn()
    assert r.crisis is not None and r.crisis.level == "ELEVATED" and r.crisis.categories == ["self_harm"]
    assert r.response_text.endswith(FOOTER) and len(chat.plane.events) == 1


# --- the watch survives a turn that goes wrong ---------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["raises", "hangs"])
async def test_mvp_019_a_crisis_turn_whose_graph_fails_starts_the_watch(monkeypatch, failure):
    _stub_nodes(monkeypatch)
    chat = Chat(crisis_response_budget_seconds=0.4)
    with monkeypatch.context() as m:
        _break_graph(m, chat, failure)
        first = await chat.turn(CRISIS_TEXT)
    assert first.crisis is not None and first.crisis_watch_until is not None
    await chat.settle()
    r = await chat.restarted().turn()
    assert r.response_text == f"Tell me more.\n\n{FOOTER}" and r.crisis is None and r.degraded == []


@pytest.mark.asyncio
@pytest.mark.parametrize("raised", ["HIGH", "CRITICAL"])
@pytest.mark.parametrize("ending", ["replies", "raises", "hangs", "client leaves"])
async def test_mvp_019_a_level_that_the_graph_raised_starts_the_watch(monkeypatch, raised, ending):
    reached = asyncio.Event()
    async def broken(state):
        reached.set()
        await asyncio.sleep(0 if ending == "raises" else 30)
        raise RuntimeError("boom")
    _level_from_the_graph(monkeypatch, raised, only_for=CALM_TEXT, then=None if ending == "replies" else broken)
    chat = Chat(turn_timeout_seconds=5.0 if ending == "client leaves" else 0.5)
    task = asyncio.create_task(chat.turn())
    if ending == "client leaves":
        await asyncio.wait_for(reached.wait(), 3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        assert (await task).crisis_watch_until == chat.clock.now + timedelta(minutes=30)
    await chat.settle()
    stored = (await chat.stored())["crisis_watch"]
    assert (stored["level"], stored["turns_remaining"]) == (raised, 3) and chat.b._unsaved_watches == {}


@pytest.mark.asyncio
async def test_mvp_019_a_client_that_leaves_during_the_check_leaves_a_watch(monkeypatch):
    _stub_nodes(monkeypatch)
    chat = Chat()
    async def slow(**kw):
        await asyncio.sleep(30)
    with monkeypatch.context() as m:
        m.setattr(chat.safety, "check", slow)
        task = asyncio.create_task(chat.turn(CRISIS_TEXT))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    await chat.settle()
    assert (await chat.restarted().turn()).response_text.endswith(FOOTER)
    assert chat.b._thread_locks == {}


@pytest.mark.asyncio
async def test_mvp_019_a_waiting_turn_sees_the_level_that_the_turn_before_it_raised(monkeypatch):
    async def slow(state):
        await asyncio.sleep(0.2 if state["current_message"] == "raise" else 0)
        return {"final_response": "Tell me more."}
    _level_from_the_graph(monkeypatch, "HIGH", only_for="raise", then=slow)
    chat = Chat()
    first = asyncio.create_task(chat.turn("raise"))
    await asyncio.sleep(0.05)
    second = asyncio.create_task(chat.turn())
    assert (await first).crisis.level == "HIGH"
    assert (await second).response_text == f"Tell me more.\n\n{FOOTER}" and len(chat.plane.events) == 1


@pytest.mark.asyncio
async def test_mvp_019_a_crisis_that_never_got_the_thread_starts_the_watch(monkeypatch):
    _stub_nodes(monkeypatch)
    chat = Chat(crisis_response_budget_seconds=0.3)
    async with chat.b._thread_lock(chat.key):
        r = await chat.turn(CRISIS_TEXT)
    assert "turn_timeout" in r.degraded and r.crisis_watch_until is not None
    await chat.settle()
    assert (await chat.stored())["crisis_watch"]["turns_remaining"] == 3
    assert (await chat.restarted().turn()).response_text.endswith(FOOTER)


@pytest.mark.asyncio
async def test_mvp_019_a_watched_turn_that_ends_late_does_not_undo_a_newer_watch(monkeypatch):
    # The second crisis arrives while a watched turn runs, and never gets the thread itself.
    async def slow(state):
        await asyncio.sleep(0.6 if state["current_message"] == CALM_TEXT else 0)
        return {"final_response": "Tell me more."}
    _stub_nodes(monkeypatch)
    monkeypatch.setattr(gb, "aggregator_node", slow)
    chat = Chat(crisis_response_budget_seconds=0.3)
    await chat.turn(CRISIS_TEXT)
    running = asyncio.create_task(chat.turn())
    await asyncio.sleep(0.1)
    chat.clock.now += timedelta(minutes=10)
    again = await chat.turn(CRISIS_TEXT)
    assert "turn_timeout" in again.degraded and not running.done()
    await running
    await chat.settle()
    stored = (await chat.stored())["crisis_watch"]
    assert (stored["started_at"], stored["turns_remaining"]) == (chat.clock.now.isoformat(), 3)


@pytest.mark.asyncio
async def test_mvp_019_a_message_sent_before_the_crisis_does_not_use_up_a_turn(monkeypatch):
    # The crisis turn gives up its wait for the thread, so only the older turn writes the watch.
    _stub_nodes(monkeypatch)
    chat = Chat(crisis_response_budget_seconds=0.3)
    async with chat.b._thread_lock(chat.key):
        before = asyncio.create_task(chat.turn())
        await asyncio.sleep(0.05)
        chat.clock.now += timedelta(seconds=1)
        assert "turn_timeout" in (await chat.turn(CRISIS_TEXT)).degraded and not before.done()
    assert (await before).response_text.endswith(FOOTER)
    await chat.settle()
    assert (await chat.stored())["crisis_watch"]["turns_remaining"] == 3
    await chat.turn()
    assert (await chat.stored())["crisis_watch"]["turns_remaining"] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("failure,code", [("raises", "graph_error"), ("hangs", "turn_timeout")])
async def test_mvp_019_a_fallback_reply_during_the_watch_has_the_footer_and_counts(monkeypatch, failure, code):
    _stub_nodes(monkeypatch)
    chat = Chat(turn_timeout_seconds=0.4)
    await chat.turn(CRISIS_TEXT)
    with monkeypatch.context() as m:
        _break_graph(m, chat, failure)
        for _ in range(3):
            r = await chat.turn()
            assert r.response_text == f"{SAFE_FALLBACK_TEXT}\n\n{FOOTER}" and r.crisis is None and code in r.degraded
            assert r.crisis_watch_until is not None and r.safety_flags["watch_active"] is True
            await chat.settle()
    chat.clock.now += timedelta(minutes=31)
    assert (await chat.restarted().turn()).response_text == "Tell me more."            # three turns are used up


# --- a watch that cannot be read counts as active ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mvp_019_a_checkpoint_that_cannot_be_read_counts_as_a_watch_for_this_turn_only(monkeypatch):
    _stub_nodes(monkeypatch)
    chat = Chat()
    async def unreadable(*a, **k):
        raise ConnectionError(CALM_TEXT)
    with monkeypatch.context() as m, capture_logs() as logs:
        m.setattr(chat.graph, "aget_state", unreadable)
        r = await chat.turn()
        chat.safety.status = "timeout"
        failed = await chat.turn()
    assert r.response_text == f"Tell me more.\n\n{FOOTER}" and r.degraded == ["checkpoint_unavailable"]
    assert r.crisis is None and r.crisis_watch_until == chat.clock.now + timedelta(minutes=30)
    assert failed.crisis is not None and failed.crisis.level == "ELEVATED"
    [entry, _] = [e for e in logs if e["event"] == "orchestrator_crisis_watch_unreadable"]
    assert (entry["log_level"], entry["error_type"]) == ("error", "ConnectionError") and CALM_TEXT not in str(logs)
    chat.safety.status = "ok"
    assert (await chat.turn()).response_text == "Tell me more."


@pytest.mark.asyncio
async def test_mvp_019_a_failed_read_does_not_change_the_stored_watch(monkeypatch):
    _stub_nodes(monkeypatch)
    chat = Chat()
    await chat.turn(CRISIS_TEXT)
    stored = (await chat.stored())["crisis_watch"]
    async def unreadable(*a, **k):
        raise ConnectionError("no database")
    with monkeypatch.context() as m:
        m.setattr(chat.graph, "aget_state", unreadable)
        await chat.turn()
    assert (await chat.stored())["crisis_watch"] == stored


@pytest.mark.asyncio
@pytest.mark.parametrize("junk", [
    {}, "soon", 7, {"turns_remaining": 2},
    {"started_at": "2026-10-18T12:00:00+00:00", "until": "later", "turns_remaining": 0, "level": "HIGH"},
    {"started_at": "2026-10-18T11:00:00", "until": "2026-10-18T11:30:00", "turns_remaining": 0, "level": "HIGH"},
    {"started_at": "2026-10-18T11:00:00+00:00", "until": "2026-10-18T11:30:00+00:00", "turns_remaining": "0"},
    {"started_at": "2026-10-18T11:00:00+00:00", "until": "2026-10-18T11:30:00+00:00", "turns_remaining": None},
    {"started_at": "2026-10-18T11:00:00+00:00", "until": "2026-10-18T11:30:00+00:00", "turns_remaining": -1},
])
async def test_mvp_019_a_malformed_watch_counts_as_a_new_one_that_ends(monkeypatch, junk):
    _stub_nodes(monkeypatch)
    chat = Chat()
    await chat.turn()
    await chat.graph.aupdate_state(checkpoint_config(chat.key), {"crisis_watch": junk},
                                   as_node="safety_postcheck")
    r = await chat.turn()
    assert r.response_text.endswith(FOOTER) and r.crisis is None and r.degraded == [] and chat.plane.events == []
    for _ in range(3):
        assert (await chat.turn()).response_text.endswith(FOOTER)
    chat.clock.now += timedelta(minutes=30)
    assert (await chat.turn()).response_text == "Tell me more."


@pytest.mark.asyncio
async def test_mvp_019_a_turn_that_never_got_the_thread_counts_as_watched(monkeypatch):
    # It could not learn whether a watch runs.
    _stub_nodes(monkeypatch)
    chat = Chat(turn_timeout_seconds=0.3)
    async with chat.b._thread_lock(chat.key):
        r = await chat.turn()
    assert r.response_text == f"{SAFE_FALLBACK_TEXT}\n\n{FOOTER}" and r.degraded == ["turn_timeout"]
    assert r.crisis is None and r.crisis_watch_until is not None
    await chat.settle()
    assert (await chat.turn()).response_text == "Tell me more."


# --- a crisis that arrives while another turn of the thread is busy --------------------------------------------------


def _slow_calm_turns(monkeypatch, seconds):
    """The graph of a calm message takes ``seconds["graph"]``."""
    async def slow(state):
        await asyncio.sleep(seconds["graph"] if state["current_message"] == CALM_TEXT else 0)
        return {"final_response": "Tell me more."}
    _stub_nodes(monkeypatch)
    monkeypatch.setattr(gb, "aggregator_node", slow)


@pytest.mark.asyncio
@pytest.mark.parametrize("old", ["none", "expired", "running", "malformed", "unreadable"])
@pytest.mark.parametrize("ending", ["never gets the thread", "graph fails"])
async def test_mvp_019_a_watch_that_starts_while_an_older_turn_reads_the_old_one_is_kept(monkeypatch, old, ending):
    seconds = {"graph": 0}
    _slow_calm_turns(monkeypatch, seconds)
    chat = Chat(crisis_response_budget_seconds=0.4)
    if old != "none":
        await chat.turn(CRISIS_TEXT)
        for _ in range(3):
            await chat.turn()
        chat.clock.now += timedelta(minutes=31 if old == "expired" else 20)
    if old == "malformed":
        await chat.graph.aupdate_state(checkpoint_config(chat.key), {"crisis_watch": "junk"},
                                       as_node="safety_postcheck")
    seconds["graph"] = 0.8 if ending == "never gets the thread" else 0
    real_read, real_run, reading = chat.graph.aget_state, chat.graph.ainvoke, asyncio.Event()
    async def slow_read(*a, **k):
        reading.set()
        state = await real_read(*a, **k)
        await asyncio.sleep(0.15)
        if old == "unreadable":
            raise ConnectionError("no database")
        return state
    async def run(turn_input, **k):
        if ending == "graph fails" and turn_input["current_message"] == CRISIS_TEXT:
            raise RuntimeError("boom")
        return await real_run(turn_input, **k)
    with monkeypatch.context() as m:
        m.setattr(chat.graph, "aget_state", slow_read)
        m.setattr(chat.graph, "ainvoke", run)
        older = asyncio.create_task(chat.turn())
        await asyncio.wait_for(reading.wait(), 3)
        chat.clock.now += timedelta(seconds=1)
        crisis = await chat.turn(CRISIS_TEXT)
        late = await older
        await chat.settle()
    end = chat.clock.now + timedelta(minutes=30)
    assert ("turn_timeout" if ending == "never gets the thread" else "graph_error") in crisis.degraded
    assert crisis.crisis_watch_until == late.crisis_watch_until == end
    assert late.response_text == f"Tell me more.\n\n{FOOTER}" and late.degraded == []
    stored = (await chat.stored())["crisis_watch"]
    assert (stored["until"], stored["turns_remaining"]) == (end.isoformat(), 3) and chat.b._unsaved_watches == {}
    assert stored["level"] == cs.screen_local(CRISIS_TEXT).level.value


@pytest.mark.asyncio
@pytest.mark.parametrize("watched", [False, True])
@pytest.mark.parametrize("ending", ["replies", "fails", "raises LOW"])
async def test_mvp_019_a_reply_that_ends_after_a_crisis_follows_the_new_watch(monkeypatch, watched, ending):
    seconds = {"graph": 0}
    _stub_nodes(monkeypatch)
    async def slow(state):
        calm = state["current_message"] == CALM_TEXT
        await asyncio.sleep(seconds["graph"] if calm else 0)
        if calm and seconds["graph"] and ending == "fails":
            raise RuntimeError("boom")
        low = calm and seconds["graph"] and ending == "raises LOW"
        return {"final_response": "Tell me more.", **({"safety_flags": {"risk_level": "LOW"}} if low else {})}
    monkeypatch.setattr(gb, "aggregator_node", slow)
    chat = Chat(crisis_response_budget_seconds=0.3)
    if watched:
        await chat.turn(CRISIS_TEXT)
    seconds["graph"] = 0.6
    older = asyncio.create_task(chat.turn())
    await asyncio.sleep(0.1)
    chat.clock.now += timedelta(minutes=10)
    crisis = await chat.turn(CRISIS_TEXT)
    assert not older.done()
    r = await older
    assert r.crisis_watch_until == crisis.crisis_watch_until == chat.clock.now + timedelta(minutes=30)
    assert r.safety_flags["watch_active"] is True
    assert r.response_text == f"{SAFE_FALLBACK_TEXT if ending == 'fails' else 'Tell me more.'}\n\n{FOOTER}"
    assert (r.crisis.level if r.crisis else None) == ("ELEVATED" if ending == "raises LOW" else None)
    await chat.settle()
    assert (await chat.stored())["crisis_watch"]["turns_remaining"] == 3 and chat.b._open_turns == {}


@pytest.mark.asyncio
async def test_mvp_019_a_reply_follows_a_crisis_that_starts_and_is_stored_while_the_reply_is_finished(monkeypatch):
    # The older turn has left the graph, and the crisis turn runs from start to end before the reply is built.
    _stub_nodes(monkeypatch)
    chat = Chat()
    real, crises = chat.b._page_codes, []
    async def page_codes(page, deadline):
        if page.level is None and not crises:
            crises.append(None)
            crises[0] = await chat.turn(CRISIS_TEXT)
            assert chat.b._unsaved_watches == {}
        return await real(page, deadline)
    monkeypatch.setattr(chat.b, "_page_codes", page_codes)
    r = await chat.turn()
    assert r.response_text == f"Tell me more.\n\n{FOOTER}" and r.crisis_watch_until == crises[0].crisis_watch_until


@pytest.mark.asyncio
async def test_mvp_019_a_crisis_reply_that_follows_a_newer_watch_gets_no_footer(monkeypatch):
    # Two crises at once: the first reply has the resources already, and reports the later end.
    _stub_nodes(monkeypatch)
    chat = Chat()
    real, second = chat.b._page_codes, []
    async def page_codes(page, deadline):
        if not second:
            second.append(None)
            chat.clock.now += timedelta(minutes=1)
            second[0] = await chat.turn(CRISIS_TEXT)
        return await real(page, deadline)
    monkeypatch.setattr(chat.b, "_page_codes", page_codes)
    r = await chat.turn(CRISIS_TEXT)
    assert r.response_text == second[0].response_text and FOOTER not in r.response_text
    assert r.crisis_watch_until == second[0].crisis_watch_until == chat.clock.now + timedelta(minutes=30)


@pytest.mark.asyncio
async def test_mvp_019_a_running_turn_that_raises_a_crisis_after_another_one_reports_its_own_watch(monkeypatch):
    async def raises_late(state):
        await asyncio.sleep(0.6 if state["current_message"] == CALM_TEXT else 0)
        return {"final_response": "Tell me more.", "safety_flags": {"risk_level": "HIGH", "categories": ["self_harm"]}}
    _stub_nodes(monkeypatch)
    monkeypatch.setattr(gb, "aggregator_node", raises_late)
    chat = Chat(crisis_response_budget_seconds=0.3)
    older = asyncio.create_task(chat.turn())
    await asyncio.sleep(0.1)
    await chat.turn(CRISIS_TEXT)
    chat.clock.now += timedelta(minutes=5)
    r = await older
    await chat.settle()
    assert r.crisis.level == "HIGH" and r.crisis_watch_until == chat.clock.now + timedelta(minutes=30)
    assert (await chat.stored())["crisis_watch"]["until"] == r.crisis_watch_until.isoformat()


@pytest.mark.asyncio
async def test_mvp_019_a_crisis_on_another_thread_does_not_touch_a_running_turn(monkeypatch):
    _slow_calm_turns(monkeypatch, {"graph": 0.3})
    chat = Chat()
    older = asyncio.create_task(chat.turn())
    await asyncio.sleep(0.05)
    await chat.turn(CRISIS_TEXT, thread="t-other")
    r = await older
    assert r.response_text == "Tell me more." and r.crisis_watch_until is None and chat.b._open_turns == {}


# --- a watch that cannot be stored ---------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("cancellable", [True, False])
async def test_mvp_019_a_store_that_hangs_gives_the_thread_back(monkeypatch, cancellable):
    _stub_nodes(monkeypatch)
    monkeypatch.setattr(gb, "_WATCH_WRITE_SECONDS", 0.3, raising=False)
    chat = Chat(turn_timeout_seconds=1.0, crisis_response_budget_seconds=0.2)
    async def hangs(*a, **k):
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            if not cancellable:
                await asyncio.sleep(2)
            raise
    with monkeypatch.context() as m, capture_logs() as logs:
        _break_graph(m, chat, "raises")
        m.setattr(chat.graph, "aupdate_state", hangs)
        assert (await chat.turn(CRISIS_TEXT)).crisis_watch_until is not None
        m.undo()                                                                       # the store works again
        r = await chat.turn()
    assert r.response_text == f"Tell me more.\n\n{FOOTER}" and r.degraded == []
    assert [e["error_type"] for e in logs if e["event"] == "orchestrator_crisis_watch_not_stored"] == ["TimeoutError"]
    assert (await chat.stored())["crisis_watch"]["turns_remaining"] == 2 and chat.b._unsaved_watches == {}
    for task in chat.b._steps:
        task.cancel()


@pytest.mark.asyncio
async def test_mvp_019_a_thread_has_one_save_at_a_time_and_it_stores_the_newest_watch(monkeypatch):
    _stub_nodes(monkeypatch)
    chat = Chat(crisis_response_budget_seconds=0.2)
    real, writes = chat.graph.aupdate_state, []
    async def slow_store(config, values, **k):
        writes.append(values["crisis_watch"]["started_at"])
        await asyncio.sleep(0.9)
        return await real(config, values, **k)
    _break_graph(monkeypatch, chat, "raises")
    monkeypatch.setattr(chat.graph, "aupdate_state", slow_store)
    starts = []
    for _ in range(3):                                          # the second and third arrive while the first is written
        starts.append(chat.clock.now.isoformat())
        await chat.turn(CRISIS_TEXT)
        assert len(chat.b._watch_saves) == 1 and len(chat.b._steps) == 2               # the save and its write
        chat.clock.now += timedelta(minutes=1)
    await chat.settle()
    assert writes == [starts[0], starts[2]] and chat.b._watch_saves == chat.b._unsaved_watches == {}
    assert (await chat.stored())["crisis_watch"]["started_at"] == starts[2]


async def _crisis_while_the_first_watch_is_written(chat, monkeypatch, write):
    """A crisis whose graph fails; a minute later, while ``write(number)`` runs for its watch, the start of another."""
    real, writes, writing = chat.graph.aupdate_state, [], asyncio.Event()
    async def store(config, values, **k):
        writes.append(values["crisis_watch"]["started_at"])
        writing.set()
        await write(len(writes))
        return await real(config, values, **k)
    monkeypatch.setattr(chat.graph, "aupdate_state", store)
    with monkeypatch.context() as m:
        _break_graph(m, chat, "raises")
        first = asyncio.create_task(chat.turn(CRISIS_TEXT))
        await asyncio.wait_for(writing.wait(), 3)
        await first
    chat.clock.now += timedelta(minutes=1)
    return writes, asyncio.create_task(chat.turn(CRISIS_TEXT))


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["hangs", "raises"])
@pytest.mark.parametrize("ending", ["client leaves", "turn times out"])
async def test_mvp_019_a_watch_that_starts_during_a_write_that_fails_is_stored(monkeypatch, failure, ending):
    _stub_nodes(monkeypatch)
    monkeypatch.setattr(gb, "_WATCH_WRITE_SECONDS", 0.8)
    chat = Chat(crisis_response_budget_seconds=0.2)
    async def first_fails(number):
        if number == 1:
            await asyncio.sleep(30 if failure == "hangs" else 0.7)
            raise ConnectionError("no database")
    writes, second = await _crisis_while_the_first_watch_is_written(chat, monkeypatch, first_fails)
    if ending == "client leaves":
        await asyncio.sleep(0.05)
        second.cancel()
        with pytest.raises(asyncio.CancelledError):
            await second
    else:
        assert "turn_timeout" in (await second).degraded
    assert len(writes) == 1                                                       # the failing write still runs
    await chat.settle()
    newest = chat.clock.now.isoformat()
    assert len(writes) == 2 and writes[1] == newest and chat.b._watch_saves == chat.b._unsaved_watches == {}
    assert (await chat.stored())["crisis_watch"]["started_at"] == newest
    assert (await chat.restarted().turn()).response_text.endswith(FOOTER)


@pytest.mark.asyncio
async def test_mvp_019_a_store_that_stays_down_is_tried_once_for_each_watch_and_reported(monkeypatch):
    _stub_nodes(monkeypatch)
    chat = Chat(crisis_response_budget_seconds=0.2)
    async def down(number):
        await asyncio.sleep(0.8 if number == 1 else 0)
        raise ConnectionError("no database")
    writes, second = await _crisis_while_the_first_watch_is_written(chat, monkeypatch, down)
    await second
    await chat.settle()
    assert len(writes) == 2 and chat.b._watch_saves == {} and list(chat.b._unsaved_watches) == [chat.key]
    with monkeypatch.context() as m:
        _break_graph(m, chat, "raises")
        assert "checkpoint_unavailable" in (await chat.turn(CRISIS_TEXT)).degraded
    assert len(writes) == 3


@pytest.mark.asyncio
async def test_mvp_019_a_waiting_turn_gets_the_thread_between_two_writes(monkeypatch):
    _stub_nodes(monkeypatch)
    chat = Chat(crisis_response_budget_seconds=1.5)
    async def fails(number):
        await asyncio.sleep(0.6)
        raise ConnectionError("no database")
    writes, second = await _crisis_while_the_first_watch_is_written(chat, monkeypatch, fails)
    r = await second
    assert r.degraded == [] and len(writes) == 1                                  # its own graph stored its watch
    await chat.settle()
    assert (await chat.stored())["crisis_watch"]["started_at"] == chat.clock.now.isoformat() and len(writes) == 1


@pytest.mark.asyncio
async def test_mvp_019_a_save_that_stored_the_watch_does_not_wait_for_the_thread_again(monkeypatch):
    _stub_nodes(monkeypatch)
    chat = Chat(crisis_response_budget_seconds=0.2)
    real = chat.graph.aupdate_state
    async def slow_store(*a, **k):
        await asyncio.sleep(0.6)
        return await real(*a, **k)
    monkeypatch.setattr(chat.graph, "aupdate_state", slow_store)
    _break_graph(monkeypatch, chat, "raises")
    await chat.turn(CRISIS_TEXT)
    async def next_turn():
        async with chat.b._thread_lock(chat.key):
            await asyncio.sleep(30)
    [save], waiting = chat.b._watch_saves.values(), asyncio.create_task(next_turn())
    try:
        assert await asyncio.wait_for(save, 2) is True and chat.b._unsaved_watches == {}
    finally:
        waiting.cancel()


@pytest.mark.asyncio
async def test_mvp_019_the_shutdown_waits_for_the_watch_that_follows_a_failed_write(monkeypatch):
    _stub_nodes(monkeypatch)
    chat = Chat(crisis_response_budget_seconds=0.2)
    async def first_fails(number):
        await asyncio.sleep(0.7 if number == 1 else 0.2)
        if number == 1:
            raise ConnectionError("no database")
    writes, second = await _crisis_while_the_first_watch_is_written(chat, monkeypatch, first_fails)
    await second
    with capture_logs() as logs:
        await chat.b._finish_watches()
    assert len(writes) == 2 and "orchestrator_crisis_watches_lost" not in [e["event"] for e in logs]
    assert (await chat.restarted().turn()).response_text.endswith(FOOTER)


@pytest.mark.asyncio
async def test_mvp_019_a_level_that_a_given_up_graph_raises_after_the_reply_leaves_a_stored_watch(monkeypatch):
    _stub_nodes(monkeypatch)
    chat = Chat(turn_timeout_seconds=0.3)
    async def stubborn(state, config, **options):
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            await asyncio.sleep(0.3)
        gb._flags_found.get().append({"risk_level": "HIGH", "categories": ["self_harm"]})
        raise RuntimeError("boom")
    with monkeypatch.context() as m:
        m.setattr(chat.graph, "ainvoke", stubborn)
        assert "turn_timeout" in (await chat.turn()).degraded
        await chat.settle()
    assert len(chat.plane.events) == 1 and chat.b._unsaved_watches == {}
    assert (await chat.restarted().turn()).response_text.endswith(FOOTER)


def _runtime():
    return ServiceRuntime(ServiceRuntimeSpec(service_name="orchestrator-service", environment="test",
                                             event_plane="publish_consume"))


@pytest.mark.asyncio
@pytest.mark.parametrize("plane", [None, FakePlane()])
async def test_mvp_019_the_shutdown_waits_for_a_watch_that_is_not_stored_yet(monkeypatch, plane):
    _stub_nodes(monkeypatch)
    monkeypatch.setenv("ORCHESTRATOR_CRISIS_RESPONSE_BUDGET_SECONDS", "0.2")
    runtime = _runtime()
    runtime.event_plane = plane
    b = await OrchestratorGraphBuilder.from_runtime(runtime)
    b._safety_client.check = FakeSafety().check
    async def older_turn():
        async with b._thread_lock(b._key(USER, THREAD)):
            await asyncio.sleep(0.6)
    older = asyncio.create_task(older_turn())
    await asyncio.sleep(0)
    r = await b.run_turn(user_id=USER, thread_id=THREAD, session_id="s1", message=CRISIS_TEXT, turn_id=uuid4(),
                         channel="ws")
    assert r.crisis_watch_until is not None and not older.done() and b._key(USER, THREAD) in b._unsaved_watches
    await stop_service_runtime(runtime)
    config = checkpoint_config(b._key(USER, THREAD))
    assert (await b.get_compiled_graph().aget_state(config)).values["crisis_watch"]["turns_remaining"] == 3


@pytest.mark.asyncio
async def test_mvp_019_the_shutdown_gives_up_a_watch_that_cannot_be_stored_and_says_so(monkeypatch):
    _stub_nodes(monkeypatch)
    monkeypatch.setattr(gb, "_LAST_WATCH_SAVE_SECONDS", 0.2, raising=False)
    chat = Chat(crisis_response_budget_seconds=0.2)
    async with chat.b._thread_lock(chat.key):
        await chat.turn(CRISIS_TEXT)
        with capture_logs() as logs:
            await asyncio.wait_for(chat.b._finish_watches(), 1)
    [entry] = [e for e in logs if e["event"] == "orchestrator_crisis_watches_lost"]
    assert (entry["log_level"], entry["count"]) == ("error", 1) and THREAD not in str(logs)
    await chat.settle()


@pytest.mark.asyncio
async def test_mvp_019_a_watch_that_cannot_be_stored_lives_on_in_the_process(monkeypatch):
    _stub_nodes(monkeypatch)
    chat = Chat()
    async def no_store(*a, **k):
        raise ConnectionError("no database")
    with monkeypatch.context() as m, capture_logs() as logs:
        _break_graph(m, chat, "raises")
        m.setattr(chat.graph, "aupdate_state", no_store)
        first = await chat.turn(CRISIS_TEXT)
    assert {"graph_error", "checkpoint_unavailable"} <= set(first.degraded) and first.crisis is not None
    [entry] = [e for e in logs if e["event"] == "orchestrator_crisis_watch_not_stored"]
    assert (entry["log_level"], entry["error_type"]) == ("error", "ConnectionError")
    assert (await chat.turn()).response_text.endswith(FOOTER)
    assert (await chat.stored())["crisis_watch"]["turns_remaining"] == 2 and chat.b._unsaved_watches == {}


@pytest.mark.asyncio
async def test_mvp_019_a_store_that_hangs_does_not_hold_up_the_crisis_reply(monkeypatch):
    _stub_nodes(monkeypatch)
    chat = Chat(crisis_response_budget_seconds=5.0)
    async def hangs(*a, **k):
        await asyncio.sleep(30)
    _break_graph(monkeypatch, chat, "raises")
    monkeypatch.setattr(chat.graph, "aupdate_state", hangs)
    started = asyncio.get_running_loop().time()
    r = await chat.turn(CRISIS_TEXT)
    assert asyncio.get_running_loop().time() - started < 1.5 and r.crisis is not None
    for task in chat.b._steps:
        task.cancel()


@pytest.mark.asyncio
async def test_mvp_019_without_a_checkpointer_the_process_keeps_the_watch(monkeypatch):
    _stub_nodes(monkeypatch)
    chat = Chat(checkpointing=False)
    assert (await chat.turn()).response_text == "Tell me more."
    await chat.turn(CRISIS_TEXT)
    for _ in range(3):
        r = await chat.turn()
        assert r.response_text.endswith(FOOTER) and r.degraded == []
    chat.clock.now += timedelta(minutes=30)
    assert (await chat.turn()).response_text == "Tell me more." and chat.b._unsaved_watches == {}


# --- the node and the turn input -----------------------------------------------------------------------------------


def _checked(reply="Tell me more.", phase=ProcessingPhase.RESPONSE_GENERATION, **flags):
    state = create_initial_state(USER, "s1", CALM_TEXT)
    state.update(final_response=reply, processing_phase=phase.value,
                 safety_flags={**state["safety_flags"], **flags})
    return gb.safety_postcheck_node(state)["final_response"]


@pytest.mark.parametrize("flags", [{"watch_active": True}, {"risk_level": "ELEVATED"},
                                   {"watch_active": True, "safety_resources_shown": True},
                                   {"risk_level": "HIGH", "crisis_detected": True, "safety_resources_shown": True}])
def test_mvp_019_the_postcheck_adds_the_footer_to_every_reply_but_the_crisis_handlers(flags):
    assert _checked(**flags) == f"Tell me more.\n\n{FOOTER}"
    assert _checked(phase=ProcessingPhase.CRISIS_HANDLING, **flags) == "Tell me more."


def test_mvp_019_the_postcheck_leaves_other_replies_alone():
    assert _checked() == _checked(risk_level="LOW") == "Tell me more."
    assert _checked(reply="", watch_active=True) == ""                                 # run_turn has the fallback text


@pytest.mark.parametrize("watch", [None, {"turns_remaining": 2}])
def test_mvp_019_the_turn_input_carries_a_watch_only_when_the_turn_sets_one(watch):
    state = create_initial_state(USER, "s1", CALM_TEXT)
    assert "crisis_watch" not in build_turn_input(state)
    state["crisis_watch"] = watch
    assert build_turn_input(state)["crisis_watch"] == watch
