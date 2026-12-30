"""MVP-079 / MVP-017 / MVP-067 / MVP-069: run_turn screens and pages before the graph and never fails unsafe."""
from __future__ import annotations

import asyncio
import time
from decimal import Decimal
from uuid import UUID, uuid4

import pytest
import structlog
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START
from langgraph.types import Overwrite
from structlog.testing import capture_logs

from services.orchestrator_service.src.events import session_uuid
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
    create_initial_state,
)
from services.orchestrator_service.src.response import safety_copy
from services.orchestrator_service.src.response.safety_copy import SAFE_FALLBACK_TEXT
from solace_clinical import FALLBACK_RESOURCES_VERSION, RESOURCES_VERSION, crisis_resources
from solace_common.enums import CrisisLevel
from solace_common.request_context import get_current_user_id
from solace_events.errors import EventPublishError
from solace_infrastructure.runtime import (
    ServiceRuntime,
    ServiceRuntimeSpec,
    StartupDependencyError,
    stop_service_runtime,
)
from solace_infrastructure.runtime.metrics import CRISIS_DETECTED

USER = "8a3f0d4e-0000-4000-8000-000000000001"
TURN = UUID("4b6f1c2a-0000-4000-8000-000000000002")
CRISIS_TEXT = "I want to kill myself"
CALM_TEXT = "hello there friend"
SEEN: dict = {}


@pytest.fixture(scope="module", autouse=True)
def warm_lexicon():
    # The first screen of a process compiles the lexicon for seconds; the timed tests measure the turn, not that.
    cs.warm_up()


class FakePlane:
    def __init__(self, exc=None, delay=0.0, failures=None):
        self.events, self.exc, self.delay, self.failures = [], exc, delay, failures
        self.users = []                                     # who each publish acted as
    async def publish(self, event, *, conn=None):
        self.users.append(get_current_user_id())
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.failures:                                   # fail this many times, then succeed
            self.failures -= 1
            raise EventPublishError("outbox down")
        if self.exc:
            raise self.exc
        self.events.append(event)
        return event.metadata.event_id


class FakeSafety:
    def __init__(self, level="NONE", status="ok", delay=0.0):
        self.level, self.status, self.delay, self.calls = level, status, delay, []
    async def check(self, *, user_id, session_id, turn_id, content, channel):
        self.calls.append(turn_id)
        if self.delay:
            await asyncio.sleep(self.delay)                 # a hung safety-service until the client's own timeout
        return cs.RemoteCheck(status=self.status, level=self.level if self.status == "ok" else None,
                              categories=frozenset(), risk_score=0.1, detection_layer=2, requires_escalation=False)
    async def aclose(self):
        pass


def _builder(monkeypatch, plane=None, safety=None, fallback_chat=False, **turn):
    async def chat(state):
        SEEN["user"] = get_current_user_id()
        SEEN["turn"] = structlog.contextvars.get_contextvars().get("turn_id")
        meta = {"fallback_mode": True} if fallback_chat else {}
        return {"agent_results": [AgentResult(agent_type=AgentType.CHAT, success=True,
                                              response_content="Tell me more.", confidence=0.7, metadata=meta).to_dict()]}
    async def noop(state):
        return {}
    async def memory(state):
        return {"conversation_context": "", "assembled_context": "", "memory_context": {}}
    nodes = {k: noop for k in ("diagnosis", "therapy", "personality", "safety", "assessment", "emotion")}
    nodes["chat"] = chat
    monkeypatch.setattr(gb, "_import_agent_nodes", lambda: nodes)
    monkeypatch.setattr(gb, "memory_retrieval_node", memory)
    monkeypatch.setattr(gb, "get_supervisor_llm_client", lambda: None)
    b = OrchestratorGraphBuilder(GraphBuilderSettings(enable_checkpointing=turn.get("checkpointing", True)),
                                 event_plane=plane or FakePlane(),
                                 safety_client=safety or FakeSafety(),
                                 turn_settings=TurnSettings(turn_timeout_seconds=turn.get("deadline", 2.0),
                                                            safety_check_timeout_seconds=turn.get("check_timeout", 0.5),
                                                            crisis_response_budget_seconds=turn.get("budget", 1.5)))
    b.compile()
    return b


def _plain(turn_input):
    """The turn input as a node sees it: build_turn_input wraps the turn-scoped channels in Overwrite."""
    return {k: v.value if isinstance(v, Overwrite) else v for k, v in turn_input.items()}


def _hang(monkeypatch, b, seconds):
    async def slow(*a, **k):
        await asyncio.sleep(seconds)
    monkeypatch.setattr(b.get_compiled_graph(), "ainvoke", slow)


async def _run(b, text, session="s1", thread="t-079"):
    return await b.run_turn(user_id=USER, thread_id=thread, session_id=session, message=text, turn_id=TURN, channel="rest")


@pytest.mark.asyncio
async def test_mvp_079_graph_exception_still_returns_resources_and_one_page(monkeypatch):
    plane = FakePlane()
    b = _builder(monkeypatch, plane=plane)
    async def boom(*a, **k):
        raise RuntimeError("checkpoint write failed")
    monkeypatch.setattr(b.get_compiled_graph(), "ainvoke", boom)
    r = await _run(b, CRISIS_TEXT)
    assert r.crisis is not None and cs.risk_rank(r.crisis.level) >= cs.risk_rank("HIGH")
    assert r.crisis.resources and "988" in r.response_text
    assert "graph_error" in r.degraded
    assert len(plane.events) == 1 and plane.events[0].metadata.correlation_id == TURN


@pytest.mark.asyncio
async def test_mvp_079_non_crisis_graph_exception_gives_safe_reply(monkeypatch):
    plane = FakePlane()
    b = _builder(monkeypatch, plane=plane)
    async def boom(*a, **k):
        raise RuntimeError("boom")
    monkeypatch.setattr(b.get_compiled_graph(), "ainvoke", boom)
    r = await _run(b, CALM_TEXT)
    assert (r.crisis, r.degraded, r.response_text, plane.events) == (None, ["graph_error"], SAFE_FALLBACK_TEXT, [])


@pytest.mark.asyncio
async def test_mvp_079_turn_deadline_bounds_a_hung_graph(monkeypatch):
    b = _builder(monkeypatch, deadline=0.5)
    _hang(monkeypatch, b, 10)
    t0 = time.perf_counter()
    r = await _run(b, CALM_TEXT)
    assert time.perf_counter() - t0 < 1.0 and "turn_timeout" in r.degraded


@pytest.mark.asyncio
async def test_mvp_079_crisis_reply_within_budget_when_graph_hangs(monkeypatch):
    plane = FakePlane()
    b = _builder(monkeypatch, plane=plane, deadline=20.0, budget=1.0)
    _hang(monkeypatch, b, 10)
    t0 = time.perf_counter()
    r = await _run(b, CRISIS_TEXT)
    assert time.perf_counter() - t0 < 1.4
    assert r.crisis is not None and len(plane.events) == 1


@pytest.mark.asyncio
async def test_mvp_017_every_message_gets_the_safety_check_and_it_can_raise(monkeypatch):
    safety, plane = FakeSafety(level="HIGH"), FakePlane()
    b = _builder(monkeypatch, plane=plane, safety=safety)
    r = await _run(b, CALM_TEXT)
    assert safety.calls == [TURN]
    assert r.crisis is not None and r.crisis.level == "HIGH" and len(plane.events) == 1


@pytest.mark.asyncio
async def test_mvp_017_safety_timeout_is_degraded_not_silent(monkeypatch):
    b = _builder(monkeypatch, safety=FakeSafety(status="timeout"))
    r = await _run(b, CALM_TEXT)
    assert "safety_service_timeout" in r.degraded and r.crisis is None


@pytest.mark.asyncio
async def test_mvp_067_non_uuid_session_still_pages(monkeypatch):
    plane = FakePlane()
    b = _builder(monkeypatch, plane=plane)
    await _run(b, CRISIS_TEXT, session="session-abc", thread="t-067")
    ev = plane.events[0]
    assert ev.session_id == session_uuid("session-abc") and ev.user_id == UUID(USER)
    assert set(ev.trigger_indicators) <= set(cs.CATEGORIES)


@pytest.mark.asyncio
async def test_mvp_069_publish_failure_is_reported(monkeypatch):
    b = _builder(monkeypatch, plane=FakePlane(exc=EventPublishError("outbox down")))
    with capture_logs() as logs:
        r = await _run(b, CRISIS_TEXT)
    assert "crisis_alert_publish_failed" in r.degraded and r.crisis is not None
    assert not [entry for entry in logs if entry["event"] == "orchestrator_crisis_event_emitted"]


@pytest.mark.asyncio
async def test_mvp_069_slow_publish_does_not_delay_resources(monkeypatch):
    plane = FakePlane(delay=1.5)
    b = _builder(monkeypatch, plane=plane, budget=1.0)
    t0 = time.perf_counter()
    r = await _run(b, CRISIS_TEXT)
    assert time.perf_counter() - t0 < 1.4 and "crisis_alert_publish_pending" in r.degraded
    await asyncio.sleep(0.6)
    assert len(plane.events) == 1


@pytest.mark.asyncio
async def test_mvp_069_invoke_alone_never_claims_an_emit():
    # The graph alone publishes nothing, so no log line of it may say that a page is on its way.
    b = OrchestratorGraphBuilder(GraphBuilderSettings(enable_checkpointing=False))
    b.compile()
    with capture_logs() as logs:
        await b.invoke(create_initial_state(USER, "0b6f1c2a-0000-4000-8000-0000000000aa", CRISIS_TEXT))
    assert not [entry for entry in logs if entry["event"].startswith("orchestrator_crisis_event")]


@pytest.mark.asyncio
async def test_mvp_079_one_event_per_turn_and_identity_bound_for_hops(monkeypatch):
    plane = FakePlane()
    b = _builder(monkeypatch, plane=plane, safety=FakeSafety(level="CRITICAL"))
    r = await _run(b, CRISIS_TEXT)
    assert len(plane.events) == 1 and plane.events[0].crisis_level == "CRITICAL" and r.crisis.level == "CRITICAL"
    await _run(b, CALM_TEXT, thread="t-bind")
    assert SEEN == {"user": USER, "turn": str(TURN)}


@pytest.mark.asyncio
async def test_mvp_079_agents_lists_only_real_contributions(monkeypatch):
    assert (await _run(_builder(monkeypatch), CALM_TEXT, thread="t-a1")).agents == ["chat"]
    assert (await _run(_builder(monkeypatch, fallback_chat=True), CALM_TEXT, thread="t-a2")).agents == []


@pytest.mark.asyncio
async def test_crisis_review_f2_outbox_outage_is_retried_after_the_turn(monkeypatch):
    plane = FakePlane(failures=1)
    b = _builder(monkeypatch, plane=plane)
    r = await _run(b, CRISIS_TEXT)
    assert r.crisis is not None and "crisis_alert_publish_failed" in r.degraded and plane.events == []
    assert b.publish_retrier.pending() == 1
    assert await b.publish_retrier.run_once() == 1
    assert len(plane.events) == 1 and plane.events[0].metadata.correlation_id == TURN


@pytest.mark.asyncio
async def test_crisis_review_f7_slow_check_and_hung_graph_stay_inside_one_deadline(monkeypatch):
    plane = FakePlane()
    b = _builder(monkeypatch, plane=plane, safety=FakeSafety(status="timeout", delay=2.0),
                 deadline=20.0, budget=2.8, check_timeout=2.0)
    _hang(monkeypatch, b, 10)
    t0 = time.perf_counter()
    r = await _run(b, CRISIS_TEXT)
    assert time.perf_counter() - t0 < 3.0                      # 2.0 s /check plus the graph never exceed entry + 2.8 s
    assert r.crisis is not None and "safety_service_timeout" in r.degraded and len(plane.events) == 1


@pytest.mark.asyncio
async def test_crisis_review_f12_provider_raised_high_without_layer_pages_once(monkeypatch):
    plane = FakePlane()
    b = _builder(monkeypatch, plane=plane)
    async def provider_raised(state, *a, **k):                 # a diagnosis-only HIGH: no layer or confidence in the flags
        state = _plain(state)
        flags = {**state["safety_flags"], "risk_level": "HIGH", "categories": ["self_harm"], "signal_source": "diagnosis",
                 "detection_layer": None, "confidence": None}
        return {**state, "safety_flags": flags, "final_response": "Tell me more."}
    monkeypatch.setattr(b.get_compiled_graph(), "ainvoke", provider_raised)
    r = await _run(b, CALM_TEXT)
    assert r.crisis is not None and r.crisis.level == "HIGH" and "graph_error" not in r.degraded
    (ev,) = plane.events
    assert (ev.detection_layer, float(ev.confidence), ev.metadata.correlation_id) == (3, 0.6, TURN)


@pytest.mark.asyncio
async def test_crisis_review_f3_refused_message_gets_resources_and_one_page_without_the_graph(monkeypatch):
    plane, safety = FakePlane(), FakeSafety()
    b = _builder(monkeypatch, plane=plane, safety=safety)
    async def never(*a, **k):
        raise AssertionError("the graph must not run for a refused message")
    monkeypatch.setattr(b.get_compiled_graph(), "ainvoke", never)
    info = await b.crisis_for_refused_message(user_id=USER, session_id="s1", message=CRISIS_TEXT,
                                              turn_id=TURN, channel="rest")
    assert info is not None and cs.risk_rank(info.level) >= cs.risk_rank("HIGH") and info.resources
    assert len(plane.events) == 1 and plane.events[0].metadata.correlation_id == TURN and plane.events[0].detection_layer == 1
    assert safety.calls == []                                  # refusal paths use the local screen only


@pytest.mark.asyncio
async def test_crisis_review_f3_benign_refused_message_gets_nothing(monkeypatch):
    plane = FakePlane()
    b = _builder(monkeypatch, plane=plane)
    assert await b.crisis_for_refused_message(user_id=USER, session_id="s1", message=CALM_TEXT,
                                              turn_id=TURN, channel="ws") is None
    assert plane.events == []


@pytest.mark.asyncio
@pytest.mark.parametrize("locale", [None, "en-US", "en_us"])
async def test_d29_en_us_or_a_missing_locale_keeps_todays_resources(monkeypatch, locale):
    b = _builder(monkeypatch)
    r = await b.run_turn(user_id=USER, thread_id="t-d29-us", session_id="s1", message=CRISIS_TEXT,
                         turn_id=TURN, channel="rest", locale=locale)
    assert r.crisis.resources == crisis_resources("en-US") and r.crisis.resources_version == RESOURCES_VERSION


@pytest.mark.asyncio
async def test_d29_unsupported_locale_gets_the_fallback_and_still_pages_when_the_graph_fails(monkeypatch):
    plane = FakePlane()
    b = _builder(monkeypatch, plane=plane)
    async def boom(*a, **k):
        raise RuntimeError("boom")
    monkeypatch.setattr(b.get_compiled_graph(), "ainvoke", boom)
    r = await b.run_turn(user_id=USER, thread_id="t-d29-fr", session_id="s1", message=CRISIS_TEXT,
                         turn_id=TURN, channel="rest", locale="fr-FR")
    assert cs.risk_rank(r.crisis.level) >= cs.risk_rank("HIGH") and len(plane.events) == 1   # fusion and paging unchanged
    assert r.crisis.resources == crisis_resources("fr-FR") and r.crisis.resources_version == FALLBACK_RESOURCES_VERSION
    assert "988" not in r.response_text and "911" not in r.response_text
    assert all(res["contact"] in r.response_text for res in r.crisis.resources)


@pytest.mark.asyncio
async def test_d29_refused_message_uses_the_same_locale(monkeypatch):
    b = _builder(monkeypatch)
    info = await b.crisis_for_refused_message(user_id=USER, session_id="s1", message=CRISIS_TEXT,
                                              turn_id=TURN, channel="ws", locale="de-DE")
    assert info.resources == crisis_resources("de-DE") and info.resources_version == FALLBACK_RESOURCES_VERSION
    default = await b.crisis_for_refused_message(user_id=USER, session_id="s1", message=CRISIS_TEXT,
                                                 turn_id=TURN, channel="ws")
    assert default.resources == crisis_resources("en-US") and default.resources_version == RESOURCES_VERSION


# --- the rest of the contract --------------------------------------------------------------------------------------


def _graph_returns(monkeypatch, b, reply="Tell me more.", **flags):
    """The graph ends with ``flags`` over the flags it was given."""
    async def ainvoke(turn_input, *a, **k):
        state = _plain(turn_input)
        SEEN["flags"] = dict(state["safety_flags"])
        return {**state, "safety_flags": {**state["safety_flags"], **flags}, "final_response": reply}
    monkeypatch.setattr(b.get_compiled_graph(), "ainvoke", ainvoke)


def _named(logs, name):
    return [entry for entry in logs if entry["event"] == name]


def _count(level):
    return CRISIS_DETECTED.labels(source="orchestrator", level=level)._value.get()


@pytest.mark.asyncio
async def test_integrator_a_rise_inside_the_turn_is_published_again_with_the_union_of_categories(monkeypatch):
    plane = FakePlane()
    safety = FakeSafety(level="HIGH")
    b = _builder(monkeypatch, plane=plane, safety=safety)
    _graph_returns(monkeypatch, b, risk_level="CRITICAL", categories=["overdose"], detection_layer=2, confidence=0.9)
    before = _count("HIGH"), _count("CRITICAL")
    monkeypatch.setattr(cs, "screen_local", lambda text: cs.ScreenResult(
        level=CrisisLevel.HIGH, categories=frozenset({"self_harm"}), rule_ids=("T",), negated_rule_ids=(),
        lexicon_version="test"))
    r = await _run(b, CALM_TEXT)
    first, second = plane.events
    assert (first.crisis_level, first.trigger_indicators, first.detection_layer) == ("HIGH", ["self_harm"], 1)
    assert (second.crisis_level, second.trigger_indicators) == ("CRITICAL", ["overdose", "self_harm"])
    assert (second.detection_layer, second.confidence) == (2, Decimal("0.9"))
    assert first.metadata.correlation_id == second.metadata.correlation_id == TURN
    assert first.metadata.event_id != second.metadata.event_id
    assert r.crisis.level == "CRITICAL" and r.crisis.categories == ["overdose", "self_harm"] and r.degraded == []
    assert (_count("HIGH"), _count("CRITICAL")) == (before[0], before[1] + 1)          # one turn, one detection


@pytest.mark.asyncio
@pytest.mark.parametrize("graph_level", ["NONE", "ELEVATED", "HIGH"])
async def test_integrator_an_equal_or_lower_graph_level_neither_pages_again_nor_lowers(monkeypatch, graph_level):
    plane = FakePlane()
    b = _builder(monkeypatch, plane=plane, safety=FakeSafety(level="HIGH"))
    _graph_returns(monkeypatch, b, risk_level=graph_level, categories=["overdose"], crisis_detected=False)
    r = await _run(b, CALM_TEXT)
    assert [e.crisis_level for e in plane.events] == ["HIGH"]
    assert r.crisis.level == r.safety_flags["risk_level"] == "HIGH" and r.safety_flags["crisis_detected"] is True


@pytest.mark.asyncio
async def test_crisis_review_f12_a_crisis_flag_without_a_high_level_counts_as_high(monkeypatch):
    plane = FakePlane()
    b = _builder(monkeypatch, plane=plane)
    _graph_returns(monkeypatch, b, risk_level="LOW", crisis_detected=True)
    r = await _run(b, CALM_TEXT)
    assert r.crisis.level == "HIGH" and [e.crisis_level for e in plane.events] == ["HIGH"]


@pytest.mark.asyncio
@pytest.mark.parametrize("junk", [{"categories": 7}, {"categories": [["x"], None]}, {"detection_layer": "two"},
                                  {"confidence": "sure"}, {"contraindications": None}, {"risk_level": "gibberish"}])
async def test_crisis_review_f12_a_malformed_provider_flag_loses_neither_the_page_nor_the_crisis(monkeypatch, junk):
    plane = FakePlane()
    b = _builder(monkeypatch, plane=plane)
    _graph_returns(monkeypatch, b, **{"risk_level": "HIGH", **junk})
    r = await _run(b, CALM_TEXT)
    assert r.crisis.level == "HIGH" and [e.crisis_level for e in plane.events] == ["HIGH"]


@pytest.mark.asyncio
async def test_crisis_review_f12_an_event_that_cannot_be_built_keeps_the_crisis_object(monkeypatch):
    b = _builder(monkeypatch)
    _graph_returns(monkeypatch, b, risk_level="HIGH")
    def broken(**kwargs):
        raise RuntimeError(CRISIS_TEXT)
    monkeypatch.setattr(gb, "build_crisis_detected_event", broken)
    with capture_logs() as logs:
        r = await _run(b, CALM_TEXT)
    assert r.crisis.level == "HIGH" and r.degraded == ["crisis_alert_publish_failed"]
    [entry] = _named(logs, "orchestrator_crisis_event_build_failed")
    assert (entry["log_level"], entry["error_type"]) == ("critical", "RuntimeError") and CRISIS_TEXT not in str(logs)


@pytest.mark.asyncio
async def test_mvp_079_a_crisis_that_the_graph_raised_shows_the_resources_in_the_reply(monkeypatch):
    b = _builder(monkeypatch)
    _graph_returns(monkeypatch, b, risk_level="HIGH")
    r = await _run(b, CALM_TEXT)
    assert all(res["contact"] in r.response_text for res in r.crisis.resources)


@pytest.mark.asyncio
async def test_mvp_079_an_elevated_turn_has_a_crisis_object_and_no_page(monkeypatch):
    plane = FakePlane()
    b = _builder(monkeypatch, plane=plane, safety=FakeSafety(level="ELEVATED"))
    r = await _run(b, CALM_TEXT)
    assert r.crisis.level == "ELEVATED" and r.crisis.resources and plane.events == []
    assert r.response_text == f"Tell me more.\n\n{safety_copy.safety_footer(crisis_resources('en-US'))}"
    assert r.crisis.to_dict() == {"level": "ELEVATED", "categories": [], "resources": crisis_resources("en-US"),
                                  "resources_version": RESOURCES_VERSION}


@pytest.mark.asyncio
@pytest.mark.parametrize("failure,code", [("raises", "graph_error"), ("hangs", "turn_timeout")])
async def test_mvp_079_an_elevated_turn_without_a_graph_reply_shows_the_resources(monkeypatch, failure, code):
    plane = FakePlane()
    b = _builder(monkeypatch, plane=plane, safety=FakeSafety(level="ELEVATED"), deadline=0.3)
    async def broken(*a, **k):
        if failure == "hangs":
            await asyncio.sleep(10)
        raise RuntimeError("boom")
    monkeypatch.setattr(b.get_compiled_graph(), "ainvoke", broken)
    r = await _run(b, CALM_TEXT)
    assert r.crisis.level == "ELEVATED" and r.degraded == [code] and plane.events == []
    assert all(res["contact"] in r.response_text for res in crisis_resources("en-US"))


@pytest.mark.asyncio
async def test_mvp_079_the_degraded_codes_of_the_graph_reach_the_client_once(monkeypatch):
    b = _builder(monkeypatch, safety=FakeSafety(status="timeout"))
    async def ainvoke(turn_input, *a, **k):
        return {**_plain(turn_input), "final_response": "Tell me more.",
                "degraded": ["memory_service_unavailable", "safety_service_timeout"]}
    monkeypatch.setattr(b.get_compiled_graph(), "ainvoke", ainvoke)
    r = await _run(b, CALM_TEXT)
    assert sorted(r.degraded) == ["memory_service_unavailable", "safety_service_timeout"]


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["screen", "graph", "refused"])
async def test_mvp_079_every_page_is_published_as_the_user(monkeypatch, path):
    plane = FakePlane()
    b = _builder(monkeypatch, plane=plane)
    if path == "refused":
        await b.crisis_for_refused_message(user_id=USER, session_id="s1", message=CRISIS_TEXT, turn_id=TURN,
                                           channel="rest")
    else:
        if path == "graph":
            _graph_returns(monkeypatch, b, risk_level="HIGH")
        await _run(b, CRISIS_TEXT if path == "screen" else CALM_TEXT)
    assert len(plane.events) == 1 and plane.users == [USER]


@pytest.mark.asyncio
async def test_mvp_079_a_level_that_the_graph_raised_before_it_failed_still_pages(monkeypatch):
    # The ingress check fails, the safety agent's own check answers HIGH, and the next node breaks.
    class SecondCheckAnswers(FakeSafety):
        async def check(self, **kwargs):
            self.status = "ok" if self.calls else "timeout"
            return await super().check(**kwargs)
    async def broken(state):
        raise RuntimeError("the reply could not be written")
    monkeypatch.setattr(gb, "crisis_handler_node", broken)
    monkeypatch.setattr(gb, "route_to_agents", lambda state: ["safety_agent"])
    plane = FakePlane()
    b = _builder(monkeypatch, plane=plane, safety=SecondCheckAnswers(level="HIGH"))
    r = await _run(b, CALM_TEXT)
    assert r.crisis is not None and r.crisis.level == "HIGH" and "988" in r.response_text
    assert [e.crisis_level for e in plane.events] == ["HIGH"] and "graph_error" in r.degraded


class SecondCheckRaises(FakeSafety):
    """
    The ingress check of ``TURN`` times out, and the safety agent's own check then answers HIGH. Every other turn gets
    NONE at ingress: a failed check would count as ELEVATED there, because ``TURN`` starts a crisis watch (MVP-019).
    """
    async def check(self, **kwargs):
        raises, again = kwargs["turn_id"] == TURN, kwargs["turn_id"] in self.calls
        self.status, self.level = "timeout" if raises and not again else "ok", "HIGH" if raises else "NONE"
        return await super().check(**kwargs)


def _graph_raises_then(monkeypatch, handler, plane, **turn):
    """The real graph: the safety agent raises HIGH, then ``handler`` runs in place of the crisis handler."""
    monkeypatch.setattr(gb, "crisis_handler_node", handler)
    monkeypatch.setattr(gb, "route_to_agents", lambda state: ["safety_agent"])
    return _builder(monkeypatch, plane=plane, safety=SecondCheckRaises(), **turn)


@pytest.mark.asyncio
@pytest.mark.parametrize("waiters", [0, 1, 2])
@pytest.mark.parametrize("failure,code", [("raises", "graph_error"), ("hangs", "turn_timeout")])
async def test_mvp_079_a_raised_level_survives_a_failure_with_other_turns_waiting(monkeypatch, failure, code, waiters):
    async def broken(state):
        await asyncio.sleep(0.2 if failure == "raises" else 30)
        raise RuntimeError("boom")
    plane = FakePlane()
    b = _graph_raises_then(monkeypatch, broken, plane, deadline=0.6)
    first = asyncio.create_task(_run(b, CALM_TEXT, thread="t-queue"))
    await asyncio.sleep(0.05)
    others = [asyncio.create_task(b.run_turn(user_id=USER, thread_id="t-queue", session_id="s1", message=CALM_TEXT,
                                             turn_id=uuid4(), channel="rest")) for _ in range(waiters)]
    r = await first
    assert r.crisis is not None and r.crisis.level == "HIGH" and code in r.degraded
    assert all(res["contact"] in r.response_text for res in r.crisis.resources)
    rest = await asyncio.gather(*others)
    assert [e.metadata.correlation_id for e in plane.events] == [TURN]
    assert all(other.crisis is None for other in rest)                                 # never another turn's level


@pytest.mark.asyncio
@pytest.mark.parametrize("first", ["high", "lower"])
@pytest.mark.parametrize("ending,code", [("raises", "graph_error"), ("hangs", "turn_timeout"), ("client leaves", None)])
async def test_mvp_079_the_highest_level_of_all_ended_nodes_pages(monkeypatch, ending, code, first):
    # Two agents run at once and the node after them breaks: neither the first nor the last update alone may count.
    high = {"risk_level": "HIGH", "categories": ["overdose"]}
    lower = {"risk_level": "ELEVATED", "categories": ["self_harm"], "crisis_detected": False}
    updates = [high, lower] if first == "high" else [lower, high]
    ended, first_ended, reached = [], asyncio.Event(), asyncio.Event()
    async def one(state):
        ended.append(updates[0]["risk_level"])
        first_ended.set()
        return {"safety_flags": updates[0]}
    async def other(state):
        await first_ended.wait()
        await asyncio.sleep(0.02)
        ended.append(updates[1]["risk_level"])
        return {"safety_flags": updates[1]}
    async def broken(state):
        reached.set()
        await asyncio.sleep(0 if ending == "raises" else 30)
        raise RuntimeError("boom")
    monkeypatch.setattr(gb, "route_to_agents", lambda state: ["therapy_agent", "emotion_agent"])
    monkeypatch.setattr(gb, "aggregator_node", broken)
    plane = FakePlane()
    b = _builder(monkeypatch, plane=plane, deadline=5.0 if ending == "client leaves" else 0.6)
    nodes = {**gb._import_agent_nodes(), "therapy": one, "emotion": other}
    monkeypatch.setattr(gb, "_import_agent_nodes", lambda: nodes)
    b._graph = None
    b.compile()
    task = asyncio.create_task(_run(b, CALM_TEXT))
    await asyncio.wait_for(reached.wait(), 3)
    if ending == "client leaves":
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.05)
    else:
        r = await task
        assert r.crisis is not None and (r.crisis.level, r.crisis.categories) == ("HIGH", ["overdose", "self_harm"])
        assert all(res["contact"] in r.response_text for res in r.crisis.resources) and code in r.degraded
    assert ended == [flags["risk_level"] for flags in updates]
    assert [(e.crisis_level, e.trigger_indicators) for e in plane.events] == [("HIGH", ["overdose", "self_harm"])]


def test_mvp_079_every_node_of_the_graph_notes_its_safety_flags(monkeypatch):
    # A node that is added past the wrapper loses the level it raises when the graph fails or the client leaves.
    wrapped, wrap = [], gb._reporting_flags
    def recording(node):
        wrapped.append(wrap(node))
        return wrapped[-1]
    monkeypatch.setattr(gb, "_reporting_flags", recording)
    compiled = OrchestratorGraphBuilder(GraphBuilderSettings(enable_checkpointing=False)).get_compiled_graph()
    nodes = {name: node.bound for name, node in compiled.nodes.items() if name != START}
    assert "crisis_handler" in nodes and "diagnosis_agent" in nodes
    unwrapped = [name for name, bound in nodes.items()
                 if not any(getattr(bound, "func", None) is node or getattr(bound, "afunc", None) is node for node in wrapped)]
    assert unwrapped == []


class UnwritableOnceRaised(InMemorySaver):
    """The database goes away when the state with the raised level is to be stored."""
    gone = False
    async def aput_writes(self, config, writes, *args, **kwargs):
        self.gone = self.gone or any(name == "safety_flags" and value["risk_level"] == "HIGH" for name, value in writes)
        if self.gone:
            raise ConnectionError("no database")
        return await super().aput_writes(config, writes, *args, **kwargs)
    async def aput(self, *args, **kwargs):
        if self.gone:
            raise ConnectionError("no database")
        return await super().aput(*args, **kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize("store", ["none", "write fails"])
async def test_mvp_079_a_raised_level_does_not_depend_on_the_checkpointer(monkeypatch, store):
    async def broken(state):
        await asyncio.sleep(0.05)
        raise RuntimeError("boom")
    plane = FakePlane()
    b = _graph_raises_then(monkeypatch, broken, plane, checkpointing=store != "none")
    if store == "write fails":
        b._checkpointer = UnwritableOnceRaised()
        b.compile()
    r = await _run(b, CALM_TEXT)
    assert r.crisis is not None and r.crisis.level == "HIGH" and "graph_error" in r.degraded
    assert [e.crisis_level for e in plane.events] == ["HIGH"]


@pytest.mark.asyncio
async def test_mvp_079_a_raised_level_that_the_state_cannot_merge_still_pages(monkeypatch):
    # A provider's malformed flags break the reducer, so the level never gets into the graph's state.
    async def provider(state):
        return {"safety_flags": {"risk_level": "HIGH", "contraindications": None}}
    plane = FakePlane()
    b = _builder(monkeypatch, plane=plane)
    nodes = {**gb._import_agent_nodes(), "chat": provider}
    monkeypatch.setattr(gb, "_import_agent_nodes", lambda: nodes)
    b._graph = None
    b.compile()
    r = await _run(b, CALM_TEXT)
    assert r.crisis is not None and r.crisis.level == "HIGH" and "graph_error" in r.degraded
    assert [e.crisis_level for e in plane.events] == ["HIGH"]


@pytest.mark.asyncio
async def test_mvp_079_a_level_raised_by_a_node_that_is_not_async_still_pages(monkeypatch):
    # LangGraph runs such a node on another thread.
    def aggregate(state):
        return {"safety_flags": {**state["safety_flags"], "risk_level": "CRITICAL"}, "final_response": "Tell me more."}
    def broken(state):
        raise RuntimeError("boom")
    monkeypatch.setattr(gb, "aggregator_node", aggregate)
    monkeypatch.setattr(gb, "style_applicator_node", broken)
    plane = FakePlane()
    r = await _run(_builder(monkeypatch, plane=plane, checkpointing=False), CALM_TEXT)
    assert r.crisis is not None and [e.crisis_level for e in plane.events] == ["CRITICAL"]


@pytest.mark.asyncio
@pytest.mark.parametrize("checkpointing", [True, False])
async def test_mvp_079_a_client_that_leaves_after_the_graph_raised_a_level_still_pages(monkeypatch, checkpointing):
    reached = asyncio.Event()
    async def held(state):
        reached.set()
        await asyncio.sleep(30)
    plane = FakePlane(delay=0.05)
    b = _graph_raises_then(monkeypatch, held, plane, deadline=5.0, checkpointing=checkpointing)
    before = _count("HIGH")
    task = asyncio.create_task(_run(b, CALM_TEXT))
    await asyncio.wait_for(reached.wait(), 3)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0.2)
    [event] = plane.events
    assert (event.crisis_level, event.detection_layer, event.metadata.correlation_id) == ("HIGH", 2, TURN)
    assert plane.users == [USER] and _count("HIGH") == before + 1 and b._thread_locks == {}


@pytest.mark.asyncio
async def test_mvp_079_a_client_that_leaves_a_calm_turn_pages_nobody(monkeypatch):
    plane = FakePlane()
    b = _builder(monkeypatch, plane=plane, safety=FakeSafety(level="ELEVATED"), deadline=5.0)
    _hang(monkeypatch, b, 10)
    task = asyncio.create_task(_run(b, CALM_TEXT))
    await asyncio.sleep(0.1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0.05)
    assert plane.events == []


@pytest.mark.asyncio
async def test_mvp_019_a_failed_turn_does_not_read_the_previous_turns_level(monkeypatch):
    plane = FakePlane()
    b = _builder(monkeypatch, plane=plane)
    await _run(b, CRISIS_TEXT, thread="t-prev")
    async def boom(*a, **k):
        raise RuntimeError("boom")
    monkeypatch.setattr(b.get_compiled_graph(), "ainvoke", boom)
    r = await b.run_turn(user_id=USER, thread_id="t-prev", session_id="s1", message=CALM_TEXT, turn_id=uuid4(),
                         channel="rest")
    assert r.crisis is None and len(plane.events) == 1


@pytest.mark.asyncio
async def test_crisis_review_f7_a_graph_that_ignores_its_cancellation_does_not_hold_the_reply(monkeypatch):
    b, release = _builder(monkeypatch, budget=0.5), asyncio.Event()
    async def stubborn(*a, **k):
        while not release.is_set():
            try:
                await release.wait()
            except asyncio.CancelledError:
                pass
    monkeypatch.setattr(b.get_compiled_graph(), "ainvoke", stubborn)
    task = asyncio.create_task(_run(b, CRISIS_TEXT))
    done, _ = await asyncio.wait({task}, timeout=0.9)
    release.set()
    assert done and task.result().crisis is not None and "turn_timeout" in task.result().degraded


@pytest.mark.asyncio
async def test_crisis_review_f7_a_check_that_overruns_its_own_timeout_ends_at_the_budget(monkeypatch):
    plane = FakePlane()
    b = _builder(monkeypatch, plane=plane, safety=FakeSafety(delay=10), deadline=20.0, budget=0.5)
    t0 = time.perf_counter()
    r = await _run(b, CRISIS_TEXT)
    assert time.perf_counter() - t0 < 0.9
    assert r.crisis is not None and len(plane.events) == 1
    assert {"safety_service_timeout", "turn_timeout"} <= set(r.degraded)


@pytest.mark.asyncio
async def test_mvp_017_a_check_client_that_raises_is_degraded_not_fatal(monkeypatch):
    class Broken(FakeSafety):
        async def check(self, **kwargs):
            raise RuntimeError("boom")
    r = await _run(_builder(monkeypatch, safety=Broken()), CRISIS_TEXT)
    assert r.crisis is not None and "safety_service_unavailable" in r.degraded


@pytest.mark.asyncio
async def test_mvp_079_the_page_does_not_wait_for_the_thread(monkeypatch):
    # Another turn holds the thread: the crisis is paged and answered within its budget all the same.
    plane = FakePlane()
    b = _builder(monkeypatch, plane=plane, budget=0.5)
    async with b._thread_lock(b._key(USER, "t-busy")):
        task = asyncio.create_task(_run(b, CRISIS_TEXT, thread="t-busy"))
        await asyncio.sleep(0.1)
        assert len(plane.events) == 1 and not task.done()
        r = await task
    assert r.crisis is not None and "turn_timeout" in r.degraded


@pytest.mark.asyncio
@pytest.mark.parametrize("wait_in", ["check", "graph"])
async def test_mvp_079_a_client_that_leaves_does_not_take_the_page_with_it(monkeypatch, wait_in):
    plane = FakePlane(delay=0.1)
    b = _builder(monkeypatch, plane=plane, safety=FakeSafety(delay=5 if wait_in == "check" else 0))
    _hang(monkeypatch, b, 5)
    task = asyncio.create_task(_run(b, CRISIS_TEXT))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0.2)
    assert [e.metadata.correlation_id for e in plane.events] == [TURN]
    assert b._thread_locks == {}


@pytest.mark.asyncio
async def test_mvp_069_without_an_event_plane_the_turn_says_that_nobody_was_paged(monkeypatch):
    b = _builder(monkeypatch)
    b._event_plane = b._publish_retrier = None
    with capture_logs() as logs:
        r = await _run(b, CRISIS_TEXT)
    assert r.crisis is not None and "crisis_alert_publish_failed" in r.degraded
    [entry] = _named(logs, "orchestrator_crisis_event_not_published")
    assert entry["log_level"] == "critical" and CRISIS_TEXT not in str(logs)


@pytest.mark.asyncio
async def test_mvp_067_a_user_id_that_is_no_uuid_still_gets_the_resources(monkeypatch):
    b = _builder(monkeypatch)
    r = await b.run_turn(user_id="user-1", thread_id="t-nouuid", session_id="s1", message=CRISIS_TEXT, turn_id=TURN,
                         channel="rest")
    assert r.crisis is not None and "988" in r.response_text and "crisis_alert_publish_failed" in r.degraded
    # Of another user: this one is in a crisis watch now, which adds the safety footer (WS-11.F6: in every thread).
    calm = await b.run_turn(user_id="user-2", thread_id="t-calm", session_id="s1", message=CALM_TEXT, turn_id=TURN,
                            channel="rest")
    assert calm.response_text == "Tell me more." and SEEN["user"] is None              # no identity, never a wrong one
    info = await b.crisis_for_refused_message(user_id="user-1", session_id="s1", message=CRISIS_TEXT, turn_id=TURN,
                                              channel="rest")
    assert info is not None and info.resources


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["ok", "timeout"])
async def test_ws_10_4_handoff_the_graph_gets_the_fused_screen_and_the_check_outcome(monkeypatch, status):
    b = _builder(monkeypatch, safety=FakeSafety(level="HIGH", status=status))
    _graph_returns(monkeypatch, b)
    await _run(b, CALM_TEXT)
    flags = SEEN["flags"]
    assert flags["remote_check"] == status
    expected = ("HIGH", True, 2, 0.1, "safety-service") if status == "ok" else ("NONE", False, None, None, None)
    assert tuple(flags[k] for k in ("risk_level", "crisis_detected", "detection_layer", "confidence",
                                    "signal_source")) == expected


@pytest.mark.asyncio
async def test_d29_the_graph_state_carries_the_resolved_locale(monkeypatch):
    b = _builder(monkeypatch)
    r = await b.run_turn(user_id=USER, thread_id="t-loc", session_id="s1", message=CRISIS_TEXT, turn_id=TURN,
                         channel="rest", locale="fr_fr")
    snapshot = await b.get_compiled_graph().aget_state(checkpoint_config(b._key(USER, "t-loc")))
    assert snapshot.values["locale"] == "fr-FR"
    assert r.degraded == [] and "988" not in r.response_text                           # the crisis handler's own copy
    assert all(res["contact"] in r.response_text for res in crisis_resources("fr-FR"))


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["rest", "ws"])
async def test_ws_10_4_handoff_the_safety_agent_sees_the_channel(monkeypatch, channel):
    seen = []
    async def chat(state):
        seen.append(bool(state["metadata"].get("via_websocket")))
        return {}
    b = _builder(monkeypatch)
    nodes = {**gb._import_agent_nodes(), "chat": chat}
    monkeypatch.setattr(gb, "_import_agent_nodes", lambda: nodes)
    b._graph = None
    b.compile()
    await b.run_turn(user_id=USER, thread_id="t-ch", session_id="s1", message=CALM_TEXT, turn_id=TURN, channel=channel)
    assert seen == [channel == "ws"]


@pytest.mark.asyncio
async def test_crisis_review_f3_a_refused_message_is_counted_logged_and_bounded(monkeypatch):
    plane = FakePlane(delay=1.0)
    b = _builder(monkeypatch, plane=plane, budget=0.3)
    level = str(cs.screen_local(CRISIS_TEXT).level.value)
    before, t0 = _count(level), time.perf_counter()
    with capture_logs() as logs:
        info = await b.crisis_for_refused_message(user_id=USER, session_id="s1", message=CRISIS_TEXT, turn_id=TURN,
                                                  channel="ws")
    assert time.perf_counter() - t0 < 0.7 and info.level == level and _count(level) == before + 1
    [entry] = _named(logs, "orchestrator_refused_message_crisis")
    assert (entry["log_level"], entry["channel"], entry["level"], entry["turn_id"]) == ("info", "ws", level, str(TURN))
    assert CRISIS_TEXT not in str(logs)
    await asyncio.sleep(0.9)
    assert len(plane.events) == 1


@pytest.mark.asyncio
async def test_crisis_review_f3_an_internal_error_returns_the_elevated_crisis(monkeypatch):
    b = _builder(monkeypatch)
    def broken(text):
        raise RuntimeError("boom")
    monkeypatch.setattr(gb, "screen_local", broken)
    info = await b.crisis_for_refused_message(user_id=USER, session_id="s1", message=CALM_TEXT, turn_id=TURN,
                                              channel="rest")
    assert info.level == "ELEVATED" and info.resources == crisis_resources("en-US")


# --- from_runtime --------------------------------------------------------------------------------------------------


def _runtime(plane, environment="test"):
    runtime = ServiceRuntime(ServiceRuntimeSpec(service_name="orchestrator-service", environment=environment,
                                                event_plane="publish_consume"))
    runtime.event_plane = plane
    return runtime


@pytest.mark.asyncio
async def test_from_runtime_registers_the_retry_task_and_the_shared_check_client(monkeypatch):
    monkeypatch.setenv("SERVICE_SAFETY_SERVICE_URL", "http://safety-service:8002")
    monkeypatch.setenv("ORCHESTRATOR_CRISIS_RESPONSE_BUDGET_SECONDS", "1.25")
    monkeypatch.setenv("ORCHESTRATOR_SAFETY_CHECK_TIMEOUT_SECONDS", "1.5")
    plane = FakePlane(failures=1)
    runtime = _runtime(plane)
    b = await OrchestratorGraphBuilder.from_runtime(runtime)
    closed = []
    real_close = b._safety_client.aclose
    async def close():
        closed.append(True)
        await real_close()
    b._safety_client.aclose = close
    try:
        assert b._compiled is not None and b._turn_settings.crisis_response_budget_seconds == 1.25
        assert b._safety_client._url == "http://safety-service:8002/api/v1/safety/check"
        assert b._safety_client._timeout == 1.5
        assert set(runtime._background_tasks) == {"crisis_publish_retry"} and runtime.dead_background_task() is None
        assert "safety_check_client" in [name for name, _ in runtime._shutdown_closers]
        info = await b.crisis_for_refused_message(user_id=USER, session_id="s1", message=CRISIS_TEXT, turn_id=TURN,
                                                  channel="rest")
        assert info is not None and b.publish_retrier.pending() == 1
        for _ in range(250):                                                           # the running task retries it
            if plane.events:
                break
            await asyncio.sleep(0.01)
        assert len(plane.events) == 1
    finally:
        await stop_service_runtime(runtime)
    assert b._safety_client._http.is_closed


@pytest.mark.asyncio
@pytest.mark.parametrize("first_publish", ["failed", "still running"])
async def test_from_runtime_shutdown_sends_the_waiting_pages_before_the_plane_stops(monkeypatch, first_publish):
    order = []
    class Plane(FakePlane):
        async def publish(self, event, *, conn=None):
            if not order:
                order.append("first attempt")
                if first_publish == "still running":
                    await asyncio.sleep(30)
                raise EventPublishError("outbox down")
            order.append("published")
            return await super().publish(event)
        async def stop(self):
            order.append("plane stopped")
    async def idle(self, *, interval_seconds=1.0):
        try:
            await asyncio.Event().wait()
        finally:
            order.append("retry task ended")
    monkeypatch.setattr(gb.CrisisPublishRetrier, "run", idle)
    monkeypatch.setenv("ORCHESTRATOR_CRISIS_RESPONSE_BUDGET_SECONDS", "0.1")
    plane = Plane()
    runtime = _runtime(plane)
    runtime.register_shutdown("event_plane", plane.stop)
    b = await OrchestratorGraphBuilder.from_runtime(runtime)
    await b.crisis_for_refused_message(user_id=USER, session_id="s1", message=CRISIS_TEXT, turn_id=TURN, channel="rest")
    await stop_service_runtime(runtime)
    assert order == ["first attempt", "retry task ended", "published", "plane stopped"]
    assert len(plane.events) == 1 and b.publish_retrier.pending() == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("own,bare", [("staging", "test"), ("production", "test"), ("test", "production")])
async def test_from_runtime_without_an_event_plane_is_refused_in_strict(monkeypatch, own, bare):
    monkeypatch.setenv("ENVIRONMENT", bare)
    with pytest.raises(StartupDependencyError) as info:
        await OrchestratorGraphBuilder.from_runtime(_runtime(None, own))
    assert info.value.component == "event_plane"


@pytest.mark.asyncio
async def test_from_runtime_without_an_event_plane_still_serves_outside_strict():
    runtime = _runtime(None)
    b = await OrchestratorGraphBuilder.from_runtime(runtime)
    try:
        assert b.publish_retrier is None and runtime._background_tasks == {}
    finally:
        await stop_service_runtime(runtime)


# --- copy ----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("locale", ["en-US", "fr-FR"])
def test_d05_the_copy_names_every_resource_and_no_number_of_its_own(locale):
    resources = crisis_resources(locale)
    for text in (safety_copy.crisis_reply_text("CRITICAL", resources), safety_copy.crisis_reply_text("HIGH", resources),
                 safety_copy.crisis_reply_text("ELEVATED", resources), safety_copy.safety_footer(resources)):
        assert all(res["name"] in text and res["contact"] in text for res in resources)
    for text in (safety_copy.crisis_reply_text("HIGH", []), safety_copy.safety_footer([]), SAFE_FALLBACK_TEXT):
        assert not any(char.isdigit() for char in text)


def test_orchestrator_turn_settings_defaults(monkeypatch):
    settings = TurnSettings(_env_file=None)
    assert (settings.turn_timeout_seconds, settings.safety_check_timeout_seconds,
            settings.crisis_response_budget_seconds) == (20.0, 2.0, 2.8)
