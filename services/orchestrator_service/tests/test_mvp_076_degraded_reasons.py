"""MVP-076: a failing provider is reported as degraded, counted, and never listed as a contributor."""
from __future__ import annotations

import asyncio
from uuid import UUID, uuid4

import httpx
import pytest
from prometheus_client import REGISTRY
from pydantic import ValidationError

from services.orchestrator_service.src.agents import configure_agent_runtime
from services.orchestrator_service.src.agents.assessment_agent import (
    AssessmentAgentSettings,
    assessment_agent_node,
)
from services.orchestrator_service.src.agents.diagnosis_agent import (
    DiagnosisAgentSettings,
    DiagnosisTurn,
    diagnosis_agent_node,
)
from services.orchestrator_service.src.agents.personality_agent import (
    PersonalityAgentSettings,
    personality_agent_node,
)
from services.orchestrator_service.src.agents.therapy_agent import (
    TherapyAgent,
    TherapyAgentSettings,
    therapy_agent_node,
)
from services.orchestrator_service.src.infrastructure import clients as cl
from services.orchestrator_service.src.infrastructure.clients import ServiceClientFactory
from services.orchestrator_service.src.infrastructure.thread_registry import InMemoryThreadRegistry
from services.orchestrator_service.src.langgraph import graph_builder as gb
from services.orchestrator_service.src.langgraph.memory_node import (
    MemoryNodeSettings,
    memory_retrieval_node,
)
from services.orchestrator_service.src.langgraph.state_schema import create_initial_state

USER = "8a3f0d4e-0000-4000-8000-000000000001"
SESSION = "5c1d2e3f-0000-4000-8000-000000000004"
LONG = "I have been feeling very low and tired for weeks and I need coping strategies for the evenings"
NODES = {
    "therapy": therapy_agent_node,
    "diagnosis": diagnosis_agent_node,
    "personality": personality_agent_node,
    "assessment": assessment_agent_node,
    "memory": memory_retrieval_node,
}
AGENTS = list(NODES)
REASONS = ("unavailable", "timeout", "bad_response")
DETECT, STYLE = "/api/v1/personality/detect", "/api/v1/personality/style"
MESSAGE, ASSESS = f"/api/v1/therapy/sessions/{SESSION}/message", "/api/v1/diagnosis/assess"
UNPAGED = {"degraded": ["crisis_event_publish_failed"]}
HIGH = {"risk_level": "HIGH", "risk_categories": ["suicidal_ideation"]}
GOOD = {
    "/api/v1/therapy/sessions/start": {"session_id": SESSION},
    MESSAGE: {"response_text": "Let us try one small step."},
    "/api/v1/diagnosis/session/start": {"session_id": SESSION, "initial_phase": "rapport"},
    ASSESS: {"extracted_symptoms": [], "confidence_score": 0.6, "phase": "history"},
    DETECT: {"ocean_scores": {}, "assessment_source": "ensemble", "confidence": 0.7},
    STYLE: {"style_parameters": {"warmth": 0.85, "style_type": "amiable"}, "profile_confidence": 0.8},
    "/api/v1/memory/context": {"assembled_context": "The user has a dog.", "total_tokens": 7},
}


def _count(agent: str) -> dict[str, float]:
    """How often ``agent`` fell back so far, by reason."""
    return {reason: REGISTRY.get_sample_value("solace_orchestrator_agent_fallback_total", {"agent": agent, "reason": reason}) or 0.0
            for reason in REASONS}


class Counted:
    """The fallbacks that the block added, as ``{(agent, reason): n}``."""

    def __enter__(self):
        self._before = {agent: _count(agent) for agent in AGENTS}
        self.added: dict[tuple[str, str], float] = {}
        return self.added

    def __exit__(self, *_):
        for agent, before in self._before.items():
            for reason, now in _count(agent).items():
                if now != before[reason]:
                    self.added[(agent, reason)] = now - before[reason]


@pytest.fixture(autouse=True)
def headers(monkeypatch):
    async def obo(target, *, on_behalf_of=None):
        return {"Authorization": "Bearer obo"}
    monkeypatch.setattr(cl, "service_auth_headers", obo)


def _serve(answers):
    """
    Every provider answers as in ``GOOD``, but for the paths in ``answers`` (or for all of them, when it is no dict).

    An answer is a status, a body, both, an exception, a function that gives a status or a body, or ``asyncio.sleep``:
    it never comes.
    """
    async def handler(req):
        answer = answers.get(req.url.path, GOOD.get(req.url.path)) if isinstance(answers, dict) else answers
        if isinstance(answer, Exception):
            raise answer
        if answer is asyncio.sleep:
            await asyncio.sleep(3600)
        if callable(answer):
            answer = answer()
        status, body = answer if isinstance(answer, tuple) else (answer, {}) if isinstance(answer, int) else (200, answer)
        return httpx.Response(status, json=body)
    configure_agent_runtime(clients=ServiceClientFactory(transport=httpx.MockTransport(handler)), threads=InMemoryThreadRegistry())


def _state(agent="therapy", *, selected=()):
    state = create_initial_state(USER, "s1", LONG, thread_id=str(uuid4()))
    state["intent"] = "coping_strategy"
    state["selected_agents"] = list(selected or [agent])
    return state


def _fell_back(update):
    [result] = update["agent_results"]
    return result["metadata"].get("fallback_mode") is True


# --- every agent, every kind of failure ----------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_mvp_076_therapy_failure_is_degraded_and_counted():
    _serve(httpx.ConnectError("refused"))
    state = _state()
    template = TherapyAgent()._generate_fallback_content(LONG, "coping_strategy")
    with Counted() as added:
        out = await TherapyAgent().process(state)
    assert out["degraded"] == ["therapy_unavailable"]
    assert _fell_back(out) and out["agent_results"][0]["response_content"] == template
    assert added == {("therapy", "unavailable"): 1}


@pytest.mark.asyncio
@pytest.mark.parametrize("agent", AGENTS)
@pytest.mark.parametrize("answer,reason", [
    pytest.param(httpx.ConnectError("refused"), "unavailable", id="refused"),
    pytest.param(500, "unavailable", id="500"),
    pytest.param(503, "unavailable", id="503"),
    pytest.param(httpx.ReadTimeout("slow"), "timeout", id="timeout"),
    pytest.param(422, "bad_response", id="422"),
    pytest.param(403, "bad_response", id="403"),
    pytest.param([], "bad_response", id="unreadable"),
])
async def test_mvp_076_a_failure_gives_one_code_and_one_count_with_its_reason(agent, answer, reason):
    _serve(answer)
    with Counted() as added:
        out = await NODES[agent](_state(agent))
    assert _fell_back(out)
    assert out["degraded"] == [f"{agent}_unavailable"]
    assert added == {(agent, reason): 1}


@pytest.mark.parametrize("agent", AGENTS)
def test_mvp_076_a_provider_that_hangs_is_a_timeout(agent, in_virtual_time):
    _serve(asyncio.sleep)
    with Counted() as added:
        out, _ = in_virtual_time(lambda: NODES[agent](_state(agent)))
    assert out["degraded"] == [f"{agent}_unavailable"] and added == {(agent, "timeout"): 1}


@pytest.mark.asyncio
@pytest.mark.parametrize("agent", AGENTS)
async def test_mvp_076_a_provider_that_is_not_asked_is_unavailable(agent):
    _serve(503)
    for _ in range(5):
        await NODES[agent](_state(agent))
    with Counted() as added:  # the circuit breaker is open now
        out = await NODES[agent](_state(agent))
    assert out["degraded"] == [f"{agent}_unavailable"] and added == {(agent, "unavailable"): 1}


@pytest.mark.asyncio
@pytest.mark.parametrize("agent", AGENTS)
@pytest.mark.parametrize("error", [RuntimeError("not initialized"), ValueError("not configured")], ids=["runtime", "value"])
async def test_mvp_076_a_token_that_cannot_be_made_is_unavailable(monkeypatch, agent, error):
    async def no_token(target, *, on_behalf_of=None):
        raise error
    _serve({})
    monkeypatch.setattr(cl, "service_auth_headers", no_token)
    with Counted() as added:
        out = await NODES[agent](_state(agent))
    assert out["degraded"] == [f"{agent}_unavailable"] and added == {(agent, "unavailable"): 1}


@pytest.mark.asyncio
@pytest.mark.parametrize("agent,variable", [
    ("therapy", "ORCHESTRATOR_THERAPY_AGENT_ENABLE_HOMEWORK"),
    ("diagnosis", "ORCHESTRATOR_DIAGNOSIS_SESSION_MAX_TURNS"),
    ("personality", "ORCHESTRATOR_PERSONALITY_AGENT_MIN_TEXT_LENGTH_FOR_DETECTION"),
    ("assessment", "ORCHESTRATOR_DIAGNOSIS_SESSION_MAX_TURNS"),
    ("memory", "ORCHESTRATOR_MEMORY_NODE_TOKEN_BUDGET"),
])
async def test_mvp_076_an_agent_with_an_invalid_setting_is_reported(monkeypatch, agent, variable):
    _serve({})
    monkeypatch.setenv(variable, "hunter2")
    with Counted() as added:
        out = await NODES[agent](_state(agent))
    assert _fell_back(out)
    assert out["degraded"] == [f"{agent}_unavailable"] and added == {(agent, "unavailable"): 1}


@pytest.mark.asyncio
@pytest.mark.parametrize("agent", AGENTS)
async def test_mvp_076_a_good_turn_reports_nothing(agent):
    _serve({})
    with Counted() as added:
        out = await NODES[agent](_state(agent))
    assert not _fell_back(out) and "degraded" not in out and added == {}


def test_mvp_076_the_reason_of_an_error():
    with pytest.raises(ValidationError) as invalid:
        MemoryNodeSettings(token_budget=1)
    request = httpx.Request("POST", "http://therapy-service:8006/x")
    refused = {code: httpx.HTTPStatusError("m", request=request, response=httpx.Response(code)) for code in (302, 404, 499, 500)}
    assert [(type(e).__name__, cl.fallback_reason(e)) for e in (
        cl.AgentCallTimeout("m"), TimeoutError(), cl.AgentCallUnavailable("m"), httpx.ReadError("m"), invalid.value,
        RuntimeError("the client has been closed"), ValueError("m"), TypeError("m"), KeyError("session_id"), AttributeError("m"),
    )] == [
        ("AgentCallTimeout", "timeout"), ("TimeoutError", "timeout"), ("AgentCallUnavailable", "unavailable"),
        ("ReadError", "unavailable"), ("ValidationError", "unavailable"), ("RuntimeError", "unavailable"),
        ("ValueError", "bad_response"), ("TypeError", "bad_response"), ("KeyError", "bad_response"),
        ("AttributeError", "bad_response"),
    ]
    assert {code: cl.fallback_reason(e) for code, e in refused.items()} == {
        302: "bad_response", 404: "bad_response", 499: "bad_response", 500: "unavailable"}


# --- the risk that a provider named goes with the code -------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("agent,path,unreadable", [
    ("therapy", MESSAGE, {"response_text": 7}),
    ("diagnosis", ASSESS, {"extracted_symptoms": None}),
    ("assessment", ASSESS, {"extracted_symptoms": None}),
])
@pytest.mark.parametrize("failure", ["unreadable", "500"])
async def test_mvp_076_a_failure_after_the_risk_was_read_reports_both(agent, path, unreadable, failure):
    _serve({path: {**unreadable, **HIGH} if failure == "unreadable" else (500, {"detail": HIGH})})
    with Counted() as added:
        out = await NODES[agent](_state(agent))
    assert out["safety_flags"]["risk_level"] == "HIGH" and out["safety_flags"]["categories"] == ["suicidal_ideation"]
    assert _fell_back(out) and out["degraded"] == [f"{agent}_unavailable"]
    assert added == {(agent, "bad_response" if failure == "unreadable" else "unavailable"): 1}


@pytest.mark.asyncio
@pytest.mark.parametrize("agent", ["therapy", "diagnosis", "assessment"])
@pytest.mark.parametrize("answer", [
    (500, {"detail": {**HIGH, **UNPAGED}}), (403, {"detail": UNPAGED}), (404, {"detail": UNPAGED}),
    {"response_text": 7, "extracted_symptoms": None, **UNPAGED},
], ids=["500", "403", "lost_twice", "unreadable"])
async def test_mvp_076_the_reasons_of_the_provider_stay_beside_the_code(agent, answer):
    _serve({MESSAGE if agent == "therapy" else ASSESS: answer})
    out = await NODES[agent](_state(agent))
    assert out["degraded"] == ["crisis_event_publish_failed", f"{agent}_unavailable"]


@pytest.mark.asyncio
@pytest.mark.parametrize("agent", ["therapy", "diagnosis", "assessment"])
async def test_mvp_076_the_reasons_of_a_lost_session_outlive_the_good_answer_after_it(agent):
    path = MESSAGE if agent == "therapy" else ASSESS
    answers = iter([(404, {"detail": UNPAGED}), {**GOOD[path], "degraded": ["llm_unavailable"]}])
    _serve({path: lambda: next(answers)})
    with Counted() as added:
        out = await NODES[agent](_state(agent))
    assert not _fell_back(out) and added == {}
    assert out["degraded"] == ["crisis_event_publish_failed", "llm_unavailable"]


@pytest.mark.parametrize("agent", ["diagnosis", "assessment"])
@pytest.mark.parametrize("failure", ["error", "limit"])
def test_mvp_076_an_assessment_that_arrived_is_no_fallback_whatever_fails_after_it(monkeypatch, in_virtual_time, agent, failure):
    after = []

    async def fails(*_):
        after.append(failure)
        if failure == "error":
            raise RuntimeError("the session was not stored")
        await asyncio.sleep(3600)  # until the time of the node is over
    monkeypatch.setattr(DiagnosisTurn, "_store_or_end", fails)
    _serve({})
    with Counted() as added:
        out, _ = in_virtual_time(lambda: NODES[agent](_state(agent)))
    assert after == [failure] and not _fell_back(out)
    assert out["agent_results"][0]["metadata"]["phase"] == "history"
    assert "degraded" not in out and added == {}


@pytest.mark.asyncio
async def test_mvp_076_a_session_that_is_refused_is_reported_without_a_reply():
    _serve({ASSESS: (403, {"detail": {"code": "USER_ID_MISMATCH"}})})
    with Counted() as added:
        out = await diagnosis_agent_node(_state("diagnosis"))
    [result] = out["agent_results"]
    assert result["success"] is False and result["response_content"] is None
    assert out["degraded"] == ["diagnosis_unavailable"] and added == {("diagnosis", "bad_response"): 1}


@pytest.mark.asyncio
@pytest.mark.parametrize("agent,path", [
    ("therapy", MESSAGE), ("diagnosis", ASSESS),
    ("assessment", ASSESS),
])
async def test_mvp_076_a_session_that_is_lost_twice_is_counted_once(agent, path):
    _serve({path: 404})
    with Counted() as added:
        out = await NODES[agent](_state(agent))
    assert _fell_back(out)
    assert out["degraded"] == [f"{agent}_unavailable"] and added == {(agent, "bad_response"): 1}


# --- the agents with a second call, or none ------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("answer,reason", [(503, "unavailable"), (422, "bad_response"), (httpx.ReadTimeout("slow"), "timeout")],
                         ids=["503", "422", "timeout"])
async def test_mvp_076_a_failed_detection_is_reported_although_a_style_is_there(answer, reason):
    _serve({DETECT: answer})
    with Counted() as added:
        out = await personality_agent_node(_state("personality"))
    assert out["personality_style"]["warmth"] == 0.85 and not _fell_back(out)
    assert out["degraded"] == ["personality_unavailable"] and added == {("personality", reason): 1}


@pytest.mark.asyncio
@pytest.mark.parametrize("detect,style,reason", [
    (422, 503, "unavailable"), (503, {"style_parameters": {"custom_params": None}}, "bad_response"),
], ids=["refused_then_down", "down_then_unreadable"])
async def test_mvp_076_two_failed_calls_of_a_turn_count_once_with_the_reason_of_the_last(detect, style, reason):
    _serve({DETECT: detect, STYLE: style})
    with Counted() as added:
        out = await personality_agent_node(_state("personality"))
    assert _fell_back(out) and out["degraded"] == ["personality_unavailable"]
    assert added == {("personality", reason): 1}


@pytest.mark.asyncio
async def test_mvp_076_an_assessment_that_leaves_the_call_to_the_diagnosis_agent_reports_nothing():
    _serve(503)
    both = ["assessment", "diagnosis"]
    with Counted() as added:
        asked = await assessment_agent_node(_state(selected=both))
        failed = await diagnosis_agent_node(_state(selected=both))
    assert "degraded" not in asked and failed["degraded"] == ["diagnosis_unavailable"]
    assert added == {("diagnosis", "unavailable"): 1}


# --- no switch turns an outage into an error -----------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("agent,settings,variable", [
    ("therapy", TherapyAgentSettings, "ORCHESTRATOR_THERAPY_AGENT_FALLBACK_ON_SERVICE_ERROR"),
    ("diagnosis", DiagnosisAgentSettings, "ORCHESTRATOR_DIAGNOSIS_AGENT_FALLBACK_ON_SERVICE_ERROR"),
    ("personality", PersonalityAgentSettings, "ORCHESTRATOR_PERSONALITY_AGENT_FALLBACK_ON_SERVICE_ERROR"),
    ("assessment", AssessmentAgentSettings, "ORCHESTRATOR_ASSESSMENT_AGENT_FALLBACK_ON_SERVICE_ERROR"),
    ("memory", MemoryNodeSettings, "ORCHESTRATOR_MEMORY_NODE_FALLBACK_ON_ERROR"),
])
@pytest.mark.parametrize("value", ["false", "hunter2"])
async def test_mvp_076_the_old_fallback_switch_does_nothing(monkeypatch, agent, settings, variable, value):
    monkeypatch.setenv(variable, value)
    _serve({})
    assert not _fell_back(await NODES[agent](_state(agent)))
    assert not [name for name in settings.model_fields if name.startswith("fallback_on")]


# --- through the graph ---------------------------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("message,asked", [
    ("What coping strategies help when I feel overwhelmed?", "therapy"),
    ("I would like to do an assessment", "diagnosis"),  # with the assessment agent, which leaves the call to it
])
async def test_mvp_076_turn_reports_degraded_and_omits_the_agent(monkeypatch, calm_screen, message, asked):
    monkeypatch.setattr(gb, "get_supervisor_llm_client", lambda: None)
    _serve(httpx.ConnectError("refused"))
    b = gb.OrchestratorGraphBuilder(gb.GraphBuilderSettings(enable_checkpointing=True), turn_settings=gb.TurnSettings())
    b.compile()
    with Counted() as added:
        r = await b.run_turn(user_id=USER, thread_id=str(uuid4()), session_id="s1", message=message,
                             turn_id=UUID("4b6f1c2a-0000-4000-8000-000000000002"), channel="rest")
    assert {f"{asked}_unavailable", "memory_unavailable"} <= set(r.degraded)
    assert not {code.removesuffix("_unavailable") for code in r.degraded} & set(r.agents) and r.response_text
    # What is counted is what is reported, once for each agent.
    assert added == {(code.removesuffix("_unavailable"), "unavailable"): 1 for code in r.degraded}
    assert gb.GRAPH_ERROR not in r.degraded
