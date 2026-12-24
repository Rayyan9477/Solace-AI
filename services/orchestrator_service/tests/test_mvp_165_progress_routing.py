"""MVP-165: progress updates reach therapy, deteriorating ones also reach emotion."""
from __future__ import annotations

import json

import pytest

from services.orchestrator_service.src.langgraph import supervisor as sv
from services.orchestrator_service.src.langgraph.state_schema import AgentType, IntentType, create_initial_state
from services.orchestrator_service.src.langgraph.supervisor import (
    AgentRouter,
    SupervisorAgent,
    SupervisorSettings,
)

THERAPY, DIAGNOSIS, EMOTION, CHAT, PERSONALITY, SAFETY = (
    AgentType.THERAPY, AgentType.DIAGNOSIS, AgentType.EMOTION, AgentType.CHAT, AgentType.PERSONALITY, AgentType.SAFETY)
BETTER = "I've been getting better since last week"
WORSE = "it's getting worse and I feel hopeless"
PLAN = {"therapy_session_id": "x", "treatment_plan_id": "y"}


class FakeLLM:
    is_available = True

    def __init__(self, intent, confidence=0.99, category=None):
        self.reply = json.dumps({"intent": intent, "confidence": confidence, "category": category})

    async def generate(self, **kwargs):
        return self.reply


def _route(intent=IntentType.PROGRESS_UPDATE, flags=None, *, plan=False, deteriorating=False, **settings):
    router = AgentRouter(SupervisorSettings(**settings))
    return router.select_agents(intent, flags or {}, plan, deteriorating=deteriorating)[0]


@pytest.mark.asyncio
async def test_mvp_165_progress_without_plan_reaches_therapy():
    d = await SupervisorAgent(llm_client=None).make_decision(BETTER)
    assert d.intent == IntentType.PROGRESS_UPDATE and AgentType.THERAPY in d.selected_agents
    assert d.selected_agents == [THERAPY, CHAT, PERSONALITY]


@pytest.mark.asyncio
async def test_mvp_165_deteriorating_progress_adds_emotion():
    d = await SupervisorAgent(llm_client=None).make_decision(WORSE)
    assert {AgentType.THERAPY, AgentType.EMOTION} <= set(d.selected_agents)
    assert d.selected_agents == [THERAPY, EMOTION, CHAT, PERSONALITY]


@pytest.mark.asyncio
async def test_mvp_165_active_treatment_reaches_therapy_and_diagnosis():
    d = await SupervisorAgent(llm_client=None).make_decision(BETTER, active_treatment=PLAN)
    assert {AgentType.THERAPY, AgentType.DIAGNOSIS} <= set(d.selected_agents)
    assert d.selected_agents == [THERAPY, DIAGNOSIS, PERSONALITY]


@pytest.mark.asyncio
async def test_mvp_165_the_node_reads_the_treatment_and_the_message_from_the_state():
    state = create_initial_state("user-1", "session-1", WORSE)
    state["active_treatment"] = PLAN
    update = await SupervisorAgent(llm_client=None).process(state)
    assert update["selected_agents"] == ["therapy", "diagnosis", "emotion", "personality"]


@pytest.mark.asyncio
@pytest.mark.parametrize("treatment", [
    None, {}, {"treatment_plan_id": "y"}, {"therapy_session_id": ""}, {"therapy_session_id": None}])
async def test_mvp_165_a_treatment_without_a_therapy_session_is_not_active(treatment):
    d = await SupervisorAgent(llm_client=None).make_decision(BETTER, active_treatment=treatment)
    assert d.selected_agents == [THERAPY, CHAT, PERSONALITY]


# The cut at max_parallel_agents drops the end of the list.
@pytest.mark.parametrize(("plan", "deteriorating", "limit", "expected"), [
    (False, False, 1, [THERAPY]),
    (False, False, 2, [THERAPY, CHAT]),
    (False, True, 1, [THERAPY]),
    (False, True, 2, [THERAPY, EMOTION]),
    (False, True, 3, [THERAPY, EMOTION, CHAT]),
    (True, True, 2, [THERAPY, DIAGNOSIS]),
    (True, True, 3, [THERAPY, DIAGNOSIS, EMOTION]),
])
def test_mvp_165_the_limit_still_caps_the_list(plan, deteriorating, limit, expected):
    assert _route(plan=plan, deteriorating=deteriorating, max_parallel_agents=limit) == expected


@pytest.mark.parametrize(("plan", "deteriorating", "off", "expected"), [
    (False, False, "enable_therapy_agent", [CHAT]),
    (False, True, "enable_therapy_agent", [EMOTION, CHAT]),
    (True, False, "enable_therapy_agent", [CHAT]),
    (True, True, "enable_therapy_agent", [EMOTION, CHAT]),
    (False, False, "enable_diagnosis_agent", [THERAPY, CHAT]),
    (True, False, "enable_diagnosis_agent", [THERAPY, CHAT]),
    (True, True, "enable_diagnosis_agent", [THERAPY, EMOTION, CHAT]),
])
def test_mvp_165_an_agent_that_is_off_is_not_selected(plan, deteriorating, off, expected):
    agents = _route(plan=plan, deteriorating=deteriorating, enable_personality_adaptation=False, **{off: False})
    assert agents == expected


@pytest.mark.parametrize(("intent", "flags"), [
    (IntentType.CRISIS_DISCLOSURE, {}),
    (IntentType.PROGRESS_UPDATE, {"crisis_detected": True}),
    (IntentType.PROGRESS_UPDATE, {"risk_level": "HIGH"}),
    (IntentType.PROGRESS_UPDATE, {"risk_level": "unreadable"}),
])
def test_mvp_165_a_crisis_still_goes_to_safety_alone(intent, flags):
    assert _route(intent, flags, plan=True, deteriorating=True) == [SAFETY]


@pytest.mark.parametrize("intent", [i for i in IntentType if i != IntentType.PROGRESS_UPDATE])
def test_mvp_165_other_intents_keep_their_row(intent):
    assert _route(intent, deteriorating=True) == _route(intent)


@pytest.mark.asyncio
async def test_mvp_165_the_final_intent_decides():
    to_progress = SupervisorAgent(llm_client=FakeLLM("progress_update"))
    d = await to_progress.make_decision("this month I can't cope")
    assert d.intent == IntentType.PROGRESS_UPDATE
    assert d.selected_agents == [THERAPY, EMOTION, CHAT, PERSONALITY]

    from_progress = SupervisorAgent(llm_client=FakeLLM("session_management"))
    d = await from_progress.make_decision(WORSE)
    assert d.intent == IntentType.SESSION_MANAGEMENT
    assert d.selected_agents == [CHAT, PERSONALITY]


@pytest.mark.asyncio
async def test_mvp_165_a_crisis_that_the_llm_finds_goes_to_safety_alone():
    supervisor = SupervisorAgent(llm_client=FakeLLM("crisis_disclosure", 0.4, "suicidal_ideation"))
    d = await supervisor.make_decision(WORSE, active_treatment=PLAN)
    assert d.selected_agents == [SAFETY] and d.requires_safety_override


@pytest.mark.parametrize("message", [
    "It got WORSE", "it worsens at night", "my mood has worsened", "it is worsening", "it may worsen",
    "I feel hopeless", "the hopelessness is back",
    "I can't cope", "I can\u2019t cope", "I cant cope", "I cannot cope", "I can not cope", "I can't  cope",
])
def test_mvp_165_a_message_about_getting_worse_is_deteriorating(message):
    assert sv._is_deteriorating(message)


@pytest.mark.parametrize("message", [
    "", BETTER, "I can cope now", "I improved a lot", "the worst is over", "they decant cope",
    "hopelessly late", "I can't copy the sheet"])
def test_mvp_165_other_messages_are_not_deteriorating(message):
    assert not sv._is_deteriorating(message)
