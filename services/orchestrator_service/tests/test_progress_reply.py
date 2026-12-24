"""A progress update shows a real reply before a canned one, and answers the feeling when things get worse."""
from __future__ import annotations

from itertools import product

import pytest
import structlog

from services.orchestrator_service.src.agents import emotion_agent as ea
from services.orchestrator_service.src.agents.emotion_agent import emotion_agent_node
from services.orchestrator_service.src.agents.therapy_agent import TherapyAgent
from services.orchestrator_service.src.langgraph import aggregator as ag
from services.orchestrator_service.src.langgraph import graph_builder as gb
from services.orchestrator_service.src.langgraph.aggregator import Aggregator, AggregatorSettings
from services.orchestrator_service.src.langgraph.state_schema import (
    AgentResult,
    AgentType,
    IntentType,
    create_initial_state,
)
from services.orchestrator_service.src.langgraph.supervisor import (
    SupervisorAgent,
    SupervisorSettings,
)

WORSE = "It's getting worse every day"
HOPELESS = "it's getting worse and I feel hopeless"         # one emotion word: below the confidence threshold today
BETTER = "I've been getting better since last week"
SAD_TEXT, NEUTRAL_TEXT = ea._EMPATHIC_RESPONSES["sadness"], ea._DEFAULT_RESPONSE
# A joy word next to a message that things get worse, and the text that answers it.
JOY_WORDS = [
    ("I was happy but it's getting worse", NEUTRAL_TEXT),
    ("I'm not happy and it's getting worse", NEUTRAL_TEXT),
    ("I'm not happy, I feel hopeless and it's getting worse", SAD_TEXT),
]
PLAN = {"therapy_session_id": "x", "treatment_plan_id": "y"}
CHAT_REPLY = "Synthetic chat reply about this very message"
THERAPY_REPLY = "Synthetic therapy reply about this very message"
CANNED = "Thank you for sharing that with me. It takes courage to open up"


def _result(agent, text, confidence, success=True, **metadata):
    return AgentResult(agent_type=agent, success=success, response_content=text, confidence=confidence,
                       metadata=metadata).to_dict()


async def _reply(message, *, therapy=None, plan=None, off=None):
    """The selected agents' results through the aggregator; the services are down unless ``therapy`` replies."""
    state = {**create_initial_state("u", "s", message), "active_treatment": plan}
    settings = SupervisorSettings(**({off: False} if off else {}))
    state.update(await SupervisorAgent(settings=settings, llm_client=None).process(state))
    results = {
        "therapy": [_result(AgentType.THERAPY, therapy, 0.85)] if therapy
        else TherapyAgent()._build_fallback_response(message, state["intent"])["agent_results"],
        "diagnosis": [_result(AgentType.DIAGNOSIS, "Canned diagnosis question for the user", 0.5, fallback_mode=True)],
        "chat": [_result(AgentType.CHAT, CHAT_REPLY, 0.6)],
        "emotion": (await emotion_agent_node(state))["agent_results"],
        "personality": [],
    }
    state["agent_results"] = [r for a in state["selected_agents"] for r in results[a]]
    empathy = results["emotion"][0]["response_content"]
    return Aggregator().aggregate(state)["final_response"], empathy.split(". ")


@pytest.mark.asyncio
@pytest.mark.parametrize("plan", [None, PLAN])
@pytest.mark.parametrize("message", [WORSE, HOPELESS])
async def test_the_feeling_leads_when_therapy_falls_back(message, plan):
    reply, empathy = await _reply(message, plan=plan)
    assert reply.startswith(empathy[0]) and CANNED not in reply
    assert (CHAT_REPLY in reply) == (plan is None)


@pytest.mark.asyncio
@pytest.mark.parametrize("off", [None, "enable_diagnosis_agent"])
@pytest.mark.parametrize("plan", [None, PLAN])
@pytest.mark.parametrize("message", [WORSE, HOPELESS])
async def test_the_feeling_follows_a_real_therapy_reply(message, plan, off):
    reply, empathy = await _reply(message, therapy=THERAPY_REPLY, plan=plan, off=off)
    assert reply == f"{THERAPY_REPLY}\n\n{empathy[0]}. {empathy[1].rstrip('.')}."


@pytest.mark.asyncio
@pytest.mark.parametrize("message", [WORSE, HOPELESS])
async def test_the_feeling_follows_the_chat_reply_when_the_therapy_agent_is_off(message):
    reply, empathy = await _reply(message, off="enable_therapy_agent")
    assert reply.startswith(f"{CHAT_REPLY}\n\n{empathy[0]}")


@pytest.mark.asyncio
@pytest.mark.parametrize("sentence", ["This is one synthetic sentence of a long reply. ", "syllable "])
async def test_a_long_therapy_reply_leaves_room_for_the_feeling(sentence):
    limit = AggregatorSettings().max_response_length
    long_reply = sentence * limit
    reply, empathy = await _reply(HOPELESS, therapy=long_reply)
    first, second = reply.split("\n\n")
    assert second == f"{empathy[0]}. {empathy[1].rstrip('.')}."
    assert long_reply.startswith(first) and limit - len(sentence) < len(reply) <= limit


@pytest.mark.asyncio
@pytest.mark.parametrize("plan", [None, PLAN])
@pytest.mark.parametrize(("message", "text"), JOY_WORDS, ids=["past", "negated", "sad"])
async def test_a_joy_word_never_brings_the_joy_text_when_therapy_falls_back(message, text, plan):
    reply, _ = await _reply(message, plan=plan)
    assert reply == (f"{text}\n\n{CHAT_REPLY}." if plan is None else text)


@pytest.mark.asyncio
@pytest.mark.parametrize("off", [None, "enable_therapy_agent"])
@pytest.mark.parametrize("plan", [None, PLAN])
@pytest.mark.parametrize(("message", "text"), JOY_WORDS, ids=["past", "negated", "sad"])
async def test_a_joy_word_never_brings_the_joy_text_after_a_real_reply(message, text, plan, off):
    reply, _ = await _reply(message, therapy=THERAPY_REPLY, plan=plan, off=off)
    feeling = ". ".join(text.split(". ")[:2]).rstrip(".")
    assert reply == f"{CHAT_REPLY if off else THERAPY_REPLY}\n\n{feeling}."


@pytest.mark.parametrize(("detected", "text"), [
    ([("sadness", 0.9), ("joy", 0.8)], SAD_TEXT),
    ([("joy", 0.9), ("sadness", 0.8)], SAD_TEXT),
    ([("joy", 0.9)], NEUTRAL_TEXT),
], ids=["second", "first", "only"])
def test_joy_leaves_the_whole_emotion_reply(detected, text):
    worded = ea._build_empathic_response(detected)[0]
    assert worded != text
    emotion = _result(AgentType.EMOTION, worded, 0.9, primary_emotion=detected[0][0],
                      detected_emotions=[{"emotion": e, "score": s} for e, s in detected])
    state = {**create_initial_state("u", "s", "m"), "intent": IntentType.PROGRESS_UPDATE.value,
             "agent_results": [emotion]}
    assert Aggregator().aggregate(state)["final_response"] == text


def _after_a_long_reply(long_reply, settings, text=SAD_TEXT):
    state = {**create_initial_state("u", "s", "m"), "intent": IntentType.PROGRESS_UPDATE.value,
             "agent_results": [_result(AgentType.THERAPY, long_reply, 0.85), _result(AgentType.EMOTION, text, 0.434)]}
    return Aggregator(settings).aggregate(state)["final_response"]


def test_a_first_reply_just_under_the_limit_gives_up_only_its_last_sentences():
    settings = AggregatorSettings()
    sentences = [f"This is synthetic sentence number {n:02} of a long reply." for n in range(27)]
    long_reply = " ".join(sentences)
    assert settings.max_response_length - 50 < len(long_reply) < settings.max_response_length
    first, feeling = _after_a_long_reply(long_reply, settings).split("\n\n")
    assert SAD_TEXT.startswith(feeling)
    kept = first.count(".")
    assert first == " ".join(sentences[:kept])
    # One sentence more would not fit: the cut is no longer than the feeling needs.
    assert len(" ".join(sentences[:kept + 1])) + 2 + len(feeling) > settings.max_response_length


def test_the_first_reply_keeps_at_least_half_of_a_small_limit():
    long_reply = "syllable " * 100
    reply = _after_a_long_reply(long_reply, AggregatorSettings(max_response_length=100))
    assert reply.startswith(f"{long_reply[:50]}\n\n") and len(reply) == 100


def test_another_intent_still_cuts_the_second_reply_after_a_long_first_one():
    settings = AggregatorSettings()
    long_reply = "syllable " * settings.max_response_length
    state = {**create_initial_state("u", "s", "m"), "intent": IntentType.TREATMENT_INQUIRY.value,
             "agent_results": [_result(AgentType.THERAPY, long_reply, 0.85), _result(AgentType.CHAT, CHAT_REPLY, 0.6)]}
    assert Aggregator(settings).aggregate(state)["final_response"] == long_reply[:settings.max_response_length]


@pytest.mark.asyncio
async def test_a_real_chat_reply_stands_before_the_canned_therapy_text():
    reply, _ = await _reply(BETTER)
    assert reply == CHAT_REPLY


@pytest.mark.asyncio
async def test_canned_replies_stay_when_there_is_nothing_else():
    reply, _ = await _reply(BETTER, plan=PLAN)
    assert reply.startswith(CANNED)


@pytest.mark.asyncio
async def test_the_graph_gives_the_aggregator_the_intent(monkeypatch):
    async def therapy(state):
        return TherapyAgent()._build_fallback_response(state["current_message"], state["intent"])

    async def chat(state):
        return {"agent_results": [_result(AgentType.CHAT, CHAT_REPLY, 0.6)]}

    async def noop(state):
        return {}

    nodes = dict.fromkeys(("diagnosis", "personality", "assessment"), noop)
    nodes |= {"therapy": therapy, "chat": chat, "emotion": emotion_agent_node}
    monkeypatch.setattr(gb, "_import_agent_nodes", lambda: nodes)
    monkeypatch.setattr(gb, "memory_retrieval_node", noop)
    monkeypatch.setattr(gb, "get_supervisor_llm_client", lambda: None)
    builder = gb.OrchestratorGraphBuilder(gb.GraphBuilderSettings(enable_checkpointing=False))
    builder.compile()
    state = await builder.get_compiled_graph().ainvoke(create_initial_state("u", "s", WORSE))
    assert state["intent"] == IntentType.PROGRESS_UPDATE.value
    assert "It takes courage to share" in state["final_response"] and CHAT_REPLY in state["final_response"]
    assert CANNED not in state["final_response"]


# --- Everything else keeps the output it had before WS-10.14 -----------------------------------------------------

BASE = {"safety": 1.0, "therapy": 0.85, "diagnosis": 0.80, "chat": 0.60, "emotion": 0.55}
BOOST = {"safety": 0.3, "therapy": 0.2}
TEXTS = {agent: f"First {agent} sentence of the grid. Second {agent} sentence of the grid" for agent in BASE}
# Absent, a real reply, a weak one, a canned one, a failed one.
KINDS = {"-": None, "real": (0.85, True, {}), "weak": (0.434, True, {}),
         "canned": (0.6, True, {"fallback_mode": True}), "failed": (0.7, False, {})}
SAFE = {"crisis_detected": False, "risk_level": "ELEVATED"}
CRISES = [{"crisis_detected": True}, {"risk_level": "HIGH"}, {"risk_level": "critical"}, {"risk_level": "unreadable"},
          {"requires_escalation": True}]


def _grid(*safety):
    """Every combination of the four agents' kinds of reply, with each of the ``safety`` kinds."""
    for kinds in product(KINDS, KINDS, KINDS, KINDS, safety):
        chosen = zip(("chat", "emotion", "diagnosis", "therapy", "safety"), kinds, strict=False)
        yield [_result(AgentType(agent), TEXTS[agent], KINDS[kind][0], KINDS[kind][1], **KINDS[kind][2])
               for agent, kind in chosen if KINDS[kind]]


def _before(results, flags):
    """
    The reply, the ranking and the confidence of the aggregator as it was before WS-10.14.

    Written out here on purpose: a comparison with the aggregator's own parts would not see a change of them.
    """
    ranked = sorted(
        ((min(BASE[a] * 0.6 + r["confidence"] * 0.4 + BOOST.get(a, 0), 1.0), a, r["confidence"])
         for r in results if r["success"] for a in [r["agent_type"]]), reverse=True)
    if not ranked:
        return None
    (_, first, _), *others = ranked
    if flags.get("crisis_detected") or not others:
        reply = TEXTS[next((a for _, a, c in ranked if c >= 0.5), first)]
    else:
        reply = TEXTS[first]
        if first != "safety" and others[0][2] >= 0.5:
            reply += f"\n\n{TEXTS[others[0][1]]}."
    weight = sum(p for p, _, _ in ranked)
    return reply, [a for _, a, _ in ranked], pytest.approx(sum(p * c for p, _, c in ranked) / weight)


@pytest.fixture(scope="module")
def aggregator():
    return Aggregator()


@pytest.fixture(autouse=True)
def quiet(monkeypatch):
    # The grid has thousands of turns, and each writes two lines.
    monkeypatch.setattr(ag, "logger", structlog.wrap_logger(None, processors=[_drop]))


def _drop(*_):
    raise structlog.DropEvent


def _now(aggregator, results, intent, flags):
    state = {**create_initial_state("u", "s", "m"), "intent": intent, "safety_flags": flags, "agent_results": results}
    update = aggregator.aggregate(state)
    about = update["metadata"]["aggregation"]
    if not about["contributions"]:
        return None
    assert about["primary_source"] == about["contributions"][0]["agent_type"]
    assert update["final_response"] == about["final_content"]
    return about["final_content"], [c["agent_type"] for c in about["contributions"]], about["overall_confidence"]


def _differences(aggregator, grid, intent, flags):
    return [results for results in grid if _now(aggregator, results, intent, flags) != _before(results, flags)]


@pytest.mark.parametrize("flags", [SAFE, {"crisis_detected": True}], ids=["safe", "crisis"])
@pytest.mark.parametrize("intent", [None, *(i.value for i in IntentType if i != IntentType.PROGRESS_UPDATE)])
def test_every_other_intent_keeps_its_reply(aggregator, intent, flags):
    assert _differences(aggregator, _grid("-", "real"), intent, flags) == []


@pytest.mark.parametrize("flags", CRISES, ids=str)
def test_a_crisis_turn_keeps_its_reply(aggregator, flags):
    assert _differences(aggregator, _grid("-", "real"), IntentType.PROGRESS_UPDATE.value, flags) == []


def test_the_safety_text_keeps_its_place(aggregator):
    assert _differences(aggregator, _grid("real", "weak", "canned"), IntentType.PROGRESS_UPDATE.value, SAFE) == []


def test_a_progress_update_without_a_canned_or_an_emotion_reply_keeps_its_reply(aggregator):
    grid = [results for results in _grid("-")
            if not any(r["success"] and (r["metadata"] or r["agent_type"] == "emotion") for r in results)]
    assert len(grid) > 50
    assert _differences(aggregator, grid, IntentType.PROGRESS_UPDATE.value, SAFE) == []


def test_a_progress_update_follows_the_rule_on_the_whole_grid(aggregator):
    for results in _grid("-"):
        shown = {r["agent_type"]: bool(r["metadata"]) for r in results if r["success"]}
        now = _now(aggregator, results, IntentType.PROGRESS_UPDATE.value, SAFE)
        if not shown:
            assert now is None
            continue
        reply, order, _ = now
        ranking = [a for a in ("therapy", "diagnosis", "chat", "emotion") if a in shown]
        real = [a for a in ranking if not shown[a]]
        assert set(order) == set(real or ranking)
        if "emotion" in real:
            place = 0 if shown.get("therapy") or len(real) == 1 else 1
            assert order[place] == "emotion" and TEXTS["emotion"] in reply
