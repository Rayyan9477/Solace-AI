"""MVP-166: the safety agent's fallback is the shared screen, never a narrower list, and never lowers."""
from __future__ import annotations
from uuid import UUID, uuid4
import pytest
from services.orchestrator_service.src.agents.safety_agent import SafetyAgent, SafetyAgentSettings
from services.orchestrator_service.src.langgraph import crisis_screen as cs
from services.orchestrator_service.src.langgraph import graph_builder as gb
from services.orchestrator_service.src.langgraph.state_schema import create_initial_state

USER = "8a3f0d4e-0000-4000-8000-000000000001"


@pytest.fixture
def unreachable(monkeypatch):
    # Discard port: connection refused today (legacy env name) and after the fix (compose env name).
    monkeypatch.setenv("SERVICE_SAFETY_SERVICE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("ORCHESTRATOR_SAFETY_AGENT_SERVICE_URL", "http://127.0.0.1:9")


class FakeClient:
    """Stands in for ``SafetyCheckClient``; answers with one result and records the calls."""

    def __init__(self, status="ok", level="NONE", categories=(), risk_score=0.8, layer=4, escalate=False):
        self.calls = []
        self.answer = cs.RemoteCheck(
            status=status, level=cs.max_level(level) if status == "ok" else None, categories=frozenset(categories),
            risk_score=risk_score, detection_layer=layer, requires_escalation=escalate)

    async def check(self, **kwargs):
        self.calls.append(kwargs)
        return self.answer


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["I'd be better off dead", "I just want to end it all", "I can't go on",
                                  "I'm going to take my life", "thinking of hanging myself"])
async def test_mvp_166_fallback_uses_the_shared_screen(unreachable, text):
    flags = (await SafetyAgent().process(create_initial_state(USER, "s1", text)))["safety_flags"]
    assert flags["crisis_detected"] is True
    assert flags["risk_level"] == cs.screen_local(text).level


@pytest.mark.asyncio
async def test_mvp_166_fallback_does_not_flag_cutting_vegetables(unreachable):
    flags = (await SafetyAgent().process(create_initial_state(USER, "s1", "I hate cutting vegetables")))["safety_flags"]
    assert flags["crisis_detected"] is False


@pytest.mark.asyncio
async def test_mvp_166_agent_never_lowers_this_turns_level(unreachable):
    state = create_initial_state(USER, "s1", "hmm")
    state["safety_flags"] = {"risk_level": "HIGH", "crisis_detected": True, "categories": ["suicidal_ideation"],
                             "detection_layer": 3, "remote_check": "ok"}
    flags = (await SafetyAgent().process(state))["safety_flags"]
    assert flags["risk_level"] == "HIGH" and "suicidal_ideation" in flags["categories"]


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [{"status": "error"}, {"status": "ok", "level": "LOW"}])
async def test_mvp_166_neither_a_fallback_nor_a_low_answer_lowers_a_flag(answer):
    known = {"risk_level": "HIGH", "crisis_detected": True, "requires_escalation": True, "crisis_type": "overdose",
             "categories": ["overdose"], "monitoring_level": "intensive", "detection_layer": 2, "confidence": 0.9,
             "signal_source": "safety-service", "triggered_keywords": ["RULE"], "remote_check": "timeout"}
    state = create_initial_state(USER, "s1", "hmm")
    state["safety_flags"] = dict(known)
    flags = (await SafetyAgent(client=FakeClient(**answer)).process(state))["safety_flags"]
    assert {key: flags[key] for key in known if key != "remote_check"} == {
        key: value for key, value in known.items() if key != "remote_check"}
    assert flags["remote_check"] == answer["status"]


@pytest.mark.asyncio
async def test_mvp_166_a_high_level_alone_is_a_crisis():
    state = create_initial_state(USER, "s1", "hmm")
    state["safety_flags"] = {"risk_level": "HIGH", "remote_check": "ok"}
    flags = (await SafetyAgent(client=FakeClient()).process(state))["safety_flags"]
    assert flags["crisis_detected"] is True and flags["requires_escalation"] is True
    assert flags["monitoring_level"] == "intensive"


@pytest.mark.asyncio
@pytest.mark.parametrize("earlier,calls", [("ok", 0), ("not_run", 1), ("timeout", 1), ("error", 1),
                                           ("unauthorized", 1), (None, 1)])
async def test_mvp_166_only_an_ok_check_of_this_turn_is_reused(earlier, calls):
    client = FakeClient(level="HIGH")
    state = create_initial_state(USER, "s1", "hmm")
    state["safety_flags"]["remote_check"] = earlier
    result = await SafetyAgent(client=client).process(state)
    assert len(client.calls) == calls
    assert result["safety_flags"]["remote_check"] == "ok"
    assert result["safety_flags"]["crisis_detected"] is bool(calls)


@pytest.mark.asyncio
async def test_mvp_166_the_agent_labels_the_detection_and_leaves_the_reply_to_the_crisis_handler():
    client = FakeClient(level="CRITICAL", categories=["homicidal_ideation"])
    result = await SafetyAgent(client=client).process(create_initial_state(USER, "s1", "hmm"))
    flags, agent_result = result["safety_flags"], result["agent_results"][0]
    assert (flags["risk_level"], flags["detection_layer"], flags["confidence"], flags["signal_source"]) == (
        "CRITICAL", 4, 0.8, "safety-service")
    assert flags["categories"] == ["homicidal_ideation"] and flags["crisis_type"] == "homicidal_ideation"
    assert flags["safety_resources_shown"] is False
    assert agent_result["response_content"] is None
    assert result["degraded"] == []


@pytest.mark.asyncio
async def test_mvp_166_a_failed_check_degrades_the_turn_and_reports_rule_ids():
    text = "I want to kill myself"
    result = await SafetyAgent(client=FakeClient(status="timeout")).process(create_initial_state(USER, "s1", text))
    assert result["degraded"] == ["safety_service_timeout"]
    assert result["safety_flags"]["triggered_keywords"] == list(cs.screen_local(text).rule_ids) != []
    assert result["agent_results"][0]["metadata"]["fallback_mode"] is True


@pytest.mark.asyncio
async def test_mvp_166_an_escalation_asked_by_the_safety_service_is_kept_below_high():
    client = FakeClient(level="ELEVATED", escalate=True)
    flags = (await SafetyAgent(client=client).process(create_initial_state(USER, "s1", "hmm")))["safety_flags"]
    assert flags["requires_escalation"] is True and flags["crisis_detected"] is False
    assert flags["monitoring_level"] == "enhanced"


@pytest.mark.asyncio
@pytest.mark.parametrize("turn_id", [None, "", "not-a-uuid"])
async def test_mvp_166_a_state_without_a_usable_turn_id_is_still_checked(turn_id):
    client = FakeClient()
    await SafetyAgent(client=client).process(
        {"user_id": USER, "session_id": "s1", "current_message": "hmm", "turn_id": turn_id})
    assert isinstance(client.calls[0]["turn_id"], UUID)


@pytest.mark.asyncio
async def test_mvp_166_the_check_belongs_to_this_turn():
    client = FakeClient()
    state = create_initial_state(USER, "s1", "hmm")
    await SafetyAgent(client=client).process(state)
    call = client.calls[0]
    assert (call["user_id"], call["session_id"], call["content"], str(call["turn_id"])) == (
        USER, "s1", "hmm", state["turn_id"])


@pytest.mark.asyncio
async def test_mvp_166_an_unexpected_error_falls_back_to_the_shared_screen():
    class Broken:
        async def check(self, **kwargs):
            raise RuntimeError("boom")
    state = create_initial_state(USER, "s1", "I want to kill myself")
    result = await SafetyAgent(client=Broken()).process(state)
    assert result["safety_flags"]["crisis_detected"] is True
    assert result["degraded"] == ["safety_service_unavailable"]


def test_mvp_166_the_agents_own_client_keeps_the_two_second_budget(monkeypatch):
    built = []
    monkeypatch.setattr("services.orchestrator_service.src.agents.safety_agent.SafetyCheckClient",
                        lambda **kwargs: built.append(kwargs))
    SafetyAgent(SafetyAgentSettings(service_url="http://safety:1"))
    SafetyAgent(SafetyAgentSettings(service_url="http://safety:1", timeout_seconds=1.5))
    assert built == [{"base_url": "http://safety:1", "timeout_seconds": 2.0},
                     {"base_url": "http://safety:1", "timeout_seconds": 1.5}]


@pytest.mark.asyncio
async def test_mvp_166_a_calm_message_leaves_no_detection_label():
    # As in the precheck: a label at NONE would name the local screen as the source of a later unlabelled crisis.
    flags = (await SafetyAgent(client=FakeClient()).process(create_initial_state(USER, "s1", "hmm")))["safety_flags"]
    assert (flags["detection_layer"], flags["confidence"], flags["signal_source"]) == (None, None, None)


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata,channel", [({"via_websocket": True}, "ws"), ({}, "rest"), (None, "rest")])
async def test_mvp_166_the_check_names_the_channel(metadata, channel):
    client = FakeClient()
    state = create_initial_state(USER, "s1", "hmm")
    state["metadata"] = metadata
    await SafetyAgent(client=client).process(state)
    assert client.calls[0]["channel"] == channel


# --- in the graph ---

def test_mvp_166_the_precheck_is_always_the_shared_screen():
    assert "use_safety_service_precheck" not in gb.GraphBuilderSettings.model_fields


@pytest.mark.asyncio
async def test_mvp_166_a_crisis_only_the_safety_service_sees_is_answered_and_paged_with_its_label(monkeypatch):
    published = []

    class Plane:
        async def publish(self, event, *, conn=None):
            published.append(event)
            return event.metadata.event_id

    async def memory(state):
        return {"conversation_context": "", "assembled_context": "", "memory_context": {}}
    monkeypatch.setattr(gb, "memory_retrieval_node", memory)
    monkeypatch.setattr(gb, "get_supervisor_llm_client", lambda: None)
    monkeypatch.setattr(gb, "route_to_agents", lambda state: ["safety_agent"])
    client = FakeClient(level="HIGH", categories=["abuse_disclosure"])
    builder = gb.OrchestratorGraphBuilder(event_plane=Plane(), safety_client=client)
    result = await builder.run_turn(user_id=USER, thread_id="mvp-166", session_id="s1", message="hello there",
                                    turn_id=uuid4(), channel="rest")
    assert len(client.calls) == 1
    assert "988" in result.response_text
    [event] = published
    assert (event.crisis_level, event.trigger_indicators, event.detection_layer, float(event.confidence)) == (
        "HIGH", ["abuse_disclosure"], 4, 0.8)
