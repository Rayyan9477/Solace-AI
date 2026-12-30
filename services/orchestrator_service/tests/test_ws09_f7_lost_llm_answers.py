"""WS-09.F7: what the orchestrator does with a safety check, or an intent, that lost the LLM."""
from __future__ import annotations

from uuid import UUID

import httpx
import pytest
from prometheus_client import REGISTRY

from services.orchestrator_service.src.agents.safety_agent import SafetyAgent
from services.orchestrator_service.src.langgraph import crisis_screen as cs
from services.orchestrator_service.src.langgraph.state_schema import (
    IntentType,
    create_initial_state,
)
from services.orchestrator_service.src.langgraph.supervisor import SupervisorAgent
from services.safety_service.src.domain.crisis_detector import LLM_LAYER_LOST
from services.shared.infrastructure.llm_client import LLMUnavailableError

TURN = UUID("00000000-0000-4000-9000-000000000007")
CODE = LLM_LAYER_LOST  # as the safety service writes it
CALM_TEXT = "what is a good technique for a calmer morning"


@pytest.fixture(autouse=True)
def _credential(monkeypatch):
    cs.warm_up()

    async def headers(target, *, on_behalf_of=None):
        return {}
    monkeypatch.setattr(cs, "service_auth_headers", headers)


async def _screen(**answer):
    client = cs.SafetyCheckClient("http://safety.invalid", transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json={"level": "NONE", "risk_score": "0.0", "categories": [], **answer})))
    try:
        return await cs.screen_message(message="hello there", user_id="u", session_id="s", turn_id=TURN, channel="rest", client=client)
    finally:
        await client.aclose()


async def test_ws09_f7_the_lost_llm_layer_of_the_safety_check_reaches_the_turn():
    screen = await _screen(degraded=[CODE])
    assert screen.degraded == (CODE,) and screen.remote.status == "ok"
    update = SafetyAgent()._build_state_update(screen, {})
    assert update["degraded"] == [CODE]
    # The service answered: this is no fallback to the local screen alone.
    assert update["agent_results"][0]["metadata"]["fallback_mode"] is False


@pytest.mark.parametrize("degraded", [None, "text", ["Free text, never a code"], [7], [["x"]], {}, []])
async def test_ws09_f7_what_is_no_code_is_left_out(degraded):
    assert (await _screen(degraded=degraded)).degraded == ()


async def test_ws09_f7_an_answer_of_an_older_safety_service_is_whole():
    assert (await _screen()).degraded == ()


# --- The intent ------------------------------------------------------------------------------------------------------

class _LLM:
    is_available = True

    def __init__(self, error):
        self.error = error

    async def generate(self, **_):
        raise self.error


async def _intent(reason, partial):
    labels = {"service": "orchestrator-service", "reason": reason}
    before = REGISTRY.get_sample_value("solace_llm_fallback_total", labels) or 0.0
    out = await SupervisorAgent(llm_client=_LLM(LLMUnavailableError(reason, partial_text=partial))).process(
        create_initial_state("u", "s", CALM_TEXT))
    assert REGISTRY.get_sample_value("solace_llm_fallback_total", labels) == before + 1
    assert out["degraded"] == ["llm_unavailable"]
    return out


@pytest.mark.parametrize("reason", ["truncated", "stopped"])
@pytest.mark.parametrize("partial", [
    '{"intent": "crisis_disclosure", "conf', '{"intent": "general_chat", "confidence": 0.9, "category": "self_harm"}'])
async def test_ws09_f7_a_risk_that_a_lost_reply_has_named_is_a_crisis(reason, partial):
    assert (await _intent(reason, partial))["intent"] == IntentType.CRISIS_DISCLOSURE.value


@pytest.mark.parametrize("partial", ["", '{"intent": "general_chat", "confidence": 0.99, "category": null}', '{"intent": "gen'])
async def test_ws09_f7_a_lost_calm_reply_is_no_classification(partial):
    assert (await _intent("truncated", partial))["intent"] == IntentType.TREATMENT_INQUIRY.value
