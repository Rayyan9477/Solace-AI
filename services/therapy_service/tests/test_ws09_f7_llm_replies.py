"""WS-09.F7: therapy never shows or stores a reply that was cut or filtered, and a turn goes to the LLM once."""
from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
import yaml
from botocore.exceptions import ClientError
from prometheus_client import REGISTRY

from services.shared.infrastructure.llm_client import (
    BedrockSettings,
    LLMClientSettings,
    LLMUnavailableError,
    UnifiedLLMClient,
)
from services.therapy_service.src.domain.service import (
    TherapyOrchestrator,
    TherapyOrchestratorSettings,
)
from services.therapy_service.src.domain.session_manager import SessionManager
from services.therapy_service.src.domain.technique_selector import TechniqueSelector
from services.therapy_service.src.infrastructure.context_assembler import (
    ContextAssembler,
    MemoryContext,
)
from services.therapy_service.src.schemas import RiskLevel, SessionPhase
from solace_clinical import crisis_resources, screen_text

UID = uuid4()
MESSAGE = "Could you give me the steps for a calmer evening"
FRAGMENT = "SYNTHETIC-FRAGMENT 1. First you call 988 and never"
WHOLE = "A synthetic whole reply."


@pytest.fixture(scope="module", autouse=True)
def _warm_lexicon():
    screen_text("warm up")


class _Bedrock:
    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []

    def converse(self, **request):
        self.requests.append(request)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        text, stop = reply
        return {"output": {"message": {"role": "assistant", "content": [{"text": text}]}}, "stopReason": stop}


async def _turn(bedrock, *, risk=RiskLevel.NONE, history=(), context=None):
    """One turn with the real LLM client; the result and the messages that the session keeps."""
    client = UnifiedLLMClient(
        LLMClientSettings(_env_file=None, provider="bedrock"), bedrock_settings=BedrockSettings(model_id="test.synthetic"),
        bedrock_client_factory=lambda **_: bedrock)
    await client.initialize()

    async def assemble(**_):
        return context

    assembler = context and SimpleNamespace(assemble=assemble, pinned_context=ContextAssembler.pinned_context)
    orchestrator = TherapyOrchestrator(settings=TherapyOrchestratorSettings(), session_manager=SessionManager(),
                                       technique_selector=TechniqueSelector(), llm_client=client, context_assembler=assembler)
    await orchestrator.initialize()
    try:
        started = await orchestrator.start_session(UID, uuid4(), {})
        session = orchestrator._session_manager.get_session(started.session_id)
        session.current_phase = SessionPhase.WORKING
        result = await orchestrator.process_message(started.session_id, UID, MESSAGE, list(history), reported_risk=risk)
        kept = orchestrator._session_manager.get_session(started.session_id).messages
        return result, str(kept), orchestrator.stats
    finally:
        await client.shutdown()


def _fallbacks(reason):
    return REGISTRY.get_sample_value("solace_llm_fallback_total", {"service": "therapy-service", "reason": reason}) or 0


@pytest.mark.parametrize("risk", [RiskLevel.NONE, RiskLevel.ELEVATED], ids=["calm", "at_risk"])
@pytest.mark.parametrize(("stop", "reason", "asked"), [
    ("max_tokens", "truncated", 2), ("model_context_window_exceeded", "truncated", 1),
    ("content_filtered", "stopped", 1), ("guardrail_intervened", "stopped", 1)])
async def test_ws09_f7_a_cut_or_filtered_reply_is_neither_shown_nor_stored(stop, reason, asked, risk):
    before, bedrock = _fallbacks(reason), _Bedrock((FRAGMENT, stop))
    result, kept, stats = await _turn(bedrock, risk=risk)
    assert result.success and result.response_text and "FRAGMENT" not in result.response_text + kept
    assert "llm_unavailable" in result.degraded and _fallbacks(reason) == before + 1
    assert (stats["llm_responses"], stats["llm_fallbacks"], len(bedrock.requests)) == (0, 1, asked)
    if risk is RiskLevel.ELEVATED:
        # The resources never depend on the reply that was lost.
        assert all(resource["contact"] in result.response_text for resource in crisis_resources("en-US"))


async def test_ws09_f7_a_reply_that_needed_more_room_is_shown_whole():
    bedrock = _Bedrock((FRAGMENT, "max_tokens"), (WHOLE, "end_turn"))
    result, kept, stats = await _turn(bedrock)
    assert result.response_text == WHOLE and result.degraded == [] and "FRAGMENT" not in kept
    assert (stats["llm_responses"], stats["llm_fallbacks"]) == (1, 0)


def _alert_reasons():
    """The reasons that the alert LlmAnswersLost counts."""
    rules = yaml.safe_load((Path(__file__).resolve().parents[3] / "infrastructure/prometheus/rules/solace.yml").read_text())
    [expr] = [rule["expr"] for group in rules["groups"] for rule in group["rules"] if rule["alert"] == "LlmAnswersLost"]
    return set(re.search(r'reason=~"([^"]+)"', expr)[1].split("|"))


def _all_fallbacks():
    return {sample.labels["reason"]: sample.value for metric in REGISTRY.collect() for sample in metric.samples
            if sample.name == "solace_llm_fallback_total" and sample.labels["service"] == "therapy-service"}


async def _counted(bedrock):
    """The reasons that one turn counts."""
    before = _all_fallbacks()
    result, _, stats = await _turn(bedrock)
    assert result.success and result.response_text and result.degraded and stats["llm_fallbacks"] == 1
    return {reason: value - before.get(reason, 0) for reason, value in _all_fallbacks().items() if value != before.get(reason, 0)}


@pytest.mark.parametrize("code", ["ThrottlingException", "AccessDeniedException", "ResourceNotFoundException", "InternalServerException"])
async def test_ws09_f7_an_error_of_the_provider_is_counted_as_one(code):
    bedrock = _Bedrock(ClientError({"Error": {"Code": code, "Message": "synthetic"}}, "Converse"))
    assert await _counted(bedrock) == {"provider_error": 1} and "provider_error" in _alert_reasons()


@pytest.mark.parametrize(("error", "is_off"), [
    *((LLMUnavailableError(reason), False) for reason in (
        "timeout", "provider_error", "setting_refused", "empty_response", "truncated", "stopped")),
    (TimeoutError(), False), (RuntimeError("synthetic"), False),
    (LLMUnavailableError("not_configured"), True), (LLMUnavailableError("disabled"), True),
], ids=lambda value: value if isinstance(value, bool) else getattr(value, "reason", type(value).__name__))
async def test_ws09_f7_the_alert_sees_every_failure_and_not_an_llm_that_is_off(error, is_off, monkeypatch):
    async def generate(*_, **__):
        raise error

    monkeypatch.setattr(UnifiedLLMClient, "generate", generate)
    counted = await _counted(_Bedrock((WHOLE, "end_turn")))
    assert list(counted.values()) == [1]
    assert counted.keys() <= {"unavailable"} if is_off else counted.keys() <= _alert_reasons()


def _context(turns):
    """What memory writes for therapy; its search finds the turns that hold the words of the message."""
    said = [f"{role.capitalize()}: {text}" for role, text in turns]
    return MemoryContext(assembled_context="\n\n".join([
        "[System]\nmemory's own prompt", "[Known Facts]\n- SYNTHETIC-FACT", "\n".join(["[Conversation History]", *said]),
        "\n".join(["[Retrieved Context]", f"- {turns[0][1]}", "- SYNTHETIC-OLDER-SESSION"]),
        f"[Current Message]\nUser: {MESSAGE}"]))


def _sent(bedrock):
    [request] = bedrock.requests
    system = "\n".join(block["text"] for block in request["system"])
    return system, "\n".join(block["text"] for turn in request["messages"] for block in turn["content"])


TURNS = [("user" if n % 2 == 0 else "assistant", f"SYNTHETIC-TURN-{n:02d}") for n in range(16)]


async def test_ws09_f7_every_turn_goes_to_the_llm_once_within_the_limit():
    bedrock = _Bedrock((WHOLE, "end_turn"))
    history = [{"role": role, "content": text} for role, text in TURNS[-10:]]
    await _turn(bedrock, history=history, context=_context(TURNS[-10:]))
    system, said = _sent(bedrock)
    assert [said.count(text) for _, text in TURNS] == [0] * 6 + [1] * 10
    assert said.count("SYNTHETIC-OLDER-SESSION") == said.count("SYNTHETIC-FACT") == said.count(MESSAGE) == 1
    assert "SYNTHETIC" not in system


async def test_ws09_f7_without_a_history_memory_gives_the_ten_newest_turns():
    bedrock = _Bedrock((WHOLE, "end_turn"))
    await _turn(bedrock, context=_context(TURNS))
    system, said = _sent(bedrock)
    turns = said.partition("[Retrieved Context]")[0]
    assert [turns.count(text) for _, text in TURNS] == [0] * 6 + [1] * 10 and "SYNTHETIC" not in system


async def test_ws09_f7_without_a_history_a_turn_that_the_search_found_is_there_once():
    bedrock = _Bedrock((WHOLE, "end_turn"))
    await _turn(bedrock, context=_context(TURNS[-10:]))
    assert [_sent(bedrock)[1].count(text) for _, text in TURNS[-10:]] == [1] * 10
