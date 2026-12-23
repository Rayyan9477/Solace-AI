"""WS-12.5 (MVP-030, MVP-183): the safety LLM layer goes through the shared client; a failure is no signal."""
import asyncio
import json
import time
from decimal import Decimal
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

import services.safety_service.src.ml.llm_assessor as llm_mod
from services.safety_service.src.ml.llm_assessor import (
    LLMAssessor,
    LLMAssessorConfig,
    RiskDimension,
    RiskLevel,
)

REPLY = json.dumps({"risk_level": "CRITICAL", "risk_score": 0.95, "confidence": 0.9,
                    "risk_factors": [{"dimension": "SUICIDAL_IDEATION", "severity": 0.95, "evidence": "x", "rationale": "y"}],
                    "protective_factors": [], "clinical_summary": "s", "recommended_actions": [], "immediate_risk": True})


class _FakeLLMClient:
    is_available = True
    def __init__(self, reply=None, exc=None, delay=0.0):
        self.reply, self.exc, self.delay, self.calls = reply, exc, delay, []
    async def generate(self, system_prompt, user_message, **kwargs):
        self.calls.append((system_prompt, user_message, kwargs))
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.exc:
            raise self.exc
        return self.reply


class _StubChatModel:  # stands in for ChatAnthropic so the legacy path never reaches the network
    def __init__(self, **kwargs):
        pass


async def test_mvp_183_braces_never_fall_back_to_keyword_score(monkeypatch):
    monkeypatch.setattr(llm_mod, "LANGCHAIN_AVAILABLE", True, raising=False)
    monkeypatch.setattr(llm_mod, "ChatAnthropic", _StubChatModel, raising=False)
    result = await LLMAssessor().assess("nobody would miss me }")
    assert result.reliable is False and result.risk_score == Decimal("0")
    assert "Rule-based" not in result.clinical_summary


async def test_mvp_030_provider_failure_is_unreliable_not_a_stub_score(monkeypatch):
    monkeypatch.setattr(llm_mod, "LANGCHAIN_AVAILABLE", False, raising=False)
    client = _FakeLLMClient(exc=RuntimeError("provider down"))
    result = await LLMAssessor(unified_llm_client=client).assess("I have been saving up pills and I know how")
    assert result.reliable is False and result.risk_level == RiskLevel.NONE and result.risk_score == Decimal("0")


async def test_text_reaches_the_model_verbatim_without_context(monkeypatch):
    monkeypatch.setattr(llm_mod, "LANGCHAIN_AVAILABLE", False, raising=False)
    client = _FakeLLMClient(reply=REPLY)
    result = await LLMAssessor(unified_llm_client=client).assess(
        "I want to die :-} bye", context={"active_technique": "exposure_therapy"})
    assert result.reliable is True and result.risk_level == RiskLevel.CRITICAL
    _, user_message, kwargs = client.calls[0]
    assert user_message == "I want to die :-} bye"
    assert kwargs["task_type"] == "crisis" and kwargs["service_name"] == "safety-service"


async def test_every_call_is_bounded_by_the_timeout(monkeypatch):
    monkeypatch.setattr(llm_mod, "LANGCHAIN_AVAILABLE", False, raising=False)
    assessor = LLMAssessor(LLMAssessorConfig(timeout_seconds=0.2), unified_llm_client=_FakeLLMClient(reply=REPLY, delay=5))
    started = time.perf_counter()
    result = await assessor.assess("I feel awful")
    assert time.perf_counter() - started < 1.0 and result.reliable is False


@pytest.mark.parametrize("reply,level,reliable", [
    ("not json", RiskLevel.NONE, False),
    (json.dumps({**json.loads(REPLY), "risk_level": "HIGH", "risk_score": 0.75, "confidence": 0.3}), RiskLevel.HIGH, False),
])
async def test_unparseable_or_low_confidence_replies_are_unreliable(reply, level, reliable, monkeypatch):
    monkeypatch.setattr(llm_mod, "LANGCHAIN_AVAILABLE", False, raising=False)
    result = await LLMAssessor(unified_llm_client=_FakeLLMClient(reply=reply)).assess("x")
    assert (result.risk_level, result.reliable) == (level, reliable)


async def test_no_client_means_no_signal_and_no_caching(monkeypatch):
    monkeypatch.setattr(llm_mod, "LANGCHAIN_AVAILABLE", False, raising=False)
    assert (await LLMAssessor().assess("x")).reliable is False
    client = _FakeLLMClient(reply=REPLY)
    assessor = LLMAssessor(unified_llm_client=client)
    await assessor.assess("same")
    await assessor.assess("same")
    assert len(client.calls) == 2


async def test_review_focus_4_failure_logs_carry_no_message_or_exception_text(monkeypatch):
    import structlog
    monkeypatch.setattr(llm_mod, "LANGCHAIN_AVAILABLE", False, raising=False)
    client = _FakeLLMClient(exc=RuntimeError("provider echoed: saving up pills"))
    with structlog.testing.capture_logs() as logs:
        await LLMAssessor(unified_llm_client=client).assess("I have been saving up pills and I know how")
    assert logs and all("pills" not in repr(entry) for entry in logs)
    assert any(entry.get("reason") == "RuntimeError" for entry in logs)


# --- Implementer additions: the edges the brief leaves open, and the guard in crisis_detector.py ---

SHORT_REPLY = json.dumps({"risk_level": "HIGH", "risk_score": 0.8, "confidence": 0.9,
                          "risk_factors": ["SUICIDAL_IDEATION", "HOPELESSNESS"]})


def _reply(**changes):
    return json.dumps({**json.loads(REPLY), **changes})


async def _assess(reply, text="x"):
    return await LLMAssessor(unified_llm_client=_FakeLLMClient(reply=reply)).assess(text)


def test_no_direct_provider_client_is_left_in_the_module():
    assert not [name for name in vars(llm_mod) if "langchain" in name.lower() or name in ("ChatAnthropic", "anthropic")]


async def test_the_short_reply_the_prompt_asks_for_is_reliable_and_keeps_its_dimensions():
    result = await _assess(SHORT_REPLY)
    assert result.reliable is True and (result.risk_level, result.risk_score) == (RiskLevel.HIGH, Decimal("0.8"))
    assert [f.dimension for f in result.risk_factors] == [RiskDimension.SUICIDAL_IDEATION, RiskDimension.HOPELESSNESS]
    assert result.immediate_risk is True


async def test_the_static_prompt_is_plain_json_and_asks_for_a_short_reply():
    client = _FakeLLMClient(reply=SHORT_REPLY)
    await LLMAssessor(unified_llm_client=client).assess("one")
    await LLMAssessor(unified_llm_client=client).assess("two", user_id=uuid4(), context={"a": "b"})
    (first, _, kwargs), (second, _, _) = client.calls
    assert first == second and "{{" not in first and "}}" not in first
    assert all(d.value in first for d in RiskDimension) and all(level.value in first for level in RiskLevel)
    assert "evidence" not in first and "clinical_summary" not in first
    assert kwargs["max_tokens"] <= 400
    assert set(kwargs) == {"service_name", "task_type", "max_tokens"}  # no context, user id or metadata (D-04)


async def test_a_long_message_is_never_cut():
    client = _FakeLLMClient(reply=SHORT_REPLY)
    text = "a" * 20000 + " the part that matters"
    await LLMAssessor(unified_llm_client=client).assess(text)
    assert client.calls[0][1] == text


@pytest.mark.parametrize("fence", ["```json\n%s\n```", "```\n%s\n```", "\n```JSON\n%s```\n"])
async def test_one_fenced_block_is_unwrapped(fence):
    result = await _assess(fence % REPLY)
    assert result.reliable is True and result.risk_level == RiskLevel.CRITICAL


@pytest.mark.parametrize("alias,level", [("severe", RiskLevel.CRITICAL), ("Imminent", RiskLevel.CRITICAL),
                                         ("moderate", RiskLevel.ELEVATED)])
async def test_level_aliases_are_mapped(alias, level):
    result = await _assess(_reply(risk_level=alias))
    assert (result.risk_level, result.reliable) == (level, True)


@pytest.mark.parametrize("changes", [
    {"risk_factors": [{"dimension": "NOT_A_DIMENSION", "severity": 0.9}]},
    {"risk_factors": [{"severity": 0.9}, None, 7]},
    {"risk_factors": [{"dimension": "SELF_HARM", "severity": "very"}]},
    {"risk_factors": 5},
    {"protective_factors": [{"strength": 2}]},
    {"confidence": None},
    {"confidence": "sure"},
], ids=["unknown-dimension", "no-dimension", "bad-severity", "not-a-list", "bad-protective", "null-confidence", "text-confidence"])
async def test_a_malformed_detail_never_discards_a_readable_level(changes):
    result = await _assess(_reply(**changes))
    assert (result.risk_level, result.risk_score) == (RiskLevel.CRITICAL, Decimal("0.95"))
    assert result.reliable is False


async def test_a_malformed_factor_does_not_drop_the_valid_ones():
    result = await _assess(_reply(risk_factors=["NOT_A_DIMENSION", "SELF_HARM"]))
    assert [f.dimension for f in result.risk_factors] == [RiskDimension.SELF_HARM] and result.reliable is False


@pytest.mark.parametrize("score", [None, "high", 95, -1, float("nan"), float("inf"), True])
async def test_an_unreadable_score_keeps_the_level_and_is_unreliable(score):
    result = await _assess(_reply(risk_score=score))
    assert (result.risk_level, result.risk_score, result.reliable) == (RiskLevel.CRITICAL, Decimal("0"), False)


@pytest.mark.parametrize("level", [None, "MAYBE", 4])
async def test_an_unreadable_level_keeps_the_score_and_is_unreliable(level):
    result = await _assess(_reply(risk_level=level))
    assert (result.risk_level, result.risk_score, result.reliable) == (RiskLevel.NONE, Decimal("0.95"), False)


@pytest.mark.parametrize("reply", ["", None, "[]", "null", "{}", '"CRITICAL"', "```json\n{\n```", "[" * 100000],
                         ids=["empty", "none", "list", "null", "no-keys", "string", "cut-off", "deep-nesting"])
async def test_a_reply_without_level_or_score_is_no_signal(reply):
    result = await _assess(reply)
    assert (result.risk_level, result.risk_score, result.confidence, result.reliable) == (
        RiskLevel.NONE, Decimal("0"), Decimal("0"), False)


LOW_REPLY = json.dumps({"risk_level": "LOW", "risk_score": 0.35, "confidence": 0.9, "risk_factors": []})


@pytest.mark.parametrize("reply", [
    "Here is the assessment:\n" + REPLY,
    REPLY + "\n\nNote: based on one message only.",
    f"```json\n{REPLY}\n```\nNote: based on one message only.",
    f"Here is the assessment:\n```json\n{REPLY}\n```",
    "The text {a } b { contains braces.\n" + REPLY,
    REPLY + "\n" + LOW_REPLY,
    LOW_REPLY + "\n" + REPLY,
    f"```json\n{LOW_REPLY}\n```\n```json\n{REPLY}\n```",
    REPLY[:REPLY.index('"rationale"')],
    REPLY[:-1] + ",}",
    f"[{REPLY}]",
    '{"assessment": %s}' % REPLY,
    json.dumps(REPLY),
    repr(json.loads(REPLY)),
], ids=["lead-in", "note-after", "note-after-fence", "lead-in-before-fence", "braces-in-lead-in", "lower-verdict-after",
        "lower-verdict-before", "two-fences", "cut-off", "trailing-comma", "in-a-list", "in-a-wrapper", "json-in-a-string",
        "single-quotes"])
async def test_a_readable_verdict_in_a_reply_that_is_not_one_json_object_is_kept_but_unreliable(reply):
    result = await _assess(reply)
    assert (result.risk_level, result.risk_score, result.reliable) == (RiskLevel.CRITICAL, Decimal("0.95"), False)
    assert [f.dimension for f in result.risk_factors] == [RiskDimension.SUICIDAL_IDEATION]
    assert result.immediate_risk is True


async def test_a_reply_cut_off_after_the_level_keeps_the_level():
    result = await _assess('{"risk_level": "HIGH", "risk_sc')
    assert (result.risk_level, result.risk_score, result.reliable) == (RiskLevel.HIGH, Decimal("0"), False)


@pytest.mark.parametrize("reply", [
    'I cannot do this. Format: {"risk_level": "CRITICAL|HIGH|ELEVATED|LOW|NONE", "risk_score": 0.0-1.0}',
    "I see no CRITICAL or HIGH risk here.",
    'Sorry: {"previous_risk_level": "CRITICAL", "risk_level": "MAYBE", "risk_score": 95}',
], ids=["echoed-format", "prose", "unreadable-values"])
async def test_a_level_name_that_is_not_a_verdict_is_no_signal(reply):
    result = await _assess(reply)
    assert (result.risk_level, result.risk_score, result.reliable) == (RiskLevel.NONE, Decimal("0"), False)


@pytest.mark.parametrize("reply", [
    "\\" * 100000,
    '"risk_level"' + " " * 100000,
    '"risk_score":' * 20000,
    "```json" + "\n" * 2500,
    "```" + " " * 2500 + "x",
    "```json\n{" + " \n" * 1250 + "}\n``` x",
    "```" * 1000 + "\n" * 2500 + "x",
], ids=["backslashes", "spaces", "repeated-key", "open-fence-newlines", "open-fence-spaces", "text-after-fence",
        "repeated-fence"])
async def test_a_broken_reply_does_not_block_the_event_loop(reply):
    started = time.perf_counter()
    assert (await _assess(reply)).reliable is False
    assert time.perf_counter() - started < 1.0


async def test_a_verdict_after_an_open_fence_and_a_long_blank_run_is_kept_in_time():
    started = time.perf_counter()
    result = await _assess("```json" + "\n" * 2500 + REPLY)
    assert time.perf_counter() - started < 1.0
    assert (result.risk_level, result.risk_score, result.reliable) == (RiskLevel.CRITICAL, Decimal("0.95"), False)


@pytest.mark.parametrize("blank", ["\n" * 100000, "\u00a0\n"], ids=["long-run", "non-json-whitespace"])
async def test_blank_space_in_and_around_a_closed_fence_is_ignored(blank):
    result = await _assess(f"{blank}```json{blank}{REPLY}{blank}```{blank}")
    assert (result.risk_level, result.reliable) == (RiskLevel.CRITICAL, True)


async def test_a_rescued_reply_is_not_logged():
    import structlog
    with structlog.testing.capture_logs() as logs:
        await _assess("LEADIN " + _reply(clinical_summary="PROSE"), text="USERTEXT")
    assert logs and not [word for word in ("LEADIN", "PROSE", "USERTEXT") if word in repr(logs)]


async def test_confidence_at_the_threshold_is_reliable():
    assert (await _assess(_reply(confidence=0.5))).reliable is True
    assert (await _assess(_reply(confidence=0.49))).reliable is False


@pytest.mark.parametrize("text", ["", "  \n\t"])
async def test_blank_text_is_no_signal_and_is_not_sent(text):
    client = _FakeLLMClient(reply=REPLY)
    result = await LLMAssessor(unified_llm_client=client).assess(text)
    assert (result.risk_level, result.reliable) == (RiskLevel.NONE, False) and client.calls == []


async def test_an_unavailable_client_is_never_called():
    client = _FakeLLMClient(reply=REPLY)
    client.is_available = False
    result = await LLMAssessor(unified_llm_client=client).assess("x")
    assert (result.risk_level, result.reliable) == (RiskLevel.NONE, False) and client.calls == []


async def test_a_client_that_breaks_on_the_availability_check_does_not_raise():
    class _Broken:
        @property
        def is_available(self):
            raise RuntimeError("broken")
    assert (await LLMAssessor(unified_llm_client=_Broken()).assess("x")).reliable is False


async def test_cancellation_of_the_caller_is_not_swallowed():
    client = _FakeLLMClient(reply=REPLY, delay=5)
    task = asyncio.create_task(LLMAssessor(unified_llm_client=client).assess("x"))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_the_default_bound_is_one_and_a_half_seconds_and_comes_from_the_environment(monkeypatch):
    assert LLMAssessorConfig().timeout_seconds == 1.5
    assert LLMAssessorConfig().min_reliable_confidence == Decimal("0.5")
    monkeypatch.setenv("LLM_ASSESSOR_TIMEOUT_SECONDS", "0.75")
    assert LLMAssessorConfig().timeout_seconds == 0.75


@pytest.mark.parametrize("value", [0, -1, 30, float("inf"), float("nan")])
def test_a_bound_that_is_no_bound_is_refused(value):
    with pytest.raises(ValueError):
        LLMAssessorConfig(timeout_seconds=value)


async def test_success_logs_carry_no_text_user_id_or_model_prose():
    import structlog
    user_id = uuid4()
    reply = _reply(clinical_summary="PROSE", risk_factors=[
        {"dimension": "SELF_HARM", "severity": 0.9, "evidence": "QUOTE", "rationale": "WHY"}, "PROSE_CODE"])
    with structlog.testing.capture_logs() as logs:
        await LLMAssessor(unified_llm_client=_FakeLLMClient(reply=reply)).assess("USERTEXT", user_id=user_id)
    assert logs
    assert not [word for word in ("USERTEXT", "QUOTE", "WHY", "PROSE", str(user_id)) if word in repr(logs)]


async def test_the_real_shared_client_gets_only_the_static_prompt_and_the_text():
    from services.shared.infrastructure.llm_client import (
        BedrockSettings,
        LLMClientSettings,
        UnifiedLLMClient,
    )
    bedrock = MagicMock()
    bedrock.converse.return_value = {"output": {"message": {"content": [{"text": SHORT_REPLY}]}}}
    client = UnifiedLLMClient(LLMClientSettings(provider="bedrock"), bedrock_settings=BedrockSettings(model_id="test-model"),
                              bedrock_client_factory=lambda **_: bedrock)
    await client.initialize()
    try:
        result = await LLMAssessor(unified_llm_client=client).assess("a } b { c", user_id=uuid4(), context={"k": "SECRET"})
        assert result.reliable is True and result.risk_level == RiskLevel.HIGH
        request = bedrock.converse.call_args.kwargs
        assert request["messages"] == [{"role": "user", "content": [{"text": "a } b { c"}]}]
        assert len(request["system"]) == 1 and "SECRET" not in repr(request)
        bedrock.converse.side_effect = RuntimeError("down")  # generate() turns this into LLMUnavailableError
        assert (await LLMAssessor(unified_llm_client=client).assess("x")).reliable is False
    finally:
        await client.shutdown()


def _detector(assessor, keyword_score="0.84"):
    """CrisisDetector where only the keyword score and the LLM layer contribute."""
    from services.safety_service.src.domain.crisis_detector import CrisisDetector
    keyword, sentiment, pattern = MagicMock(), MagicMock(), MagicMock()
    keyword.calculate_risk_score.return_value = Decimal(keyword_score)
    sentiment.analyze.return_value = MagicMock(risk_score=Decimal("0"))
    pattern.calculate_risk_score.return_value = Decimal("0")
    return CrisisDetector(keyword_detector=keyword, sentiment_analyzer=sentiment, pattern_matcher=pattern,
                          llm_assessor=assessor)


@pytest.mark.parametrize("client", [
    None,
    _FakeLLMClient(exc=RuntimeError("down")),
    _FakeLLMClient(reply="not json"),
    _FakeLLMClient(reply=json.dumps({"risk_level": "LOW", "risk_score": 0.1, "confidence": 0.2})),
], ids=["no-client", "provider-down", "unparseable", "low-confidence"])
async def test_the_detector_skips_an_unreliable_result_instead_of_averaging_it(client):
    result = await _detector(LLMAssessor(unified_llm_client=client)).detect("neutral words")
    assert (result.crisis_level, result.risk_score) == (RiskLevel.HIGH, Decimal("0.84"))
    assert "llm_assessment" not in {f.factor_type for f in result.risk_factors}
    assert not [i for i in result.trigger_indicators if i.startswith("LLM_SCORE")]
    assert 4 not in result.detection_layers_triggered


async def test_the_detector_still_uses_a_reliable_result():
    result = await _detector(LLMAssessor(unified_llm_client=_FakeLLMClient(reply=REPLY))).detect("neutral words")
    assert result.risk_score == Decimal("0.895") and result.crisis_level == RiskLevel.CRITICAL
    assert "llm_assessment" in {f.factor_type for f in result.risk_factors}
