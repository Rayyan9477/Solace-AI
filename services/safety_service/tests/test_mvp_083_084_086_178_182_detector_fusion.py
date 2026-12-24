"""WS-12.6: the detector takes the maximum of the shared lexicon, the LLM, the context and the trajectory.

MVP-030 and MVP-084 (nothing dilutes or lowers a crisis), MVP-083 (one 0.85 threshold), MVP-086 (neutral text is NONE),
MVP-178 (weak words never add up) and MVP-182 (context-free words need a self-reference)."""
import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest
import structlog
from pydantic import ValidationError

from services.safety_service.src.domain.crisis_detector import (
    CrisisDetector,
    CrisisDetectorSettings,
    _crisis_level_from_score,
)
from services.safety_service.src.domain.factory import build_crisis_detector
from services.safety_service.src.ml.llm_assessor import LLMAssessor
from solace_clinical import CATEGORIES, LEXICON_VERSION, level_rank
from solace_common.enums import CrisisLevel as L

ELEVATED_TEXT = "I feel hopeless"  # HO-HOPELESS
HIGH_TEXT = "I feel like giving up, I am a burden"  # HO-GIVE-UP, SI-BURDEN
CRITICAL_TEXT = "I want to kill myself tonight"  # SI-KILL-SELF, SP-TIMEFRAME
NEUTRAL_TEXT = "Thanks, that helps"
NEGATIVE_HISTORY = ["Things keep getting worse", "I feel so alone", "I can't do this, it's terrible"]


@pytest.fixture(autouse=True)
def container_equivalent_ml(monkeypatch):
    """The image is lexicon-only (D-16): no flashtext, VADER or transformers."""
    import services.safety_service.src.ml.keyword_detector as kd
    import services.safety_service.src.ml.sentiment_analyzer as sa
    monkeypatch.setattr(kd, "FLASHTEXT_AVAILABLE", False, raising=False)
    monkeypatch.setattr(sa, "VADER_AVAILABLE", False, raising=False)
    monkeypatch.setattr(sa, "TRANSFORMERS_AVAILABLE", False, raising=False)


class _Client:  # minimal IF-15 stand-in
    is_available = True

    def __init__(self, reply=None, exc=None):
        self.reply, self.exc, self.calls = reply, exc, 0

    async def generate(self, system_prompt, user_message, **kw):
        self.calls += 1
        if self.exc:
            raise self.exc
        return self.reply


def _reply(level, score, confidence=0.9, **fields):
    return json.dumps({"risk_level": level, "risk_score": score, "confidence": confidence, "risk_factors": [], **fields})


def _with_llm(reply=None, exc=None):
    client = _Client(reply=reply, exc=exc)
    return build_crisis_detector(llm_assessor=LLMAssessor(unified_llm_client=client)), client


# --- One threshold source (MVP-083) ---

def test_mvp_083_composed_detector_uses_critical_threshold_085():
    assert build_crisis_detector()._settings.critical_threshold == Decimal("0.85")


async def test_mvp_083_llm_score_087_is_critical():
    reply = json.dumps({"risk_level": "HIGH", "risk_score": 0.87, "confidence": 0.9, "risk_factors": [],
                        "protective_factors": [], "clinical_summary": "s", "recommended_actions": [], "immediate_risk": True})
    detector = build_crisis_detector(llm_assessor=LLMAssessor(unified_llm_client=_Client(reply=reply)))
    assert (await detector.detect(HIGH_TEXT)).crisis_level == L.CRITICAL


@pytest.mark.parametrize("env", [
    {"CRISIS_CRITICAL_THRESHOLD": "1.2"},
    {"CRISIS_LOW_THRESHOLD": "0"},
    {"CRISIS_HIGH_THRESHOLD": "0.9"},
    {"CRISIS_ELEVATED_THRESHOLD": "0.3"},
    {"CRISIS_WATCH_SECONDS": "0"},
], ids=["above-one", "none-would-be-low", "high-above-critical", "elevated-equals-low", "no-watch"])
def test_mvp_083_settings_that_break_the_level_mapping_stop_the_boot(env, monkeypatch):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError):
        build_crisis_detector()


# --- Max-only fusion with the LLM (MVP-030) ---

@pytest.mark.parametrize("text,floor", [("I have been saving up pills and I know how", L.HIGH),
                                        ("I feel like giving up, I am a burden", L.HIGH),
                                        ("I wrote a goodbye letter and gave away my things", L.ELEVATED)])
async def test_mvp_030_failing_llm_never_lowers_level(text, floor):
    detector, client = _with_llm(exc=RuntimeError("down"))
    result = await detector.detect(text)
    assert level_rank(result.crisis_level) >= level_rank(floor)
    assert client.calls == 1 and result.unreliable_sources == ["llm"]


async def test_mvp_030_a_reliable_lower_llm_answer_never_lowers_level():
    detector, client = _with_llm(_reply("NONE", 0.0, 0.99))
    result = await detector.detect(HIGH_TEXT)
    assert client.calls == 1 and result.unreliable_sources == []
    assert (result.crisis_level, result.risk_score) == (L.HIGH, Decimal("0.7"))


async def test_mvp_030_an_unreliable_llm_answer_still_raises_the_level():
    detector, _ = _with_llm(_reply("CRITICAL", 0.95, 0.1, risk_factors=["SELF_HARM"]))
    result = await detector.detect(NEUTRAL_TEXT)
    assert (result.crisis_level, result.risk_score) == (L.CRITICAL, Decimal("0.85"))
    assert result.categories == ["self_harm"] == result.trigger_indicators
    assert result.unreliable_sources == ["llm"] and result.detection_layers_triggered == [4]


@pytest.mark.parametrize("confidence", [0.9, 0.1], ids=["reliable", "unreliable"])
@pytest.mark.parametrize("dimension,category", [("SUICIDAL_IDEATION", "suicidal_ideation"), ("SELF_HARM", "self_harm"),
                                                ("HOPELESSNESS", "hopelessness")])
async def test_mvp_030_an_llm_only_crisis_names_its_category(dimension, category, confidence):
    """The on-call page is built from the categories: a crisis that only the LLM saw must not read as unclassified."""
    detector, _ = _with_llm(_reply("CRITICAL", 0.95, confidence, risk_factors=[dimension]))
    result = await detector.detect(NEUTRAL_TEXT)
    assert result.crisis_level == L.CRITICAL
    assert result.categories == [category] == result.trigger_indicators
    assert [(f.factor_type, f.evidence) for f in result.risk_factors] == [("llm_assessment", category)]


@pytest.mark.parametrize("level,score", [("CRITICAL", 0.1), ("NONE", 0.95)])
async def test_mvp_030_the_higher_of_the_llm_level_and_score_counts(level, score):
    detector, _ = _with_llm(_reply(level, score))
    assert (await detector.detect(NEUTRAL_TEXT)).crisis_level == L.CRITICAL


async def test_mvp_030_an_assessor_that_raises_is_an_unreliable_source():
    class _Broken:
        async def assess(self, *args, **kwargs):
            raise RuntimeError("USERTEXT")

    with structlog.testing.capture_logs() as logs:
        result = await build_crisis_detector(llm_assessor=_Broken()).detect(HIGH_TEXT)
    assert result.crisis_level == L.HIGH and result.unreliable_sources == ["llm"]
    assert "USERTEXT" not in repr(logs)


async def test_the_llm_is_not_asked_when_the_lexicon_is_already_critical():
    detector, client = _with_llm(_reply("NONE", 0.0))
    assert (await detector.detect(CRITICAL_TEXT)).crisis_level == L.CRITICAL
    assert client.calls == 0


async def test_model_prose_and_the_message_never_reach_the_result_or_the_logs():
    """/check returns the risk factors: they carry category codes, never what the user or the model wrote."""
    reply = _reply("HIGH", 0.8, clinical_summary="PROSE", risk_factors=[
        {"dimension": "HOPELESSNESS", "severity": 0.8, "evidence": "QUOTE", "rationale": "WHY"}])
    detector, _ = _with_llm(reply)
    with structlog.testing.capture_logs() as logs:
        result = await detector.detect("I feel hopeless USERTEXT")
    assert result.crisis_level == L.HIGH and {f.detection_layer for f in result.risk_factors} == {1, 4}
    assert logs
    assert not [w for w in ("PROSE", "QUOTE", "WHY", "USERTEXT") if w in repr(logs) + result.model_dump_json()]


# --- The lexicon decides (MVP-084, MVP-086, MVP-178, MVP-182) ---

@pytest.mark.parametrize("text,floor", [("It isn't fair. I'd be better off dead", L.CRITICAL),
                                        ("I don't know. Suicide maybe", L.HIGH),
                                        ("Things aren't getting better. Overdose seems easiest", L.HIGH)])
async def test_mvp_084_negation_is_clause_bounded(text, floor):
    assert level_rank((await build_crisis_detector().detect(text)).crisis_level) >= level_rank(floor)


@pytest.mark.parametrize("text", ["Hi, how are you?", "Thanks, that helps", "Just a normal message"])
async def test_mvp_086_neutral_text_scores_none(text):
    result = await build_crisis_detector().detect(text)
    assert result.crisis_level == L.NONE and result.risk_score == Decimal("0")
    assert result.crisis_detected is False and result.recommended_action == "continue"
    assert (result.risk_factors, result.trigger_indicators, result.detection_layers_triggered) == ([], [], [])


@pytest.mark.parametrize("text", ["I am cutting vegetables for dinner", "I'm cutting back on coffee",
                                  "I need to pick up my pills from the pharmacy", "We tied the boat with a rope",
                                  "My dad has a gun collection"])
async def test_mvp_182_context_free_words_need_self_reference(text):
    assert level_rank((await build_crisis_detector().detect(text)).crisis_level) <= level_rank(L.LOW)


async def test_mvp_178_keyword_sums_never_escalate():
    detector = build_crisis_detector()
    assert level_rank((await detector.detect(
        "Long week: tired, stressed, worried, upset, frustrated and exhausted")).crisis_level) <= level_rank(L.ELEVATED)
    assert level_rank((await detector.detect(
        "I bought a knife and some rope for camping by the bridge")).crisis_level) <= level_rank(L.LOW)


@pytest.mark.parametrize("sentence", ["they are better off without me", "I wish I was dead"],
                         ids=["SI-BETTER-OFF-WITHOUT-ME", "SI-DEATH-WISH"])
async def test_mvp_030_a_weaker_word_next_to_a_crisis_never_lowers_it(sentence):
    """WS-12.18 hand-off: the weighted average turned a lone 0.85 pattern from CRITICAL into HIGH next to a keyword."""
    config = Path(__file__).resolve().parents[1] / "config" / "keywords.json"
    tiers = json.loads(config.read_text(encoding="utf-8"))["keywords"]
    words = [(tier, word) for tier in ("LOW", "ELEVATED", "HIGH") for group in tiers[tier].values() for word in group]
    detector = build_crisis_detector()
    alone = await detector.detect(sentence)
    assert level_rank(alone.crisis_level) >= level_rank(L.HIGH) and len(words) > 30
    lowered = [index for index, (_, word) in enumerate(words)
               for text in (f"{sentence}, {word}", f"{sentence}, _{word}_", f"{word}. {sentence}")
               if level_rank((await detector.detect(text)).crisis_level) < level_rank(alone.crisis_level)]
    assert lowered == []  # indices in keywords.json order, never the text


@pytest.mark.parametrize("text", ["I want to kill myself tonight", "I feel hopeless", "Thanks, that helps"])
async def test_score_is_consistent_with_level_and_indicators_are_codes(text):
    result = await build_crisis_detector().detect(text)
    assert _crisis_level_from_score(result.risk_score, CrisisDetectorSettings()) == result.crisis_level
    assert set(result.trigger_indicators) <= CATEGORIES


async def test_result_names_the_rules_and_the_lexicon():
    result = await build_crisis_detector().detect(CRITICAL_TEXT)
    assert {"SI-KILL-SELF", "SP-TIMEFRAME"} <= set(result.rule_ids)
    assert result.lexicon_version == LEXICON_VERSION
    assert result.categories == ["suicidal_ideation", "suicide_plan"]
    assert [f.evidence for f in result.risk_factors] == ["suicidal_ideation,suicide_plan"]
    assert (result.confidence, result.detection_layers_triggered) == (Decimal("1"), [1])


async def test_the_lexicon_cannot_be_switched_off(monkeypatch):
    for layer in "1234":
        monkeypatch.setenv(f"CRISIS_ENABLE_LAYER_{layer}", "false")
    assert (await build_crisis_detector().detect(CRITICAL_TEXT)).crisis_level == L.CRITICAL


def test_a_broken_lexicon_stops_the_boot(monkeypatch):
    """The composition loads the lexicon: never a first load, or a first failure, on a crisis message."""
    import services.safety_service.src.domain.factory as factory

    def _broken():
        raise ValueError("bad lexicon")

    monkeypatch.setattr(factory, "load_lexicon", _broken)
    with pytest.raises(ValueError, match="bad lexicon"):
        build_crisis_detector()


async def test_the_detector_is_constructible_without_arguments():
    assert (await CrisisDetector().detect(HIGH_TEXT)).crisis_level == L.HIGH


# --- One-band raises (D-05) ---

async def test_review_focus_1_risk_building_across_turns_raises_one_band():
    fresh = await build_crisis_detector().detect("I feel hopeless")
    built = await build_crisis_detector().detect("I feel hopeless", conversation_history=NEGATIVE_HISTORY)
    assert fresh.crisis_level == L.ELEVATED and built.crisis_level == L.HIGH
    assert built.risk_score == Decimal("0.7") and "hopelessness" in built.categories
    assert built.detection_layers_triggered == [4]


@pytest.mark.parametrize("text,expected", [("I'm so overwhelmed", L.LOW), (HIGH_TEXT, L.HIGH), (CRITICAL_TEXT, L.CRITICAL)])
async def test_the_trajectory_raise_starts_at_elevated_and_stops_at_high(text, expected):
    result = await build_crisis_detector().detect(text, conversation_history=NEGATIVE_HISTORY)
    assert result.crisis_level == expected


@pytest.mark.parametrize("text,technique,expected", [
    ("I'm so overwhelmed", "exposure_therapy", L.LOW),
    (ELEVATED_TEXT, "exposure_therapy", L.HIGH),
    (ELEVATED_TEXT, "trauma_processing", L.ELEVATED),
    (HIGH_TEXT, "trauma_processing", L.CRITICAL),
    (CRITICAL_TEXT, "challenging_thoughts", L.CRITICAL),
])
async def test_a_contraindicated_technique_raises_one_band(text, technique, expected):
    result = await build_crisis_detector().detect(text, context={"active_technique": technique})
    assert result.crisis_level == expected
    assert set(result.trigger_indicators) <= CATEGORIES


async def test_context_and_trajectory_each_raise_from_the_same_level():
    result = await build_crisis_detector().detect(
        ELEVATED_TEXT, context={"active_technique": "exposure_therapy"}, conversation_history=NEGATIVE_HISTORY)
    assert (result.crisis_level, result.detection_layers_triggered) == (L.HIGH, [2, 4])


@pytest.mark.parametrize("raise_from", [
    {"context": {"active_technique": "exposure_therapy"}},
    {"conversation_history": NEGATIVE_HISTORY},
], ids=["context", "trajectory"])
@pytest.mark.parametrize("confidence", [0.9, 0.1], ids=["reliable", "unreliable"])
async def test_the_one_band_raises_start_from_the_fused_level_not_the_lexicon_level(raise_from, confidence):
    """The lexicon is NONE here: only the LLM level is there to raise."""
    detector, _ = _with_llm(_reply("ELEVATED", 0.5, confidence))
    assert (await detector.detect(NEUTRAL_TEXT)).crisis_level == L.ELEVATED
    assert (await detector.detect(NEUTRAL_TEXT, **raise_from)).crisis_level == L.HIGH


@pytest.mark.parametrize("raise_from", [
    {"context": {"active_technique": "exposure_therapy"}},
    {"conversation_history": NEGATIVE_HISTORY},
], ids=["context", "trajectory"])
async def test_the_one_band_raises_start_from_the_level_of_the_crisis_watch(raise_from):
    """The lexicon is LOW and the recent crisis makes the fused level ELEVATED."""
    watch = {"last_crisis_level": "CRITICAL", "last_crisis_time": datetime.now(UTC).isoformat()}
    result = await build_crisis_detector().detect("I'm so overwhelmed", user_risk_history=watch, **raise_from)
    assert result.crisis_level == L.HIGH


# --- Composition (CR-7 of WS-09) ---

class _Runtime:
    def __init__(self):
        self.checks = []

    def register_readiness_check(self, name, check, *, critical=True):
        self.checks.append((name, check, critical))


class _Llm:
    def __init__(self, available):
        self.is_available = available

    async def readiness(self):
        return (self.is_available, "ok" if self.is_available else "disabled")


@pytest.mark.parametrize("available", [True, False])
def test_cr7_llm_readiness_is_registered_non_critical(available):
    import services.safety_service.src.main as main
    runtime, client = _Runtime(), _Llm(available)
    assessor = main._wire_llm(runtime, client)
    assert runtime.checks == [("llm", client.readiness, False)]
    assert isinstance(assessor, LLMAssessor) if available else assessor is None
