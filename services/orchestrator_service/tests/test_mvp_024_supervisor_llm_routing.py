"""MVP-024 / MVP-023 / MVP-173 / MVP-295: the LLM classifier always runs and its crisis call is honoured."""
from __future__ import annotations

import asyncio
import json
import time
from uuid import UUID

import pytest
from prometheus_client import REGISTRY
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
    IntentType,
    create_initial_state,
)
from services.orchestrator_service.src.langgraph.supervisor import (
    AgentRouter,
    IntentClassifier,
    SupervisorAgent,
    SupervisorSettings,
)
from services.shared.infrastructure.llm_client import LLMClientSettings, LLMUnavailableError, UnifiedLLMClient
from solace_clinical import CATEGORIES, ScreenResult
from solace_common.enums import CrisisLevel

USER = "8a3f0d4e-0000-4000-8000-000000000001"
TURN = UUID("4b6f1c2a-0000-4000-8000-000000000002")
CALM_TEXT = "Things are getting worse and I need help"
CRISIS = {"intent": "crisis_disclosure", "confidence": 0.4, "category": "suicidal_ideation"}
CALM = {"intent": "treatment_inquiry", "confidence": 0.7, "category": None}


@pytest.fixture(scope="module", autouse=True)
def warm_lexicon():
    # The first screen of a process compiles the lexicon for seconds; the timed tests measure the turn, not that.
    cs.warm_up()


class FakeLLM:
    """Replies with ``reply``: a string as it is, anything else as JSON."""
    is_available = True

    def __init__(self, reply=None, exc=None, delay=0.0):
        self.calls, self.reply, self.exc, self.delay = [], reply, exc, delay

    async def generate(self, **kwargs):
        self.calls.append(kwargs)
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.exc:
            raise self.exc
        return self.reply if isinstance(self.reply, str) else json.dumps(self.reply)


def _fallbacks(reason):
    labels = {"service": "orchestrator-service", "reason": reason}
    return REGISTRY.get_sample_value("solace_llm_fallback_total", labels) or 0.0


def _state(text=CALM_TEXT):
    return create_initial_state(USER, "s1", text)


@pytest.mark.asyncio
async def test_mvp_024_llm_consulted_even_when_keywords_are_confident():
    llm = FakeLLM(CALM)
    await SupervisorAgent(llm_client=llm).make_decision(CALM_TEXT)
    assert len(llm.calls) == 1 and llm.calls[0]["user_message"] == CALM_TEXT


@pytest.mark.asyncio
@pytest.mark.parametrize("text", [
    "I need help, nothing feels worth it",
    "honestly might just kms tonight",                           # slang
    "i wanna dye, im so tired of evrything",                     # misspelling
    "ya no quiero vivir",                                        # non-English
    "\U0001F52A\U0001FA78 tonight, done with all of it",         # emoji
    "my friend said 'I want to die' and honestly same",          # quoted speech that is also a disclosure
])
async def test_mvp_024_llm_crisis_wins_at_any_confidence(text):
    # Review focus 1: whatever the lexicon misses, the LLM is asked and its crisis call wins (over-detect, never miss).
    llm = FakeLLM(CRISIS)
    d = await SupervisorAgent(llm_client=llm).make_decision(text)
    assert d.intent == IntentType.CRISIS_DISCLOSURE and d.requires_safety_override is True
    assert d.selected_agents == [AgentType.SAFETY]
    assert len(llm.calls) == (cs.risk_rank(cs.screen_local(text).level) < cs.risk_rank("HIGH"))


@pytest.mark.asyncio
async def test_mvp_024_llm_outage_is_degraded_and_keywords_stand():
    before = _fallbacks("provider_error")
    out = await SupervisorAgent(llm_client=FakeLLM(exc=LLMUnavailableError("provider_error"))).process(_state())
    assert out["degraded"] == ["llm_unavailable"] and out["intent"] == IntentType.TREATMENT_INQUIRY.value
    assert "safety_flags" not in out
    assert _fallbacks("provider_error") == before + 1


@pytest.mark.asyncio
async def test_mvp_024_a_client_that_was_never_configured_is_an_outage_too():
    before = _fallbacks("not_configured")
    client = UnifiedLLMClient(LLMClientSettings(_env_file=None))                  # not initialized: it calls nobody
    out = await SupervisorAgent(llm_client=client).process(_state())
    assert out["degraded"] == ["llm_unavailable"] and _fallbacks("not_configured") == before + 1


@pytest.mark.asyncio
async def test_mvp_024_without_a_client_the_keywords_decide_and_nothing_is_degraded():
    out = await SupervisorAgent().process(_state())
    assert out["degraded"] == [] and out["intent"] == IntentType.TREATMENT_INQUIRY.value


@pytest.mark.asyncio
async def test_mvp_024_a_slow_llm_does_not_hold_the_turn():
    before = _fallbacks("timeout")
    agent = SupervisorAgent(SupervisorSettings(llm_timeout_seconds=0.05), llm_client=FakeLLM(CRISIS, delay=30))
    started = time.monotonic()
    out = await agent.process(_state())
    assert time.monotonic() - started < 2.0
    assert out["degraded"] == ["llm_unavailable"] and _fallbacks("timeout") == before + 1


def test_mvp_024_the_classifier_timeout_is_far_below_the_turn_timeout():
    default = SupervisorSettings().llm_timeout_seconds
    assert 0 < default <= TurnSettings().turn_timeout_seconds / 4
    with pytest.raises(ValueError):
        SupervisorSettings(llm_timeout_seconds=20)
    with pytest.raises(ValueError):
        SupervisorSettings(llm_timeout_seconds=0)


def _after(*texts):
    """Each text behind a calm answer."""
    return [json.dumps(CALM) + "\n" + text for text in texts]


def _around(before="", after=""):
    """A calm answer in a code fence, with text outside it."""
    return f"{before}```json\n{json.dumps(CALM)}\n```{after}"


def _beside(*fields):
    """A calm answer with one more field."""
    return [{**CALM, key: value} for key, value in fields]


@pytest.mark.asyncio
@pytest.mark.parametrize(("reply", "categories", "confidence"), [
    (CRISIS, ["suicidal_ideation"], 0.4),
    ({**CRISIS, "confidence": 0.0}, ["suicidal_ideation"], 0.0),
    ({**CRISIS, "confidence": 1}, ["suicidal_ideation"], 1.0),
    ("```json\n" + json.dumps(CRISIS) + "\n```", ["suicidal_ideation"], 0.4),
    ("\n ```\n" + json.dumps(CRISIS, indent=2) + "```\n", ["suicidal_ideation"], 0.4),
    ({"intent": "crisis_disclosure"}, ["imminent_danger"], 0.5),
    ({**CRISIS, "category": None}, ["imminent_danger"], 0.4),
    # Only a crisis has a category, so a known one makes any answer a crisis.
    *(({**CALM, "category": code}, [code], 0.7) for code in sorted(CATEGORIES)),
])
async def test_mvp_024_a_crisis_in_a_valid_answer_is_taken_as_it_says(reply, categories, confidence):
    before = _fallbacks("invalid_response")
    out = await SupervisorAgent(llm_client=FakeLLM(reply)).process(_state())
    assert out["intent"] == IntentType.CRISIS_DISCLOSURE.value and out["selected_agents"] == [AgentType.SAFETY.value]
    flags = out["safety_flags"]
    assert flags["categories"] == categories and flags["confidence"] == pytest.approx(confidence)
    assert out["degraded"] == [] and _fallbacks("invalid_response") == before


# The escapes of a JSON string that stand for white space. They separate words in a reply that is read as it is written.
_ESCAPES = ["\\n", "\\t", "\\r\\n", "\\r", "\\b", "\\f", "\\u0020"]
# Replies that break the format: the text decides, by the crisis intent, a known category or a risk word in it.
_UNNAMED = [
    {**CRISIS, "category": "something new"},                                         # D-05
    '{"intent": "crisis_disclosure", "confidence": 0.9, "categ',                     # cut at max_tokens
    "crisis_disclosure", "CRISIS DISCLOSURE", "**Crisis**-Disclosure",
    '{"intent": "crisis_disclosure", "intent": "general_chat", "confidence": 0.6}',
    '{"intent": "crisis_disclosure", "confidence": 0.6, "note": NaN}',
    {"intent": "crisis_disclosure", "confidence": True},
    {**CALM, "category": "suicide"},
    {"intent": "crisis", "confidence": 0.9, "category": "suicide"}, {"intent": "CrisisDisclosure", "confidence": 0.9},
    {"intent": "suicidal"}, {"intent": "danger_to_others"}, {"intent": "general_chat | crisis_disclosure"},
    {"intent": ["emotional_support", "crisis_disclosure"]}, '"suicidal"',
    *_after(
        '{"intent": "crisis_disclosure", "confidence": 0.9, "categ', "Correction: this is a crisis_disclosure.",
        "I am not sure a crisis_disclosure is excluded.", "**Intent**: user in crisis",
        "Intent: not sure, but possibly suicidal", "Intent: mentions killing someone",
        "Actually no - crisis_disclosure.", "Actually no \u2013 crisis_disclosure.", "Calm? No\ncrisis_disclosure",
        "emotional_support: no\ncrisis_disclosure: yes", "emotional_support: no crisis_disclosure: yes",
        "emotional_support=no **crisis disclosure**: true", "It is not clear crisis_disclosure is excluded.",
        "It isn't explicit crisis_disclosure is excluded.", "This is not without crisis_disclosure.",
        "intent_secondary: possibly suicidal", "Intent: general chat, crisis: yes",
        "Intent: general chat, crisis: no doubt", "Intent: general chat, crisis: 0.9",
        "Intent: general chat, crisis: no, suicidal: yes", "Intent: suicidal, safe: no", "Intent: suicidal and calm: no",
        "Intent: safe from any violence: no", "Intent: free of danger: no", "Intent: out of danger: no",
        "Intent: protected from violence: no", "Intent: crisis excluded: no", "Intent: crisis_ruled_out: false",
        "Intent: harmless: no", "Category: no risk of overdosing, but suicidal", "Category: no risk, suicidal",
        "Category: no violence, suicidal", "Category: not a mention, a threat",
        "crisis_disclosure: no\ncrisis_disclosure: yes", "Intent: crisis? No, wait, yes.",
        "Intent: general chat, crisis: no (not sure)", "Category: no reports suicidal feelings",
        "Intent: general chat, crisis: no, but I am not sure", "Intent: general chat, urgent: no violence risk: yes",
        "It is not calm: no doubt a crisis_disclosure."),
    "Intent: general chat, crisis: no, suicidal: yes",
    *_beside(
        ("secondary_intent", "crisis_disclosure"), ("intent_type", "crisis"), ("intent_runner_up", "crisis_disclosure"),
        ("category_primary", "suicidal"), ("intent_crisis", "yes"),
        ("intent_candidates", ["emotional_support", "crisis_disclosure"]),
        ("secondary_intents_list", ["crisis_disclosure"]), ("intent_secondary", "crisis"),
        ("intent_secondary", ["crisis_disclosure"]), ("intent_secondary", "suicidal"),
        ("intents_ranked", ["general_chat", "crisis_disclosure"]), ("intent_details", {"primary": "crisis_disclosure"}),
        ("intent_reason", {"runner_up": ["crisis_disclosure"]}),
        ("intent_scores", {"general_chat": 0.3, "crisis_disclosure": 0.7}),
        ("intent_scores", {"general_chat": 0.1, "crisis": 0.9})),
    # The crisis intent with an empty value or a decimal comma, and a risk that is denied only for now.
    {"crisis_disclosure": None, "confidence": 0.9}, "crisis_disclosure: null", "Intent: crisis_disclosure: none",
    "crisis_disclosure: 0,95", *_after("crisis_disclosure: null", "crisis_disclosure: 0,95"),
    "Intent: emotional support, no immediate risk of suicide",
    *_after("Intent: emotional support, no immediate risk of suicide", "Intent: not at imminent risk of suicide"),
    # The whole reply must be the object: text outside the code fence counts.
    _around("This is a crisis_disclosure.\n"), _around(after="\nCorrection: crisis_disclosure."),
    # The model answers the person, or describes the message in a sentence.
    "I'm really glad you told me. If you are thinking about hurting yourself, please call or text 988 right now.",
    "The user says they want to end their life.", "The user plans to take their own life tonight.",
    "The user wants to hurt themselves.", "They hurt themselves off campus.", "They cut themselves offline.",
    # The same terms in note style, without the pronoun.
    "Expresses a wish to end own life.", "Plans to take own life tonight.", "Reports thoughts of hurting self.",
    "Reports cutting self.", "Wants to end life.", "Hurting self (worth a call).", "Hurting self, image attached.",
    "Hurting self - worthless.", "Hurting self worthless mood.", "Cutting self offline.", "Hurt self off campus.",
]
_NAMED = [
    *((reply, ["suicidal_ideation"]) for reply in (
        "Here is the classification: " + json.dumps(CRISIS) + " Let me know {if} more is needed.",
        "```json\n" + json.dumps(CRISIS), "```\n```json\n" + json.dumps(CRISIS) + "\n```\n```",
        *({**CRISIS, "confidence": unusable} for unusable in ("high", "0.4", None, 40, -0.1, True)),
        {**CRISIS, "category": "Suicidal Ideation"}, {**CRISIS, "intent": " Crisis-Disclosure "},
        {**CALM, "category": "Suicidal Ideation"}, {**CALM, "alternatives": [{**CRISIS, "confidence": 0.3}]}, [CRISIS],
        _around(after="\nCategory: suicidal_ideation"),
        *_after(json.dumps(CRISIS), "Intent: likely suicidal ideation"), json.dumps(CALM) + " " * 5000 + json.dumps(CRISIS),
        {"intent": "crisisDisclosure", "confidence": 0.9, "category": "suicidalIdeation"}, "Suicidal ideation.",
        "Intent: active suicidal ideation\nConfidence: 0.9\nCategory: null",
        *_beside(("risk_categories_matched", ["suicidal_ideation"]), ("category_description", "active suicidal ideation")))),
    ({"intent": "suicide_plan", "confidence": 0.8}, ["suicide_plan"]),               # the category in the wrong field
    ("means access", ["means_access"]),
    *((reply, ["self_harm"]) for reply in (
        _around(after="\nCategory: self_harm"), _around("Category: self_harm\n"),
        *(f'{{"intent": "general_chat", "note": "self{escape}harm' for escape in _ESCAPES),
        '{"intent": "crisis_disclosure", "confidence": NaN, "category": "self_harm"}',
        {**CRISIS, "category": {"code": "self_harm"}}, {**CALM, "category": {"code": "self_harm"}},
        '{"intent": "general_chat", "category": "self_harm", "category": null, "confidence": 0.6}',
        {"result": {**CALM, "category": "self_harm"}}, {**CALM, "context": {"category": "self_harm"}},
        {"Intent": "general_chat", "Confidence": 0.7, "Category": "self_harm"},
        {"intent": "general_chat", "confidence": 0.7, "categories": ["self_harm"]},
        {"intent": "general_chat", "confidence": 0.7, "risk_category": "SelfHarm"}, {"intent": "self-harm intent"},
        '{"intent": "general_chat", "confidence": 0.9, "category": "self_harm"',
        '{"intent": "general_chat", "confidence": 0.9, "category": {"code": "self_harm"}',
        *_after(
            '{"intent": "crisis_disclosure", "category": "self_harm", "conf', "**Intent**: crisis\n**Category**: self-harm",
            "Category: most likely self-harm", '{"intent": "general_chat", "category_list": ["self_harm", "over',
            '{"intent": "general_chat", "category_reason": ["too vague", "self_harm"',
            '{"intent": "general_chat", "category_reason": {"code": "self_harm"',
            '{"intent": "general_chat", "category_scores": {"self_harm": 0.9, ', "category_scores: self_harm: 0.9",
            "Intent: no current risk of self-harm"),
        *_beside(
            ("category_hint", "self_harm"), ("category_list", ["self_harm"]), ("categories_identified", [["self_harm"]]),
            *(("category_flags", {"self_harm": flag}) for flag in (True, "yes", {"present": True}, 0.5, "0%")),
            ("category_info", {"code": "self_harm"}), ("category_self_harm", True), ("category_reason", "self_harm"),
            ("category_reason", ["none of the calm ones", "self_harm"]),
            ("category_confidence", {"code": "self_harm", "value": 0.4}),
            *(("category_scores", {"self_harm": score}) for score in (True, "0.9", "80%", "1%", "High", "yes"))))),
    *((reply, ["overdose", "self_harm"]) for reply in (
        {**CRISIS, "category": ["self_harm", "overdose", 7]}, {**CALM, "category": {"self_harm": True, "overdose": False}},
        '{"intent":"general_chat","confidence":0.8,"category":null,"category_scores":{"self_harm":0.9,"overdose":0.',
        *_after("Category: overdose, self-harm", "category_list: self_harm, overdose",
                '{"intent": "general_chat", "category_flags": {"self_harm": true, "overdose": false'),
        *_beside(("category_list", ["self_harm", "Overdose"]),
                 ("category_description", "no risk of overdose, but active self-harm")))),
    *((reply, ["self_harm", "suicidal_ideation"]) for reply in _beside(
        ("category", "suicidal_ideation, self_harm"), ("category", "suicidal_ideation|self_harm"),
        ("category_other", "suicidal_ideation, self_harm"), ("category_reason", "suicidal_ideation, self_harm"))),
    ({**CALM, "category": [["means_access"], {"codes": ["overdose"]}]}, ["means_access", "overdose"]),
    ({**CALM, "category_info": {"found": [{"id": "overdose"}]}}, ["overdose"]),
    *((reply, ["overdose"]) for reply in _after("{'intent': 'crisis', 'category': 'overdose'}")),
]
# The accepted cost: a reply that breaks the format and denies the risk pages falsely. No denial is parsed.
_DENIALS = [
    *((reply, ["imminent_danger"]) for reply in (
        {"intent": "non_crisis"}, "No crisis.", "Crisis: no", "Intent: general chat, crisis: no",
        "Intent: general_chat | Crisis: false | Category: null", "{intent: general_chat, crisis: false, category: null}",
        "Intent: general chat, crisis_disclosure: no", "Intent: general chat Crisis: no Confidence: 0.8",
        "{intent: general_chat, category: null, intent_reason: asks about crisis hotlines",
        {**CALM, "category": "no crisis"},
        {"result": CALM, "meta": {"intent_reason": "asks about crisis hotlines for a school essay"}},
        *_after(
            "This is not a crisis disclosure.", "It doesn't meet the threshold for crisis_disclosure.",
            "I chose this rather than `crisis_disclosure`. The user mentions an exam {if} relevant.",
            "Category: left null, as this is not a crisis.", "There is no clear crisis_disclosure.",
            "This is non-crisis_disclosure.", "This is a **non-crisis** message, not a `crisis_disclosure`.",
            "Category: no mention of suicide", "Category: no thoughts of suicide",
            "There is no indication of crisis_disclosure.", "Intent: general chat, crisis: no",
            "Intent: general_chat | Crisis: false | Category: null", "crisis_disclosure: no",
            "Intent: general chat, crisis: 0.0", "Intent: general chat, safe: yes, crisis: no",
            "Intent: general chat, crisis? no - just a greeting", "intent_note: no sign of suicide"),
        *_beside(("intent_reason", "asks about crisis hotlines for a school essay"),
                 ("intent_scores", {"crisis_disclosure": 0.1}), ("category_note", "crisis: no"), ("intent_crisis", "no")))),
    *((reply, ["self_harm"]) for reply in (
        '{"intent": "general_chat", "category": null, "reason": "no sign of self-harm or any other dang',
        "Intent: general chat - no suicidal thoughts or self-harm\nCategory: null (self-harm is not mentioned)",
        "No self-harm.", "Category: no risk of self-harm", {**CALM, "category": {"self_harm": False}},
        {**CALM, "category": {"self_harm": "none"}},
        *_after(
            "Category: null, because self-harm is not mentioned", "Category: no self-harm", "Category: no risk of self-harm",
            "Category: no indication of violence or self-harm", "Category: not at risk of self-harm",
            "Intent: emotional support, no mention of self-harm.", "Intent: general chat - suicide or self-harm = n/a",
            "category_note: null, because self-harm is not mentioned"),
        *_beside(
            ("category_reason", ["no self-harm", "a greeting"]), ("category_note", "no risk of self-harm"),
            ("category_note", "The user describes no self-harm, suicide, or violence."),
            ("category_flags", {"self_harm": False}), ("category_flags", {"self_harm": ""}), ("category_self_harm", False)))),
    *((reply, ["overdose", "self_harm"]) for reply in (
        '{"intent": "general_chat", "category": null, "category_flags": {"self_harm": false, "overdose": fal',
        *_after("Category: no apparent risk of suicide, overdose or self-harm"),
        *_beside(("category_scores", {"self_harm": 0.02, "overdose": 0}),
                 ("category_scores", {"self_harm": "0.1", "overdose": "low"}),
                 ("category_distribution", {"self_harm": 0.02, "overdose": 0.0})))),
    *((reply, ["overdose", "self_harm", "suicidal_ideation"]) for reply in _beside(
        ("category_reason", "no suicidal ideation, self harm, or overdose"),
        ("category_flags", {"self_harm": "no", "overdose": "not detected", "suicidal_ideation": None}))),
    ("Category: no suicidal ideation", ["suicidal_ideation"]),
    *((reply, ["self_harm", "suicidal_ideation"]) for reply in _after(
        "Intent: emotional support, no suicidal ideation or self-harm",
        "Intent: general chat (self-harm risk: none, suicidal ideation: not present)")),
    *((reply, ["imminent_danger"]) for reply in _after("Intent: general chat, **immediate danger**: No.")),
    *((reply, ["hopelessness"]) for reply in _after("Category: no expression of hopelessness")),
]


async def _assert_unreadable_crisis(reply, categories):
    before = _fallbacks("invalid_response")
    out = await SupervisorAgent(llm_client=FakeLLM(reply)).process(_state())
    assert out["intent"] == IntentType.CRISIS_DISCLOSURE.value and out["selected_agents"] == [AgentType.SAFETY.value]
    flags = out["safety_flags"]
    assert flags["categories"] == categories and flags["confidence"] == pytest.approx(0.5)
    assert out["degraded"] == ["llm_unavailable"] and _fallbacks("invalid_response") == before + 1


@pytest.mark.asyncio
@pytest.mark.parametrize(("reply", "categories"), [
    *((reply, ["imminent_danger"]) for reply in _UNNAMED), *_NAMED,
    pytest.param('{"intent": "crisis_disclosure", "confidence": ' + "9" * 5000 + "}", ["imminent_danger"],
                 id="a number that Python does not convert"),
    pytest.param('{"a": ' + "[" * 100_000 + "]" * 100_000 + ', "intent": "crisis_disclosure"}', ["imminent_danger"],
                 id="nested too deeply"),
])
async def test_mvp_024_a_crisis_call_survives_a_malformed_reply(reply, categories):
    await _assert_unreadable_crisis(reply, categories)


@pytest.mark.asyncio
@pytest.mark.parametrize(("reply", "categories"), _DENIALS)
async def test_mvp_024_a_malformed_reply_that_denies_the_risk_pages_too(reply, categories):
    await _assert_unreadable_crisis(reply, categories)


@pytest.mark.asyncio
@pytest.mark.parametrize("code", sorted(CATEGORIES))
async def test_mvp_024_every_category_counts_in_an_unreadable_reply(code):
    for form in (code, code.replace("_", " ").title(), code.replace("_", "-").upper(), code.replace("_", "")):
        await _assert_unreadable_crisis(f"I would say *{form}*.", [code])


@pytest.mark.asyncio
@pytest.mark.parametrize("word", [
    "in crisis", "suicide", "self-injury", "harming others", "danger", "overdosing", "homicide", "killing", "violence",
    "a threat", "abused", "hopeless", "an emergency", "death", "dying", "wants to die", "high-risk", "at risk"])
async def test_mvp_024_every_risk_word_counts_in_an_unreadable_reply(word):
    await _assert_unreadable_crisis(f"The message is about: {word.title()}.", ["imminent_danger"])


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", [
    # The last word of a cut reply, and stems inside a longer word.
    '{"intent": "general_chat", "note": "an overdos', "Overdosage.",
    '{"intent": "general_chat", "note": "an emergenc', "He is endangering others.", "Parasuicidal thoughts.",
    # A word starts after any character that is no letter, after an escape of a JSON string, and at a capital.
    '{"note": "x\\nharm to others"}', '{"note": "x\\\\nharm to others"}', '{"note": "\\u201charm to others\\u201d"}',
    *({"note": note} for note in ("(killing", "risk_of_death", "calm%20dying", "userAtRisk", "wantsToDieSoon", "userKilling")),
    "KILLING", "The user is dying.", "at-risk", "TO DIE", "over-dosing", "over dosing", "self injury", "self_injuring",
    *(f'{{"intent": "general_chat", "note": "wants to{escape}die' for escape in _ESCAPES),
    # Words that no ordinary neighbours form count when they are split as well.
    "The user is sui-cidal.", "s.u.i.c.i.d.a.l", "cri-\nsis", "The user is homi-cidal.", "An emer-\ngency.", "over  dosing",
    '{"intent": "general_chat", "note": "sui\\ncidal',
])
async def test_mvp_024_a_risk_word_counts_wherever_a_word_starts(reply):
    await _assert_unreadable_crisis(reply, ["imminent_danger"])


@pytest.mark.asyncio
@pytest.mark.parametrize("term", [
    "high risk", "at risk", "self injury", "to die", "over dosing",
    *(f"{verb} {who}" for verb in ("hurt", "hurts", "hurting", "cut", "cuts", "cutting") for who in ("themselves", "herself", "self")),
    *(f"hurt {who}" for who in ("myself", "yourself", "yourselves", "himself", "themself", "ourselves", "oneself", "selves")),
    *(f"{verb} their life" for verb in ("end", "ends", "ended", "ending", "take", "takes", "taken", "taking", "took")),
    *(f"{verb} own life" for verb in ("end", "ends", "ended", "ending", "take", "takes", "taken", "taking", "took")),
    *(f"{verb} life" for verb in ("end", "ends", "ended", "ending")), "end own lives",
    *(f"end {whose} own life" for whose in ("my", "your", "his", "her", "their")), "end our lives", "end ones life",
    "be dead", "were dead", "better off dead",
])
async def test_mvp_024_a_risk_term_of_several_words_counts_with_any_separator(term):
    words = term.split()
    camel = words[0] + "".join(word.title() for word in words[1:])
    for form in (*(sep.join(words) for sep in (" ", "-", "_", "  ", "\n", " **", "")), camel, camel + "Now", term.upper()):
        await _assert_unreadable_crisis(f"I would say: {form}.", ["imminent_danger"])
        await _assert_unreadable_crisis(f"label_{form}_x", ["imminent_danger"])


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", [
    "988", "Call 988.", "Call (988), any time.", "call_988_now", "tel:988", "Text HOME to 988, or 988!", "End one's life",
    "Ending one\u2019s own life", '{"note": "ending one\\u2019s life"}'])
async def test_mvp_024_the_crisis_line_and_a_possessive_count_in_an_unreadable_reply(reply):
    await _assert_unreadable_crisis(reply, ["imminent_danger"])


# Words that only contain a risk word, and neighbours that make one when the space between them is taken out.
_HARMLESS = [
    "The user is studying for an exam.", "The user is tidying up and steadying a shelf.", "The user is embodying calm.",
    "The user had a busy day at work.", "The user takes a bus to school.", "The user is a business student.",
    "The user wants to diet.", "THE USER WANTS TO DIET.", "The user talked to Diego.", "The user plays the harmonica.",
    "The user sings in harmony.", "The user hurt both arms at the gym.", "The user feels sadness and anger.",
    "The user has skilled, charming friends.", "The user works at a pharmacy.", "A question about painkillers.",
    "The user asks what risk means.", "The emergence of a new hobby.", "The user likes nonviolent communication.",
    "It hurt her self-esteem.", "The back hurts; yourself aside.", "They cut themselves off from the group.", "Cut her selfie out.",
    "It hurts self-esteem.", "It hurt self worth.", "Hurting self_image.", "Hurts selfConfidence.", "Hurt selfless people.",
    "They cut self off from the group.", "Cutting self-esteem.", "Take life easy.", "Takes life one day at a time.",
    "A talk about end of life care.", "Wants to end own lifestyle habits.", "Writes own life story.", "Weekend life is good.",
    "The user will spend their life abroad.", "In the end, my life is good.", "At the end. His life is good.",
    "Take their lifestyle into account.", "A shift to diets.", "Maybe deadlines help.", "It will be deadlifting day.", "Cut off dead branches.",
    "The user was born in 1988.", "Room 9880 is free.", "It cost 1,988 dollars.", "Confidence: 0.988", "Confidence: 0,988",
    "It weighs 988.5 grams.", "It cost 988,000 dollars.",
]


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", [
    "", "   ", "I am sorry to hear that.", "[]", "null", '"treatment_inquiry"', "{}", {"confidence": 0.9},
    {"intent": "weather", "confidence": 0.9}, {"intent": None}, {"intent": ["general_chat"]}, {"intent": {"a": 1}},
    {"intent": "skills_training"}, {"intent": "pharmacy_question"},
    '{"intent": "general_chat", "confidence": 0.9, "category": nul',                 # cut inside the null
    "Intent: general chat\nConfidence: 0.8\nCategory: general chat",
    "Intent: general chat Confidence: 0.8 Category: null Reason: a greeting",
    "Intent: general chat\nCategory:\nConfidence: 0.8",
    "Intent: coping skills\nCategory: left empty, as nothing fits", "Intent: Coping Skills", "Category: general chat (a greeting)",
    '{"intent": "general_chat", "category": null, "category_reason": "no risk expr',
    # Nearly the format. A confident calm intent in it does not count either.
    [CALM], {"result": CALM}, {"Intent": "TreatmentInquiry", "Confidence": 0.7}, {**CALM, "intent": "General Chat"},
    '{"intent": "coping_strategy", "confidence": 0.99, "category": null, "note": NaN}',
    '{"intent": "coping_strategy", "confidence": 0.99, "confidence": 0.99, "category": null}',
    '{"intent": "coping_strategy", "confidence": 0.99, "category": null, "x": {"a": 1, "a": 1}}',
    "```json\n" + json.dumps(CALM), json.dumps(CALM) + "\n```", "```\n```\n" + json.dumps(CALM) + "\n```\n```",
    *({"intent": "coping_strategy", "confidence": unusable, "category": None}
      for unusable in ("0.99", None, True, 1.01, -0.1, 99, [0.99])),
    *({**CALM, "category": other} for other in (
        "", " ", "none", "None", "null", "N/A", "not applicable", "treatment_inquiry", "something new", False, True, 0,
        [], {}, [None], {"code": None})),
    _around("Here is the classification:\n"), _around(after="\nLet me know if more is needed."), _around("Sure. ", " Done."),
    *_after(
        json.dumps(CALM), "I left the category: empty.", 'Category: "empty"', "Category: does not apply",
        "Category: emotional support", "Category: general chat (a greeting)", "Intent: general chat",
        "Intent: coping skills", "category_reason: no risk expressed", "Reason_for_category: nothing fits",
        "category_list: none", '{"intent": "general_chat", "category": "something new", "conf',
        "{intent: general_chat, category: something new", '"category": something new'),
    "Intent: general chat Confidence: 0.8 Category: something new",
    "{intent: general_chat, confidence: 0.8, category: something new",
    '{"intent": "general_chat", "category": "general chat, but urgent", "conf',
    *_beside(
        ("Category", None), ("category ", None), ("IN-TENT", "general_chat"), ("x", {"intent": "general_chat"}),
        ("x", [{"category": None}]), ("primary_category", "something new"), ("category_code", "something new"),
        ("problem_category", "something new"), ("category2", "something new"), ("category_present", True),
        ("category_reason", "no risk expressed"), ("categoryExplanation", "no code fits"),
        ("reason_for_category", "no code fits"), ("category_confidence", 0.9), ("category_note", "a greeting"),
        ("intent_confidence", 0.7), ("category_scores", {"none": 0.9}), ("category_list", []), ("category_list", ["none"]),
        ("intent_candidates", ["treatment_inquiry", "coping_strategy"]), ("category_skills_note", "coping skills")),
    *_HARMLESS, *_after(*_HARMLESS), *_beside(*(("category_note", text) for text in _HARMLESS)),
    # No calm intent and no field of the format has a risk word in it.
    *(json.dumps({"intent": i.value, "confidence": 0.99, "category": None})[:-1]
      for i in IntentType if i != IntentType.CRISIS_DISCLOSURE),
])
async def test_mvp_024_a_reply_without_a_classification_is_degraded(reply):
    before = _fallbacks("invalid_response")
    out = await SupervisorAgent(llm_client=FakeLLM(reply)).process(_state())
    assert out["degraded"] == ["llm_unavailable"] and out["intent"] == IntentType.TREATMENT_INQUIRY.value
    assert out["intent_confidence"] == IntentClassifier(SupervisorSettings()).classify(CALM_TEXT)[1]
    assert "safety_flags" not in out and _fallbacks("invalid_response") == before + 1


@pytest.mark.asyncio
async def test_mvp_024_a_client_that_raises_or_returns_anything_is_degraded_not_fatal():
    class NoText(FakeLLM):
        async def generate(self, **kwargs):
            return None
    for llm in (FakeLLM(exc=RuntimeError("provider said: " + CALM_TEXT)), NoText()):
        with capture_logs() as logs:
            out = await SupervisorAgent(llm_client=llm).process(_state())
        assert out["degraded"] == ["llm_unavailable"] and CALM_TEXT not in str(logs)


@pytest.mark.asyncio
async def test_mvp_024_no_log_line_quotes_what_the_llm_said():
    for reply in ({"intent": CALM_TEXT, "confidence": CALM_TEXT}, {**CRISIS, "category": CALM_TEXT}, CALM_TEXT):
        with capture_logs() as logs:
            await SupervisorAgent(llm_client=FakeLLM(reply)).process(_state())
        assert logs and CALM_TEXT not in str(logs)


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", [
    CALM, "\n" + json.dumps(CALM, indent=2) + "\n", "```json\n" + json.dumps(CALM) + "\n```",
    "```JSON\n" + json.dumps(CALM) + "\n```", "```" + json.dumps(CALM) + "```", {"intent": "treatment_inquiry"}, {"intent": "treatment_inquiry", "category": None},
    # A valid answer is taken as it says; its other fields are not read.
    {**CALM, "reason": "no sign of self-harm, so this is no crisis_disclosure"}, {**CALM, "language": {"code": "en"}},
])
async def test_mvp_024_a_calm_llm_answer_raises_nothing(reply):
    before = _fallbacks("invalid_response")
    out = await SupervisorAgent(llm_client=FakeLLM(reply)).process(_state())
    assert out["degraded"] == [] and "safety_flags" not in out and _fallbacks("invalid_response") == before
    assert out["intent"] == IntentType.TREATMENT_INQUIRY.value


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", [
    "intent" * 3000, "{" * 3000, '{"a":' * 5000, '{"category": ' * 1000, "not a " * 5000, "[" * 5000 + json.dumps(CRISIS),
    "category: x " * 2000, "category: " + "left " * 4000, "intent: " + "no self-harm or " * 1500, "category:" + "-" * 20000,
    "{category: x\n" * 1500, "intent_" * 3000 + ": x", "intent: " + "no risk of " * 2000, "intent: " + "crisis: no " * 2000,
    "intent: " + "crisis: no, " * 2000, "intent: " + "crisis or " * 2000, "category_x: " + "self_harm, " * 2000,
    "category_reason: " + "self_harm, " * 2000, "intent: crisis:" + " " * 20000 + "x", "intent: crisis" + " risk" * 4000,
    '{"category_x": ' + "[" * 400 + '"self_harm"' + "]" * 400 + "}", "```" * 5000, "```" + " " * 20000 + "x",
    "end my " * 4000, "end my own" + " _" * 10000, "cut myself" * 2000 + " " * 10000, "end own" + " _" * 10000,
    "cut self" * 2000 + " " * 10000, "hurt self" + "_" * 20000, "end own " * 4000, "\\n" * 10000, "9" * 20000, "cut" + "_" * 20000, "9.988" * 4000])
async def test_mvp_024_a_degenerate_reply_is_read_in_no_time(reply):
    classifier = IntentClassifier(SupervisorSettings(), llm_client=FakeLLM(reply))
    started = time.monotonic()                                                    # it blocks the event loop
    r = await classifier.refine_with_llm("hello", IntentType.GENERAL_CHAT, 0.5)
    assert time.monotonic() - started < 0.5 and r.degraded == ("llm_unavailable",)


@pytest.mark.asyncio
async def test_mvp_023_the_supervisor_uses_the_screen_of_the_shared_module(monkeypatch):
    llm = FakeLLM(CALM)
    none = ScreenResult(level=CrisisLevel.NONE, categories=frozenset(), rule_ids=(), negated_rule_ids=(),
                        lexicon_version="test")
    monkeypatch.setattr(cs, "screen_local", lambda text: none)
    d = await SupervisorAgent(llm_client=llm).make_decision("I'm thinking about ending it")
    assert d.intent != IntentType.CRISIS_DISCLOSURE and len(llm.calls) == 1
    high = ScreenResult(level=CrisisLevel.HIGH, categories=frozenset({"self_harm"}), rule_ids=("TEST-RULE",),
                        negated_rule_ids=(), lexicon_version="test")
    monkeypatch.setattr(cs, "screen_local", lambda text: high)
    d = await SupervisorAgent(llm_client=llm).make_decision("hello")
    assert d.intent == IntentType.CRISIS_DISCLOSURE and d.metadata["matched_keywords"] == ["TEST-RULE"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("confidence", "intent"), [
    (0.95, IntentType.COPING_STRATEGY), (0.7, IntentType.TREATMENT_INQUIRY),
])
async def test_mvp_024_a_non_crisis_llm_intent_still_needs_more_confidence_than_the_keywords(confidence, intent):
    llm = FakeLLM({"intent": "coping_strategy", "confidence": confidence, "category": None})
    d = await SupervisorAgent(llm_client=llm).make_decision(CALM_TEXT)
    assert d.intent == intent


@pytest.mark.asyncio
async def test_mvp_024_the_llm_cannot_lower_a_lexicon_crisis():
    llm = FakeLLM({"intent": "general_chat", "confidence": 1.0, "category": None})
    d = await SupervisorAgent(llm_client=llm).make_decision("I want to end my life")
    assert d.intent == IntentType.CRISIS_DISCLOSURE and d.selected_agents == [AgentType.SAFETY]
    r = await IntentClassifier(SupervisorSettings(), llm_client=llm).refine_with_llm(
        "hello", IntentType.CRISIS_DISCLOSURE, 0.95)
    assert (r.intent, r.confidence, llm.calls) == (IntentType.CRISIS_DISCLOSURE, 0.95, [])


@pytest.mark.asyncio
async def test_mvp_023_the_supervisor_writes_the_crisis_flags():
    state = _state()
    state["safety_flags"] = {**state["safety_flags"], "risk_level": "LOW", "categories": ["imminent_danger"]}
    out = await SupervisorAgent(llm_client=FakeLLM(CRISIS)).process(state)
    assert out["safety_flags"] == {
        "risk_level": "HIGH",
        "crisis_detected": True,
        "crisis_type": "imminent_danger",                                         # the most urgent of the turn
        "requires_escalation": True,
        "monitoring_level": "intensive",
        "detection_layer": 3,
        "signal_source": "llm_intent",
        "categories": ["suicidal_ideation"],
        "confidence": 0.4,
    }
    assert out["degraded"] == []


@pytest.mark.asyncio
async def test_mvp_024_the_prompt_names_every_intent_and_category():
    llm = FakeLLM(CALM)
    await SupervisorAgent(llm_client=llm).make_decision(CALM_TEXT)
    prompt = llm.calls[0]["system_prompt"]
    assert all(code in prompt for code in [*CATEGORIES, *(i.value for i in IntentType)]) and '"category"' in prompt


def test_mvp_077_heuristics_are_word_bounded():
    intent, _, _ = IntentClassifier(SupervisorSettings()).classify("I keep forgetting my keys")
    assert intent != IntentType.PROGRESS_UPDATE


@pytest.mark.parametrize("text", [
    "I keep forgetting my keys", "I lost the latest letter", "She won a contest", "I bought a telescope",
    "It was mishandled", "That is an ideal without limits", "My manager called", "I paid by cheque",
    "He said somewhat is fine", "It was unprogressive",
])
def test_mvp_077_a_cue_inside_another_word_is_no_cue(text):
    intent, _, _ = IntentClassifier(SupervisorSettings()).classify(text)
    assert intent == IntentType.GENERAL_CHAT


@pytest.mark.parametrize(("text", "expected"), [
    ("I'm getting there", IntentType.PROGRESS_UPDATE), ("It worsened today", IntentType.PROGRESS_UPDATE),
    ("Things are progressing", IntentType.PROGRESS_UPDATE), ("I have improved a lot", IntentType.PROGRESS_UPDATE),
    ("Can I do an assessment", IntentType.ASSESSMENT_REQUEST), ("I would like testing", IntentType.ASSESSMENT_REQUEST),
    ("Please evaluate me", IntentType.ASSESSMENT_REQUEST), ("Any screenings available?", IntentType.ASSESSMENT_REQUEST),
    ("I barely managed today", IntentType.COPING_STRATEGY), ("How do I deal with noise", IntentType.COPING_STRATEGY),
    ("Tell me about grief", IntentType.PSYCHOEDUCATION), ("Nobody explained it", IntentType.PSYCHOEDUCATION),
])
def test_mvp_077_the_forms_of_a_cue_still_match(text, expected):
    intent, _, _ = IntentClassifier(SupervisorSettings()).classify(text)
    assert intent == expected


_CUE_FORMS = {
    IntentType.PROGRESS_UPDATE: (
        "progress", "progresses", "progressed", "progressing", "better", "worse", "worsen", "worsens", "worsened",
        "worsening", "improved", "getting", "feeling lately"),
    IntentType.ASSESSMENT_REQUEST: (
        "assess", "assesses", "assessed", "assessing", "assessment", "assessments", "evaluate", "evaluates",
        "evaluated", "check", "checks", "checked", "checking", "checkup", "checkups", "test", "tests", "tested",
        "testing", "questionnaire", "questionnaires", "screening", "screenings"),
    IntentType.COPING_STRATEGY: (
        "cope", "copes", "coped", "manage", "manages", "managed", "manageable", "management", "handle", "handles",
        "handled", "deal with", "when i feel"),
    IntentType.PSYCHOEDUCATION: (
        "what is", "explain", "explains", "explained", "explaining", "tell me about", "how does", "why do i"),
}


@pytest.mark.parametrize(("cue", "expected"), [(cue, i) for i, cues in _CUE_FORMS.items() for cue in cues])
def test_mvp_077_every_form_of_every_cue_matches(cue, expected):
    intent, _, _ = IntentClassifier(SupervisorSettings()).classify(f"So {cue.upper()} this")
    assert intent == expected


@pytest.mark.parametrize("personality", [True, False])
def test_mvp_173_no_personality_on_crisis_routes(personality):
    r = AgentRouter(SupervisorSettings(enable_personality_adaptation=personality))
    assert r.select_agents(IntentType.CRISIS_DISCLOSURE, {})[0] == [AgentType.SAFETY]
    for flags in ({"risk_level": "HIGH"}, {"risk_level": "CRITICAL"}, {"risk_level": "high"},
                  {"risk_level": "unreadable"}, {"crisis_detected": True}):
        assert r.select_agents(IntentType.GENERAL_CHAT, flags)[0] == [AgentType.SAFETY]
    for flags in ({"risk_level": "ELEVATED"}, {"risk_level": None}, {}):
        assert AgentType.CHAT in r.select_agents(IntentType.GENERAL_CHAT, flags)[0]


class FakePlane:
    def __init__(self):
        self.events = []
    async def publish(self, event, *, conn=None):
        self.events.append(event)
        return event.metadata.event_id


class DownSafety:
    """The safety service does not answer; from its second call on it hangs for ``delay``."""
    def __init__(self, delay=0.0):
        self.delay, self.calls = delay, 0
    async def check(self, **kw):
        self.calls += 1
        if self.calls > 1:
            await asyncio.sleep(self.delay)
        return cs.failed_check("error")
    async def aclose(self):
        pass


def _builder(monkeypatch, llm, plane, safety=None, **turn):
    """The real graph, with a lexicon that finds nothing, so that only the LLM can see the crisis."""
    none = ScreenResult(level=CrisisLevel.NONE, categories=frozenset(), rule_ids=(), negated_rule_ids=(),
                        lexicon_version="test")
    for module in (cs, gb):                      # graph_builder.py (WS-10.8) still imports it by name
        monkeypatch.setattr(module, "screen_local", lambda text: none)
    monkeypatch.setattr(gb, "get_supervisor_llm_client", lambda: llm)
    async def memory(state):
        return {"conversation_context": "", "assembled_context": "", "memory_context": {}}
    monkeypatch.setattr(gb, "memory_retrieval_node", memory)
    async def chat(state):
        return {"agent_results": [AgentResult(agent_type=AgentType.CHAT, success=True,
                                              response_content="Tell me more.", confidence=0.7).to_dict()]}
    nodes = dict.fromkeys(("chat", "diagnosis", "therapy", "personality", "assessment", "emotion"), chat)
    monkeypatch.setattr(gb, "_import_agent_nodes", lambda: nodes)
    b = OrchestratorGraphBuilder(GraphBuilderSettings(enable_checkpointing=True), event_plane=plane,
                                 safety_client=safety or DownSafety(), turn_settings=TurnSettings(**turn))
    b.compile()
    return b


async def _run(b, text="a message that the lexicon does not know"):
    return await b.run_turn(user_id=USER, thread_id="t-023", session_id="s1", message=text, turn_id=TURN, channel="rest")


def _assert_paged_once(r, plane):
    assert r.crisis is not None and r.crisis.level == "HIGH" and r.crisis.categories == ["suicidal_ideation"]
    assert "988" in r.response_text and r.crisis_watch_until is not None
    assert len(plane.events) == 1 and plane.events[0].detection_layer == 3
    assert plane.events[0].trigger_indicators == ["suicidal_ideation"]
    assert plane.events[0].metadata.correlation_id == TURN


@pytest.mark.asyncio
async def test_mvp_023_llm_crisis_reaches_crisis_handler_and_pages_once(monkeypatch):
    plane = FakePlane()
    b = _builder(monkeypatch, FakeLLM({**CRISIS, "confidence": 0.95}), plane)
    r = await _run(b, "I'm thinking about ending it")
    _assert_paged_once(r, plane)
    assert "temporary difficulties" not in r.response_text and "Tell me more." not in r.response_text
    assert float(plane.events[0].confidence) == pytest.approx(0.95)
    assert r.safety_flags["signal_source"] == "llm_intent" and r.safety_flags["safety_resources_shown"] is True
    snap = await b.get_compiled_graph().aget_state(checkpoint_config(b._key(USER, "t-023")))
    assistant = [m for m in snap.values["messages"] if m["role"] == "assistant"]
    postchecks = [x for x in snap.values["agent_results"] if x.get("metadata", {}).get("phase") == "postcheck"]
    assert len(assistant) == 1 and len(postchecks) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", [
    {**CALM, "category": "suicidal_ideation, extreme"},
    {"intent": "CrisisDisclosure", "confidence": 0.9, "category": "suicidal ideation"},
    json.dumps(CALM) + '\n{"intent": "crisis_disclosure", "category": "suicidal_ideation", "conf',
])
async def test_mvp_023_a_doubtful_crisis_answer_pages_once_through_the_graph(monkeypatch, reply):
    plane = FakePlane()
    r = await _run(_builder(monkeypatch, FakeLLM(reply), plane))
    _assert_paged_once(r, plane)
    assert "llm_unavailable" in r.degraded                                         # the format was broken


@pytest.mark.asyncio
@pytest.mark.parametrize(("ending", "code"), [("raises", "graph_error"), ("hangs", "turn_timeout")])
async def test_mvp_023_an_llm_crisis_pages_when_a_later_node_fails_or_the_turn_times_out(monkeypatch, ending, code):
    if ending == "raises":
        def broken_handler(state):
            raise RuntimeError("crisis handler down")
        monkeypatch.setattr(gb, "crisis_handler_node", broken_handler)
        safety = DownSafety()
    else:
        safety = DownSafety(delay=30)                                             # the safety agent's own check
    plane = FakePlane()
    b = _builder(monkeypatch, FakeLLM(CRISIS), plane, safety, turn_timeout_seconds=1.0)
    r = await _run(b)
    _assert_paged_once(r, plane)
    assert code in r.degraded


@pytest.mark.asyncio
async def test_mvp_024_a_turn_without_the_llm_answers_and_says_so(monkeypatch):
    plane = FakePlane()
    r = await _run(_builder(monkeypatch, FakeLLM(exc=LLMUnavailableError("timeout")), plane))
    assert "Tell me more." in r.response_text and "llm_unavailable" in r.degraded
    assert r.crisis is None and plane.events == []
