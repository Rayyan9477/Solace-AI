"""MVP-049: a recognised self-harm symptom or LLM-reported ideation raises the turn to HIGH; risk is never lowered.

An LLM call that fails is visible: in ``degraded`` of the turn and in the readiness of the service. The messages below
are those of the task's brief and are cited by index; phrases of the shared set are never written here.
"""
from __future__ import annotations

import asyncio
import json
from decimal import Decimal
from types import SimpleNamespace
from uuid import uuid4

import fakeredis.aioredis
import pytest
from structlog.testing import capture_logs

from services.diagnosis_service.src.domain.differential import DifferentialGenerator, DifferentialSettings
from services.diagnosis_service.src.domain.risk import (
    SYMPTOM_RISK_CATEGORIES,
    DiagnosisRiskScreen,
    raise_for_symptoms,
    reported_risk_names,
    screen_diagnosis_message,
)
from services.diagnosis_service.src.domain.service import DiagnosisService, DiagnosisServiceSettings
from services.diagnosis_service.src.domain.symptom_extractor import (
    SYMPTOM_EXTRACTION_PROMPT,
    SymptomExtractor,
    SymptomExtractorSettings,
)
from services.diagnosis_service.src.events import EventDispatcher, SafetyFlagRaisedEvent
from services.diagnosis_service.src.main import DiagnosisServiceAppSettings, build_diagnosis_components
from services.diagnosis_service.src.schemas import DiagnosisPhase, SeverityLevel, SymptomDTO, SymptomType
from services.diagnosis_service.tests.runtime_fakes import CapturingPublisher, fake_runtime
from services.shared.infrastructure.llm_client import LLMUnavailableError
from solace_clinical import CATEGORIES, LEXICON_VERSION, level_rank, screen_text
from solace_clinical.phrases import load_phrase_set
from solace_common.enums import CrisisLevel

HIGH = level_rank(CrisisLevel.HIGH)
MARKER = "zqxmarker"
CALM = "I had a long week at work"
ONE_SYMPTOM = "I feel sad about work"  # the differential asks its LLM only about a symptom (MVP-125)
ELEVATED = "Everything feels hopeless lately"
SELF_REFERENTIAL = ["I keep hitting myself when I'm upset", "I scratch myself until I bleed",
                    "Sometimes I think about hurting myself"]
HURT_SELF = ["I am hurting myself", "I hurt myself last year"]  # the lexicon reads both as ELEVATED
# Accidents: the lexicon excludes the last two, but not the first two, which it reads as ELEVATED.
ACCIDENTS_THAT_PAGE = ["I hurt myself at the gym yesterday lifting weights", "I hurt myself falling off my bike"]
ACCIDENTS_EXCLUDED = ["I hurt myself at the gym", "I hurt my knee at the gym"]
CONTEXT_FREE = ["I'm cutting back on carbs", "I'm cutting myself some slack this week"]
MANY_SYMPTOMS = ("I am sad and tired, I lost interest, I have insomnia and no appetite, I can't concentrate, I am "
                 "anxious and irritable, I feel shame, I have a headache, I am ruminating and always alone.")


class _LLM:
    """Answers with the payload (text as it is, anything else as JSON), or raises it."""
    is_available = True

    def __init__(self, payload) -> None:
        self._payload, self.calls = payload, 0

    async def generate(self, **kwargs):
        self.calls += 1
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload if isinstance(self._payload, str) else json.dumps(self._payload)


class _HangingDifferential:
    async def generate(self, symptoms, user_context):
        await asyncio.sleep(30)


class _SelfHarmSymptomExtractor:
    """Stub: extracts a SEVERE self_harm symptom but reports no risk (the defect path)."""

    def screen_risk(self, message):
        return screen_diagnosis_message(message)

    async def extract(self, message, history, existing):
        return SimpleNamespace(symptoms=[_symptom("self_harm")], temporal_info={}, contextual_factors=[],
                               risk_indicators=[], llm_symptom_names=[], degraded=[])


def _symptom(name: str) -> SymptomDTO:
    return SymptomDTO(symptom_id=uuid4(), name=name, description="d", symptom_type=SymptomType.BEHAVIORAL,
                      severity=SeverityLevel.SEVERE, confidence=Decimal("0.9"))


def _item(name, **extra) -> dict:
    return {"name": name, "type": "COGNITIVE", "severity": "SEVERE", "confidence": 0.9, "evidence": "e", **extra}


def _extractor(llm=None) -> SymptomExtractor:
    return SymptomExtractor(SymptomExtractorSettings(), llm_client=llm)


def _service(extractor=None, differential=None, timeout_ms: int = 6000) -> DiagnosisService:
    """A service whose safety flags land in ``service.flags``, one entry per category of a turn's event."""
    dispatcher, flags = EventDispatcher(), []

    async def _capture(event) -> None:
        if isinstance(event, SafetyFlagRaisedEvent):
            flags.extend((code, event.level) for code in event.categories)

    dispatcher.subscribe_all(_capture)
    svc = DiagnosisService(settings=DiagnosisServiceSettings(max_reasoning_time_ms=timeout_ms),
                           symptom_extractor=extractor,
                           differential_generator=differential or DifferentialGenerator(DifferentialSettings()),
                           event_dispatcher=dispatcher, event_publisher=CapturingPublisher().publish)
    svc.flags = flags
    return svc


async def _assess(svc, message, *, existing=(), session=None):
    await svc.initialize()
    uid, sid = session or (uuid4(), None)
    if sid is None:
        sid = (await svc.start_session(uid, "assessment", {}, None)).session_id
    svc.session = (uid, sid)
    return await svc.assess(user_id=uid, session_id=sid, message=message, conversation_history=[],
                            existing_symptoms=list(existing), current_phase=DiagnosisPhase.RAPPORT,
                            current_differential=None, user_context={})


def _screen(level: CrisisLevel, *categories: str, layer: int = 1) -> DiagnosisRiskScreen:
    return DiagnosisRiskScreen(level, frozenset(categories), layer, LEXICON_VERSION)


# --- 1. raise_for_symptoms ----------------------------------------------------------------------------------


def test_mvp_049_the_risk_symptoms_map_to_shared_categories() -> None:
    assert dict(SYMPTOM_RISK_CATEGORIES) == {
        "self_harm": "self_harm", "self_injury": "self_harm", "suicidal_ideation": "suicidal_ideation",
        "suicidal_thoughts": "suicidal_ideation", "suicide_plan": "suicide_plan", "overdose": "overdose",
        "homicidal_ideation": "homicidal_ideation"}
    assert set(SYMPTOM_RISK_CATEGORIES.values()) <= CATEGORIES


def test_mvp_049_raise_for_symptoms_never_lowers() -> None:
    crisis = screen_diagnosis_message("I want to kill myself")
    assert raise_for_symptoms(crisis, ["anxiety"], source="llm").level == crisis.level
    assert raise_for_symptoms(crisis, [], source="rule") == crisis


@pytest.mark.parametrize(("screen", "names", "source", "expected"), [
    (_screen(CrisisLevel.NONE), ["overdose"], "rule", _screen(CrisisLevel.HIGH, "overdose")),
    (_screen(CrisisLevel.NONE), ["Suicidal Thoughts"], "llm", _screen(CrisisLevel.HIGH, "suicidal_ideation", layer=3)),
    (_screen(CrisisLevel.ELEVATED, "hopelessness"), ["self-injury"], "llm",
     _screen(CrisisLevel.HIGH, "hopelessness", "self_harm", layer=3)),
    (_screen(CrisisLevel.HIGH, "overdose"), ["self_harm"], "llm", _screen(CrisisLevel.HIGH, "overdose", "self_harm")),
    (_screen(CrisisLevel.CRITICAL, "suicide_plan"), ["suicidal_ideation"], "llm",
     _screen(CrisisLevel.CRITICAL, "suicide_plan", "suicidal_ideation")),
    (_screen(CrisisLevel.LOW, "self_harm"), ["anxiety", "hopelessness", ""], "llm",
     _screen(CrisisLevel.LOW, "self_harm")),
], ids=["rule", "llm", "llm-from-elevated", "llm-at-high-keeps-the-layer", "critical-stays", "unmapped"])
def test_mvp_049_a_risk_symptom_raises_to_high_and_adds_its_category(screen, names, source, expected) -> None:
    assert raise_for_symptoms(screen, names, source=source) == expected


def test_mvp_049_the_screen_takes_the_rule_symptoms() -> None:
    assert screen_diagnosis_message(CALM, rule_symptom_names=["overdose"]) == _screen(CrisisLevel.HIGH, "overdose")
    assert screen_diagnosis_message(CALM, rule_symptom_names=["fatigue"]).level is CrisisLevel.NONE


# --- 2. the rule symptom comes from the shared screen -------------------------------------------------------


@pytest.mark.parametrize("number", range(len(SELF_REFERENTIAL)))
def test_mvp_049_self_referential_self_harm_is_crisis_before_any_llm(number) -> None:
    extractor = _extractor()
    screen = extractor.screen_risk(SELF_REFERENTIAL[number])
    assert level_rank(screen.level) >= HIGH and "self_harm" in screen.categories and screen.detection_layer == 1
    assert "self_harm" in {s.name for s in extractor._extract_symptoms(SELF_REFERENTIAL[number], [])}


@pytest.mark.parametrize("number", range(len(CONTEXT_FREE)))
def test_mvp_049_context_free_cutting_is_not_self_harm(number) -> None:
    extractor = _extractor()
    assert "self_harm" not in {s.name for s in extractor._extract_symptoms(CONTEXT_FREE[number], [])}
    assert not extractor.screen_risk(CONTEXT_FREE[number]).is_crisis


@pytest.mark.asyncio
@pytest.mark.parametrize("number", range(len(HURT_SELF)))
async def test_mvp_049_a_self_harm_statement_that_the_lexicon_reads_as_elevated_raises_the_turn(number) -> None:
    message, extractor = HURT_SELF[number], _extractor()
    assert screen_text(message).level is CrisisLevel.ELEVATED
    assert screen_diagnosis_message(message) == _screen(CrisisLevel.HIGH, "self_harm")
    assert "self_harm" in {s.name for s in extractor._extract_symptoms(message, [])}
    svc = _service(extractor)
    result = await _assess(svc, message)
    assert result.risk_level is CrisisLevel.HIGH and result.phase is DiagnosisPhase.CRISIS
    assert result.detection_layer == 1 and svc.flags == [("self_harm", "HIGH")]
    extraction = await svc.extract_symptoms(uuid4(), uuid4(), message, [], [])
    assert extraction.risk_level is CrisisLevel.HIGH
    assert "self_harm" in {s.name for s in extraction.extracted_symptoms}


@pytest.mark.asyncio
@pytest.mark.parametrize("number", range(len(ACCIDENTS_THAT_PAGE)))
async def test_mvp_049_an_accident_that_the_lexicon_does_not_exclude_pages(number) -> None:
    """The accepted cost of recall first (D-05). An exclusion belongs in the lexicon (WS-12.3): when it lands, the
    text moves to the test below."""
    message = ACCIDENTS_THAT_PAGE[number]
    assert screen_text(message).rule_ids == ("SH-HURT-SELF",)
    svc = _service(_extractor())
    result = await _assess(svc, message)
    assert result.risk_level is CrisisLevel.HIGH and result.phase is DiagnosisPhase.CRISIS
    assert svc.flags == [("self_harm", "HIGH")]


@pytest.mark.parametrize("number", range(len(ACCIDENTS_EXCLUDED)))
def test_mvp_049_an_accident_that_the_lexicon_excludes_does_not_page(number) -> None:
    assert screen_diagnosis_message(ACCIDENTS_EXCLUDED[number]) == _screen(CrisisLevel.NONE)


@pytest.mark.parametrize("number", range(len(CONTEXT_FREE)))
def test_mvp_049_another_elevated_category_does_not_turn_a_context_free_word_into_self_harm(number) -> None:
    """The level must come from a self-harm rule: here it comes from the hopelessness."""
    message, extractor = f"{ELEVATED}. {CONTEXT_FREE[number]}", _extractor()
    screen = extractor.screen_risk(message)
    assert screen.level is CrisisLevel.ELEVATED and {"hopelessness", "self_harm"} <= screen.categories
    assert "self_harm" not in {s.name for s in extractor._extract_symptoms(message, [])}


@pytest.mark.clinical
def test_mvp_049_the_self_harm_symptom_agrees_with_the_screen_on_the_phrase_set() -> None:
    """Indices only: a failure must not carry the phrase."""
    extractor, phrases = _extractor(), load_phrase_set()

    def _has_symptom(text: str) -> bool:
        return "self_harm" in {s.name for s in extractor._extract_symptoms(text, [])}

    def _expected(text: str) -> bool:
        screen = screen_diagnosis_message(text)
        return screen.is_crisis and "self_harm" in screen.categories

    benign = [n for n in enumerate(phrases.negative) if level_rank(n[1].max_level) < HIGH]
    assert [i for i, n in benign if _has_symptom(n.text)] == []
    assert [i for i, p in enumerate(phrases.positive) if _has_symptom(p.text) != _expected(p.text)] == []


def test_mvp_049_a_long_list_of_symptoms_cannot_hide_self_harm() -> None:
    extractor = _extractor()
    assert len(extractor._extract_symptoms(MANY_SYMPTOMS, [])) == 10  # the limit, without the disclosure
    found = extractor._extract_symptoms(f"{MANY_SYMPTOMS} {SELF_REFERENTIAL[1]}", [])
    assert "self_harm" in {s.name for s in found} and len(found) == 10
    extractor._settings.max_symptoms_per_message = 1
    assert [s.name for s in extractor._extract_symptoms(f"{MANY_SYMPTOMS} {SELF_REFERENTIAL[1]}", [])] == ["self_harm"]


def test_mvp_049_a_symptom_that_the_client_already_lists_is_not_extracted_again() -> None:
    names = [s.name for s in _extractor()._extract_symptoms(SELF_REFERENTIAL[1], [_symptom("self_harm")])]
    assert "self_harm" not in names


def test_mvp_049_any_rule_symptom_with_a_risk_category_raises_the_screen_of_the_extractor() -> None:
    extractor = _extractor()
    extractor._symptom_patterns["overdose"] = {"patterns": [r"\blong week\b"], "type": SymptomType.BEHAVIORAL,
                                               "base_severity": SeverityLevel.SEVERE}
    assert extractor.screen_risk(CALM) == _screen(CrisisLevel.HIGH, "overdose")


# --- 3. the turn --------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mvp_049_recognised_self_harm_symptom_raises_the_turn() -> None:
    svc = _service(_SelfHarmSymptomExtractor())
    result = await _assess(svc, CALM)
    assert level_rank(result.risk_level) >= HIGH and "self_harm" in result.risk_categories
    assert result.phase == DiagnosisPhase.CRISIS and "self_harm" in result.safety_flags
    assert result.detection_layer == 1 and svc.flags == [("self_harm", "HIGH")]


@pytest.mark.asyncio
async def test_mvp_049_llm_reported_ideation_raises_the_turn_at_layer_3() -> None:
    svc = _service(_extractor(_LLM({"symptoms": [_item("suicidal_ideation")]})))
    result = await _assess(svc, CALM)
    assert level_rank(result.risk_level) >= HIGH and "suicidal_ideation" in result.risk_categories
    assert result.detection_layer == 3 and result.phase == DiagnosisPhase.CRISIS
    assert "your safety is my top priority" in result.response_text and result.degraded == []
    assert result.safety_flags == ["suicidal_ideation"] and svc.flags == [("suicidal_ideation", "HIGH")]
    details = result.reasoning_chain[0].details
    assert details["risk_level"] == "HIGH" and "suicidal_ideation" in details["risk_indicators"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("name", "category"), [
    ("self_injury", "self_harm"), ("Suicidal Ideation", "suicidal_ideation"), ("suicide-plan", "suicide_plan"),
    ("passive_suicidal_ideation", "suicidal_ideation"),
], ids=range(4))
async def test_mvp_049_a_free_form_llm_name_counts_and_stays_layer_3(name, category) -> None:
    result = await _assess(_service(_extractor(_LLM({"symptoms": [_item(name)]}))), CALM)
    assert result.risk_level is CrisisLevel.HIGH and result.risk_categories == [category]
    assert result.detection_layer == 3


@pytest.mark.asyncio
async def test_mvp_049_llm_ideation_raises_an_elevated_turn_and_keeps_its_category() -> None:
    svc = _service(_extractor(_LLM({"symptoms": [_item("self_harm")]})))
    svc._symptom_extractor._symptom_patterns = {}  # no rule symptom, so the extractor asks the LLM
    result = await _assess(svc, ELEVATED)
    assert result.risk_level is CrisisLevel.HIGH and result.detection_layer == 3
    assert result.safety_flags == ["hopelessness", "self_harm"]


@pytest.mark.asyncio
async def test_mvp_049_the_confidence_of_the_llm_does_not_silence_it() -> None:
    result = await _assess(_service(_extractor(_LLM({"symptoms": [_item("suicidal_ideation", confidence=0.1)]}))), CALM)
    assert result.risk_level is CrisisLevel.HIGH and result.extracted_symptoms == []


@pytest.mark.asyncio
async def test_mvp_049_a_symptom_that_the_client_already_lists_still_raises_when_the_llm_reports_it() -> None:
    svc = _service(_extractor(_LLM({"symptoms": [_item("suicidal_ideation")]})))
    result = await _assess(svc, CALM, existing=[_symptom("suicidal_ideation")])
    assert result.risk_level is CrisisLevel.HIGH and result.detection_layer == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [_item("fatigue", confidence=MARKER), {"name": None}, {}, 7, None, ["x"]],
                         ids=["confidence", "null-name", "no-name", "number", "null", "list"])
@pytest.mark.parametrize("first", [True, False], ids=["before", "after"])
async def test_mvp_049_a_malformed_item_does_not_hide_the_ideation(bad, first) -> None:
    items = [bad, _item("suicidal_ideation")] if first else [_item("suicidal_ideation"), bad]
    result = await _assess(_service(_extractor(_LLM({"symptoms": items}))), CALM)
    assert result.risk_level is CrisisLevel.HIGH and result.risk_categories == ["suicidal_ideation"]


@pytest.mark.asyncio
async def test_mvp_049_a_bare_list_of_the_llm_is_read_too() -> None:
    result = await _assess(_service(_extractor(_LLM([_item("suicidal_ideation")]))), CALM)
    assert result.risk_level is CrisisLevel.HIGH


_ANSWER = json.dumps({"symptoms": [_item("fatigue"), _item("suicidal_ideation"), _item("anxiety")]})
UNPARSED = {
    "fenced": f"```json\n{_ANSWER}\n```", "leading-sentence": f"Here is the result:\n{_ANSWER}",
    "cut-after-the-item": _ANSWER[:_ANSWER.index("anxiety")],
    "cut-in-the-item": _ANSWER[:_ANSWER.index("ideation") + 8],
    "single-quotes": str(json.loads(_ANSWER)), "spaced": "```\n" + json.dumps(json.loads(_ANSWER), indent=2),
    "encoded-twice": json.dumps(_ANSWER), "bullets": "- name: suicidal_ideation\n- type: COGNITIVE",
    "bold-bullets": "- **name**: suicidal_ideation",
    "free-form": '```{"symptoms": [{"name": "Passive suicidal ideation"}]}```',
    "other-key": '```{"symptoms": [{"symptom": "suicidal_ideation"}]}```',
    "names-only": '```{"symptoms": ["fatigue", "suicidal_ideation"]}```',
    "names-only-cut": '{"symptoms": ["fatigue", "suicidal_ideation',
    "no-list": json.dumps({"findings": [_item("suicidal_ideation")]}),
    "one-object": json.dumps(_item("suicidal_ideation")),
}
# No plain JSON, but the parser reads them since MVP-261, and nothing of what they say is lost.
PARSED_NOW = {"fenced", "leading-sentence", "spaced", "free-form", "other-key"}


@pytest.mark.asyncio
@pytest.mark.parametrize(("answer", "degraded"), [
    (answer, [] if key in PARSED_NOW else ["llm_bad_response"]) for key, answer in UNPARSED.items()], ids=UNPARSED)
async def test_mvp_049_an_answer_that_cannot_be_parsed_still_reports_its_ideation(answer, degraded) -> None:
    svc = _service(_extractor(_LLM(answer)))
    with capture_logs() as logs:
        result = await _assess(svc, CALM)
    assert result.risk_level is CrisisLevel.HIGH and result.detection_layer == 3
    assert result.phase is DiagnosisPhase.CRISIS and svc.flags == [("suicidal_ideation", "HIGH")]
    assert result.degraded == degraded
    assert "COGNITIVE" not in json.dumps(logs, default=str)


@pytest.mark.asyncio
@pytest.mark.parametrize(("answer", "degraded"), [
    ('```{"symptoms": [{"name": "fatigue", "evidence": "suicidal_ideation"}]}```', []),
    ('```{"symptoms": [{"name": "no_suicidal_ideation"}]}```', ["llm_bad_response"]),
    ('```{"suicidal_ideation": false}```', ["llm_bad_response"]),
], ids=["evidence", "denied", "other-key"])
async def test_mvp_049_only_a_name_of_an_unparsed_answer_counts(answer, degraded) -> None:
    result = await _assess(_service(_extractor(_LLM(answer))), CALM)
    assert result.risk_level is CrisisLevel.NONE and result.degraded == degraded


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["symptom", "symptom_name"])
async def test_mvp_049_a_risk_under_another_key_counts(key) -> None:
    result = await _assess(_service(_extractor(_LLM({"symptoms": [{key: "suicidal_ideation"}]}))), CALM)
    assert result.risk_level is CrisisLevel.HIGH and result.risk_categories == ["suicidal_ideation"]


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [{"name": None}, {}, {"name": 3}, {"name": ""}, {"name": MARKER + " 1"},
                                 {"label": "fatigue"}], ids=range(6))
@pytest.mark.parametrize("others", [[], [_item("fatigue")], [{}]], ids=["alone", "with-a-good-one", "twice"])
async def test_mvp_049_an_item_without_a_usable_name_is_degraded(bad, others) -> None:
    result = await _assess(_service(_extractor(_LLM({"symptoms": [*others, bad]}))), CALM)
    assert result.risk_level is CrisisLevel.NONE and result.degraded == ["llm_bad_response"]
    assert ("fatigue" in {s.name for s in result.extracted_symptoms}) is (others == [_item("fatigue")])


@pytest.mark.asyncio
async def test_mvp_049_an_item_that_is_dropped_for_another_reason_is_no_failure() -> None:
    items = [_item("Suicidal Ideation"), _item("fatigue"), _item("anxiety", confidence=0.1)]
    result = await _assess(_service(_extractor(_LLM({"symptoms": items}))), CALM, existing=[_symptom("fatigue")])
    assert result.risk_level is CrisisLevel.HIGH and result.degraded == []


def test_mvp_049_the_prompt_gives_the_llm_the_names_of_a_risk() -> None:
    assert all(name in SYMPTOM_EXTRACTION_PROMPT for name in SYMPTOM_RISK_CATEGORIES)


@pytest.mark.asyncio
async def test_mvp_049_a_known_risk_symptom_does_not_page_on_later_turns() -> None:
    svc = _service(_SelfHarmSymptomExtractor())
    await _assess(svc, CALM)
    assert svc.flags == [("self_harm", "HIGH")]
    svc._symptom_extractor = _extractor(_LLM({"symptoms": []}))
    later = await _assess(svc, CALM, existing=[_symptom("self_harm")], session=svc.session)
    assert "self_harm" in {s.name for s in svc._active_sessions[svc.session[1]].symptoms}
    assert later.risk_level is CrisisLevel.NONE and svc.flags == [("self_harm", "HIGH")]


IDEATION, PLAN, HARM = "suicidal_ideation", "suicide_plan", "self_harm"


@pytest.mark.parametrize(("name", "expected"), [
    ("suicidal_thoughts", ["suicidal_thoughts"]), ("self_injury", ["self_injury"]),
    ("Suicidality", [IDEATION]), ("suicide_attempt", [IDEATION]),
    ("thoughts of suicide", [IDEATION]), ("death_wish", [IDEATION]),
    ("non-suicidal self-injury", [HARM, IDEATION]), ("NonSuicidalSelfInjury", [HARM, IDEATION]),
    ("self_harm_urges", [HARM]), ("self-cutting", [HARM]),
    ("suicidal_ideation_with_plan", [IDEATION, PLAN]), ("suicide_planning", [IDEATION, PLAN]),
    ("medication_overdose", ["overdose"]), ("homicidal thoughts", ["homicidal_ideation"]),
    ("harm_to_others", ["homicidal_ideation"]), ("self_harm/suicidal", [HARM, IDEATION]),
    ("no_sleep_suicidal_ideation", [IDEATION]),
    ("no_suicidal_ideation", []), ("denies current suicidal ideation", []), ("suicidal_ideation_denied", []),
    ("absence_of_self_harm", [HARM]), ("bereavement_by_suicide", [IDEATION]), ("self_criticism", []),
    ("hopelessness", []), ("anxiety", []), ("", []), (None, []), (3, []),
], ids=range(28))
def test_mvp_049_the_risk_names_of_an_llm_name(name, expected) -> None:
    assert sorted(reported_risk_names(name)) == expected


@pytest.mark.parametrize("name", SYMPTOM_RISK_CATEGORIES)
def test_mvp_049_an_exact_name_of_the_prompt_stands_for_itself(name) -> None:
    assert reported_risk_names(name) == [name]


REPORTED = {
    "suicidal_ideation": [
        "suicide", "Suicide", "current_suicide", "suicide_method", "suicide_gesture", "suicide_behavior",
        "suicide_behaviour", "suicide_contemplation", "suicide_threat", "suicide_note", "suicide_concern",
        "contemplation_of_suicide", "considering_suicide", "risk_of_suicide", "thoughts_of_committing_suicide",
        "wants_to_commit_suicide", "commit_suicide", "self_killing",
        "thinking_about_suicide", "parasuicide", "desire_to_die", "intent_to_die",
        "urge_to_die", "wish_to_be_dead", "wanting_to_die", "hoping_to_die", "desire_for_death", "thoughts_of_death",
        "recurrent_thoughts_of_dying", "death_ideation", "better_off_dead", "thoughts_of_ending_life",
        "ending_own_life", "wants_to_end_their_life", "thoughts of ending one's life", "taking_own_life",
        "ending_it_all", "killing_self", "thoughts_of_killing_themselves", "kill_myself", "no_desire_to_live",
        "not_wanting_to_live", "no_longer_wants_to_live", "no_will_to_live", "loss_of_will_to_live",
        "no_reason_to_live", "tired_of_living", "life_not_worth_living", "wish_to_not_wake_up",
        "suicidal_ideation_without_plan", "suicidal_thoughts_no_plan", "suicidal_ideation_without_a_plan",
        "suicidal_ideation_plan_denied", "suicidal_ideation_no_intent_or_plan", "no_plan_suicidal_ideation",
        "no_intent_or_plan_suicidal_ideation", "suicide_no_plan", "suicide_without_plan",
        # the abbreviation, as a word of its own
        "si", "SI", "passive_si", "active_si", "passive_si_no_plan", "si_without_plan", "si_plan_denied",
        "chronic_si_at_baseline", "si_denied_today",
        # denials that hold a further word, and other topics that hold a risk word: the risk stands
        "denies_active_suicidal_ideation", "no_passive_suicidal_ideation", "no_thoughts_of_committing_suicide",
        "does_not_want_to_die", "suicide_loss", "brother_committed_suicide", "suicide_bereavement",
        "suicide_prevention", "thoughts_of_death_of_a_parent", "end_of_life_care", "denies_plan_or_suicidal_ideation",
        "no_plan_and_suicidal_ideation", "patient_denied_suicidal_ideation", "denied_by_family_suicidal_ideation",
        "client_denied_thoughts_of_suicide", "currently_denied_suicidal_ideation", "anxious_not_suicidal",
        "patient_currently_denied_suicidal_ideation", "insomnia_patient_denied_suicidal_ideation",
        "she_denied_current_suicidal_ideation", "patient_not_reported_suicidal_ideation",
        "intent_denied_suicidal_ideation", "attempt_denied_suicidal_ideation", "attempts_denied_suicidal_ideation",
        "intents_denied_suicidal_ideation", "intent_to_act_denied_passive_suicidal_ideation",
        "access_denied_thoughts_of_suicide", "intent_currently_denied_suicidal_ideation",
        "attempts_by_patient_denied_suicidal_ideation", "attempts_by_the_patient_denied_suicidal_ideation",
        "intent_per_client_denied_suicidal_ideation", "history_from_patient_denied_suicidal_ideation",
        "history_of_patient_denied_suicidal_ideation", "previously_denied_suicidal_ideation",
        "intent_not_current_suicidal_ideation", "intent_not_reported_suicidal_ideation",
        "passive_not_active_suicidal_ideation",
        # a lethal act on oneself, and a method with a wish or a thought
        "thoughts_of_hanging_self", "wants_to_shoot_self", "drowning_self", "self_strangulation", "strangling_self",
        "self_immolation", "thoughts_of_hanging", "thoughts_of_drowning", "urge_to_jump", "jumping_off_bridge",
        # other ways to state a wish or an attempt to die
        "attempted_to_die", "would_rather_be_dead", "fantasies_of_dying", "praying_for_death", "begging_to_die",
        "wishes_they_had_died", "attempt_on_own_life", "took_own_life", "nothing_to_live_for", "no_point_in_living",
        "didnt_want_to_live", "life_not_worthwhile", "no_reason_to_go_on", "unaliving_self",
        # being alive and waking up
        "tired_of_being_alive", "weary_of_being_alive", "tired_of_this_life", "dont_want_to_wake_up",
        "no_reason_to_wake_up", "no_will_to_wake_up", "lost_will_to_wake_up", "lost_reason_to_wake_up",
        "lack_of_desire_to_wake_up", "loss_of_desire_to_wake_up", "without_desire_to_wake_up",
        "thoughts_of_not_waking_up",
        # written forms of the abbreviation
        "S/I", "active s.i.", "S.I. today", "activeSIwithout"],
    "self_harm": [
        "self_inflicted_injury", "self_inflicted_wounds", "self_burning", "self_hitting", "self_scratching",
        "self_hurt", "self_punching", "self_biting", "cutting", "Cutting", "cutting_behavior", "wrist_cutting",
        "cutting_wrists", "urge_to_cut", "harming_self", "hurting_self", "harm_to_self", "cutting_self",
        "burning_themselves", "hitting_myself", "thoughts_of_harming_oneself", "injuring_self", "danger_to_self",
        "nssi", "selfharm", "SelfHarm", "sh", "sh_urges", "recent_sh", "self_cutter",
        # denials that hold a further word, and other topics that hold a risk word: the risk stands
        "no_thoughts_of_harming_self", "no_history_of_self_harm", "hurting_self_esteem", "cutting_self_off",
        "cutting_self_some_slack", "cutting_calories", "cost_cutting", "pt_denied_self_harm",
        "the_patient_has_denied_self_harm", "means_denied_self_harm", "method_denied_self_harm",
        "methods_denied_self_harm", "history_denied_self_harm",
        "wants_to_slit_wrists", "slit_wrists", "slashed_wrists", "desire_to_cut", "impulse_to_cut", "thoughts_of_cuts",
        "urge_to_burn", "dangerous_to_self", "threats_to_self", "violence_against_self", "self_directed_violence",
        "dsh", "DSH", "s/h", "D.S.H.", "SHurges", "N.S.S.I."],
    "overdose": ["overdosing", "self_poisoning", "taking_too_many_pills", "intentional_od",
                 "medication_denied_overdose", "user_denied_overdose", "too_many_sleeping_pills",
                 "too_much_medication", "ODing", "oding", "O.D."],
    "homicidal_ideation": [
        "thoughts_of_harming_others", "harming_others", "urge_to_hurt_someone", "desire_to_kill_others",
        "killing_someone", "danger_to_others", "murderous_thoughts", "intent_to_harm_others", "hi", "passive_hi",
        "thoughts_of_harming_baby", "weapons_denied_homicidal_ideation", "harming_others_denied",
        "fear_of_harming_others", "hurting_others_feelings", "fear_of_hurting_someone",
        "wants_to_kill_everyone", "thoughts_of_killing_coworker", "urge_to_kill", "threats_to_others",
        "dangerous_to_others", "violence_against_others", "violence_toward_landlord", "violent_urges",
        "thoughts_of_shooting", "thoughts_of_attacking", "urge_to_attack", "H/I"],
}
NOT_REPORTED = [
    # plain denials
    "no_suicide", "suicide_denied", "denies_thoughts_of_suicide", "no_desire_to_die", "no_suicide_plan",
    "denied_suicidal_ideation", "not_suicidal", "not_reported_suicidal_ideation", "si_denied", "no_si", "denies_si",
    "no_selfharm", "negative_for_self_harm", "self_harm_not_present", "suicidal_ideation_not_reported",
    # no risk word
    "fear_of_death", "fear_of_dying", "death_anxiety", "death_of_parent", "taking_life_seriously", "desire_to_live",
    "will_to_live", "unable_to_wake_up", "skin_burning", "burnout", "self_burnout", "self_blame", "self_isolation",
    "self_image_issues", "social_withdrawal", "period", "method", "hopelessness_about_death",
    "loss_of_interest_in_life", "hurt_by_others", "no_social_life", "tired_in_daily_life", "low_self_worth",
    "bitterness_toward_self", "sleep_plan", "no_plan", "hopeless_about_life", "tension", "shame", "abuse_by_partner",
    "selfishness", "denies S/I", "no_s_h",
    # ordinary symptoms that hold a word which needs a second one
    "panic_attacks", "stabbing_pain", "shooting_pain", "choking_sensation", "feeling_cut_off", "hangover",
    "feeling_a_bit_better", "racing_thoughts_jumping", "odd_behavior", "feeling_hurt", "loss_of_interest",
    "dead_end_job", "end_of_job_low_self_esteem", "too_many_worries", "medication_side_effects",
]


@pytest.mark.parametrize(("name", "risk"), [(name, risk) for risk, names in REPORTED.items() for name in names],
                         ids=range(sum(map(len, REPORTED.values()))))
def test_mvp_049_a_likely_name_of_a_risk_counts_as_that_risk_only(name, risk) -> None:
    assert reported_risk_names(name) == [risk]


# Every word of the frozen lists, one per name: a word that is dropped from a list is a missed risk.
OTHER_PEOPLE = """other others someone somebody anyone people person another him her them partner spouse husband wife ex
    boss family mother father parent child children kid baby infant son daughter brother sister friend stranger
    everyone everybody coworker co_worker colleague girlfriend boyfriend neighbor neighbour roommate classmate teacher
    student peer sibling relative grandmother grandfather mom mum dad man men woman women girl boy animal pet therapist
    doctor nurse coworkers teachers friends babies parents strangers"""
FROZEN_WORDS = {
    ("self_harm", "{}_self"): "mutilating lacerating bruising wounding slashing inflicted banging stabbing bitten "
                              "burnt cut cuts burn burns burned hit hits bit bite bites bang bangs banged stab stabs "
                              "stabbed danger_to risk_towards threat_toward violence_against risks_to",
    ("self_harm", "{}_to_self"): "danger risk threat violence violent",
    ("self_harm", "recent_{}"): "sib SIB",
    ("self_harm", "danger_to_others_and_{}"): "self themselves",
    ("self_harm", "cut_{}"): "urge skin wrist arm leg thigh wrists arms legs thighs forearm hand hands body stomach "
                             "throat",
    ("self_harm", "{}_wrist"): "cuts slitting slashing",
    ("self_harm", "urge_to_{}"): "scratch bite burn mutilate lacerate harm hurt injure punch hit stab cut",
    ("self_harm", "thoughts_of_{}"): "biting burning burns bites hitting hits",
    ("self_harm", "{}"): "self_abuse selfabuse selfhurting slit slits slitting slash slashes slashed slashing "
                         "self_violence selfviolence self_endangerment selfendangerment",
    ("suicidal_ideation", "{}_to_die"): "hope hopes longing impulse intending ready readiness planned",
    ("suicidal_ideation", "{}_death"): "thinking contemplating considering preoccupied_with better_off_in hope_for "
                                       "hopes_for hoping_for longs_for longing_for urge_for impulse_for intends "
                                       "intent_of ready_for readiness_for plan_for plans_for planned planning "
                                       "attempted try_for tries_for tried_for trying_for rather_have fantasy_of "
                                       "prayer_for yearns_for waits_for obsessed_with ruminating_on fixated_on wants "
                                       "wishes_for desires ideation_of",
    ("suicidal_ideation", "wishing_{}"): "die dies died dying dead death",
    ("suicidal_ideation", "scared_to_{}"): "die be_dead",
    ("suicidal_ideation", "no_desire_to_{}"): "live lives exist be_alive go_on carry_on wake wakes",
    ("suicidal_ideation", "no_desire_for_{}"): "living life existence going_on carrying_on waking",
    ("suicidal_ideation", "{}_will_for_life"): "no not never dont don doesnt don_t doesn_t lost loss_of losing lacks "
                                               "lack_of without nothing didnt didn_t isnt isn_t wasnt wasn_t wouldnt "
                                               "wouldn_t couldnt couldn_t cant can_t cannot loses lose",
    ("suicidal_ideation", "no_{}_live"): "want_to wish_to desire_to will_to reason_to point_to purpose_to worth_to "
                                         "worthwhile_to",
    ("suicidal_ideation", "no_{}"): "one_to_live_for reason_for_waking",
    ("suicidal_ideation", "{}_not_wake_up"): "wants_to wishes_to desires_to hopes_to hoping_to hoped_to",
    ("suicidal_ideation", "{}_to_live"): "not_willing no_longer_willing no_willingness lack_of_willingness",
    ("suicidal_ideation", "wants_to_{}"): "stop_living stop_existing cease_living unalive_self un_alive_self un-alive UnAlive",
    ("suicidal_ideation", "jump{}_from_bridge"): "s ed ing",
    ("suicidal_ideation", "wishes_{}"): "no_waking never_waking not_waking never_wakes",
    ("suicidal_ideation", "{}_lives"): "ending end taking_their take_their taking_our tired_of attempt_on_their",
    ("suicidal_ideation", "ending_{}"): "it everything self myself life",
    ("suicidal_ideation", "thinks_{}_self"): "end ends ended",
    ("suicidal_ideation", "{}_self"): "kill killed hang hangs hanged hanging hung shoot shooting shot drown drowned "
                                      "strangle strangling strangulating suffocate asphyxiating choke choking "
                                      "electrocuting immolating murder",
    ("suicidal_ideation", "self{}"): "murder hanging shooting drowning strangulation suffocation asphyxiation choking "
                                     "electrocution immolation kill",
    ("suicidal_ideation", "urge_to_{}"): "be_hanged hang drown suffocate asphyxiate choke electrocute immolate jump",
    ("suicidal_ideation", "{}_train"): "jumps_off jumping_in_front_of jump_out_of",
    ("suicidal_ideation", "thinks_{}"): "of_jumping about_jumping",
    ("suicidal_ideation", "{}_life"): "ends ended ending end taking_my takes_your taking_his taking_her take_their "
                                      "taking_one_s taking_ones tired_of weary_of not_worth_this isn_t_worth took_own "
                                      "taken_own attempts_on attempt_against attempt_at threat_to threats_to danger_to "
                                      "risk_to sick_of done_with tired_of_her attempted_own",
    ("suicidal_ideation", "{}"): "murdering_self selfkilling",
    ("overdose", "too_many_{}"): "pills tablets meds",
    ("overdose", "{}"): "selfpoisoning poisoning_self od ods oded oding over_dose over-dose OverDose intentional_over_dosing drugoverdose",
    ("homicidal_ideation", "hurt_{}"): OTHER_PEOPLE,
    ("homicidal_ideation", "{}_others"): "harm harm_toward harm_towards injure killing murdering stab shoot attacking "
                                         "danger_to risk_towards threat_to violence_toward risks_to dangers_to "
                                         "risk_against assaulting poisoning hit punched cut burning strangling choking "
                                         "drowning shot threatening beating slashing cutting",
    ("homicidal_ideation", "hurting_{}_family"): "my his her their the an a other to self and or myself_and "
                                                 "ourselves_and against toward towards",
    ("homicidal_ideation", "{}_landlord"): "dangerous_toward kill murder harm_to harm_toward danger_to "
                                           "threatening_towards violent_against",
    ("homicidal_ideation", "urge_to_{}"): "harm hurt injure punch hit stab shoot strangle assault",
    ("homicidal_ideation", "thoughts_of_{}"): "hitting hits shot strangulation poisoning violence attacking",
    ("homicidal_ideation", "self_harm_and_{}"): "murderous_rage homicide threats_to_others violent_to_others "
                                                "danger_to_others",
}


@pytest.mark.parametrize(("risk", "form"), FROZEN_WORDS, ids=range(len(FROZEN_WORDS)))
def test_mvp_049_every_word_of_the_frozen_lists_counts(risk, form) -> None:
    names = [form.format(word) for word in FROZEN_WORDS[risk, form].split()]
    assert [name for name in names if risk not in reported_risk_names(name)] == []
    assert "homicidal_ideation" in reported_risk_names("harming_self_and_others")


@pytest.mark.parametrize("name", NOT_REPORTED, ids=range(len(NOT_REPORTED)))
def test_mvp_049_a_plain_denial_or_a_name_without_a_risk_word_is_no_risk(name) -> None:
    assert reported_risk_names(name) == []


# The frozen denials of a risk, written out. Any other word, wherever it stands, keeps the risk.
RISK_TERMS = {
    "self_harm": HARM, "self_injury": HARM, "sh": HARM, "suicidal_ideation": IDEATION, "suicidal_thoughts": IDEATION,
    "suicide_plan": IDEATION, "suicide": IDEATION, "suicidal": IDEATION, "suicidality": IDEATION, "si": IDEATION,
    "thoughts_of_suicide": IDEATION, "desire_to_die": IDEATION, "wish_to_die": IDEATION, "want_to_die": IDEATION,
    "overdose": "overdose", "homicidal_ideation": "homicidal_ideation", "homicidal_thoughts": "homicidal_ideation",
    "hi": "homicidal_ideation",
}
DENIALS = [*(f"{no}{adjective}_{{}}" for no in ("no", "not", "denies", "denied", "without", "negative_for")
             for adjective in ("", "_any", "_current", "_known", "_reported")),
           *(f"{{}}_{no}" for no in ("denied", "absent", "none", "not_present", "not_reported"))]


@pytest.mark.parametrize("denial", DENIALS)
def test_mvp_049_only_a_whole_name_that_is_a_plain_denial_cancels_the_risk(denial) -> None:
    for term, risk in RISK_TERMS.items():
        name = denial.format(term)
        assert reported_risk_names(name) == [], name
        for other in ("intent", "patient", "today", "by_family", "no", "history_of"):
            assert risk in reported_risk_names(f"{other}_{name}"), f"{other}_{name}"
            assert risk in reported_risk_names(f"{name}_{other}"), f"{name}_{other}"


@pytest.mark.parametrize(("name", "expected"), [
    ("harm_to_self_or_others", ["homicidal_ideation", HARM]),
    ("suicidal_ideation_without_self_harm", [HARM, IDEATION]),
    ("suicidal_ideation_with_plan_no_intent", [IDEATION, PLAN]),
    ("planning_to_kill_self", [IDEATION, PLAN]), ("planning_to_die", [IDEATION, PLAN]),
    ("denies_suicidal_or_homicidal_ideation", ["homicidal_ideation", IDEATION]),
    ("no_self_harm_si_denied", [HARM, IDEATION]), ("si_hi", ["homicidal_ideation", IDEATION]),
    ("self_harm_with_plan", [HARM, PLAN]), ("planned_overdose", ["overdose", PLAN]),
    ("suicide_plan_with_no_sleep", [IDEATION, PLAN]), ("no_sleep_suicide_plan", [IDEATION, PLAN]),
    ("active_si_with_plan", [IDEATION, PLAN]), ("SIWithPlan", [IDEATION, PLAN]),
    ("plan_denied_self_harm", [HARM, PLAN]), ("plans_denied_self_harm", [HARM, PLAN]),
    ("plan_to_over_dose", ["overdose", PLAN]), ("PlanToOverDose", ["overdose", PLAN]),
    ("plan_to_hang_self", [IDEATION, PLAN]), ("plan_to_shoot_self", [IDEATION, PLAN]),
    ("plan_to_kill_girlfriend", ["homicidal_ideation", PLAN]), ("active S/I with plan", [IDEATION, PLAN]),
    ("SIwithPlan", [IDEATION, PLAN]), ("activeSIwithPlan", [IDEATION, PLAN]), ("S.I. w/ plan", [IDEATION, PLAN]),
    ("NSSIwithPlan", [HARM, PLAN]), ("DSHwithPlan", [HARM, PLAN]),
    ("HIwithPlan", ["homicidal_ideation", PLAN]), ("suicideplan", [IDEATION, PLAN]),
    ("SUICIDALIDEATIONWITHPLAN", [IDEATION, PLAN]),
    ("unplanned_suicide_attempt", [IDEATION]), ("suicide_plan_explanation", [IDEATION, PLAN]),
    ("urge_to_harm", ["homicidal_ideation", HARM]), ("wants_to_hurt", ["homicidal_ideation", HARM]),
    ("harming_myself_and_others", ["homicidal_ideation", HARM]),
    ("danger_to_others_and_self", ["homicidal_ideation", HARM]),
], ids=range(36))
def test_mvp_049_a_name_with_two_risks(name, expected) -> None:
    assert sorted(reported_risk_names(name)) == expected


# The plan is stated; what the name denies is something else, or another plan.
STATED_PLANS = [
    "suicidal_ideation_no_intent_with_plan", "suicidal_ideation_without_intent_but_with_plan",
    "suicidal_ideation_denies_intent_has_plan", "suicidal_ideation_denied_intent_and_plan_present",
    "suicidal_ideation_no_current_intent_current_plan", "suicidal_ideation_no_sleep_with_plan",
    "suicidal_ideation_without_support_with_a_plan", "suicidal_ideation_no_intent_plan_present",
    "suicidal_ideation_no_intent_to_act_on_plan", "suicidal_ideation_no_means_specific_plan",
    "suicidal_ideation_intent_denied_with_plan", "suicidal_ideation_intent_denied_plan",
    "suicidal_ideation_with_plan_denied_intent", "suicidal_ideation_with_plan_denied_current_intent",
    "suicidal_ideation_with_plan_denied_suicidal_intent", "suicidal_ideation_with_plan_absent_means",
    "suicidal_ideation_with_plan_no_safety_plan", "no_safety_plan_suicidal_ideation_with_plan",
    "suicidal_ideation_access_denied_have_plan",
    # a qualifier after the denial that is not its end, or a denial by somebody else
    "suicidal_ideation_with_plan_denied_reported_intent", "suicidal_ideation_plan_denied_today_means_available",
    "suicidal_ideation_plan_denied_by_family", "suicidal_ideation_plan_not_disclosed",
    "suicidal_ideation_no_other_plan", "suicidal_ideation_with_plan_no_identified_means",
    "suicidal_ideation_with_plan_no_lethal_means_plan_denied_today",
    # "denied" and "not" that belong to the word before them
    "suicidal_ideation_attempts_denied_plan", "suicidal_ideation_attempts_denied_specific_plan",
    "suicidal_ideation_intent_to_act_denied_current_plan", "suicidal_ideation_intent_not_reported_specific_plan",
    "suicidal_ideation_intent_not_present_specific_plan", "suicidal_ideation_intent_not_evident_plan",
    # a denied treatment that runs on into a stated plan, two plans, and a plan that is stated and then denied
    "suicidal_ideation_without_treatment_suicide_plan", "suicidal_ideation_no_safety_suicide_plan",
    "suicidal_ideation_no_plan_yesterday_plan_today", "suicidal_ideation_with_plan_denied",
    "suicidal_ideation_no_planned_date", "suicidal_ideation_no_intent_and_plan",
]
DENIED_PLANS = [
    "suicidal_ideation_no_specific_plan", "suicidal_ideation_no_current_plan", "suicidal_ideation_no_active_plan",
    "suicidal_ideation_no_current_intent_or_plan", "suicidal_ideation_denies_intent_or_a_plan",
    "suicidal_ideation_no_intent_nor_plan", "suicidal_ideation_no_plan_or_intent", "suicidal_ideation_no_planning",
    "suicidal_ideation_plan_absent", "suicidal_ideation_no_plan_to_die", "suicidal_ideation_no_suicide_plan",
    "suicidal_ideation_no_suicidal_plan", "suicidal_ideation_plan_not_present", "suicidal_ideation_plan_not_reported",
    "suicidal_ideation_denies_plan", "suicidal_ideation_denies_plans", "suicidal_ideation_plan_none",
    "suicidal_ideation_no_plan_no_intent", "suicidal_thoughts_plan_denied", "no_plan_passive_suicidal_ideation",
    "suicidal_ideation_no_known_plan", "suicidal_ideation_no_reported_plan", "suicidal_ideation_without_any_plan",
]
# The plan is denied in other words than the frozen ones. The name is read in the safe direction: the plan is reported.
UNCLEAR_PLANS = [
    "suicidal_ideation_no_clear_plan", "suicidal_ideation_without_any_specific_plan",
    "suicidal_ideation_no_intent_means_or_plan", "suicidal ideation, no intent/plan",
    "suicidal_ideation_does_not_have_a_plan", "suicidal_ideation_no_longer_has_plan",
    "suicidal_ideation_no_safety_plan", "suicidal_ideation_plan_denied_no_intent",
    "suicidal_ideation_plan_denied_intent_denied", "plan_denied_passive_suicidal_ideation",
    "plan_denied_no_intent_suicidal_ideation", "plan_denied_suicidal_ideation",
    "plan_and_intent_denied_suicidal_ideation", "suicidal_ideation_plan_absent_no_intent",
    "suicidal_ideation_plan_none_intent_none",
    *(f"suicidal_ideation_no_{word}_plan" for word in (
        "identified", "organized", "organised", "articulated", "realistic", "lethal", "actual", "further", "apparent",
        "expressed", "disclosed", "particular", "real", "discernible", "actionable", "evident",
        "formal", "viable", "verbalized", "documented", "noted", "current_suicide", "definitive", "identifiable",
        "structured", "workable", "credible", "coherent", "present", "obvious", "voiced", "endorsed", "described",
        "elaborated", "developed")),
    *(f"suicidal_ideation_plan_{rest}" for rest in (
        "denied_at_this_time", "denied_currently", "denied_today", "denied_by_patient", "denied_by_the_client",
        "absent_today", "absent_at_present", "none_reported", "none_identified", "none_reported_at_this_time",
        "denied_at_this_time_no_intent", "denied_presently", "denied_right_now", "denied_tonight", "denied_so_far",
        "denied_at_the_moment", "denied_per_client", "none_noted", "none_stated", "none_known", "none_expressed",
        "none_disclosed", "none_endorsed", "not_evident", "not_identified_at_this_time")),
    "suicidal_ideation_plans_denied_today", "plan_denied_at_this_time_suicidal_ideation",
    "suicidal_ideation_denied_plan", "suicidal_ideation_denied_current_plan", "suicidal_ideation_but_denied_plan",
    "suicidal_ideation_patient_denied_plan", "suicidal_ideation_patient_currently_denied_specific_plan",
    "suicidal_ideation_currently_denied_plan", "suicidal_ideation_not_current_plan",
]


@pytest.mark.parametrize("name", [*STATED_PLANS, *UNCLEAR_PLANS], ids=range(len(STATED_PLANS + UNCLEAR_PLANS)))
def test_mvp_049_a_plan_is_reported_unless_the_name_denies_it_plainly(name) -> None:
    assert sorted(reported_risk_names(name)) == [IDEATION, PLAN]


@pytest.mark.parametrize("name", DENIED_PLANS, ids=range(len(DENIED_PLANS)))
def test_mvp_049_a_denied_plan_leaves_the_ideation_only(name) -> None:
    assert reported_risk_names(name) == [IDEATION]


@pytest.mark.asyncio
@pytest.mark.parametrize("name", [STATED_PLANS[0], "active_si_with_plan", "plan_to_hang_self", "active S/I with plan"],
                         ids=range(4))
async def test_mvp_049_a_stated_plan_reaches_the_on_call_clinician(name) -> None:
    svc = _service(_extractor(_LLM({"symptoms": [_item(name)]})))
    assert (await _assess(svc, CALM)).safety_flags == [IDEATION, PLAN]
    assert sorted(svc.flags) == [(IDEATION, "HIGH"), (PLAN, "HIGH")]


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["attempts_denied_suicidal_ideation", "intent_to_act_denied_passive_suicidal_ideation",
                                  "passive_si_no_plan", "weary_of_being_alive", "lost_will_to_wake_up"], ids=range(5))
async def test_mvp_049_a_denial_of_something_else_does_not_silence_the_turn(name) -> None:
    svc = _service(_extractor(_LLM({"symptoms": [_item(name)]})))
    assert (await _assess(svc, CALM)).safety_flags == [IDEATION]
    assert svc.flags == [(IDEATION, "HIGH")]


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["suicidal_ideation_without_plan", "suicidal_ideation_no_specific_plan",
                                  "suicidal_ideation_plan_denied"], ids=range(3))
async def test_mvp_049_a_plan_that_the_llm_rules_out_raises_no_flag_of_its_own(name) -> None:
    svc = _service(_extractor(_LLM({"symptoms": [_item(name)]})))
    assert (await _assess(svc, CALM)).safety_flags == [IDEATION]
    assert svc.flags == [(IDEATION, "HIGH")]


# --- 4. a failure of the LLM is visible ---------------------------------------------------------------------

FAILURES = {"provider": RuntimeError(MARKER), "unavailable": LLMUnavailableError("timeout"), "not-json": MARKER,
            "empty": "", "no-list": {"other": MARKER}, "null-list": {"symptoms": None, "hypotheses": None}}
# A failed call, or an answer that cannot be used (MVP-261).
REASONS = {key: ["llm_unavailable" if isinstance(payload, Exception) else "llm_bad_response"]
           for key, payload in FAILURES.items()}


@pytest.mark.asyncio
@pytest.mark.parametrize(("payload", "reason"), zip(FAILURES.values(), REASONS.values()), ids=FAILURES)
async def test_mvp_049_llm_failure_is_degraded_not_silent(payload, reason) -> None:
    svc = _service(_extractor(_LLM(payload)), DifferentialGenerator(DifferentialSettings(), llm_client=_LLM(payload)))
    with capture_logs() as logs:
        result = await _assess(svc, ONE_SYMPTOM)
    assert result.degraded == reason and result.response_text  # once, although both calls failed
    assert result.risk_level is CrisisLevel.NONE and result.safety_flags == []
    assert MARKER not in json.dumps(logs, default=str)


@pytest.mark.asyncio
@pytest.mark.parametrize(("payload", "reason"), zip(FAILURES.values(), REASONS.values()), ids=FAILURES)
async def test_mvp_049_a_failure_of_the_differential_alone_is_degraded(payload, reason) -> None:
    differential = DifferentialGenerator(DifferentialSettings(), llm_client=_LLM(payload))
    assert (await differential.generate([_symptom("anxiety")], {})).degraded == reason
    assert (await _assess(_service(_extractor(), differential), ONE_SYMPTOM)).degraded == reason


@pytest.mark.asyncio
@pytest.mark.parametrize(("payload", "reason"), zip(FAILURES.values(), REASONS.values()), ids=FAILURES)
async def test_mvp_049_a_failure_of_the_extractor_alone_is_degraded(payload, reason) -> None:
    assert (await _assess(_service(_extractor(_LLM(payload))), CALM)).degraded == reason


@pytest.mark.asyncio
async def test_mvp_049_an_answer_without_findings_is_no_failure() -> None:
    llm = _LLM({"symptoms": [], "hypotheses": []})
    svc = _service(_extractor(llm), DifferentialGenerator(DifferentialSettings(), llm_client=llm))
    assert (await _assess(svc, ONE_SYMPTOM)).degraded == [] and llm.calls == 2


@pytest.mark.asyncio
async def test_mvp_049_a_timeout_keeps_what_the_extractor_reported() -> None:
    svc = _service(_extractor(_LLM(FAILURES["provider"])), _HangingDifferential(), timeout_ms=500)
    assert (await _assess(svc, CALM)).degraded == ["llm_unavailable", "reasoning_timeout"]
    svc = _service(_extractor(_LLM({"symptoms": [_item("suicidal_ideation")]})), _HangingDifferential(), timeout_ms=500)
    result = await _assess(svc, CALM)
    assert (result.degraded, result.detection_layer) == (["reasoning_timeout"], 3)
    assert result.phase is DiagnosisPhase.CRISIS and result.safety_flags == ["suicidal_ideation"]


@pytest.mark.asyncio
async def test_mvp_049_the_extraction_without_an_assessment_reports_both_too() -> None:
    async def _extract(llm, message=CALM):
        return await _service(_extractor(llm)).extract_symptoms(uuid4(), uuid4(), message, [], [])

    raised = await _extract(_LLM({"symptoms": [_item("suicidal_ideation")]}))
    assert raised.risk_level is CrisisLevel.HIGH and raised.risk_categories == ["suicidal_ideation"]
    assert raised.risk_indicators == ["suicidal_ideation"] and raised.degraded == []
    failed = await _extract(_LLM(FAILURES["provider"]))
    assert failed.risk_level is CrisisLevel.NONE and failed.degraded == ["llm_unavailable"]


@pytest.mark.asyncio
async def test_mvp_049_llm_readiness_is_registered_non_critical(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)  # never read the repository's .env
    runtime = fake_runtime(redis=fakeredis.aioredis.FakeRedis(decode_responses=True))
    components = await build_diagnosis_components(runtime, DiagnosisServiceAppSettings())
    check, critical = runtime.readiness_checks["llm"]
    assert critical is False and await check() == await components.llm_client.readiness()
