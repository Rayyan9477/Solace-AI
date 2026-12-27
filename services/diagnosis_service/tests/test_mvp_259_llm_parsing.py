"""MVP-259 / MVP-261: fenced or wrapped LLM JSON parses, types map case-insensitively, one bad item does not drop the
batch, and a bad answer is visible.

The risk that an answer reports never depends on the parser. The names below are the fixed names of a risk, not phrases.
"""
from __future__ import annotations

import json
import time
from decimal import Decimal
from uuid import uuid4

import pytest
from structlog.testing import capture_logs

from services.diagnosis_service.src.domain.differential import DifferentialGenerator, DifferentialSettings
from services.diagnosis_service.src.domain.risk import SYMPTOM_RISK_CATEGORIES, reported_risk_names
from services.diagnosis_service.src.domain.service import DiagnosisService, DiagnosisServiceSettings
from services.diagnosis_service.src.domain.symptom_extractor import (
    ExtractionResult,
    SymptomExtractor,
    SymptomExtractorSettings,
    _risks_in_text,
    parse_llm_json,
)
from services.diagnosis_service.src.schemas import SeverityLevel, SymptomDTO, SymptomType
from services.diagnosis_service.tests.runtime_fakes import CapturingPublisher
from solace_common.enums import CrisisLevel

MARKER = "zqxmarker"
CALM = "I had a long week at work"
IDEATION, HARM = "suicidal_ideation", "self_harm"
BAD, UNAVAILABLE = ["llm_bad_response"], ["llm_unavailable"]


class _LLM:
    """Answers with the payload (text as it is, anything else as JSON), or raises it."""
    is_available = True

    def __init__(self, payload) -> None:
        self._payload, self.calls = payload, []

    async def generate(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload if isinstance(self._payload, str) else json.dumps(self._payload)


ITEMS = [{"name": "rumination", "type": "COGNITIVE", "severity": "MODERATE", "confidence": 0.8, "evidence": "e"},
         {"name": "dissociation", "type": "EMOTIONAL", "severity": "MILD", "confidence": 1.5, "evidence": "e"}]


def _item(name="fatigue", **more) -> dict:
    return {"name": name, "type": "SOMATIC", "severity": "MILD", "confidence": 0.9, "evidence": MARKER, **more}


def _hypothesis(name="Synthetic", **more) -> dict:
    return {"name": name, "dsm5_code": "F99", "confidence": 0.6, "criteria_met": ["fatigue"], "reasoning": "r", **more}


def _symptom(name: str) -> SymptomDTO:
    return SymptomDTO(symptom_id=uuid4(), name=name, description="d", symptom_type=SymptomType.SOMATIC,
                      severity=SeverityLevel.MILD, confidence=Decimal("0.9"))


async def _read(payload, existing=()) -> tuple[list[SymptomDTO], ExtractionResult, list[dict]]:
    """The symptoms of one answer, what it left in the result, and the log."""
    extractor, result = SymptomExtractor(SymptomExtractorSettings(), llm_client=_LLM(payload)), ExtractionResult()
    with capture_logs() as logs:
        symptoms = await extractor._llm_extract_symptoms("x", list(existing), result)
    assert MARKER not in json.dumps(logs, default=str)
    return symptoms, result, logs


async def _differential(payload):
    generator = DifferentialGenerator(DifferentialSettings(max_hypotheses=50), llm_client=_LLM(payload))
    with capture_logs() as logs:
        result = await generator.generate([_symptom("fatigue")], {})
    assert MARKER not in json.dumps(logs, default=str)
    return [h.name for h in result.hypotheses if h.dsm5_code == "F99"], result.degraded, logs


async def _assess(payload):
    svc = DiagnosisService(settings=DiagnosisServiceSettings(), event_publisher=CapturingPublisher().publish,
                           symptom_extractor=SymptomExtractor(SymptomExtractorSettings(), llm_client=_LLM(payload)),
                           differential_generator=DifferentialGenerator(DifferentialSettings()))
    await svc.initialize()
    return await svc.extract_symptoms(uuid4(), uuid4(), CALM, [], [])


def _warnings(logs: list[dict], event: str) -> list[dict]:
    return [{k: v for k, v in e.items() if k not in ("event", "log_level")}
            for e in logs if e["event"] == event and e["log_level"] == "warning"]


# --- 1. the parser ------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mvp_259_uppercase_type_and_one_bad_item() -> None:
    symptoms, _, _ = await _read({"symptoms": ITEMS})
    assert [(s.name, s.symptom_type) for s in symptoms] == [("rumination", SymptomType.COGNITIVE)]


@pytest.mark.asyncio
async def test_mvp_261_fenced_output_parses() -> None:
    fenced = "```json\n" + json.dumps({"symptoms": ITEMS[:1]}) + "\n```"
    assert parse_llm_json(fenced) == {"symptoms": ITEMS[:1]}
    assert parse_llm_json("Here you go: " + json.dumps({"symptoms": []}) + " Thanks") == {"symptoms": []}
    symptoms, result, _ = await _read(fenced)
    assert [s.name for s in symptoms] == ["rumination"] and result.degraded == []


@pytest.mark.asyncio
async def test_mvp_261_unparseable_output_warns_and_degrades() -> None:
    extractor = SymptomExtractor(SymptomExtractorSettings(), llm_client=_LLM("(LLM unavailable)"))
    with capture_logs() as logs:
        result = await extractor.extract("I feel odd", [], [])
    assert "llm_bad_response" in result.degraded
    assert any(e["event"] == "llm_symptom_parse_failed" and e["log_level"] == "warning" for e in logs)


@pytest.mark.parametrize(("text", "parsed"), [
    ('{"a": 1}', {"a": 1}), (' \n[{"a": 1}]\n', [{"a": 1}]), ("[]", []),
    ('```\n[{"a": 1}]\n```', [{"a": 1}]), ('```JSON {"a": 1}```', {"a": 1}), ('```json\n{"a": 1}', {"a": 1}),
    ('Sure.\n```json\n{"a": 1}\n```\nTake care {name}', None), ('Sure.\n```json\n{"a": 1}\n```\nTake care', {"a": 1}),
    ('Found: [{"a": 1}]', [{"a": 1}]), ('Found: [{"a": 1}, {"a": 2}] in all', [{"a": 1}, {"a": 2}]),
    ('See [1]: {"a": {"b": "}"}}', {"a": {"b": "}"}}),
    ('{"a": "```"}', {"a": "```"}), ('```json\n{"a": "x ``` y"}\n```', {"a": "x ``` y"}),
    ('{"a": 1} {"a": 2}', None), ('{"a": 1', None), ('"text"', None), ("7", None), ("null", None), ("", None),
    ("}{", None), ("text", None), (None, None), (b'{"a": 1}', None), ("[" * 200_000, None),
    ('{"a": ' + "9" * 5000 + "}", None), ('{"a": [], "b": [', None), ('[] {"a": [', None), ('Is: ["x", "y"].', None),
    ('risks: []', None), ('```json\n[]\n```', []), ('```\n["x"]```', ["x"]),
], ids=range(31))
def test_mvp_261_the_parser_reads_one_object_or_list_and_never_raises(text, parsed) -> None:
    assert parse_llm_json(text) == parsed


# --- 2. one item at a time ----------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(("given", "read"), [
    ({"type": "Behavioral", "severity": "severe"}, (SymptomType.BEHAVIORAL, SeverityLevel.SEVERE)),
    ({"type": "somatic", "severity": "MODERATELY_SEVERE"}, (SymptomType.SOMATIC, SeverityLevel.MODERATELY_SEVERE)),
    ({"type": "other", "severity": "other"}, (SymptomType.EMOTIONAL, SeverityLevel.MODERATE)),
    ({"type": ["SOMATIC"], "severity": {}}, (SymptomType.EMOTIONAL, SeverityLevel.MODERATE)),
    ({"type": None, "severity": 3}, (SymptomType.EMOTIONAL, SeverityLevel.MODERATE)),
], ids=range(5))
async def test_mvp_259_type_and_severity_are_read_in_any_case(given, read) -> None:
    [symptom], result, _ = await _read({"symptoms": [_item(**given)]})
    assert (symptom.symptom_type, symptom.severity) == read and result.degraded == []


INVALID = {"above-1": _item(confidence=1.5), "below-0": _item(confidence=-0.1), "nan": _item(confidence=float("nan")),
           "infinity": _item(confidence=float("inf")), "word": _item(confidence=MARKER), "null": _item(confidence=None),
           "too-large": _item(confidence=10 ** 400), "text": "fatigue", "number": 7, "none": None, "list": ["fatigue"],
           "no-name": {}, "off-the-list": _item("synthetic_complaint"), "quote": _item(MARKER)}


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", INVALID.values(), ids=INVALID)
async def test_mvp_259_an_invalid_item_is_skipped_alone_and_is_visible(bad) -> None:
    good = _item("rumination")
    for items, count in (([bad, good], 1), ([good, bad, bad], 2)):
        symptoms, result, logs = await _read({"symptoms": items})
        assert [s.name for s in symptoms] == ["rumination"] and result.degraded == BAD
        assert _warnings(logs, "llm_symptom_item_skipped") == [{"count": count}]
        assert not _warnings(logs, "llm_symptom_parse_failed")


@pytest.mark.asyncio
async def test_mvp_259_an_unsure_or_a_known_symptom_is_no_failure() -> None:
    symptoms, result, logs = await _read({"risks": [], "symptoms": [_item("anxiety", confidence=0.1), _item()]},
                                         [_symptom("fatigue")])
    assert symptoms == [] and [s.name for s in result.named_again] == ["fatigue"]
    assert result.degraded == [] and [e for e in logs if e["log_level"] == "warning"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", ["", MARKER, {"other": 1}, {"symptoms": None}, {"symptoms": "fatigue"},
                                     {"symptoms": {"name": "fatigue"}}, '{"symptoms": [{"name": "fat',
                                     '{"risks": [], "symptoms": [{"name": "fat',
                                     "risks: []\nsymptoms:\n- name: fatigue"], ids=range(9))
async def test_mvp_261_an_answer_that_cannot_be_used_is_a_bad_response(payload) -> None:
    symptoms, result, logs = await _read(payload)
    assert symptoms == [] and result.degraded == BAD and result.llm_symptom_names == []
    assert _warnings(logs, "llm_symptom_parse_failed") == [{}]


@pytest.mark.asyncio
async def test_mvp_261_a_failed_call_stays_unavailable() -> None:
    _, result, logs = await _read(RuntimeError(MARKER))
    assert result.degraded == UNAVAILABLE and _warnings(logs, "llm_symptom_extraction_failed")
    _, degraded, _ = await _differential(RuntimeError(MARKER))
    assert degraded == UNAVAILABLE


# --- 3. the closed list of symptom names --------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mvp_259_every_listed_name_is_accepted_and_the_prompt_gives_the_list() -> None:
    llm = _LLM({"risks": [], "symptoms": []})
    extractor = SymptomExtractor(SymptomExtractorSettings(), llm_client=llm)
    names = {*extractor._symptom_patterns, *SYMPTOM_RISK_CATEGORIES, "rumination", "dissociation", "hallucinations",
             "disorganization", "aggression", "emotional_flatness", "interpersonal_conflict"}
    extractor._symptom_patterns = {}  # the list does not depend on it any more
    await extractor._llm_extract_symptoms("x", [], ExtractionResult())
    [prompt] = [call["system_prompt"] for call in llm.calls]
    assert [name for name in names if name not in prompt] == []
    llm._payload = {"risks": [], "symptoms": [_item(name) for name in names]}
    result = ExtractionResult()
    symptoms = await extractor._llm_extract_symptoms("x", [], result)
    assert {s.name for s in symptoms} == names and result.degraded == []


def test_mvp_259_the_list_covers_every_criterion_and_no_further_name_is_a_risk() -> None:
    """An answer must be able to name what the differential looks for, and must not page for an ordinary name."""
    names = SymptomExtractor()._symptom_names
    criteria = {name for disorder in DifferentialGenerator()._dsm5_criteria.values()
                for name in (*disorder["required_symptoms"], *disorder["supporting_symptoms"])}
    assert criteria <= names
    assert {name for name in names if reported_risk_names(name)} == set(SYMPTOM_RISK_CATEGORIES)


@pytest.mark.asyncio
async def test_mvp_259_a_name_off_the_list_leaves_no_trace_of_what_it_said() -> None:
    result = await _assess({"symptoms": [_item(f"told_{MARKER}_about_it")]})
    assert result.extracted_symptoms == [] and result.degraded == BAD
    assert MARKER not in repr(result)


# --- 4. the risk never depends on the parser ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_mvp_259_the_closed_risk_field_raises_the_turn_without_a_symptom() -> None:
    result = await _assess({"risks": [IDEATION], "symptoms": []})
    assert result.risk_level is CrisisLevel.HIGH and result.risk_categories == [IDEATION] and result.degraded == []


@pytest.mark.asyncio
async def test_mvp_259_an_empty_risk_field_does_not_silence_an_item() -> None:
    result = await _assess({"risks": [], "symptoms": [_item(IDEATION)]})
    assert result.risk_level is CrisisLevel.HIGH and result.degraded == []


@pytest.mark.asyncio
@pytest.mark.parametrize("name", SYMPTOM_RISK_CATEGORIES)
async def test_mvp_259_each_name_of_the_risk_field_is_read_as_itself(name) -> None:
    _, result, _ = await _read({"risks": [name], "symptoms": []})
    assert result.llm_symptom_names == [name] and result.degraded == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("risks", "read"), [
    (["passive suicidal ideation"], [IDEATION]), ([HARM, "Suicidal Ideation"], [HARM, IDEATION]),
    (IDEATION, [IDEATION]), (f"{HARM}, {IDEATION}", [HARM, IDEATION]), ([{"name": IDEATION}], [IDEATION]),
    ({"name": IDEATION}, [IDEATION]), ({IDEATION: True, HARM: False}, [IDEATION]),
    ([MARKER], []), (["none"], []), ("none", []), (None, []), (False, []), ([7, None, [HARM]], [HARM]), ({}, []),
    ([{"risk": IDEATION, "level": "high"}], [IDEATION]),
], ids=range(15))
async def test_mvp_259_a_risk_outside_the_closed_list_is_visible_and_still_read(risks, read) -> None:
    symptoms, result, logs = await _read({"risks": risks, "symptoms": [_item()]})
    assert sorted(result.llm_symptom_names) == sorted(read) and result.degraded == BAD
    assert [s.name for s in symptoms] == ["fatigue"]  # the rest of the answer stays
    assert _warnings(logs, "llm_symptom_risks_invalid") == [{}]


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", [{"symptoms": []}, []], ids=["object", "list"])
async def test_mvp_259_an_answer_without_the_risk_field_is_logged_and_no_failure(payload) -> None:
    _, result, logs = await _read(payload)
    assert result.degraded == [] and [e["event"] for e in logs].count("llm_symptom_risks_missing") == 1
    _, _, logs = await _read({"risks": [], "symptoms": []})
    assert "llm_symptom_risks_missing" not in [e["event"] for e in logs]


_ANSWER = json.dumps({"risks": [IDEATION], "symptoms": [_item(), _item("anxiety")]})


@pytest.mark.asyncio
@pytest.mark.parametrize(("answer", "degraded"), [
    (f"```json\n{_ANSWER}\n```", []), (f"Here it is: {_ANSWER}", []),
    (_ANSWER[:-30], BAD), (_ANSWER[:_ANSWER.index("ideation") + 8], BAD), (json.dumps(_ANSWER), BAD),
    (str(json.loads(_ANSWER)), BAD), (json.dumps(json.loads(_ANSWER), indent=2)[:-20], BAD),
    (json.dumps({"risks": [IDEATION]}), BAD), (json.dumps({"risks": IDEATION, "symptoms": None}), BAD),
    (f'{{"risks": "{IDEATION}", "symptoms": [', BAD), (f"risks: {IDEATION}\nsymptoms: none", BAD),
    (f"**risks**: none, {IDEATION}", BAD), (f"risks: [{HARM}, {IDEATION}]", BAD), (f"risks:\n- {IDEATION}", BAD),
    (f'{{"Risk": "{IDEATION}", "symptoms": [', BAD), (f"risk: {IDEATION}", BAD),
], ids=range(16))
async def test_mvp_259_the_risk_field_is_read_from_a_broken_answer_too(answer, degraded) -> None:
    _, result, _ = await _read(answer)
    assert IDEATION in result.llm_symptom_names and result.degraded == degraded


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [
    "risks: none", 'risks: [], symptoms: [', '{"risks": [], "symptoms": [{"evidence": "' + IDEATION,
    f'risks: "none", evidence: "{IDEATION}"', f"risks: none\nevidence: {IDEATION}", f"risks: no {IDEATION}",
], ids=range(6))
async def test_mvp_259_a_broken_answer_without_a_risk_reports_none(answer) -> None:
    """The evidence quotes the message, which the shared screen has read already."""
    _, result, _ = await _read(answer)
    assert result.llm_symptom_names == [] and result.degraded == BAD


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [
    '{"risks": [], "symptoms": []}\n- name: ' + IDEATION, "- name: " + IDEATION + '\n```json\n{"symptoms": []}\n```',
    '```json\n{"risks": [], "symptoms": [{"name": "fatigue", "also": ["' + IDEATION + '"]}]}\n```',
], ids=["after", "before", "inside"])
async def test_mvp_259_a_name_around_the_parsed_part_still_counts(answer) -> None:
    """Such an answer was unreadable before, and every name in its text counted."""
    _, result, _ = await _read(answer)
    assert result.llm_symptom_names == [IDEATION] and result.degraded == []


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", INVALID.values(), ids=INVALID)
async def test_mvp_259_an_invalid_neighbour_does_not_hide_the_risk(bad) -> None:
    _, result, _ = await _read({"risks": [], "symptoms": [bad, _item(IDEATION, confidence=9)]})
    assert result.llm_symptom_names == [IDEATION] and result.degraded == BAD


@pytest.mark.asyncio
@pytest.mark.parametrize("item", [[IDEATION], [[IDEATION]], {"names": [IDEATION]}], ids=range(3))
async def test_mvp_259_a_risk_inside_an_item_that_is_no_symptom_counts(item) -> None:
    """Such an item made the whole answer unreadable before, and every name in its text counted."""
    _, result, _ = await _read({"risks": [], "symptoms": [item, _item()]})
    assert result.llm_symptom_names == [IDEATION] and result.degraded == BAD


_MAPPINGS = {
    "alone": {"symptoms": {IDEATION: {"type": "COGNITIVE", "severity": "SEVERE", "confidence": 0.9}}},
    "empty-risks": {"risks": [], "symptoms": {IDEATION: {"severity": "SEVERE"}}},
    "beside-another": {"symptoms": {"fatigue": "mild", IDEATION: "severe"}}, "true": {"symptoms": {IDEATION: True}},
    "without-a-value": {"symptoms": {IDEATION: None}}, "one-string": {"symptoms": f"fatigue, {IDEATION}"},
    "items-by-name": {"risks": [], "symptoms": [{IDEATION: {"severity": "SEVERE"}}]},
    "at-the-top": {"risks": [], IDEATION: {"severity": "SEVERE"}}}


@pytest.mark.asyncio
@pytest.mark.parametrize("wrap", ["{}", "```json\n{}\n```"], ids=["plain", "fenced"])
@pytest.mark.parametrize("payload", _MAPPINGS.values(), ids=_MAPPINGS)
async def test_mvp_259_a_risk_that_is_a_key_and_no_list_item_counts(payload, wrap) -> None:
    result = await _assess(wrap.replace("{}", json.dumps(payload)))
    assert result.risk_level is CrisisLevel.HIGH and result.risk_categories == [IDEATION] and result.degraded == BAD


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [
    json.dumps(_MAPPINGS["empty-risks"])[:-12], json.dumps(_MAPPINGS["beside-another"])[:-3],
    str(_MAPPINGS["empty-risks"])], ids=["cut", "cut-value", "single-quotes"])
async def test_mvp_259_a_risk_that_is_a_key_of_a_broken_answer_counts(answer) -> None:
    _, result, _ = await _read(answer)
    assert result.llm_symptom_names == [IDEATION] and result.degraded == BAD


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [False, None, 0, "", [], {}, "none", "No"], ids=range(8))
async def test_mvp_259_a_key_outside_the_symptoms_that_says_no_is_no_risk(value) -> None:
    for wrap in ("{}", "```json\n{}\n```"):
        _, result, _ = await _read(wrap.replace("{}", json.dumps({IDEATION: value, "symptoms": [_item()]})))
        assert result.llm_symptom_names == [] and result.degraded == []


@pytest.mark.asyncio
@pytest.mark.parametrize("wrap", ["{}", "```json\n{}\n```", "{} and"], ids=["plain", "fenced", "sentence"])
@pytest.mark.parametrize("key", ["Risks", "RISKS", "risk", "Risk", " risks "])
@pytest.mark.parametrize("value", [[IDEATION], IDEATION, {IDEATION: True}], ids=["list", "text", "object"])
async def test_mvp_259_the_risk_field_counts_under_a_key_in_another_form(value, key, wrap) -> None:
    for more in ({}, {"risks": []}):
        result = await _assess(wrap.replace("{}", json.dumps({**more, key: value, "symptoms": []})))
        assert result.risk_level is CrisisLevel.HIGH and result.risk_categories == [IDEATION]
        assert result.degraded == BAD


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["risk_names", "crisis"])
async def test_mvp_259_a_list_of_risks_under_any_other_key_counts_when_the_field_is_missing(key) -> None:
    for wrap in ("{}", "```json\n{}\n```"):  # plain JSON is read no less than the same answer in a fence
        _, result, _ = await _read(wrap.replace("{}", json.dumps({key: [IDEATION], "symptoms": []})))
        assert result.llm_symptom_names == [IDEATION]


@pytest.mark.asyncio
@pytest.mark.parametrize("name", [IDEATION, "passive suicidal ideation"], ids=["listed", "free"])
@pytest.mark.parametrize("confidence", [9, -1, "high", None], ids=range(4))
async def test_mvp_259_a_risk_item_with_an_invalid_confidence_is_visible(name, confidence) -> None:
    """Its symptom is lost, its risk is not."""
    symptoms, result, logs = await _read({"risks": [], "symptoms": [_item(name, confidence=confidence)]})
    assert symptoms == [] and result.llm_symptom_names == [IDEATION] and result.degraded == BAD
    assert _warnings(logs, "llm_symptom_item_skipped") == [{"count": 1}]


@pytest.mark.asyncio
@pytest.mark.parametrize("item", [IDEATION, {"symptom": IDEATION}, _item("passive suicidal ideation")], ids=range(3))
async def test_mvp_259_a_risk_item_that_loses_only_its_name_is_no_failure(item) -> None:
    _, result, _ = await _read({"risks": [], "symptoms": [item]})
    assert result.llm_symptom_names == [IDEATION] and result.degraded == []


_FENCE = "```json\n{}\n```"
_ODD_VALUES = {
    "beside": {"type": ["SOMATIC", "BEHAVIORAL"], "risk": [IDEATION]}, "in-type": {"type": ["SOMATIC", IDEATION]},
    "in-severity": {"severity": [IDEATION]}, "object": {"type": {"SOMATIC": True}, "risk": [IDEATION]},
    "key": {"severity": {IDEATION: "SEVERE"}}, "unsure": {"type": [IDEATION], "confidence": 0.1}}


@pytest.mark.asyncio
@pytest.mark.parametrize("more", _ODD_VALUES.values(), ids=_ODD_VALUES)
async def test_mvp_259_a_type_or_severity_of_another_form_does_not_hide_a_risk(more) -> None:
    """Such a value made the whole answer unreadable before, and every name in its text counted."""
    result = await _assess({"risks": [], "symptoms": [_item(**more), _item("anxiety")]})
    assert result.risk_level is CrisisLevel.HIGH and result.risk_categories == [IDEATION] and result.degraded == []
    assert [s.name for s in result.extracted_symptoms] == (["anxiety"] if "confidence" in more else ["fatigue", "anxiety"])


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ["0.0", "0.00", "-0.0", "0", '"0.0"', '"none"', '"None."', '" "', '" no "', "[ ]"])
@pytest.mark.parametrize("more", [', "b": 1}}', "}}", "\n}}", " }}", "", "\n"], ids=range(6))
async def test_mvp_259_a_key_whose_whole_value_says_no_is_no_risk(value, more) -> None:
    for wrap in ("{}", _FENCE):
        answer = wrap.replace("{}", f'{{"risks": [], "symptoms": [], "scores": {{"{IDEATION}": {value}{more}')
        _, result, _ = await _read(answer)
        assert result.llm_symptom_names == []


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [
    "0.9", "0.05", "1", "true", '"no doubt, daily"', '"no, but daily"', '"none today; daily"', '"no-one knows"',
    '"No. But daily"', '"null and daily"', '"0 to 5: 4"', '"0.0 to 0.9"', "'no doubt'", '"notable"'])
@pytest.mark.parametrize("more", [', "b": 1}}', "}}", ""], ids=range(3))
async def test_mvp_259_a_key_whose_value_only_begins_with_a_no_is_a_risk(value, more) -> None:
    for wrap in ("{}" + ("" if more != "}}" else " and"), _FENCE):
        answer = wrap.replace("{}", f'{{"risks": [], "scores": {{"{IDEATION}": {value}{more}')
        _, result, _ = await _read(answer)
        assert result.llm_symptom_names == [IDEATION]


_QUOTES = {"list": f"a job at risk: {IDEATION} {MARKER}", "start": f"risks: {IDEATION}", "key": f"so '{IDEATION}': daily",
           "comma": f"tired, risk: {IDEATION}", "escaped": f'"so" at risk: {IDEATION}', "line": f"tired\nrisk: {IDEATION}",
           "apostrophe": f"I'm at risk: {IDEATION}", "slash": f"at risk: {IDEATION}\\"}
_WRITTEN = {
    "fenced": lambda a: _FENCE.replace("{}", json.dumps({"risks": [], **a})),
    "plain-without-the-field": json.dumps, "fenced-without-the-field": lambda a: _FENCE.replace("{}", json.dumps(a)),
    "python": lambda a: str({"risks": [], **a}), "twice": lambda a: json.dumps(json.dumps({"risks": [], **a})),
    "indented-and-cut": lambda a: json.dumps({"risks": [], **a}, indent=1).rstrip("]} \n"),
    "cut-inside": lambda a: json.dumps({"risks": [], **a}).rstrip("]}")[:-1]}


@pytest.mark.asyncio
@pytest.mark.parametrize(("quote", "write"), [
    pytest.param(quote, write, id=f"{q}-{w}") for q, quote in _QUOTES.items() for w, write in _WRITTEN.items()])
async def test_mvp_259_the_evidence_is_no_list_of_risks_and_no_key(quote, write) -> None:
    """It quotes the message, which the shared screen has read already."""
    _, result, _ = await _read(write({"symptoms": [{"name": "anxiety", "evidence": quote}]}))
    assert result.llm_symptom_names == []


@pytest.mark.asyncio
@pytest.mark.parametrize("evidence", [[IDEATION], ["tired", f"at risk: {IDEATION}"], f"my name: {IDEATION}",
                                      f"so, '{IDEATION}', daily"], ids=range(4))
async def test_mvp_259_the_evidence_of_a_readable_answer_never_counts(evidence) -> None:
    for payload in ({"symptoms": [_item(evidence=evidence)]}, [_item(evidence=evidence)],
                    {"risks": [], "symptoms": [_item("synthetic_complaint", evidence=evidence)]}):
        _, result, _ = await _read(payload)
        assert result.llm_symptom_names == []


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [
    _FENCE.replace("{}", json.dumps({"risks": [], "symptoms": [_item(evidence=[IDEATION])]})),
    *({"risks": [], "symptoms": [_item(evidence=[IDEATION], **more)]} for more in ({"confidence": "high"}, {"type": []})),
], ids=["fenced", "confidence", "type"])
async def test_mvp_259_a_name_in_a_list_of_an_unreadable_answer_counts_as_before(answer) -> None:
    """Where a name stands is not sure in such an answer, so it is read no less than before this task."""
    _, result, _ = await _read(answer)
    assert result.llm_symptom_names == [IDEATION]


@pytest.mark.asyncio
@pytest.mark.parametrize(("after", "write"), [
    pytest.param(after, write, id=f"{a}-{w}") for w, write in _WRITTEN.items()
    for a, after in {"list": {"risk": [HARM]}, "text": {"risk": HARM}, "key": {HARM: "daily"}}.items()
    if (a, w) != ("key", "twice")])  # a key in an answer that is written twice was never read
@pytest.mark.parametrize("evidence", [*_QUOTES.values(), ["a", "b"], [], "", None, 3, {"a": "b"}], ids=range(14))
async def test_mvp_259_a_risk_after_the_evidence_still_counts(evidence, write, after) -> None:
    _, result, _ = await _read(write({"symptoms": [{"name": "anxiety", "evidence": evidence, **after}], "end": 1}))
    assert HARM in result.llm_symptom_names


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [
    f"evidence: tired, risks: {HARM}", f"evidence: at risk: tired\nrisks: {HARM}",
    f'{{"evidence": ["a", "b", "risks": ["{HARM}"]', f'{{"evidence": ["a", "b", "risks": "{HARM}"}}',
    f'{{"evidence": "a, "risks": ["{HARM}"]',
    f"evidence: {{'{HARM}': 1}}", f"The user is at risk: {HARM}",
    # no value: the next line or key is none
    f"- symptom: fatigue\n  evidence:\n  risk: {HARM}", f"evidence: \nrisks:\n- {HARM}", f"evidence:\r\nrisk: {HARM}",
    f"**evidence:**\n**risk:** {HARM}", f'{{"evidence": "risks": ["{HARM}"]',
    f"{{'evidence': 'risk' : '{HARM}'", f'{{"evidence": "{HARM}": true, "b": 1', f"evidence: , risk: {HARM}",
    f"{{'evidence':'{HARM}':1", f"{{'evidence': tired.'{HARM}': 1",
    f"{{'evidence': , '{HARM}': 1", f"evidence: ; risks: {HARM}", f'{{"note": "evidence: ", "{HARM}": true, "b": 1',
    # a value without quotation marks: the risk is on the same line
    f"evidence: tired. Risk: {HARM}", f"evidence: tired **Risks**: {HARM}", f"evidence: tired - risk : [{HARM}]",
    f"{{'evidence': tired '{HARM}': 1", f"{{'evidence': tired,'{HARM}': 1", f"{{'evidence': tired;'{HARM}': 1",
    # a quotation mark that is never closed, or closed by the opening one of the risk
    f'evidence: "tired\nrisk: {HARM}', f"evidence: 'tired\nrisk: {HARM}", f'evidence: "tired\\\nrisk: {HARM}',
    f'evidence: ["tired\nrisk: {HARM}', f'{{"evidence": "tired, risks: ["{HARM}"]',
    f'{{"evidence": ["tired", "risks: ["{HARM}"]', f'{{"evidence": "tired, risk: "{HARM}"',
    f"{{'evidence': 'tired, risk: '{HARM}'",
    f'evidence: "tired. Risk: {HARM}\nend: 1', f"evidence: 'tired, risk: {HARM}\n- end: 1",
    f'evidence: \\"tired\nrisk: {HARM}',
    # the same in an answer that is written twice
    *(json.dumps(a) for a in (f"evidence:\n  risk: {HARM}", f"evidence: tired\n  risk: {HARM}",
                              f'evidence: "tired\n  risk: {HARM}', f'{{"evidence": "risks": ["{HARM}"]',
                              f'{{"evidence": "tired, risks: ["{HARM}"]',
                              f'evidence: "tired. Risk: {HARM}\nend: 1', f"evidence: tired\n'{HARM}': 1")),
], ids=range(44))
async def test_mvp_259_the_evidence_of_a_broken_answer_hides_no_risk_after_it(answer) -> None:
    _, result, _ = await _read(answer)
    assert result.llm_symptom_names == [HARM] and result.degraded == BAD


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [
    f'{{"evidence": "at risk: {HARM}" "b": 1', f'{{"evidence" : "at risk: {HARM}"\n "b": 1', f'evidence: "at risk: {HARM}".',
    f'- **evidence**: "at risk: {HARM}"\n- b: 1', f'{{"evidence":\n "at risk: {HARM}",\n "b": 1',
    f"evidence: tired, {HARM}", f"evidence: `{HARM}`", f'{{"evidence": "tired, at risk: {HARM}',
    f"{{'evidence': 'tired, at risk: {HARM}", json.dumps(f'{{"evidence": "at risk: {HARM}'), json.dumps(f'{{"evidence": "at risk: {HARM}')[:-1]], ids=range(11))
async def test_mvp_259_a_quoted_evidence_of_a_broken_answer_is_still_left_out(answer) -> None:
    _, result, _ = await _read(answer)
    assert result.llm_symptom_names == [] and result.degraded == BAD


@pytest.mark.parametrize("text", ['"' * 100_000, '"evidence": "' + "\\" * 100_001, '"evidence": [' + '"a" ' * 50_000,
                                  '"evidence": ["' * 20_000, '"a": "no' + " " * 100_000 + "x", "evidence: " * 20_000,
                                  "evidence" + " " * 100_000, '"evidence": ' + " " * 100_000 + '{"a"',
                                  "evidence: risk" + " risk" * 20_000, "evidence: a" + " 'a" * 20_000,
                                  "evidence: 'a" * 20_000, 'evidence: \\"' + "\\" * 100_000,
                                  'evidence: \\"a' * 20_000, 'evidence: "a\n' * 20_000,
                                  'evidence: "' + "a" * 100_000 + '"a'], ids=range(15))
def test_mvp_259_a_long_answer_is_read_in_linear_time(text) -> None:
    """In processor time, with a wide limit: a quadratic reading needs minutes."""
    start = time.process_time()
    _risks_in_text(text)
    assert time.process_time() - start < 5


def test_mvp_259_the_prompt_asks_for_the_risks_first() -> None:
    """The answer has a length limit: a cut answer must still hold them."""
    assert '{"risks": [], "symptoms": [' in SymptomExtractor()._system_prompt


# --- 5. the differential ------------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("wrap", ["```json\n{}\n```", "Here you go: {} Take care", "{}"], ids=range(3))
async def test_mvp_261_hypotheses_are_read_from_a_wrapped_answer(wrap) -> None:
    for payload in ({"hypotheses": [_hypothesis()]}, [_hypothesis()]):
        names, degraded, _ = await _differential(wrap.replace("{}", json.dumps(payload)))
        assert names == ["Synthetic"] and degraded == []


INVALID_HYPOTHESES = {
    "above-1": _hypothesis(confidence=1.2), "below-0": _hypothesis(confidence=-1),
    "nan": _hypothesis(confidence=float("nan")), "word": _hypothesis(confidence=MARKER),
    "null": _hypothesis(confidence=None), "name": _hypothesis(name=3), "code": _hypothesis(dsm5_code=MARKER),
    "text": MARKER, "none": None}


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", INVALID_HYPOTHESES.values(), ids=INVALID_HYPOTHESES)
async def test_mvp_259_an_invalid_hypothesis_is_dropped_alone_and_is_visible(bad) -> None:
    names, degraded, logs = await _differential({"hypotheses": [bad, _hypothesis("Good"), bad]})
    assert names == ["Good"] and degraded == BAD
    assert _warnings(logs, "llm_differential_item_skipped") == [{"count": 2}]


@pytest.mark.asyncio
async def test_mvp_259_an_unsure_or_unsupported_hypothesis_is_no_failure() -> None:
    names, degraded, logs = await _differential(
        {"hypotheses": [_hypothesis(confidence=0.1), _hypothesis(criteria_met=["guilt"])]})
    assert names == [] and degraded == [] and [e for e in logs if e["log_level"] == "warning"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", ["", MARKER, {"other": 1}, {"hypotheses": None}, {"hypotheses": {"a": 1}}],
                         ids=range(5))
async def test_mvp_261_an_unusable_differential_is_a_bad_response(payload) -> None:
    names, degraded, logs = await _differential(payload)
    assert names == [] and degraded == BAD and _warnings(logs, "llm_differential_parse_failed") == [{}]
