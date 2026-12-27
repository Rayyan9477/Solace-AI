"""MVP-126: panic/fear/psychomotor are extractable; min_criteria, duration and exclusions shape the differential (WS-16.18)."""
from __future__ import annotations

import itertools
import json
from decimal import Decimal
from typing import Any
from uuid import uuid4

import pytest

from services.diagnosis_service.src.domain.differential import (
    EXCLUSION_SYMPTOMS,
    DifferentialGenerator,
    DifferentialSettings,
    _duration_days,
    ranked,
)
from services.diagnosis_service.src.domain.symptom_extractor import SymptomExtractor, SymptomExtractorSettings
from services.diagnosis_service.src.schemas import HypothesisDTO, SeverityLevel, SymptomDTO, SymptomType

MDD, GAD, PDD = "Major Depressive Disorder", "Generalized Anxiety Disorder", "Persistent Depressive Disorder"
FULL_MDD = ("depressed_mood", "anhedonia", "sleep_disturbance", "fatigue", "guilt")
NEW = {"panic", "fear", "psychomotor"}


class _Llm:
    is_available = True

    def __init__(self, **answer: Any) -> None:
        self.answer, self.calls = json.dumps(answer), 0

    async def generate(self, **kwargs: Any) -> str:
        self.calls += 1
        return self.answer


async def _hyps(message: str, llm=None):
    symptoms = SymptomExtractor(SymptomExtractorSettings())._extract_symptoms(message, [])
    return symptoms, (await DifferentialGenerator(DifferentialSettings(), llm_client=llm).generate(symptoms, {})).hypotheses


def _symptom(name: str, duration: str | None = None) -> SymptomDTO:
    return SymptomDTO(symptom_id=uuid4(), name=name, description=name, symptom_type=SymptomType.EMOTIONAL,
                      severity=SeverityLevel.MILD, duration=duration, confidence=Decimal("0.8"))


async def _by_rule(*names: str, duration: str | None = None) -> dict[str, HypothesisDTO]:
    """The rule hypotheses of these symptoms, whatever their confidence. The first symptom has the stated duration."""
    settings = DifferentialSettings(max_hypotheses=50, min_confidence_threshold=0.0)
    symptoms = [_symptom(name, duration if name == names[0] else None) for name in names]
    return {h.name: h for h in (await DifferentialGenerator(settings).generate(symptoms, {})).hypotheses}


def _found(message: str) -> list[str]:
    return [s.name for s in SymptomExtractor(SymptomExtractorSettings())._extract_symptoms(message, [])]


# --- 1. the three symptoms ----------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mvp_126_panic_attacks_support_panic_disorder() -> None:
    symptoms, hyps = await _hyps("I keep having panic attacks, my heart racing, I am scared")
    assert {"panic", "fear", "physical_tension"} <= {s.name for s in symptoms}
    conf = {h.name: h.confidence for h in hyps}
    assert conf["Panic Disorder"] >= conf.get(GAD, 0)


@pytest.mark.parametrize(("message", "symptom"), [
    ("I had a panic attack", "panic"), ("I have panic attacks", "panic"), ("I panicked at work", "panic"),
    ("I feel panicky", "panic"), ("I keep panicking", "panic"), ("Panic comes at night", "panic"),
    ("I am scared", "fear"), ("I'm afraid of dogs", "fear"), ("I feel terrified", "fear"), ("I fear the night", "fear"),
    ("I am fearful", "fear"), ("My fears are back", "fear"), ("I live in fear", "fear"),
    ("I feel slowed down", "psychomotor"), ("I am moving slowly", "psychomotor"),
    ("I can't sit still", "psychomotor"), ("I can\u2019t sit still", "psychomotor"), ("I feel agitated", "psychomotor"),
    ("There is so much agitation in me", "psychomotor")])
def test_mvp_126_the_new_symptoms_are_found(message, symptom) -> None:
    assert symptom in _found(message)


@pytest.mark.parametrize("message", [
    "I don't have panic attacks", "I'm not scared", "I am not afraid", "I'm not agitated", "I never had a panic attack",
    "I'm not scared or agitated", "I am fearless", "The hispanic festival", "I slowed the car", "I am still sitting here"])
def test_mvp_126_a_denial_and_another_word_are_no_new_symptom(message) -> None:
    assert not NEW & set(_found(message))


def test_mvp_126_the_new_symptoms_push_nothing_out_of_the_limit() -> None:
    names = list(SymptomExtractor(SymptomExtractorSettings())._symptom_patterns)
    assert set(names[-3:]) == NEW
    settings = SymptomExtractorSettings(max_symptoms_per_message=2)
    found = SymptomExtractor(settings)._extract_symptoms("I'm scared, I panic and I feel hopeless", [])
    assert not NEW & {s.name for s in found}


@pytest.mark.asyncio
@pytest.mark.parametrize("message", ["I'm scared", "I'm afraid", "I feel panicky and scared", "I feel agitated"])
async def test_mvp_126_words_that_count_twice_do_not_keep_a_message_from_the_llm(message) -> None:
    """The LLM is the second look for a crisis that the lexicon misses, and it is asked when the rules find little."""
    llm = _Llm(symptoms=[])
    extractor = SymptomExtractor(SymptomExtractorSettings(), llm_client=llm)
    result = await extractor.extract(message, [], [])
    assert llm.calls == 1 and NEW & {s.name for s in result.symptoms}
    await extractor.extract("I feel sad and I can't sleep", [], [])
    assert llm.calls == 1


def test_mvp_126_every_criterion_of_the_table_can_be_extracted() -> None:
    known = {*SymptomExtractor(SymptomExtractorSettings())._symptom_patterns, "self_harm"}
    table = DifferentialGenerator(DifferentialSettings())._dsm5_criteria
    for disorder, criteria in table.items():
        assert not {*criteria["required_symptoms"], *criteria["supporting_symptoms"]} - known, disorder
    assert set().union(*EXCLUSION_SYMPTOMS.values()) <= known
    assert set(EXCLUSION_SYMPTOMS) <= {key for criteria in table.values() for key in criteria["exclusions"]}


# --- 2. the minimum number of criteria ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mvp_126_two_of_five_mdd_criteria_is_not_a_strong_mdd() -> None:
    _, hyps = await _hyps("I feel sad and I have lost interest")
    mdd = next(h for h in hyps if "Major Depressive" in h.name)
    assert mdd.confidence < 0.6 and mdd.meets_minimum_criteria is False


@pytest.mark.asyncio
async def test_mvp_126_below_its_minimum_a_disorder_is_scaled_and_from_it_on_it_is_not() -> None:
    # Mild symptoms bring no boost: 0.6 for the two required ones, and 0.4 times the share of all eight.
    for count, factor in ((2, 2 / 5), (3, 3 / 5), (4, 4 / 5), (5, 1)):
        hypothesis = (await _by_rule(*FULL_MDD[:count]))[MDD]
        assert float(hypothesis.confidence) == pytest.approx((0.6 + 0.4 * count / 8) * factor, abs=0.006)
        assert hypothesis.meets_minimum_criteria is (count == 5)


# --- 3. the exclusions --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mvp_126_elevated_mood_excludes_unipolar_depression() -> None:
    _, plain = await _hyps("I feel sad and empty, I lost interest, I can't sleep, I'm exhausted, I feel guilty")
    _, mixed = await _hyps("I feel sad and empty, I lost interest, I can't sleep, I'm exhausted, I feel guilty, sometimes I feel euphoric")
    p = next(h for h in plain if "Major Depressive" in h.name).confidence
    m = next(h for h in mixed if "Major Depressive" in h.name).confidence
    assert m <= p / 2 + Decimal("0.01")
    assert "Bipolar" in mixed[0].name


@pytest.mark.asyncio
@pytest.mark.parametrize(("exclusion", "halved"), [
    ("elevated_mood", {MDD, PDD}), ("substance_use", {MDD, "Ptsd", "Obsessive Compulsive Disorder"}), ("grandiosity", set())])
async def test_mvp_126_a_present_exclusion_halves_the_disorders_that_name_it(exclusion, halved) -> None:
    names = (*FULL_MDD, "intrusive_thoughts", "avoidance", "anxiety")
    before, after = await _by_rule(*names), await _by_rule(*names, exclusion)
    for name in (MDD, PDD, GAD, "Ptsd", "Obsessive Compulsive Disorder", "Social Anxiety Disorder"):
        factor = 0.5 if name in halved else 1
        assert (name, float(after[name].confidence)) == (
            name, pytest.approx(float(before[name].confidence) * factor, abs=0.011))


# --- 4. the duration ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(("text", "days"), [
    ("for 3 weeks", 21), ("for 1 day", 1), ("2_weeks", 14), ("4_days", 4), ("for 4 weeks", 28),
    ("ongoing", None), ("pervasive", None), ("", None), (None, None), ("a while", None), ("for a week", None)])
def test_mvp_126_a_duration_is_read_as_days(text, days) -> None:
    assert _duration_days(text) == days


@pytest.mark.parametrize(("stated", "required"), [
    ("for 4 weeks", "1_month"), ("for 24 weeks", "6_months"), ("for 24 months", "2_years"), ("for 7 days", "1_week"),
    ("for 30 days", "1_month"), ("for 1 year", "12_months")])
def test_mvp_126_the_same_time_in_another_unit_is_not_shorter(stated, required) -> None:
    assert _duration_days(stated) >= _duration_days(required)


@pytest.mark.asyncio
@pytest.mark.parametrize(("duration", "factor"), [
    ("for 3 days", 0.7), ("for 13 days", 0.7), ("for 2 weeks", 1), ("for 3 months", 1), (None, 1), ("a while", 1)])
async def test_mvp_126_a_stated_duration_that_is_too_short_weakens(duration, factor) -> None:
    plain, stated = (await _by_rule(*FULL_MDD))[MDD], (await _by_rule(*FULL_MDD, duration=duration))[MDD]
    assert float(stated.confidence) == pytest.approx(float(plain.confidence) * factor, abs=0.006)


@pytest.mark.asyncio
async def test_mvp_126_a_disorder_that_meets_its_criteria_stays_when_an_exclusion_and_the_time_weaken_it() -> None:
    extraction = await SymptomExtractor(SymptomExtractorSettings()).extract(
        "I feel sad and I can't sleep, for 3 weeks, and sometimes I feel euphoric", [], [])
    hyps = (await DifferentialGenerator(DifferentialSettings()).generate(extraction.symptoms, {})).hypotheses
    [pdd] = [h for h in hyps if h.name == PDD]
    assert pdd.meets_minimum_criteria and pdd.confidence < Decimal(str(DifferentialSettings().min_confidence_threshold))
    # Adjustment Disorder is residual to it, so the service has another primary hypothesis.
    assert all("Adjustment" not in h.name for h in ranked(hyps)) and ranked(hyps)[0].meets_minimum_criteria


@pytest.mark.asyncio
@pytest.mark.parametrize("disorder", sorted(DifferentialGenerator()._dsm5_criteria))
async def test_mvp_126_no_smallest_set_of_criteria_is_cut_off(disorder) -> None:
    """With every factor that can weaken it: each exclusion that a symptom shows, and a time that is too short."""
    generator = DifferentialGenerator(DifferentialSettings(max_hypotheses=50))
    criteria = generator._dsm5_criteria[disorder]
    required, supporting = criteria["required_symptoms"], criteria["supporting_symptoms"]
    shown = sorted({name for key in criteria["exclusions"] for name in EXCLUSION_SYMPTOMS.get(key, ())})
    for more in itertools.combinations(supporting, max(criteria["min_criteria"] - len(required), 0)):
        names = dict.fromkeys([*required, *more, *shown])
        found = (await generator.generate([_symptom(name, "for 1 day") for name in names], {})).hypotheses
        kept = [h for h in found if h.name == generator._format_disorder_name(disorder)]
        # Without a required symptom a disorder never meets its criteria (Adjustment Disorder).
        assert not required or (kept and kept[0].meets_minimum_criteria), names


@pytest.mark.asyncio
async def test_mvp_126_the_longest_duration_of_the_met_symptoms_counts() -> None:
    settings = DifferentialSettings(max_hypotheses=50)
    said = {"depressed_mood": "for 3 days", "anhedonia": "for 3 weeks"}

    async def confidence(**extra: str) -> Decimal:
        symptoms = [_symptom(n, {**said, **extra}.get(n)) for n in (*FULL_MDD, "racing_thoughts")]
        hypotheses = (await DifferentialGenerator(settings).generate(symptoms, {})).hypotheses
        return next(h for h in hypotheses if h.name == MDD).confidence

    full = await confidence()
    assert full == (await _by_rule(*FULL_MDD))[MDD].confidence
    # Racing thoughts are no criterion of a depression: how long they have lasted says nothing about it.
    assert await confidence(anhedonia="for 2 days", racing_thoughts="for 9 years") < full


@pytest.mark.asyncio
@pytest.mark.parametrize(("names", "disorder"), [
    (("depressed_mood", "anxiety"), "Adjustment Disorder"), (("substance_use", "craving"), "Alcohol Use Disorder"),
    (("substance_use", "craving"), "Substance Use Disorder"),
    (("intrusive_thoughts", "anxiety"), "Obsessive Compulsive Disorder"),
    (("emotional_instability", "impulsivity"), "Borderline Personality Disorder")])
async def test_mvp_126_a_time_that_is_no_minimum_weakens_nothing(names, disorder) -> None:
    plain, stated = await _by_rule(*names), await _by_rule(*names, duration="for 2 weeks")
    assert stated[disorder].confidence == plain[disorder].confidence


# --- 5. the hypotheses of the LLM ---------------------------------------------------------------------------


def _item(name: str = "Synthetic", code: Any = "F40.10", **more: Any) -> dict[str, Any]:
    return {"name": name, "dsm5_code": code, "confidence": 0.5, "criteria_met": ["anxiety"], **more}


async def _of_llm(*items: dict[str, Any]) -> list[HypothesisDTO]:
    generator = DifferentialGenerator(DifferentialSettings(max_hypotheses=50), llm_client=_Llm(hypotheses=list(items)))
    names = {item["name"] for item in items}
    return [h for h in (await generator.generate([_symptom("anxiety")], {})).hypotheses if h.name in names]


@pytest.mark.asyncio
async def test_mvp_126_llm_hypothesis_needs_a_valid_code() -> None:
    llm = _Llm(hypotheses=[_item("Made Up", "XYZ", confidence=0.6), _item("Social Anxiety Disorder", "F40.10")])
    _, hyps = await _hyps("I feel anxious around people", llm=llm)
    assert "Made Up" not in {h.name for h in hyps} and "Social Anxiety Disorder" in {h.name for h in hyps}


@pytest.mark.asyncio
@pytest.mark.parametrize(("code", "read"), [
    ("F32", "F32"), ("F40.10", "F40.10"), ("F42.2", "F42.2"), (" f42.2 ", "F42.2"),
    ("F32.A", None), ("F3", None), ("F321", None), ("F32.123", None), ("F32.", None), ("G47.0", None), ("F32\nx", None),
    ("F\u0663\u0662", None), ("", None), (None, None), (32, None), (["F32"], None)])
async def test_mvp_126_only_a_code_of_the_right_form_counts(code, read) -> None:
    assert [h.dsm5_code for h in await _of_llm(_item(code=code))] == ([read] if read else [])


@pytest.mark.asyncio
async def test_mvp_126_a_missing_code_drops_the_item_alone() -> None:
    without = _item("Without")
    del without["dsm5_code"]
    assert [h.name for h in await _of_llm(without, _item("With"))] == ["With"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("severity", "read"), [
    ("SEVERE", SeverityLevel.SEVERE), ("mild", SeverityLevel.MILD), ("Moderately Severe", SeverityLevel.MODERATELY_SEVERE),
    ("catastrophic", SeverityLevel.MODERATE), (None, SeverityLevel.MODERATE), (3, SeverityLevel.MODERATE),
    (["SEVERE"], SeverityLevel.MODERATE)])
async def test_mvp_126_the_severity_of_an_item_is_read_when_it_is_one_of_the_list(severity, read) -> None:
    assert [h.severity for h in await _of_llm(_item(severity=severity))] == [read]


@pytest.mark.asyncio
async def test_mvp_126_an_item_never_brings_an_icd11_code_that_nobody_can_check() -> None:
    [hypothesis] = await _of_llm(_item(icd11_code="6B04", meets_minimum_criteria=True))
    assert hypothesis.icd11_code == "" and hypothesis.severity is SeverityLevel.MODERATE
    assert hypothesis.meets_minimum_criteria is False
