"""WS-15.F7: the bands of PHQ-9, GAD-7 and PCL-5 are the published ones, in one table that every service reads.

Published: PHQ-9 0-4, 5-9, 10-14, 15-19, 20-27 (Kroenke 2001); GAD-7 0-4, 5-9, 10-14, 15-21 (Spitzer 2006); the 20-item
PCL-5 with a cutoff of 33 (National Center for PTSD: 31 to 33). Synthetic scores.
"""
from __future__ import annotations

from dataclasses import replace
from uuid import uuid4

import pytest

from services.diagnosis_service.src.domain.severity import SeverityAssessor
from services.diagnosis_service.src.domain.value_objects import SeverityScore
from services.therapy_service.src.domain.progress import (
    InstrumentConfig,
    InstrumentType,
    ProgressTracker,
)
from services.therapy_service.src.domain.treatment_planner import TreatmentPlanner
from services.therapy_service.src.domain.value_objects import OutcomeMeasure
from services.therapy_service.src.schemas import (
    OutcomeInstrument,
    SteppedCareLevel,
    TherapyModality,
)
from solace_clinical import SCORE_BANDS, score_bands
from solace_common.enums import SeverityLevel

# The first and the last score of every band, as published.
PHQ9 = {"minimal": (0, 4), "mild": (5, 9), "moderate": (10, 14), "moderately_severe": (15, 19), "severe": (20, 27)}
GAD7 = {"minimal": (0, 4), "mild": (5, 9), "moderate": (10, 14), "severe": (15, 21)}
# How the text of an assessment begins in each band.
TEXTS = {"phq9": ("Minimal symptoms", "Mild depression", "Moderate depression", "Moderately severe depression", "Severe depression"),
         "gad7": ("Minimal anxiety", "Mild anxiety", "Moderate anxiety", "Severe anxiety")}
PCL5 = {"below_clinical": (0, 32), "clinical": (33, 80)}
CARE = dict(zip(PHQ9, SteppedCareLevel, strict=True))


@pytest.mark.parametrize(("name", "bands"), [("phq9", PHQ9), ("gad7", GAD7)])
def test_the_text_of_an_assessment_names_the_band_of_its_score(name: str, bands: dict) -> None:
    text_of = getattr(SeverityAssessor(), f"_get_{name}_interpretation")
    for text, (first, last) in zip(TEXTS[name], bands.values(), strict=True):
        assert all(text_of(score).startswith(text) for score in range(first, last + 1))


@pytest.mark.parametrize("name", ["phq9", "gad7"])
def test_the_text_and_the_level_of_an_assessment_follow_the_one_table(monkeypatch, name: str) -> None:
    """Else a band that a clinician changes there gives a result whose text and level contradict each other."""
    (_, lowest), (_, mild), *others = SCORE_BANDS[name]
    monkeypatch.setattr(score_bands, "SCORE_BANDS", {**SCORE_BANDS, name: ((0, lowest), (4, mild), *others)})
    assessor = SeverityAssessor()
    assert getattr(assessor, f"_interpret_{name}")(4) is SeverityLevel.MILD
    assert getattr(assessor, f"_get_{name}_interpretation")(4).startswith(TEXTS[name][1])


def test_the_flag_of_a_severe_depression_follows_the_one_table(monkeypatch) -> None:
    flag = "Severe depression score - consider safety assessment"

    def _flagged(score: int) -> bool:
        tracker, user = ProgressTracker(), uuid4()
        for _ in range(2):
            tracker.record_score(user, InstrumentType.PHQ9, score)
        return flag in tracker._identify_risk_flags(tracker.get_all_metrics(user))
    assert [_flagged(score) for score in (19, 20, 27)] == [False, True, True]
    monkeypatch.setattr(score_bands, "SCORE_BANDS", {**SCORE_BANDS, "phq9": (*SCORE_BANDS["phq9"][:-1], (19, "severe"))})
    assert _flagged(19)


@pytest.mark.parametrize("score", [19.5, float("nan")])
def test_a_refused_score_leaves_the_plan_as_it_was(score) -> None:
    planner = TreatmentPlanner()
    plan = planner.create_plan(uuid4(), "synthetic", None, TherapyModality.CBT, phq9_score=8)
    before = replace(plan)
    with pytest.raises(ValueError, match="whole number"):
        planner.update_outcome_score(plan.plan_id, score)
    assert plan == before
    assert planner.update_outcome_score(plan.plan_id, 19)["previous_score"] == 8


def _scores(bands: dict[str, tuple[int, int]]) -> list[tuple[int, str]]:
    return [(score, label) for label, (first, last) in bands.items() for score in range(first, last + 1)]


@pytest.mark.parametrize(("score", "label"), _scores(PHQ9))
def test_every_reader_puts_a_phq9_score_into_its_published_band(score: int, label: str) -> None:
    level = SeverityLevel(label.upper())
    assert InstrumentConfig.get_severity_label(InstrumentType.PHQ9, score) == label
    assert OutcomeMeasure(uuid4(), OutcomeInstrument.PHQ9, score).severity_category is level
    assert SeverityScore.from_phq9(score).level is level is SeverityAssessor()._interpret_phq9(score)
    assert TreatmentPlanner.calculate_stepped_care_level(score) is CARE[label]


@pytest.mark.parametrize(("score", "label"), _scores(GAD7))
def test_every_reader_puts_a_gad7_score_into_its_published_band(score: int, label: str) -> None:
    level = SeverityLevel(label.upper())
    assert InstrumentConfig.get_severity_label(InstrumentType.GAD7, score) == label
    assert OutcomeMeasure(uuid4(), OutcomeInstrument.GAD7, score).severity_category is level
    assert SeverityScore.from_gad7(score).level is level is SeverityAssessor()._interpret_gad7(score)


@pytest.mark.parametrize(("score", "label"), _scores(PCL5))
def test_a_pcl5_score_at_the_cutoff_is_clinical_wherever_it_is_read(score: int, label: str) -> None:
    measure = OutcomeMeasure(uuid4(), OutcomeInstrument.PCL5, score)
    assert measure.is_clinical is (label == "clinical")
    assert measure.severity_category is {"clinical": SeverityLevel.MODERATE, "below_clinical": SeverityLevel.MILD}[label]
    assert InstrumentConfig.get_severity_label(InstrumentType.PCL5, score) == label


@pytest.mark.parametrize("instrument", [i for i in OutcomeInstrument if i in OutcomeMeasure.INSTRUMENT_CONFIG])
def test_the_band_changes_at_the_clinical_cutoff_and_not_one_score_later(instrument: OutcomeInstrument) -> None:
    """The same slip was in every other table of the therapy service: the label and ``is_clinical`` contradicted each other."""
    cutoff = OutcomeMeasure.INSTRUMENT_CONFIG[instrument]["clinical_cutoff"]
    below, at = (OutcomeMeasure(uuid4(), instrument, score) for score in (cutoff - 1, cutoff))
    assert below.is_clinical is not at.is_clinical
    assert below.severity_category is not at.severity_category


@pytest.mark.parametrize(("instrument", "last", "below", "above"), [
    (InstrumentType.ORS, 24.9, "clinical", "non_clinical"), (InstrumentType.SRS, 35.9, "at_risk", "good")])
def test_the_scales_of_the_session_read_a_tenth_of_a_point(instrument, last, below, above) -> None:
    """ORS and SRS are marked on a line of 10 cm, so a fraction is a real score there."""
    cutoff = InstrumentConfig.get_config(instrument)["clinical_cutoff"]
    assert [InstrumentConfig.get_severity_label(instrument, s) for s in (last, cutoff)] == [below, above]


def test_the_who5_keeps_its_published_bands() -> None:
    """At or below 28 counts as low, and at or below 50 as moderate."""
    labels = [InstrumentConfig.get_severity_label(InstrumentType.WHO5, s) for s in (0, 28, 32, 48, 52, 100)]
    assert labels == ["low", "low", "moderate", "moderate", "high", "high"]


@pytest.mark.parametrize("instrument", [InstrumentType.PHQ9, InstrumentType.GAD7, InstrumentType.PCL5])
@pytest.mark.parametrize("score", [4.5, 9.9, 100.5, float("nan")])
def test_a_fraction_of_a_questionnaire_is_refused_and_leaves_nothing(instrument, score) -> None:
    tracker, user = ProgressTracker(), uuid4()
    with pytest.raises(ValueError, match="whole number"):
        tracker.record_score(user, instrument, score)
    assert tracker.get_user_scores(user) == tracker.get_all_metrics(user) == []


@pytest.mark.parametrize("instrument", [OutcomeInstrument.PHQ9, OutcomeInstrument.GAD7, OutcomeInstrument.PCL5])
def test_an_outcome_measure_refuses_a_fraction(instrument) -> None:
    with pytest.raises(ValueError, match="whole number"):
        OutcomeMeasure(uuid4(), instrument, 4.5)
