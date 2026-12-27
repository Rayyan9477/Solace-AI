"""
Solace-AI Diagnosis Service - Sample Consistency Calibration.
Implements Bayesian confidence calibration and consistency scoring.
"""
from __future__ import annotations
import math
import random
import re
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Protocol
from uuid import UUID, uuid4
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
import structlog

from ..schemas import HypothesisDTO, SymptomDTO, SeverityLevel, ConfidenceLevel

logger = structlog.get_logger(__name__)


_TIERS = (ConfidenceLevel.ESCALATE, ConfidenceLevel.LOW, ConfidenceLevel.MEDIUM, ConfidenceLevel.HIGH,
          ConfidenceLevel.VERY_HIGH)  # ascending


def confidence_tier(confidence: float | Decimal) -> ConfidenceLevel:
    """The tier of a confidence (docs/CLINICAL-VALIDATION.md, 4.5):
    >= 0.70 = HIGH, 0.50-0.70 = MEDIUM, 0.30-0.50 = LOW, < 0.30 = ESCALATE
    """
    value = float(confidence)
    if value >= 0.70:
        return ConfidenceLevel.HIGH
    if value >= 0.50:
        return ConfidenceLevel.MEDIUM
    if value >= 0.30:
        return ConfidenceLevel.LOW
    return ConfidenceLevel.ESCALATE


def level_of(hypothesis: HypothesisDTO) -> ConfidenceLevel:
    """The level that a hypothesis has, or that of its confidence if that is lower or it has none."""
    tier = confidence_tier(hypothesis.confidence)
    return tier if hypothesis.confidence_level is None else min(hypothesis.confidence_level, tier, key=_TIERS.index)


# How else the LLM and the advocate write the disorders of the generator. The first name that fits is taken.
_OTHER_NAMES = tuple((re.compile(rf"\b(?:{others})\b"), name) for others, name in (
    ("mdd|major depression", "major depressive disorder"),
    ("gad|generalised anxiety disorder", "generalized anxiety disorder"),
    ("social phobia", "social anxiety disorder"),
    ("post ?traumatic stress disorder", "ptsd"),
    ("adhd combined|attention deficit (?:hyperactivity )?disorder", "adhd"),
    ("bipolar (?:(?:i|ii|1|2) )?disorder|(?:hypo)?mania|(?:hypo)?manic episodes?", "bipolar"),
    ("alcoholism|alcohol (?:abuse|dependence|addiction)", "alcohol use disorder"),
    ("(?:substance|drug) (?:abuse|dependence|addiction)", "substance use disorder"),
    ("ocd", "obsessive compulsive disorder"),
    ("bpd", "borderline personality disorder"),
    ("dysthymia|dysthymic disorder", "persistent depressive disorder"),
))
_ANY_DISORDER = re.compile(r"\b(?:disorder|(?:agora)?phobia|bipolar|ptsd|adhd|depression)\b")


def _plain_words(text: str) -> str:
    """The words of a text in lower case, with one name for each disorder of the generator."""
    words = " ".join(re.findall(r"[a-z0-9]+", text.lower()))
    for others, name in _OTHER_NAMES:
        words = others.sub(name, words)
    return words


def _has_name(text: str, name: str) -> bool:
    """Whether the ``text`` has the ``name``. Both are plain words."""
    return f" {name} " in f" {text} "


# Codes that lie side by side and stand for one disorder of the generator, or for a case of it: another episode, another
# severity (F10.1 is a mild alcohol use disorder, F10.2 a severe one) or another substance (F11 to F19).
_CODE_FAMILIES = {"F10": "F10", **{f"F1{n}": "F19" for n in range(1, 10)}, "F30": "F31", "F31": "F31", "F32": "F32",
                  "F33": "F32", "F90": "F90"}


def _code_family(code: str | None) -> str:
    """The code without what only specifies it: see ``_CODE_FAMILIES``, and the last 0 of F43.10, which stands for
    "unspecified"."""
    code = code or ""
    return _CODE_FAMILIES.get(code[:3]) or re.sub(r"(\.[0-9])0$", r"\1", code)


def is_same_disorder(one: HypothesisDTO, other: HypothesisDTO) -> bool:
    """Whether two hypotheses stand for one disorder: the name of one has that of the other in it, or the code of one is
    a finer one than that of the other, or of the same family. The LLM words and codes a disorder in its own way."""
    name, other_name = _plain_words(one.name), _plain_words(other.name)
    if _has_name(name, other_name) or _has_name(other_name, name):
        return True
    code, other_code = _code_family(one.dsm5_code), _code_family(other.dsm5_code)
    return bool(code and other_code) and (code.startswith(other_code) or other_code.startswith(code))


def without_names(texts: list[str], names: list[str] | None) -> list[str]:
    """The texts that have none of the ``names`` of disorders. None: nobody knows the names, so a text with any
    disorder in it goes."""
    if names is None:
        return [text for text in texts if not _ANY_DISORDER.search(_plain_words(text))]
    plain = [_plain_words(name) for name in names]
    return [text for text in texts if not any(_has_name(_plain_words(text), name) for name in plain)]


def _is_of_the_rules(hypothesis: HypothesisDTO) -> bool:
    """Only a rule gives an ICD-11 code."""
    return bool(hypothesis.icd11_code)


def without_free_text(hypotheses: list[HypothesisDTO], symptoms: list[SymptomDTO]) -> list[HypothesisDTO]:
    """The hypotheses with the evidence that a rule gives: what the ``symptoms`` say that meet a criterion. The model has
    seen the names of all hypotheses of the rules, and its reasoning can name them in any words."""
    return [h if _is_of_the_rules(h) else h.model_copy(update={
        "supporting_evidence": [s.description for s in symptoms if s.name in h.criteria_met]}) for h in hypotheses]


def without_escalated(hypotheses: list[HypothesisDTO],
                      symptoms: list[SymptomDTO]) -> tuple[list[HypothesisDTO], Decimal | None]:
    """The hypotheses that may be shown and recorded, each with its level, and the highest confidence of the ESCALATE
    tier, which may not (MVP-130). None if nothing is of that tier.

    A disorder is withheld, not one hypothesis of it: the LLM cannot bring back what the rules are too unsure of. It
    cannot withhold what they show either. If anything is withheld, no free text of the LLM is left."""
    levelled = [h.model_copy(update={"confidence_level": level_of(h)}) for h in hypotheses]
    unsure = [h for h in levelled if h.confidence_level is ConfidenceLevel.ESCALATE]
    if not unsure:
        return levelled, None
    shown = [h for h in levelled if h.confidence_level is not ConfidenceLevel.ESCALATE
             and (_is_of_the_rules(h) or not any(is_same_disorder(h, u) for u in unsure))]
    return without_free_text(shown, symptoms), max(h.confidence for h in unsure)


class ConfidenceSettings(BaseSettings):
    """Confidence calibration configuration."""
    prior_weight: float = Field(default=0.3)
    evidence_weight: float = Field(default=0.5)
    consistency_weight: float = Field(default=0.2)
    min_confidence: float = Field(default=0.1)
    max_confidence: float = Field(default=0.95)
    # Sample-consistency N. Spec (SYSTEM-DESIGN-SUMMARY "Bayesian Confidence
    # Calibration") states "N=3-5 LLM samples"; default aligned to the
    # documented lower bound. Larger N (e.g. 5) yields more stable agreement
    # estimates -- flagged for clinician review of the N choice.
    calibration_samples: int = Field(default=3)
    # Sample-consistency agreement below this fraction is labelled "Uncertain"
    # (documented low-confidence clinical safety surface; wide CI).
    agreement_uncertain_threshold: float = Field(default=0.60)
    uncertainty_penalty: float = Field(default=0.1)
    # REV-27 (true N-sample): spread across the N drawn estimates is turned
    # into an agreement penalty via `agreement = mean * (1 - min(1, std * K))`.
    # K is this factor. In the degenerate/default path std==0 so the penalty is
    # inert and agreement collapses to the legacy consistency proxy.
    sample_spread_penalty: float = Field(default=2.0)
    model_config = SettingsConfigDict(env_prefix="CONFIDENCE_", env_file=".env", extra="ignore")


class ConsistencySampler(Protocol):
    """Draws N independent point-estimates around a base estimate.

    Injectable so the N-sample calibration path is deterministic under test.
    A call returns a list of estimates in [0, 1]; its length is authoritative
    for the sample count (the ``n`` argument is a hint the sampler may honour).
    """

    def __call__(self, base_estimate: float, n: int) -> list[float]: ...


def _degenerate_sampler(base_estimate: float, n: int) -> list[float]:
    """Default, inert sampler: N identical copies of the point estimate.

    Zero spread -> the N-sample aggregate collapses to the legacy single-shot
    consistency proxy, so behaviour is unchanged unless a real (stochastic)
    sampler is injected. Backward-compatible with the degenerate N=1 case.
    """
    return [base_estimate] * max(1, n)


class SeededGaussianSampler:
    """Deterministic stochastic sampler for genuine N-sample calibration.

    Draws N estimates ~ N(base_estimate, sigma) from a seeded RNG, clamped to
    [0, 1]. The RNG is re-seeded on every call, so the same seed always yields
    the same draws -> reproducible under test and in audit replay.
    """

    def __init__(self, seed: int = 0, sigma: float = 0.1) -> None:
        self._seed = seed
        self._sigma = sigma

    def __call__(self, base_estimate: float, n: int) -> list[float]:
        rng = random.Random(self._seed)
        return [
            min(1.0, max(0.0, rng.gauss(base_estimate, self._sigma)))
            for _ in range(max(1, n))
        ]


@dataclass
class SampleAggregate:
    """Distribution summary of the N drawn estimates."""
    samples: list[float] = field(default_factory=list)
    mean: float = 0.0
    spread: float = 0.0        # population standard deviation across samples
    agreement: float = 0.0     # spread-penalised mean, in [0, 1]


@dataclass
class CalibrationResult:
    """Result from confidence calibration."""
    calibration_id: UUID = field(default_factory=uuid4)
    original_confidence: Decimal = Decimal("0.5")
    calibrated_confidence: Decimal = Decimal("0.5")
    confidence_interval: tuple[Decimal, Decimal] = field(default_factory=lambda: (Decimal("0.4"), Decimal("0.6")))
    confidence_level: ConfidenceLevel = ConfidenceLevel.MEDIUM
    calibration_factors: dict[str, float] = field(default_factory=dict)
    uncertainty_score: float = 0.0
    # Sample-consistency agreement band per the documented spec:
    #   "Uncertain" (<60% agreement, wide CI), "Moderate" (60-80%), "High" (>80%).
    # "Uncertain" is a clinical low-confidence safety surface.
    agreement_label: str = "Moderate"
    # REV-27 (true N-sample): distribution of the N drawn estimates.
    sample_count: int = 1
    sample_mean: float = 0.0
    sample_spread: float = 0.0
    sample_agreement: float = 0.0


@dataclass
class ConsistencyResult:
    """Result from consistency analysis."""
    consistency_id: UUID = field(default_factory=uuid4)
    consistency_score: float = 0.0
    inconsistencies: list[str] = field(default_factory=list)
    temporal_consistency: float = 0.0
    symptom_consistency: float = 0.0
    severity_consistency: float = 0.0


class ConfidenceCalibrator:
    """Calibrates diagnostic confidence using Bayesian methods."""

    def __init__(self, settings: ConfidenceSettings | None = None,
                 sampler: ConsistencySampler | None = None) -> None:
        self._settings = settings or ConfidenceSettings()
        # REV-27: injectable N-sample sampler. Defaults to the inert degenerate
        # sampler so the N-sample path is OFF (behaviour-preserving) unless a
        # real stochastic/seeded sampler is supplied.
        self._sampler: ConsistencySampler = sampler or _degenerate_sampler
        self._base_rates = self._build_base_rates()
        self._severity_weights = self._build_severity_weights()
        self._consistency_rules = self._build_consistency_rules()
        self._stats = {"calibrations": 0, "adjustments_made": 0}

    def _build_base_rates(self) -> dict[str, float]:
        """Build population base rates for disorders."""
        return {
            "major_depressive_disorder": 0.07,
            "generalized_anxiety_disorder": 0.03,
            "panic_disorder": 0.03,
            "social_anxiety_disorder": 0.07,
            "ptsd": 0.04,
            "adjustment_disorder": 0.10,
            "persistent_depressive_disorder": 0.02,
            "bipolar_disorder": 0.03,
            "ocd": 0.01,
            "specific_phobia": 0.08,
        }

    def _build_severity_weights(self) -> dict[SeverityLevel, float]:
        """Build severity level weights for calibration."""
        return {
            SeverityLevel.MINIMAL: 0.2,
            SeverityLevel.MILD: 0.4,
            SeverityLevel.MODERATE: 0.6,
            SeverityLevel.MODERATELY_SEVERE: 0.8,
            SeverityLevel.SEVERE: 1.0,
        }

    def _build_consistency_rules(self) -> list[dict[str, Any]]:
        """Build symptom consistency rules."""
        return [
            {
                "rule": "depression_requires_mood_or_anhedonia",
                "diagnosis": "major_depressive_disorder",
                "required_any": ["depressed_mood", "anhedonia"],
            },
            {
                "rule": "anxiety_requires_worry",
                "diagnosis": "generalized_anxiety_disorder",
                "required_any": ["anxiety", "worry", "nervousness"],
            },
            {
                "rule": "panic_requires_attacks",
                "diagnosis": "panic_disorder",
                "required_any": ["panic", "panic_attack"],
            },
            {
                "rule": "ptsd_requires_trauma",
                "diagnosis": "ptsd",
                "required_any": ["intrusive_thoughts", "flashbacks", "nightmares"],
            },
            {
                "rule": "social_anxiety_requires_social_fear",
                "diagnosis": "social_anxiety_disorder",
                "required_any": ["social_withdrawal", "social_fear", "performance_anxiety"],
            },
        ]

    async def calibrate(self, hypothesis: HypothesisDTO,
                        symptoms: list[SymptomDTO],
                        context: dict[str, Any]) -> CalibrationResult:
        """Calibrate confidence score using Bayesian methods."""
        self._stats["calibrations"] += 1
        result = CalibrationResult(original_confidence=hypothesis.confidence)
        prior = self._calculate_prior(hypothesis.name)
        likelihood = self._calculate_likelihood(hypothesis, symptoms)
        evidence_strength = self._calculate_evidence_strength(symptoms)
        posterior = self._bayesian_update(prior, likelihood, evidence_strength)
        consistency = await self.analyze_consistency(hypothesis, symptoms)
        # REV-27 true N-sample: draw N independent estimates around the
        # consistency point-estimate and derive the agreement signal from their
        # DISTRIBUTION (mean + spread) rather than the single-shot proxy. With
        # the default (degenerate) sampler this collapses to the proxy exactly.
        aggregate = self._aggregate_samples(
            consistency.consistency_score, self._settings.calibration_samples
        )
        consistency_factor = aggregate.mean
        calibrated = (
            posterior * self._settings.evidence_weight +
            float(hypothesis.confidence) * self._settings.prior_weight +
            consistency_factor * self._settings.consistency_weight
        )
        calibrated = max(self._settings.min_confidence, min(self._settings.max_confidence, calibrated))
        uncertainty = self._calculate_uncertainty(hypothesis, symptoms, consistency)
        interval_width = 0.15 + (uncertainty * 0.1)
        result.calibrated_confidence = Decimal(str(round(calibrated, 2)))
        result.confidence_interval = (
            Decimal(str(max(0, round(calibrated - interval_width, 2)))),
            Decimal(str(min(1, round(calibrated + interval_width, 2))))
        )
        result.confidence_level = self._determine_confidence_level(calibrated)
        result.agreement_label = self._determine_agreement_label(aggregate.agreement)
        result.uncertainty_score = uncertainty
        result.sample_count = len(aggregate.samples)
        result.sample_mean = aggregate.mean
        result.sample_spread = aggregate.spread
        result.sample_agreement = aggregate.agreement
        result.calibration_factors = {
            "prior": prior,
            "likelihood": likelihood,
            "evidence_strength": evidence_strength,
            "consistency": consistency_factor,
            "sample_agreement": aggregate.agreement,
            "sample_spread": aggregate.spread,
            "uncertainty": uncertainty,
        }
        if abs(float(hypothesis.confidence) - calibrated) > 0.05:
            self._stats["adjustments_made"] += 1
        logger.debug("confidence_calibrated", original=float(hypothesis.confidence),
                    calibrated=calibrated, uncertainty=uncertainty)
        return result

    def _calculate_prior(self, hypothesis_name: str) -> float:
        """Calculate prior probability from base rates."""
        key = hypothesis_name.lower().replace(" ", "_")
        base_rate = self._base_rates.get(key)
        if base_rate is None:
            for rate_key, rate in self._base_rates.items():
                if rate_key in key or key in rate_key:
                    return rate
            return 0.05
        return base_rate

    def _calculate_likelihood(self, hypothesis: HypothesisDTO,
                               symptoms: list[SymptomDTO]) -> float:
        """Calculate likelihood of symptoms given hypothesis."""
        if not symptoms:
            return 0.3
        met_count = len(hypothesis.criteria_met)
        missing_count = len(hypothesis.criteria_missing)
        total = met_count + missing_count if (met_count + missing_count) > 0 else 1
        criteria_ratio = met_count / total
        severity_total = sum(self._severity_weights.get(s.severity, 0.5) for s in symptoms)
        avg_severity = severity_total / len(symptoms) if symptoms else 0.5
        likelihood = (criteria_ratio * 0.7) + (avg_severity * 0.3)
        return min(0.95, likelihood)

    def _calculate_evidence_strength(self, symptoms: list[SymptomDTO]) -> float:
        """Calculate overall evidence strength from symptoms."""
        if not symptoms:
            return 0.3
        total_confidence = sum(float(s.confidence) for s in symptoms)
        avg_confidence = total_confidence / len(symptoms)
        symptom_count_factor = min(len(symptoms) / 5, 1.0)
        severity_count = sum(1 for s in symptoms if s.severity in [SeverityLevel.MODERATE, SeverityLevel.MODERATELY_SEVERE, SeverityLevel.SEVERE])
        severity_factor = severity_count / len(symptoms) if symptoms else 0
        strength = (avg_confidence * 0.5) + (symptom_count_factor * 0.3) + (severity_factor * 0.2)
        return min(0.95, strength)

    def _bayesian_update(self, prior: float, likelihood: float,
                          evidence_strength: float) -> float:
        """Perform Bayesian update on confidence."""
        prior = max(0.01, min(0.99, prior))
        likelihood = max(0.01, min(0.99, likelihood))
        marginal = (likelihood * prior) + ((1 - likelihood) * (1 - prior))
        if marginal < 0.01:
            marginal = 0.01
        posterior = (likelihood * prior) / marginal
        weighted_posterior = (posterior * evidence_strength) + (prior * (1 - evidence_strength))
        return weighted_posterior

    async def analyze_consistency(self, hypothesis: HypothesisDTO,
                                   symptoms: list[SymptomDTO]) -> ConsistencyResult:
        """Analyze consistency of hypothesis with symptoms."""
        result = ConsistencyResult()
        symptom_consistency = self._check_symptom_consistency(hypothesis, symptoms)
        result.symptom_consistency = symptom_consistency
        temporal_consistency = self._check_temporal_consistency(symptoms)
        result.temporal_consistency = temporal_consistency
        severity_consistency = self._check_severity_consistency(hypothesis, symptoms)
        result.severity_consistency = severity_consistency
        result.consistency_score = (
            symptom_consistency * 0.5 +
            temporal_consistency * 0.25 +
            severity_consistency * 0.25
        )
        result.inconsistencies = self._identify_inconsistencies(hypothesis, symptoms)
        return result

    def _aggregate_samples(self, base_estimate: float, n: int) -> SampleAggregate:
        """Draw N estimates via the injected sampler and summarise them.

        Agreement is the spread-penalised mean:
            agreement = mean * (1 - min(1, std * sample_spread_penalty))
        so tightly-clustered high samples yield high agreement, while wide
        disagreement (large std) drives agreement down toward the "Uncertain"
        band. With the degenerate sampler std==0, giving agreement == mean ==
        the legacy consistency proxy (fully backward-compatible, incl. N=1).
        """
        samples = list(self._sampler(base_estimate, n))
        if not samples:
            samples = [base_estimate]
        mean = sum(samples) / len(samples)
        if len(samples) < 2:
            spread = 0.0
        else:
            variance = sum((s - mean) ** 2 for s in samples) / len(samples)
            spread = math.sqrt(variance)
        penalty = min(1.0, spread * self._settings.sample_spread_penalty)
        agreement = max(0.0, min(1.0, mean * (1.0 - penalty)))
        return SampleAggregate(samples=samples, mean=mean, spread=spread, agreement=agreement)

    def _check_symptom_consistency(self, hypothesis: HypothesisDTO,
                                     symptoms: list[SymptomDTO]) -> float:
        """Check if symptoms are consistent with hypothesis."""
        hypothesis_key = hypothesis.name.lower().replace(" ", "_")
        symptom_names = {s.name.lower() for s in symptoms}
        for rule in self._consistency_rules:
            if rule["diagnosis"] in hypothesis_key or hypothesis_key in rule["diagnosis"]:
                required = set(rule["required_any"])
                if required & symptom_names:
                    return 1.0
                return 0.5
        met_ratio = len(hypothesis.criteria_met) / (len(hypothesis.criteria_met) + len(hypothesis.criteria_missing) + 1)
        return met_ratio

    def _check_temporal_consistency(self, symptoms: list[SymptomDTO]) -> float:
        """Check temporal consistency of symptoms."""
        with_duration = [s for s in symptoms if s.duration]
        with_onset = [s for s in symptoms if s.onset]
        if not with_duration and not with_onset:
            return 0.5
        consistency = 0.5
        if with_duration:
            consistency += 0.25
        if with_onset:
            consistency += 0.25
        return consistency

    def _check_severity_consistency(self, hypothesis: HypothesisDTO,
                                      symptoms: list[SymptomDTO]) -> float:
        """Check if severity levels are consistent across symptoms."""
        if not symptoms:
            return 0.5
        severities = [s.severity for s in symptoms]
        severity_values = [self._severity_weights.get(s, 0.5) for s in severities]
        if len(severity_values) < 2:
            return 0.8
        mean_severity = sum(severity_values) / len(severity_values)
        variance = sum((v - mean_severity) ** 2 for v in severity_values) / len(severity_values)
        consistency = 1.0 - min(variance * 2, 0.5)
        return consistency

    def _identify_inconsistencies(self, hypothesis: HypothesisDTO,
                                    symptoms: list[SymptomDTO]) -> list[str]:
        """Identify specific inconsistencies."""
        inconsistencies: list[str] = []
        if hypothesis.criteria_missing and len(hypothesis.criteria_missing) > len(hypothesis.criteria_met):
            inconsistencies.append("More criteria missing than met for this diagnosis")
        severities = [s.severity for s in symptoms]
        if severities:
            severe = sum(1 for s in severities if s in [SeverityLevel.SEVERE, SeverityLevel.MODERATELY_SEVERE])
            mild = sum(1 for s in severities if s in [SeverityLevel.MINIMAL, SeverityLevel.MILD])
            if severe > 0 and mild > severe * 2:
                inconsistencies.append("Mixed severity levels may indicate different conditions")
        if hypothesis.confidence > Decimal("0.8") and not hypothesis.supporting_evidence:
            inconsistencies.append("High confidence without documented supporting evidence")
        return inconsistencies

    def _calculate_uncertainty(self, hypothesis: HypothesisDTO, symptoms: list[SymptomDTO],
                                 consistency: ConsistencyResult) -> float:
        """Calculate uncertainty score."""
        uncertainty = 0.0
        if len(symptoms) < 3:
            uncertainty += 0.2
        missing_ratio = len(hypothesis.criteria_missing) / (len(hypothesis.criteria_met) + len(hypothesis.criteria_missing) + 1)
        uncertainty += missing_ratio * 0.3
        uncertainty += (1 - consistency.consistency_score) * 0.3
        temporal_missing = sum(1 for s in symptoms if not s.duration and not s.onset)
        if symptoms:
            uncertainty += (temporal_missing / len(symptoms)) * 0.2
        return min(1.0, uncertainty)

    def _determine_confidence_level(self, confidence: float) -> ConfidenceLevel:
        """Determine categorical confidence level."""
        return confidence_tier(confidence)

    def _determine_agreement_label(self, agreement: float) -> str:
        """Label sample-consistency agreement per the documented spec.

        Spec (SYSTEM-DESIGN-SUMMARY "Bayesian Confidence Calibration"):
            < 60% agreement -> "Uncertain" (wide CI; clinical low-confidence
                                safety surface)
            60-80% agreement -> "Moderate"
            > 80% agreement -> "High" (narrow CI)
        """
        if agreement < self._settings.agreement_uncertain_threshold:
            return "Uncertain"
        if agreement <= 0.80:
            return "Moderate"
        return "High"

    async def calibrate_multiple(self, hypotheses: list[HypothesisDTO],
                                  symptoms: list[SymptomDTO],
                                  context: dict[str, Any]) -> list[CalibrationResult]:
        """Calibrate multiple hypotheses."""
        results: list[CalibrationResult] = []
        for hypothesis in hypotheses:
            result = await self.calibrate(hypothesis, symptoms, context)
            results.append(result)
        return results

    def get_base_rate(self, disorder: str) -> float | None:
        """Get base rate for a disorder."""
        key = disorder.lower().replace(" ", "_")
        return self._base_rates.get(key)

    def get_statistics(self) -> dict[str, int]:
        """Get calibration statistics."""
        return self._stats.copy()
