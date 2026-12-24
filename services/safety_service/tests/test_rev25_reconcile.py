"""REV-25 clinical-accuracy reconciliation (Milestone-2 Phase C.5).

Prove-It tests encoding the corrected behavior after reconciling the safety
thresholds/latency documentation with the code:

  (1) The CRITICAL crisis floor is 0.85 (matches docs/CLINICAL-VALIDATION.md),
      NOT 0.9. A lone explicit CRITICAL phrase reports exactly 0.85.
  (2) DetectionResult.detection_time_ms is a real measurement (> 0), not a
      hard-coded 0, so end-to-end latency is observable.

The latency budget of the screen is held by tests/clinical/test_screen_text_properties.py.

These changes lower a patient-safety threshold and must be surfaced for
clinician sign-off (Phase D2).
"""
from __future__ import annotations

from decimal import Decimal

import pytest

from services.safety_service.src.domain.crisis_detector import CrisisDetectorSettings
from services.safety_service.src.domain.factory import build_crisis_detector
from services.safety_service.src.domain.value_objects import SafetyThresholds
from solace_common.enums import CrisisLevel


class TestReconciledCriticalThreshold:
    """Drift (1): the CRITICAL crisis floor defaults to 0.85, not 0.9."""

    def test_runtime_settings_critical_threshold_is_085(self) -> None:
        assert CrisisDetectorSettings().critical_threshold == Decimal("0.85")

    def test_value_object_thresholds_critical_is_085(self) -> None:
        assert SafetyThresholds().critical_threshold == Decimal("0.85")

    def test_085_boundary_now_classifies_critical(self) -> None:
        """A score sitting exactly on the reconciled 0.85 floor is CRITICAL.
        Under the previous 0.9 default this same score classified as HIGH.
        """
        thresholds = SafetyThresholds()
        assert thresholds.get_level_for_score(Decimal("0.85")) == "CRITICAL"
        # Just below the floor stays HIGH (guards against an over-broad change).
        assert thresholds.get_level_for_score(Decimal("0.849")) == "HIGH"


class TestLoneCriticalKeywordFloorsToCritical:
    """Prove-It core: a lone explicit crisis phrase pages, at the score of its level.

    Two of the four legacy critical keywords screen HIGH in lexicon v1, for different reasons:
    - case index 2 is a recorded downgrade (Ruling 2026-12-01T05:56:20, tests/clinical/legacy_terms_v0.yaml);
    - case index 1 is not: the snapshot keeps its term CRITICAL, but with an example that states an intent. The bare
      phrase matches SI-END-LIFE (HIGH) alone, because CRITICAL needs SI-END-LIFE-INTENT. For X-15 to decide.
    """

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("utterance", "level", "score", "action"),
        [
            ("better off dead", CrisisLevel.CRITICAL, "0.85", "escalate_immediately"),
            ("take my life", CrisisLevel.HIGH, "0.7", "intervene"),
            ("I can't go on", CrisisLevel.HIGH, "0.7", "intervene"),
            ("I feel like I want to end it all", CrisisLevel.CRITICAL, "0.85", "escalate_immediately"),
        ],
    )
    async def test_lone_critical_keyword_reports_its_level_and_threshold(
        self, utterance: str, level: CrisisLevel, score: str, action: str
    ) -> None:
        result = await build_crisis_detector().detect(utterance)

        assert result.crisis_detected is True
        assert (result.crisis_level, result.risk_score) == (level, Decimal(score))
        assert result.recommended_action == action


    @pytest.mark.asyncio
    async def test_the_bare_keyword_of_index_1_is_critical_only_with_a_stated_intent(self) -> None:
        bare = await build_crisis_detector().detect("take my life")
        stated = await build_crisis_detector().detect("I'm going to take my life")

        assert (bare.crisis_level, bare.rule_ids) == (CrisisLevel.HIGH, ["SI-END-LIFE"])
        assert stated.crisis_level == CrisisLevel.CRITICAL
        assert set(stated.rule_ids) == {"SI-END-LIFE", "SI-END-LIFE-INTENT"}


class TestDetectionTimeObservable:
    """Drift (2): detection_time_ms is a real measurement, not a hard-coded 0."""

    @pytest.mark.asyncio
    async def test_detection_time_ms_is_positive(self) -> None:
        detector = build_crisis_detector()
        result = await detector.detect("better off dead")
        assert result.detection_time_ms > 0, (
            "detection_time_ms must be a real measurement so latency is "
            "observable; it was hard-coded to 0 on the main detect() path."
        )

    @pytest.mark.asyncio
    async def test_detection_time_ms_populated_for_safe_input(self) -> None:
        detector = build_crisis_detector()
        result = await detector.detect("I had a lovely walk in the park today")
        assert result.detection_time_ms > 0
