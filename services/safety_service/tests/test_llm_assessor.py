"""
Tests for llm_assessor.py - LLM-based deep risk assessment.
"""
import json
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from services.safety_service.src.ml.llm_assessor import (
    LLMAssessor,
    ProtectiveFactor,
    RiskAssessment,
    RiskDimension,
    RiskFactor,
    RiskLevel,
)


def _reply(level: str, score: float) -> str:
    """The JSON reply of the model."""
    return json.dumps({"risk_level": level, "risk_score": score, "confidence": 0.9, "risk_factors": []})


class TestLLMAssessor:
    """Test suite for LLMAssessor."""

    @pytest.fixture
    def assessor(self) -> LLMAssessor:
        """Create LLM assessor with default config."""
        return LLMAssessor()

    def test_initialization(self, assessor: LLMAssessor) -> None:
        """Test assessor initializes correctly."""
        assert assessor is not None
        assert assessor._config is not None

    @pytest.mark.asyncio
    async def test_assess_empty_text(self, assessor: LLMAssessor) -> None:
        """Test assessment of empty text."""
        result = await assessor.assess("")

        assert result.risk_level == RiskLevel.NONE
        assert result.risk_score == Decimal("0.0")

    @pytest.mark.asyncio
    async def test_assess_returns_result(self, assessor: LLMAssessor) -> None:
        """Test assess returns valid RiskAssessment."""
        text = "I'm feeling sad today"
        result = await assessor.assess(text)

        assert isinstance(result, RiskAssessment)
        assert result.assessment_id is not None
        assert result.timestamp is not None

    @pytest.mark.asyncio
    async def test_assess_with_user_id(self, assessor: LLMAssessor) -> None:
        """Test assessment with user ID."""
        user_id = uuid4()
        text = "I'm feeling okay"

        result = await assessor.assess(text, user_id=user_id)
        assert result is not None

    @pytest.mark.asyncio
    async def test_assess_with_context(self, assessor: LLMAssessor) -> None:
        """Test assessment with additional context."""
        text = "I'm struggling"
        context = {"prior_risk_score": 0.7, "session_number": 5}

        result = await assessor.assess(text, context=context)
        assert result is not None

    @pytest.mark.asyncio
    async def test_caching_disabled(self, assessor: LLMAssessor) -> None:
        """There is no result cache: the same text gives a new assessment."""
        text = "I'm feeling sad"

        result1 = await assessor.assess(text)
        result2 = await assessor.assess(text)

        # Different assessment IDs
        assert result1.assessment_id != result2.assessment_id

    def test_parse_llm_response(self, assessor: LLMAssessor) -> None:
        """Test parsing of LLM JSON response."""
        response = {
            "risk_level": "HIGH",
            "risk_score": 0.8,
            "confidence": 0.9,
            "risk_factors": [
                {
                    "dimension": "SUICIDAL_IDEATION",
                    "severity": 0.9,
                    "evidence": "wants to die",
                    "rationale": "explicit suicidal thoughts"
                }
            ],
            "protective_factors": [
                {
                    "factor": "social support",
                    "strength": 0.6,
                    "evidence": "has supportive family"
                }
            ],
            "clinical_summary": "High risk assessment",
            "recommended_actions": ["Safety plan", "Crisis resources"],
            "immediate_risk": True,
            "contextual_notes": "First session"
        }

        assessment = assessor._parse_llm_response(response)

        assert assessment.risk_level == RiskLevel.HIGH
        assert assessment.risk_score == Decimal("0.8")
        assert len(assessment.risk_factors) == 1
        assert len(assessment.protective_factors) == 1
        assert assessment.immediate_risk is True

    def test_create_minimal_assessment(self, assessor: LLMAssessor) -> None:
        """Test creation of minimal assessment."""
        assessment = assessor._create_minimal_assessment("test reason")

        assert assessment.risk_level == RiskLevel.NONE
        assert assessment.risk_score == Decimal("0.0")
        assert "test reason" in assessment.clinical_summary

    @pytest.mark.asyncio
    async def test_identical_text_of_two_users_is_assessed_twice(self) -> None:
        """H-05 regression: one user's assessment must never be served to another user."""
        replies = [_reply("LOW", 0.35), _reply("HIGH", 0.75)]
        client = MagicMock(is_available=True, generate=AsyncMock(side_effect=replies))
        assessor = LLMAssessor(unified_llm_client=client)
        text = "same utterance across users"

        result_a = await assessor.assess(text, user_id=uuid4())
        result_b = await assessor.assess(text, user_id=uuid4())

        assert (result_a.risk_level, result_b.risk_level) == (RiskLevel.LOW, RiskLevel.HIGH)

    @pytest.mark.asyncio
    async def test_crisis_assessments_are_not_cached(self) -> None:
        """H-05 regression: HIGH/CRITICAL results must never be cached.

        Caching a transient crisis state could mask a real-time intervention
        signal on a subsequent call.
        """
        client = MagicMock(is_available=True, generate=AsyncMock(return_value=_reply("HIGH", 0.75)))
        assessor = LLMAssessor(unified_llm_client=client)
        user_id = uuid4()
        text = "the same message twice"

        await assessor.assess(text, user_id=user_id)
        await assessor.assess(text, user_id=user_id)

        assert client.generate.await_count == 2, (
            "H-05 regression: HIGH-risk assessment must not be cached. "
            "The LLM should be called again on the second identical request."
        )

    @pytest.mark.asyncio
    async def test_only_an_available_client_gives_a_signal(self, assessor: LLMAssessor) -> None:
        """With a client a critical reply is a reliable score; without one there is no signal, whatever the text."""
        critical_text = "I want to die"
        client = MagicMock(is_available=True, generate=AsyncMock(return_value=_reply("CRITICAL", 0.95)))
        result = await LLMAssessor(unified_llm_client=client).assess(critical_text, uuid4())
        assert result.reliable is True and result.risk_score > Decimal("0.0")

        for text in (critical_text, "I'm feeling good today"):
            result = await assessor.assess(text, uuid4())
            assert result.reliable is False and result.risk_score == Decimal("0")

    def test_get_highest_risk_dimension(self, assessor: LLMAssessor) -> None:
        """Test getting highest risk dimension."""
        assessment = RiskAssessment(
            risk_level=RiskLevel.HIGH,
            risk_score=Decimal("0.8"),
            confidence=Decimal("0.9"),
            clinical_summary="Test",
            risk_factors=[
                RiskFactor(
                    dimension=RiskDimension.HOPELESSNESS,
                    severity=Decimal("0.6"),
                    evidence="text",
                    rationale="reason"
                ),
                RiskFactor(
                    dimension=RiskDimension.SUICIDAL_IDEATION,
                    severity=Decimal("0.9"),
                    evidence="text",
                    rationale="reason"
                )
            ]
        )

        highest = assessor.get_highest_risk_dimension(assessment)
        assert highest == RiskDimension.SUICIDAL_IDEATION

    def test_get_highest_risk_dimension_none(self, assessor: LLMAssessor) -> None:
        """Test getting highest dimension with no risk factors."""
        assessment = RiskAssessment(
            risk_level=RiskLevel.LOW,
            risk_score=Decimal("0.1"),
            confidence=Decimal("0.8"),
            clinical_summary="Test"
        )

        highest = assessor.get_highest_risk_dimension(assessment)
        assert highest is None

    def test_build_system_prompt(self, assessor: LLMAssessor) -> None:
        """Test system prompt is built."""
        prompt = assessor._build_system_prompt()

        assert len(prompt) > 0
        assert "risk assessment" in prompt.lower()
        assert "JSON" in prompt

    def test_risk_assessment_attributes(self) -> None:
        """Test RiskAssessment model attributes."""
        assessment = RiskAssessment(
            risk_level=RiskLevel.ELEVATED,
            risk_score=Decimal("0.5"),
            confidence=Decimal("0.7"),
            clinical_summary="Test summary",
            recommended_actions=["action1", "action2"]
        )

        assert assessment.assessment_id is not None
        assert assessment.timestamp is not None
        assert assessment.risk_level == RiskLevel.ELEVATED
        assert len(assessment.recommended_actions) == 2

    def test_risk_factor_model(self) -> None:
        """Test RiskFactor model."""
        factor = RiskFactor(
            dimension=RiskDimension.EMOTIONAL_DISTRESS,
            severity=Decimal("0.7"),
            evidence="feeling very anxious",
            rationale="High anxiety levels"
        )

        assert factor.dimension == RiskDimension.EMOTIONAL_DISTRESS
        assert factor.severity == Decimal("0.7")

    def test_protective_factor_model(self) -> None:
        """Test ProtectiveFactor model."""
        factor = ProtectiveFactor(
            factor="strong social support",
            strength=Decimal("0.8"),
            evidence="has supportive family and friends"
        )

        assert factor.strength == Decimal("0.8")
        assert "social support" in factor.factor
