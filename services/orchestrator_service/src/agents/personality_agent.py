"""
Solace-AI Orchestrator Service - Personality Agent.
Coordinates with Personality Service for Big Five trait detection and style adaptation.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any
from uuid import UUID, uuid4
import structlog
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from ..events import session_uuid
from ..infrastructure.clients import (
    agent_client,
    agent_node_budget,
    fallback_reason,
    idempotency_key,
    invalid_settings,
    record_fallback,
)
from ..langgraph.state_schema import (
    OrchestratorState,
    AgentType,
    AgentResult,
)

logger = structlog.get_logger(__name__)

_PERSONALITY_SERVICE = "personality-service"
_REUSE_CONFIDENCE = 0.7
# A confident style of the thread is taken again after so many turns or so much time: people change how they write.
_REUSE_TURNS = 20
_REUSE_TIME = timedelta(days=7)
# The degraded code of a turn whose message the provider read by its word lists alone, without the LLM, or not at all.
WORDS_ONLY = "personality_words_only"


def _now() -> datetime:
    return datetime.now(timezone.utc)


class PersonalityTrait(str, Enum):
    """Big Five personality traits (OCEAN model)."""
    OPENNESS = "openness"
    CONSCIENTIOUSNESS = "conscientiousness"
    EXTRAVERSION = "extraversion"
    AGREEABLENESS = "agreeableness"
    NEUROTICISM = "neuroticism"


class CommunicationStyleType(str, Enum):
    """Communication style types based on personality."""
    ANALYTICAL = "analytical"
    EXPRESSIVE = "expressive"
    DRIVER = "driver"
    AMIABLE = "amiable"
    BALANCED = "balanced"


class AssessmentSource(str, Enum):
    """Sources for personality assessment."""
    TEXT_ANALYSIS = "text_analysis"
    LLM_ZERO_SHOT = "llm_zero_shot"
    LIWC_FEATURES = "liwc_features"
    ENSEMBLE = "ensemble"
    CACHED_PROFILE = "cached_profile"


class PersonalityAgentSettings(BaseSettings):
    """Configuration for the personality agent."""
    # The peer URL that every service reads; the agent's own prefix does not apply to it.
    service_url: str = Field(
        default="http://localhost:8007",
        validation_alias=AliasChoices("SERVICE_PERSONALITY_SERVICE_URL", "service_url"),
    )
    enable_style_adaptation: bool = Field(default=True)
    enable_empathy_components: bool = Field(default=True)
    min_text_length_for_detection: int = Field(default=50)
    model_config = SettingsConfigDict(
        env_prefix="ORCHESTRATOR_PERSONALITY_AGENT_",
        env_file=".env",
        extra="ignore"
    )


@dataclass
class TraitScoreDTO:
    """Individual trait score with confidence."""
    trait: PersonalityTrait
    value: float
    confidence_lower: float
    confidence_upper: float
    evidence_markers: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TraitScoreDTO:
        return cls(trait=PersonalityTrait(data.get("trait", "openness")), value=float(data.get("value", 0.5)), confidence_lower=float(data.get("confidence_lower", 0.3)), confidence_upper=float(data.get("confidence_upper", 0.7)), evidence_markers=data.get("evidence_markers", []))

    def to_dict(self) -> dict[str, Any]:
        return {"trait": self.trait.value, "value": self.value, "confidence_lower": self.confidence_lower, "confidence_upper": self.confidence_upper, "evidence_markers": self.evidence_markers}


@dataclass
class OceanScoresDTO:
    """Big Five OCEAN personality scores."""
    openness: float
    conscientiousness: float
    extraversion: float
    agreeableness: float
    neuroticism: float
    overall_confidence: float
    assessed_at: datetime
    trait_scores: list[TraitScoreDTO] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OceanScoresDTO:
        assessed_at = data.get("assessed_at")
        if isinstance(assessed_at, str):
            assessed_at = datetime.fromisoformat(assessed_at)
        return cls(openness=float(data.get("openness", 0.5)), conscientiousness=float(data.get("conscientiousness", 0.5)), extraversion=float(data.get("extraversion", 0.5)), agreeableness=float(data.get("agreeableness", 0.5)), neuroticism=float(data.get("neuroticism", 0.5)), overall_confidence=float(data.get("overall_confidence", 0.5)), assessed_at=assessed_at or datetime.now(timezone.utc), trait_scores=[TraitScoreDTO.from_dict(t) for t in data.get("trait_scores", [])])

    def to_dict(self) -> dict[str, Any]:
        return {"openness": self.openness, "conscientiousness": self.conscientiousness, "extraversion": self.extraversion, "agreeableness": self.agreeableness, "neuroticism": self.neuroticism, "overall_confidence": self.overall_confidence, "assessed_at": self.assessed_at.isoformat(), "trait_scores": [t.to_dict() for t in self.trait_scores]}

    def dominant_traits(self, threshold: float = 0.6) -> list[PersonalityTrait]:
        traits = []
        if self.openness >= threshold: traits.append(PersonalityTrait.OPENNESS)
        if self.conscientiousness >= threshold: traits.append(PersonalityTrait.CONSCIENTIOUSNESS)
        if self.extraversion >= threshold: traits.append(PersonalityTrait.EXTRAVERSION)
        if self.agreeableness >= threshold: traits.append(PersonalityTrait.AGREEABLENESS)
        if self.neuroticism >= threshold: traits.append(PersonalityTrait.NEUROTICISM)
        return traits


def _style_type(value: Any) -> CommunicationStyleType:
    """The style type that ``value`` names; balanced for one that this version does not know."""
    try:
        return CommunicationStyleType(value)
    except ValueError:
        return CommunicationStyleType.BALANCED


def _is_confident(style: dict[str, Any]) -> bool:
    """Whether the provider's own confidence in a kept style is high enough to use it without asking again."""
    confidence = (style.get("custom_params") or {}).get("confidence")
    return isinstance(confidence, int | float) and confidence > _REUSE_CONFIDENCE


def _uses(style: dict[str, Any]) -> dict[str, Any] | None:
    """
    When a kept style was taken and how many turns have used it, this one included. None when it is to be taken again.

    One without these, from before they were kept, is counted from now on.
    """
    try:
        taken_at, used = style.get("taken_at") or _now().isoformat(), int(style.get("used", 1))
        if used >= _REUSE_TURNS or _now() - datetime.fromisoformat(taken_at) >= _REUSE_TIME:
            return None
    except (TypeError, ValueError):
        return None
    return {"taken_at": taken_at, "used": used + 1}


@dataclass
class StyleParametersDTO:
    """Communication style parameters for response adaptation."""
    warmth: float
    structure: float
    complexity: float
    directness: float
    energy: float
    validation_level: float
    style_type: CommunicationStyleType
    custom_params: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StyleParametersDTO:
        return cls(warmth=float(data.get("warmth", 0.6)), structure=float(data.get("structure", 0.5)), complexity=float(data.get("complexity", 0.5)), directness=float(data.get("directness", 0.5)), energy=float(data.get("energy", 0.5)), validation_level=float(data.get("validation_level", 0.6)), style_type=_style_type(data.get("style_type")), custom_params=data.get("custom_params", {}))

    def to_dict(self) -> dict[str, Any]:
        return {"warmth": self.warmth, "structure": self.structure, "complexity": self.complexity, "directness": self.directness, "energy": self.energy, "validation_level": self.validation_level, "style_type": self.style_type.value, "custom_params": self.custom_params}

    @classmethod
    def default(cls) -> StyleParametersDTO:
        return cls(warmth=0.6, structure=0.5, complexity=0.5, directness=0.5, energy=0.5, validation_level=0.6, style_type=CommunicationStyleType.BALANCED)


@dataclass
class PersonalityDetectionResult:
    """Result from personality detection."""
    user_id: str
    ocean_scores: OceanScoresDTO
    assessment_source: str  # An ``AssessmentSource`` value; one added by the provider later is kept as it is.
    confidence: float
    evidence: list[str]
    processing_time_ms: float
    has_evidence: bool = True  # an older provider does not say it

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PersonalityDetectionResult:
        return cls(user_id=data.get("user_id", ""), ocean_scores=OceanScoresDTO.from_dict(data.get("ocean_scores", {})), assessment_source=str(data.get("assessment_source", AssessmentSource.TEXT_ANALYSIS.value)), confidence=float(data.get("confidence", 0.5)), evidence=data.get("evidence", []), processing_time_ms=float(data.get("processing_time_ms", 0.0)), has_evidence=data.get("has_evidence") is not False)


@dataclass
class StyleResponse:
    """Response from style adaptation request."""
    style_parameters: StyleParametersDTO
    recommendations: list[str]
    profile_confidence: float

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StyleResponse:
        return cls(style_parameters=StyleParametersDTO.from_dict(data.get("style_parameters", {})), recommendations=data.get("recommendations", []), profile_confidence=float(data.get("profile_confidence", 0.5)))


class PersonalityServiceClient:
    """
    The calls to the Personality Service. The transport, with its limits and a token for each call, is ``agent_client``.
    """

    async def detect_personality(
        self,
        user_id: str,
        text: str,
        session_id: str | None = None,
        *,
        idempotency_key: str | None = None,
    ) -> PersonalityDetectionResult:
        """Detect personality traits from text."""
        response = await agent_client(_PERSONALITY_SERVICE).post_json(
            "/api/v1/personality/detect",
            {
                "user_id": user_id,
                "text": text,
                "session_id": session_id,
                "include_evidence": False,  # Evidence can quote the user, and nothing here reads it.
                "sources": [AssessmentSource.ENSEMBLE.value],
            },
            user_id=user_id,
            idempotency_key=idempotency_key,
        )
        response.raise_for_status()
        return PersonalityDetectionResult.from_dict(response.json())

    async def get_style(self, user_id: str, *, idempotency_key: str | None = None) -> StyleResponse:
        """Get communication style for user."""
        response = await agent_client(_PERSONALITY_SERVICE).post_json(
            "/api/v1/personality/style", {"user_id": user_id}, user_id=user_id, idempotency_key=idempotency_key
        )
        response.raise_for_status()
        return StyleResponse.from_dict(response.json())


class PersonalityAgent:
    """
    Personality adaptation agent for the orchestrator.
    Coordinates with Personality Service for trait detection and style adaptation.
    """

    def __init__(self, settings: PersonalityAgentSettings | None = None) -> None:
        self._settings = settings or PersonalityAgentSettings()
        self._client = PersonalityServiceClient()
        self._detection_count = 0

    async def process(self, state: OrchestratorState) -> dict[str, Any]:
        """
        Process state and adapt personality style.
        This is the main LangGraph node function.

        Args:
            state: Current orchestrator state

        Returns:
            State updates dictionary
        """
        self._detection_count += 1
        user_id = state.get("user_id", "")
        session_id = str(session_uuid(str(state.get("session_id", ""))))
        message = state.get("current_message", "")
        existing_style = state.get("personality_style", {})
        logger.info(
            "personality_agent_processing",
            user_id=user_id,
            message_length=len(message),
            has_existing_style=bool(existing_style),
        )
        try:
            async with agent_node_budget():
                style_params, uses, failed = await self._get_personality_style(
                    user_id=user_id,
                    session_id=session_id,
                    message=message,
                    existing_style=existing_style,
                    turn=state,
                )
            update = self._build_state_update(style_params)
            update["personality_style"] |= uses
            return {**update, **self._degraded_by(failed)}
        except Exception as e:
            logger.error("personality_agent_error", error_type=type(e).__name__)
            return self._build_fallback_response(existing_style, e)

    @staticmethod
    def _degraded_by(error: Exception | str | None) -> dict[str, Any]:
        """The code of a turn in which the provider failed, counted once, or the code itself; nothing without either."""
        if isinstance(error, str):
            return {"degraded": [error]}
        return {"degraded": [record_fallback("personality", fallback_reason(error))]} if error else {}

    async def _get_personality_style(
        self,
        user_id: str,
        session_id: str,
        message: str,
        existing_style: dict[str, Any],
        turn: OrchestratorState,
    ) -> tuple[StyleParametersDTO, dict[str, Any], Exception | str | None]:
        """
        The provider's style, after it was given a long enough message to detect from, with its ``_uses``. A confident
        kept style is used as it is, for a while. A detection that fails does not stop the style request, and its error
        is returned with the style, or the code ``WORDS_ONLY``; a style request that fails raises.
        """
        if existing_style and _is_confident(existing_style) and (uses := _uses(existing_style)):
            return StyleParametersDTO.from_dict(existing_style), uses, None
        failed: Exception | str | None = None
        if len(message) >= self._settings.min_text_length_for_detection:
            try:
                detected = await self._client.detect_personality(
                    user_id=user_id,
                    text=message,
                    session_id=session_id,
                    idempotency_key=idempotency_key(turn, "personality", "detect"),
                )
                if detected.assessment_source == AssessmentSource.LIWC_FEATURES or not detected.has_evidence:
                    failed = WORDS_ONLY
            except Exception as e:
                logger.warning("personality_detection_failed", user_id=str(user_id), error_type=type(e).__name__)
                failed = e
        style_response = await self._client.get_style(
            user_id, idempotency_key=idempotency_key(turn, "personality", "style")
        )
        return style_response.style_parameters, {"taken_at": _now().isoformat(), "used": 1}, failed

    def _build_state_update(self, style: StyleParametersDTO) -> dict[str, Any]:
        """Build state update from style parameters."""
        style_dict = style.to_dict()
        agent_result = AgentResult(
            agent_type=AgentType.PERSONALITY,
            success=True,
            confidence=style.custom_params.get("confidence", 0.7),
            metadata={
                "style_type": style.style_type.value,
                "warmth": style.warmth,
                "validation_level": style.validation_level,
            },
        )
        logger.info("personality_agent_complete")
        return {
            "personality_style": style_dict,
            "agent_results": [agent_result.to_dict()],
        }

    def _build_fallback_response(self, existing_style: dict[str, Any], error: Exception | None = None) -> dict[str, Any]:
        """Build fallback response using existing or default style. ``error`` is counted, and degrades the turn."""
        if existing_style:
            style = StyleParametersDTO.from_dict(existing_style)
        else:
            style = StyleParametersDTO.default()
        agent_result = AgentResult(
            agent_type=AgentType.PERSONALITY,
            success=True,
            confidence=0.5,
            metadata={"fallback_mode": True, "style_type": style.style_type.value},
        )
        logger.warning("personality_agent_fallback_used")
        return {
            **self._degraded_by(error),
            "personality_style": style.to_dict(),
            "agent_results": [agent_result.to_dict()],
        }

    def get_statistics(self) -> dict[str, Any]:
        """Get agent statistics."""
        return {
            "total_detections": self._detection_count,
            "service_url": self._settings.service_url,
            "style_adaptation_enabled": self._settings.enable_style_adaptation,
        }


_cached_personality_agent: PersonalityAgent | None = None


async def personality_agent_node(state: OrchestratorState) -> dict[str, Any]:
    """
    LangGraph node function for personality agent processing.

    It never fails the graph, not even with an invalid setting: the replies of the other agents would be lost with it.

    Args:
        state: Current orchestrator state

    Returns:
        State updates dictionary
    """
    global _cached_personality_agent
    try:
        if _cached_personality_agent is None:
            _cached_personality_agent = PersonalityAgent()
        return await _cached_personality_agent.process(state)
    except Exception as e:
        logger.error("personality_agent_node_failed", error_type=type(e).__name__, invalid_settings=invalid_settings(e))
        # With the declared defaults, whatever the environment says.
        agent = PersonalityAgent(PersonalityAgentSettings.model_construct())
        return agent._build_fallback_response(state.get("personality_style", {}), e)
