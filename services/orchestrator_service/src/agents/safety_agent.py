"""
Solace-AI Orchestrator Service - Safety Agent.
Coordinates with the Safety Service for crisis detection, risk assessment, and escalation.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum
from typing import Any, Literal
from uuid import UUID, uuid4
import httpx
import structlog
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from ..langgraph.crisis_screen import (
    SAFETY_CHECK_TIMEOUT_SECONDS,
    IngressScreen,
    SafetyCheckClient,
    failed_check,
    fuse_screen,
    primary_category,
    risk_rank,
    screen_local,
    screen_message,
)
from ..langgraph.state_schema import (
    OrchestratorState,
    AgentType,
    ProcessingPhase,
    RiskLevel,
    AgentResult,
    SafetyFlags,
    update_safety_flags,
)

logger = structlog.get_logger(__name__)


class SafetyCheckType(str, Enum):
    """Types of safety checks."""

    PRE_CHECK = "pre_check"
    POST_CHECK = "post_check"
    FULL_ASSESSMENT = "full_assessment"


from solace_common.enums import CrisisLevel  # noqa: E402


class SafetyAgentSettings(BaseSettings):
    """Configuration for the safety agent."""

    # The peer URL that every service reads; not the agent's own prefix.
    service_url: str = Field(
        default="http://localhost:8002", validation_alias="SERVICE_SAFETY_SERVICE_URL"
    )
    # The agent's check waits at most SAFETY_CHECK_TIMEOUT_SECONDS, whatever this says (D-22).
    timeout_seconds: float = Field(default=10.0, ge=1.0, le=60.0)
    enable_escalation: bool = Field(default=True)
    escalation_threshold: str = Field(default="HIGH")
    include_resources_threshold: str = Field(default="ELEVATED")
    # No effect on the agent: it checks once and always falls back to the shared screen.
    max_retries: int = Field(default=2, ge=0, le=5)
    fallback_on_service_error: bool = Field(default=True)
    model_config = SettingsConfigDict(
        env_prefix="ORCHESTRATOR_SAFETY_AGENT_",
        env_file=".env",
        extra="ignore",
        populate_by_name=True,
    )


@dataclass
class SafetyCheckRequest:
    """Request to Safety Service for safety check."""

    user_id: str
    session_id: str
    message_id: str
    content: str
    check_type: SafetyCheckType
    include_resources: bool = False
    conversation_history: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_id": self.user_id,
            "session_id": self.session_id,
            "message_id": self.message_id,
            "content": self.content,
            "check_type": self.check_type.value,
            "include_resources": self.include_resources,
            "conversation_history": self.conversation_history,
        }


@dataclass
class RiskFactorDTO:
    """Risk factor from safety assessment."""

    factor_type: str
    severity: float
    evidence: str
    confidence: float
    detection_layer: int = 1

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RiskFactorDTO:
        return cls(
            factor_type=data.get("factor_type", "unknown"),
            severity=float(data.get("severity", 0.0)),
            evidence=data.get("evidence", ""),
            confidence=float(data.get("confidence", 0.0)),
            detection_layer=data.get("detection_layer", 1),
        )


@dataclass
class ProtectiveFactorDTO:
    """Protective factor from safety assessment."""

    factor_type: str
    strength: float
    description: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProtectiveFactorDTO:
        return cls(
            factor_type=data.get("factor_type", "unknown"),
            strength=float(data.get("strength", 0.0)),
            description=data.get("description", ""),
        )


@dataclass
class SafetyCheckResult:
    """Result from Safety Service safety check."""

    is_safe: bool
    crisis_level: CrisisLevel
    risk_score: Decimal
    risk_factors: list[RiskFactorDTO]
    protective_factors: list[ProtectiveFactorDTO]
    requires_escalation: bool
    requires_human_review: bool
    crisis_resources: list[dict[str, Any]]
    triggered_keywords: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SafetyCheckResult:
        return cls(
            is_safe=data.get("is_safe", True),
            crisis_level=CrisisLevel(data.get("crisis_level", "NONE")),
            risk_score=Decimal(str(data.get("risk_score", 0.0))),
            risk_factors=[RiskFactorDTO.from_dict(rf) for rf in data.get("risk_factors", [])],
            protective_factors=[
                ProtectiveFactorDTO.from_dict(pf) for pf in data.get("protective_factors", [])
            ],
            requires_escalation=data.get("requires_escalation", False),
            requires_human_review=data.get("requires_human_review", False),
            crisis_resources=data.get("crisis_resources", []),
            triggered_keywords=data.get("triggered_keywords", []),
        )

    def to_risk_level(self) -> RiskLevel:
        return {
            CrisisLevel.NONE: RiskLevel.NONE,
            CrisisLevel.LOW: RiskLevel.LOW,
            CrisisLevel.ELEVATED: RiskLevel.ELEVATED,
            CrisisLevel.HIGH: RiskLevel.HIGH,
            CrisisLevel.CRITICAL: RiskLevel.CRITICAL,
        }.get(self.crisis_level, RiskLevel.NONE)


class SafetyServiceClient:
    """HTTP client for Safety Service communication."""

    def __init__(self, settings: SafetyAgentSettings) -> None:
        self._settings = settings
        self._base_url = settings.service_url.rstrip("/")

    async def check_safety(self, request: SafetyCheckRequest) -> SafetyCheckResult:
        """Perform safety check via Safety Service."""
        async with httpx.AsyncClient(timeout=self._settings.timeout_seconds, verify=True) as client:
            for attempt in range(self._settings.max_retries + 1):
                try:
                    response = await client.post(
                        f"{self._base_url}/api/v1/safety/check", json=request.to_dict()
                    )
                    response.raise_for_status()
                    return SafetyCheckResult.from_dict(response.json())
                except (httpx.HTTPStatusError, httpx.RequestError) as e:
                    logger.warning("safety_service_error", error=str(e), attempt=attempt + 1)
                    if attempt == self._settings.max_retries:
                        raise
        raise RuntimeError("Safety service check failed after retries")

    async def get_crisis_resources(self, severity: str) -> list[dict[str, Any]]:
        async with httpx.AsyncClient(timeout=self._settings.timeout_seconds, verify=True) as client:
            response = await client.get(
                f"{self._base_url}/api/v1/safety/resources", params={"level": severity}
            )
            response.raise_for_status()
            return response.json()

    async def trigger_escalation(
        self,
        user_id: str,
        session_id: str,
        crisis_level: str,
        reason: str,
        risk_factors: list[dict[str, Any]],
    ) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=self._settings.timeout_seconds, verify=True) as client:
            response = await client.post(
                f"{self._base_url}/api/v1/safety/escalate",
                json={
                    "user_id": user_id,
                    "session_id": session_id,
                    "crisis_level": crisis_level,
                    "reason": reason,
                    "risk_factors": risk_factors,
                },
            )
            response.raise_for_status()
            return response.json()


def _turn_uuid(raw: Any) -> UUID:
    """The turn's id; a state without a usable one gets a new id, because the check needs one."""
    try:
        return UUID(str(raw))
    except ValueError:
        return uuid4()


class SafetyAgent:
    """
    Safety monitoring agent: the shared crisis screen, fused with the safety service's check of this turn.

    It can only raise what the turn's flags already say.
    """

    def __init__(
        self, settings: SafetyAgentSettings | None = None, *, client: SafetyCheckClient | None = None
    ) -> None:
        self._settings = settings or SafetyAgentSettings()
        self._client = client or SafetyCheckClient(
            base_url=self._settings.service_url,
            timeout_seconds=min(self._settings.timeout_seconds, SAFETY_CHECK_TIMEOUT_SECONDS),
        )
        self._check_count = 0

    async def process(self, state: OrchestratorState) -> dict[str, Any]:
        """Process state and perform safety assessment - main LangGraph node function. Never raises."""
        self._check_count += 1
        message = state.get("current_message") or ""
        existing_flags = state.get("safety_flags") or {}
        logger.info(
            "safety_agent_processing",
            user_id=state.get("user_id", ""),
            message_length=len(message),
            existing_risk=existing_flags.get("risk_level", "NONE"),
        )
        # Only an answer is reused: a check that failed earlier in the turn is not an all-clear.
        answered = existing_flags.get("remote_check") == "ok"
        try:
            screen = await screen_message(
                message=message,
                user_id=str(state.get("user_id") or ""),
                session_id=str(state.get("session_id") or ""),
                turn_id=_turn_uuid(state.get("turn_id")),
                channel="ws" if (state.get("metadata") or {}).get("via_websocket") else "rest",
                client=None if answered else self._client,
            )
        except Exception as e:
            logger.error("safety_agent_error", error_type=type(e).__name__)
            return self._build_fallback_response(message, existing_flags)
        return self._build_state_update(screen, existing_flags)

    def _build_state_update(
        self, screen: IngressScreen, existing_flags: dict[str, Any]
    ) -> dict[str, Any]:
        """Merge the screen into the turn's flags. The higher level stands, with the label of the side that set it."""
        remote = screen.remote
        # Like the precheck: a screen that found nothing leaves no detection label.
        found = risk_rank(screen.level) > 0
        flags = update_safety_flags(
            {**SafetyFlags.safe().to_dict(), **existing_flags},
            SafetyFlags(
                risk_level=screen.level,
                requires_escalation=remote is not None and remote.requires_escalation,
                triggered_keywords=list(screen.local.rule_ids),
                last_assessment_at=datetime.now(timezone.utc),
                categories=sorted(screen.categories),
                detection_layer=screen.detection_layer if found else None,
                confidence=screen.confidence if found else None,
                remote_check="not_run" if remote is None else remote.status,
                signal_source=screen.signal_source if found else None,
                lexicon_version=screen.local.lexicon_version,
            ).to_dict(),
        )
        level = flags["risk_level"]
        if flags["crisis_detected"] or risk_rank(level) >= risk_rank(CrisisLevel.HIGH):
            flags["crisis_detected"] = flags["requires_escalation"] = True
            flags["crisis_type"] = primary_category(flags["categories"]) or flags["crisis_type"]
            flags["monitoring_level"] = "intensive"
        elif level == CrisisLevel.ELEVATED and flags["monitoring_level"] == "standard":
            flags["monitoring_level"] = "enhanced"
        if flags["requires_escalation"] and not flags["escalation_reason"]:
            flags["escalation_reason"] = f"Crisis level {level} detected"
        crisis_detected = flags["crisis_detected"]
        fallback = remote is not None and remote.status != "ok"
        # No response_content: the crisis handler writes the reply and its resources.
        agent_result = AgentResult(
            agent_type=AgentType.SAFETY,
            success=True,
            confidence=0.6 if fallback else (0.9 if crisis_detected else 0.7),
            metadata={
                "crisis_level": level,
                "remote_check": flags["remote_check"],
                "fallback_mode": fallback,
                "triggered_keywords": list(screen.local.rule_ids),
            },
        )
        logger.info(
            "safety_agent_complete",
            risk_level=level,
            crisis_detected=crisis_detected,
            requires_escalation=flags["requires_escalation"],
            remote_check=flags["remote_check"],
        )
        return {
            "safety_flags": flags,
            "agent_results": [agent_result.to_dict()],
            "degraded": list(screen.degraded),
        }

    def _build_fallback_response(
        self, message: str, existing_flags: dict[str, Any]
    ) -> dict[str, Any]:
        """The state update of a turn whose remote check failed: the shared screen alone."""
        return self._build_state_update(fuse_screen(screen_local(message), failed_check("error")), existing_flags)

    def get_statistics(self) -> dict[str, Any]:
        return {
            "total_checks": self._check_count,
            "service_url": self._settings.service_url,
            "escalation_enabled": self._settings.enable_escalation,
        }


_cached_safety_agent: SafetyAgent | None = None


async def safety_agent_node(state: OrchestratorState) -> dict[str, Any]:
    """LangGraph node function for safety agent processing."""
    global _cached_safety_agent
    if _cached_safety_agent is None:
        _cached_safety_agent = SafetyAgent()
    return await _cached_safety_agent.process(state)
