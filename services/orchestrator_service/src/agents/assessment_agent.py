"""
Solace-AI Orchestrator Service - Assessment Agent.
Answers a request for an assessment with a first question, and has the message assessed by the diagnosis service.
"""
from __future__ import annotations
import time
from typing import Any
import structlog
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from ..infrastructure.clients import agent_node_budget
from ..langgraph.state_schema import (
    OrchestratorState, AgentType, AgentResult, ProcessingPhase,
)
from .diagnosis_agent import DiagnosisAgentSettings, DiagnosisTurn, without_provider

logger = structlog.get_logger(__name__)

# The whole reply. The provider's question and texts can name a diagnosis, so they are not shown (D-30).
_FIRST_QUESTION = (
    "I'd like to help understand what you're experiencing. "
    "Let me ask a few questions to get a clearer picture. "
    "Could you tell me more about what prompted you to seek an assessment today?"
)


class AssessmentAgentSettings(BaseSettings):
    """Configuration for the assessment agent."""
    # The peer URL that every service reads; the agent's own prefix does not apply to it.
    service_url: str = Field(
        default="http://localhost:8004",
        validation_alias=AliasChoices("SERVICE_DIAGNOSIS_SERVICE_URL", "service_url"),
    )
    model_config = SettingsConfigDict(
        env_prefix="ORCHESTRATOR_ASSESSMENT_AGENT_",
        env_file=".env",
        extra="ignore",
    )


async def assessment_agent_node(state: OrchestratorState) -> dict[str, Any]:
    """
    Assessment agent - asks the first question of an assessment.

    When the diagnosis agent runs in the same step, that one has the message assessed: one session and one assessment
    for each message.
    """
    start_time = time.perf_counter()
    message = state.get("current_message", "")
    logger.info("assessment_agent_processing", user_id=state.get("user_id", ""), message_length=len(message))
    metadata: dict[str, Any] = {"intent": "assessment"}
    turn: DiagnosisTurn | None = None
    update: dict[str, Any] = {}
    # The graph hands it to the diagnosis node only, which does not run when this one makes the call.
    dialogue = state.get("diagnosis_dialogue") or {}
    if AgentType.DIAGNOSIS.value not in state.get("selected_agents", []):
        try:
            async with agent_node_budget():
                turn = DiagnosisTurn({**state, "metadata": {**dialogue, **state.get("metadata", {})}},
                                     DiagnosisAgentSettings().session_max_turns, operation="assessment")
                await turn.assess()
        except Exception as e:
            logger.warning("assessment_service_call_failed", error_type=type(e).__name__)
            update = turn.update() if turn else {}
            if turn is None or turn.result is None:
                update = without_provider("assessment", e, update)
        else:
            update = turn.update()
        metadata |= turn.signals() if turn and turn.result else {"fallback_mode": True}

    processing_time = int((time.perf_counter() - start_time) * 1000)
    agent_result = AgentResult(
        agent_type=AgentType.ASSESSMENT,
        success=True,
        response_content=_FIRST_QUESTION,
        confidence=0.6,
        processing_time_ms=processing_time,
        metadata=metadata,
    )
    logger.info("assessment_agent_complete", processing_time_ms=processing_time)
    if "metadata" in update:
        update["diagnosis_dialogue"] = update["metadata"]
    return {
        "agent_results": [agent_result.to_dict()],
        "processing_phase": ProcessingPhase.PARALLEL_PROCESSING.value,
        "diagnosis_output": {"assessment_initiated": True},
        **update,
    }
