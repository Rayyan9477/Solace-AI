"""
Solace-AI Orchestrator Service - Memory.
Retrieves and assembles context from the Memory Service for LLM consumption, and writes each turn to it (MVP-065).
"""
from __future__ import annotations
from datetime import datetime, timezone
from typing import Any
from uuid import UUID
import structlog
from prometheus_client import Counter
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from solace_infrastructure.runtime.metrics import _metric

from .state_schema import (
    OrchestratorState,
    AgentType,
    AgentResult,
    ProcessingPhase,
)
from ..events import session_uuid
from ..infrastructure.clients import (
    AgentHttpClient,
    agent_client,
    fallback_reason,
    idempotency_key,
    invalid_settings,
    record_fallback,
)

logger = structlog.get_logger(__name__)

_MEMORY_SERVICE = "memory-service"
# The longest content that the memory service accepts; a longer one would be a 422 and the whole message lost.
MAX_STORED_CHARS = 10_000

MEMORY_WRITE_FAILURES = _metric(
    Counter,
    "solace_orchestrator_memory_write_failures_total",
    "Chat messages of a turn that could not be written to the memory service.",
    (),
)


class MemoryNodeSettings(BaseSettings):
    """Configuration for memory retrieval node."""
    token_budget: int = Field(default=8000, ge=1000, le=32000)
    include_safety_context: bool = Field(default=True)
    include_therapeutic_context: bool = Field(default=True)
    # The whole retrieval, which is one call. It runs before the supervisor asks the LLM about a crisis,
    # so it gets a small part of the turn's time (20 s).
    timeout_seconds: float = Field(default=3.0, ge=1.0, le=10.0)
    enable_retrieval: bool = Field(default=True)
    model_config = SettingsConfigDict(
        env_prefix="ORCHESTRATOR_MEMORY_NODE_",
        env_file=".env",
        extra="ignore"
    )


class MemoryRetrievalNode:
    """
    Memory retrieval node for context assembly.
    Fetches relevant context from Memory Service to enrich agent processing.
    """

    def __init__(self, settings: MemoryNodeSettings | None = None) -> None:
        self._settings = settings or MemoryNodeSettings()
        self._retrieval_count = 0

    async def process(self, state: OrchestratorState) -> dict[str, Any]:
        """
        Process state and retrieve memory context.
        This is the main LangGraph node function.

        Args:
            state: Current orchestrator state

        Returns:
            State updates dictionary
        """
        self._retrieval_count += 1
        
        user_id = state.get("user_id", "")
        session_id = state.get("session_id", "")
        current_message = state.get("current_message", "")

        logger.info(
            "memory_retrieval_processing",
            user_id=user_id,
            session_id=session_id,
            message_length=len(current_message),
        )

        if not self._settings.enable_retrieval:
            logger.info("memory_retrieval_disabled")
            return self._build_empty_context()

        try:
            result = await self._retrieve_context(
                user_id=user_id,
                session_id=session_id,
                current_message=current_message,
                idempotency_key=idempotency_key(state, "memory", "context"),
            )
            return self._build_state_update(result, success=True)
        except Exception as e:
            logger.error("memory_retrieval_error", error_type=type(e).__name__)
            return self._build_empty_context(error=e)

    async def _retrieve_context(
        self,
        user_id: str,
        session_id: str,
        current_message: str,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Retrieve context from Memory Service."""
        start_time = datetime.now(timezone.utc)

        try:
            user_uuid = UUID(user_id)
        except ValueError:
            raise ValueError("the user id is not a UUID") from None

        # Call Memory Service context assembly endpoint
        limit = self._settings.timeout_seconds
        try:
            response = await agent_client(_MEMORY_SERVICE).post_json(
                "/api/v1/memory/context",
                {
                    "user_id": str(user_uuid),
                    "session_id": str(session_uuid(str(session_id))),
                    "current_message": current_message,
                    "token_budget": self._settings.token_budget,
                    # The turns are stored under this id, so memory can tell this chat from the earlier ones (WS-15.F5).
                    "summarize_previous": True,
                },
                user_id=str(user_uuid),
                idempotency_key=idempotency_key,
                timeout_seconds=limit,
            )
        except TimeoutError:
            raise TimeoutError(f"Memory service gave no answer within {limit} s") from None

        elapsed_ms = (datetime.now(timezone.utc) - start_time).total_seconds() * 1000

        response.raise_for_status()
        data = response.json()

        logger.info(
            "memory_retrieval_complete",
            total_tokens=data.get("total_tokens", 0),
            retrieval_count=data.get("retrieval_count", 0),
            sources_count=len(data.get("sources_used", [])),
            elapsed_ms=elapsed_ms,
        )

        return data

    def _build_state_update(
        self,
        memory_data: dict[str, Any],
        success: bool,
    ) -> dict[str, Any]:
        """Build state update from memory retrieval results."""
        assembled_context = memory_data.get("assembled_context", "")
        total_tokens = memory_data.get("total_tokens", 0)
        sources_used = memory_data.get("sources_used", [])
        retrieval_count = memory_data.get("retrieval_count", 0)
        assembly_time_ms = memory_data.get("assembly_time_ms", 0)

        # Update conversation_context for backward compatibility
        conversation_context = assembled_context

        agent_result = AgentResult(
            agent_type=AgentType.MEMORY,  # Using AGGREGATOR as closest match
            success=success,
            confidence=0.9 if success else 0.0,
            processing_time_ms=assembly_time_ms,
            metadata={
                "phase": "memory_retrieval",
                "total_tokens": total_tokens,
                "sources_count": len(sources_used),
                "retrieval_count": retrieval_count,
                "sources_used": sources_used,
            },
        )

        logger.info(
            "memory_node_complete",
            context_length=len(assembled_context),
            tokens_used=total_tokens,
            sources_count=len(sources_used),
        )

        return {
            "conversation_context": conversation_context,
            "assembled_context": assembled_context,
            "memory_sources": sources_used,
            "memory_context": {
                "total_tokens": total_tokens,
                "retrieval_count": retrieval_count,
                "assembly_time_ms": assembly_time_ms,
                "token_breakdown": memory_data.get("token_breakdown", {}),
            },
            "processing_phase": ProcessingPhase.CONTEXT_LOADING.value,
            "agent_results": [agent_result.to_dict()],
        }

    @staticmethod
    def _build_empty_context(error: Exception | None = None) -> dict[str, Any]:
        """Build empty context when retrieval fails or is disabled. ``error`` is counted, and degrades the turn."""
        error_type = type(error).__name__ if error else None
        agent_result = AgentResult(
            agent_type=AgentType.MEMORY,
            success=False,
            confidence=0.0,
            metadata={
                "phase": "memory_retrieval",
                "fallback_mode": True,
                "error": error_type,
            },
        )

        logger.warning("memory_retrieval_fallback", error=error_type)

        return {
            **({"degraded": [record_fallback("memory", fallback_reason(error))]} if error else {}),
            "conversation_context": "",
            "assembled_context": "",
            "memory_sources": [],
            "memory_context": {
                "total_tokens": 0,
                "retrieval_count": 0,
                "assembly_time_ms": 0,
                "fallback_mode": True,
            },
            "processing_phase": ProcessingPhase.CONTEXT_LOADING.value,
            "agent_results": [agent_result.to_dict()],
        }

    def get_statistics(self) -> dict[str, Any]:
        """Get node statistics."""
        return {
            "total_retrievals": self._retrieval_count,
            "token_budget": self._settings.token_budget,
            "retrieval_enabled": self._settings.enable_retrieval,
        }


_shared_memory_node: MemoryRetrievalNode | None = None


def _get_memory_node() -> MemoryRetrievalNode:
    """Get or create a shared MemoryRetrievalNode singleton."""
    global _shared_memory_node
    if _shared_memory_node is None:
        _shared_memory_node = MemoryRetrievalNode()
    return _shared_memory_node


async def memory_retrieval_node(state: OrchestratorState) -> dict[str, Any]:
    """
    LangGraph node function for memory retrieval processing.

    It never fails the graph, not even with an invalid setting: the LLM is asked about a crisis only after it.

    Args:
        state: Current orchestrator state

    Returns:
        State updates dictionary
    """
    try:
        return await _get_memory_node().process(state)
    except Exception as e:
        logger.error("memory_node_failed", error_type=type(e).__name__, invalid_settings=invalid_settings(e))
        return MemoryRetrievalNode._build_empty_context(error=e)


class MemoryTurnWriter:
    """Writes what the user said, and what they were shown, to the memory service (IF-11)."""

    def __init__(self, client: AgentHttpClient) -> None:
        self._client = client

    async def record_turn(
        self,
        *,
        user_id: str,
        session_id: str,
        thread_id: str,
        turn_id: UUID,
        user_text: str,
        assistant_text: str,
    ) -> None:
        """
        Write the user's message, then the reply, each on its own. It never raises.

        A message that is not stored is counted and logged, by its role and the kind of failure only. Both are written
        on behalf of the user: nobody else may speak as them. An empty text is left out.
        """
        # run_turn has unbound the turn id by now; bound again, the calls carry it as X-Turn-ID.
        with structlog.contextvars.bound_contextvars(turn_id=str(turn_id)):
            for role, content in (("user", user_text), ("assistant", assistant_text)):
                if content:
                    await self._write(user_id, session_id, thread_id, turn_id, role, content)

    async def _write(
        self, user_id: str, session_id: str, thread_id: str, turn_id: UUID, role: str, content: str
    ) -> None:
        try:
            response = await self._client.post_json(
                "/api/v1/memory/session/message",
                {
                    "user_id": user_id,
                    "session_id": str(session_uuid(session_id)),
                    "role": role,
                    "content": content[:MAX_STORED_CHARS],
                    "metadata": {"turn_id": str(turn_id), "thread_id": thread_id},
                },
                user_id=user_id,
                idempotency_key=f"{turn_id}:memory:{role}",
            )
        except Exception as e:  # the type only: an exception can quote the message
            _write_failed(role, type(e).__name__)
            return
        if not response.is_success:
            _write_failed(role, f"HTTP {response.status_code}")


def _write_failed(role: str, error_type: str) -> None:
    MEMORY_WRITE_FAILURES.inc()
    logger.error("memory_write_failed", role=role, error_type=error_type)
