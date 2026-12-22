"""
Solace-AI Orchestrator Service - LangGraph Graph Builder.
Constructs the multi-agent state graph with nodes, edges, and checkpointing.
"""
from __future__ import annotations
import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Awaitable, Callable, Literal
import structlog
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver as InMemorySaver

try:
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    _POSTGRES_CHECKPOINT_AVAILABLE = True
except ImportError:
    _POSTGRES_CHECKPOINT_AVAILABLE = False

from .state_schema import (
    OrchestratorState,
    AgentType,
    ProcessingPhase,
    RiskLevel,
    AgentResult,
    MessageEntry,
    SafetyFlags,
    DIAGNOSIS_DIALOGUE_KEYS,
    build_turn_input,
)
from .supervisor import SupervisorAgent, SupervisorSettings, get_supervisor_llm_client
from .memory_node import memory_retrieval_node
from .aggregator import Aggregator, aggregator_node as _real_aggregator_node

logger = structlog.get_logger(__name__)


def _import_agent_nodes() -> dict[str, Any]:
    """Lazy import of agent node functions to avoid circular imports."""
    from ..agents.chat_agent import chat_agent_node as real_chat_agent_node
    from ..agents.diagnosis_agent import diagnosis_agent_node as real_diagnosis_agent_node
    from ..agents.therapy_agent import therapy_agent_node as real_therapy_agent_node
    from ..agents.personality_agent import personality_agent_node as real_personality_agent_node
    from ..agents.safety_agent import safety_agent_node as real_safety_agent_node
    from ..agents.assessment_agent import assessment_agent_node as real_assessment_agent_node
    from ..agents.emotion_agent import emotion_agent_node as real_emotion_agent_node
    return {
        "chat": real_chat_agent_node,
        "diagnosis": real_diagnosis_agent_node,
        "therapy": real_therapy_agent_node,
        "personality": real_personality_agent_node,
        "safety": real_safety_agent_node,
        "assessment": real_assessment_agent_node,
        "emotion": real_emotion_agent_node,
    }


class _CrisisResourceManager:
    """Local crisis resource manager for the orchestrator.

    Mirrors the safety service's CrisisResourceManager to avoid cross-service imports.
    Provides crisis hotline/resource information for inclusion in crisis responses.
    """

    _RESOURCES = [
        {"name": "Emergency Services", "contact": "911", "type": "phone", "available": "24/7"},
        {"name": "988 Suicide & Crisis Lifeline", "contact": "Call or text 988", "type": "phone", "available": "24/7"},
        {"name": "Crisis Text Line", "contact": "Text HOME to 741741", "type": "text", "available": "24/7"},
        {"name": "SAMHSA National Helpline", "contact": "1-800-662-4357", "type": "phone", "available": "24/7"},
        {"name": "Veterans Crisis Line", "contact": "988 (Press 1)", "type": "phone", "available": "24/7"},
        {"name": "Trevor Project (LGBTQ+)", "contact": "1-866-488-7386", "type": "phone", "available": "24/7"},
    ]

    def get_resources_for_level(self, crisis_level: str) -> list[dict[str, str]]:
        """Get appropriate resources for crisis level."""
        level = crisis_level.upper()
        if level == "CRITICAL":
            return self._RESOURCES  # All resources including 911
        if level == "HIGH":
            return self._RESOURCES[1:]  # Skip 911 for HIGH
        return self._RESOURCES[1:3]  # 988 + Crisis Text Line for lower levels


_crisis_resource_manager: _CrisisResourceManager | None = None


def _get_crisis_resource_manager() -> _CrisisResourceManager:
    """Get singleton crisis resource manager."""
    global _crisis_resource_manager
    if _crisis_resource_manager is None:
        _crisis_resource_manager = _CrisisResourceManager()
    return _crisis_resource_manager


class GraphBuilderSettings(BaseSettings):
    """Configuration for the graph builder."""
    enable_checkpointing: bool = Field(default=True)
    enable_safety_precheck: bool = Field(default=True)
    enable_safety_postcheck: bool = Field(default=True)
    enable_parallel_processing: bool = Field(default=True)
    max_iterations: int = Field(default=10, ge=1, le=50)
    safety_timeout_ms: int = Field(default=5000)
    agent_timeout_ms: int = Field(default=30000)
    # Use full Safety Service for precheck instead of local rule-based check
    use_safety_service_precheck: bool = Field(default=False)
    model_config = SettingsConfigDict(env_prefix="ORCHESTRATOR_GRAPH_", env_file=".env", extra="ignore")


from .state_schema import CRISIS_KEYWORDS, HIGH_RISK_KEYWORDS


def _word_boundary_match(keyword: str, text: str) -> bool:
    """Check if keyword appears in text with word boundaries to avoid false positives.

    Uses regex word boundaries so that e.g. 'harm' does not match 'pharmacy'
    and 'kill' does not match 'skill'.
    """
    import re
    return bool(re.search(rf'\b{re.escape(keyword)}\b', text, re.IGNORECASE))


def safety_precheck_node(state: OrchestratorState) -> dict[str, Any]:
    """Safety pre-check node - analyzes input for crisis indicators."""
    message = state.get("current_message", "")
    logger.info("safety_precheck_processing", message_length=len(message))
    crisis_keywords = CRISIS_KEYWORDS
    high_risk_keywords = HIGH_RISK_KEYWORDS
    message_lower = message.lower()
    triggered = [kw for kw in crisis_keywords if _word_boundary_match(kw, message_lower)]
    high_risk_matches = [kw for kw in high_risk_keywords if _word_boundary_match(kw, message_lower)]
    crisis_detected = len(triggered) > 0
    risk_level = RiskLevel.CRITICAL if (crisis_detected and high_risk_matches) else (RiskLevel.HIGH if crisis_detected else (RiskLevel.LOW if any(kw in message_lower for kw in ["depressed", "anxious", "hopeless"]) else RiskLevel.NONE))
    safety_flags = SafetyFlags(risk_level=risk_level, crisis_detected=crisis_detected, crisis_type="suicidal_ideation" if crisis_detected else None, requires_escalation=risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL), monitoring_level="intensive" if crisis_detected else "standard", triggered_keywords=triggered, last_assessment_at=datetime.now(timezone.utc))
    agent_result = AgentResult(agent_type=AgentType.SAFETY, success=True, confidence=0.9 if crisis_detected else 0.7, metadata={"triggered_keywords": triggered, "phase": "precheck"})
    logger.info("safety_precheck_complete", risk_level=risk_level.value, crisis_detected=crisis_detected, triggered_count=len(triggered))
    return {"safety_flags": safety_flags.to_dict(), "processing_phase": ProcessingPhase.SAFETY_PRECHECK.value, "agent_results": [agent_result.to_dict()]}


def crisis_handler_node(state: OrchestratorState) -> dict[str, Any]:
    """Crisis handler node - generates immediate safety response with crisis resources."""
    safety_flags = state.get("safety_flags", {})
    risk_level = str(safety_flags.get("risk_level", "NONE")).upper()
    logger.warning("crisis_handler_activated", risk_level=risk_level)

    # Get crisis resources from the resource manager
    resource_manager = _get_crisis_resource_manager()
    resources = resource_manager.get_resources_for_level(risk_level)

    # Build resource text from dynamic resources
    resource_lines = "\n".join(
        f"- **{r['name']}**: {r['contact']} ({r['available']})"
        for r in resources
    )

    crisis_response = (
        "I'm really concerned about what you're sharing. "
        "Your safety is the most important thing right now.\n\n"
        "Please reach out for immediate support:\n"
        f"{resource_lines}\n\n"
        "I'm here with you, and I want you to know that these feelings "
        "can get better with the right support. Would you like to talk "
        "about what's been happening?"
    )

    response_msg = MessageEntry.assistant_message(
        content=crisis_response,
        metadata={
            "is_crisis_response": True,
            "risk_level": risk_level,
            "resources_provided": len(resources),
        },
    )
    agent_result = AgentResult(
        agent_type=AgentType.SAFETY,
        success=True,
        response_content=crisis_response,
        confidence=1.0,
        metadata={
            "is_crisis_response": True,
            "resources": resources,
        },
    )
    return {
        "final_response": crisis_response,
        "messages": [response_msg.to_dict()],
        "safety_flags": {**safety_flags, "safety_resources_shown": True},
        "processing_phase": ProcessingPhase.CRISIS_HANDLING.value,
        "agent_results": [agent_result.to_dict()],
    }


def aggregator_node(state: OrchestratorState) -> dict[str, Any]:
    """Aggregator node — delegates to the real Aggregator with priority-based ranking.

    Uses the full ``Aggregator`` class from ``aggregator.py`` which provides
    ``ResponseRanker`` (priority + confidence scoring) and ``ResponseMerger``
    (strategy-based content merging) instead of naively picking the last
    response in the list.
    """
    return _real_aggregator_node(state)


# Replacement phrases for harmful content detected in safety post-check.
_HARMFUL_REPLACEMENTS: dict[str, str] = {
    "you should": "you might consider",
    "just do it": "take it one step at a time",
    "give up": "take a break and revisit this later",
    "no point": "it may not feel like it right now, but there is hope",
}


def safety_postcheck_node(state: OrchestratorState) -> dict[str, Any]:
    """Safety post-check node - validates and *filters* the final response.

    If harmful patterns are detected, the response text is rewritten using
    safe replacement phrases before being returned to the user.

    Crisis responses are never filtered — they contain validated hotline
    numbers and safety instructions that must be preserved verbatim.
    """
    import re

    final_response = state.get("final_response", "")
    logger.info("safety_postcheck_processing", response_length=len(final_response))

    # Bypass filtering for crisis responses to preserve hotline instructions
    safety_flags = state.get("safety_flags", {})
    processing_phase = state.get("processing_phase", "")
    is_crisis_response = (
        safety_flags.get("crisis_detected", False)
        or processing_phase == ProcessingPhase.CRISIS_HANDLING.value
        or safety_flags.get("safety_resources_shown", False)
    )

    if is_crisis_response:
        logger.info("safety_postcheck_crisis_bypass", reason="crisis response preserved")
        return {
            "final_response": final_response,
            "processing_phase": ProcessingPhase.COMPLETED.value,
            "agent_results": [
                AgentResult(
                    agent_type=AgentType.SAFETY,
                    success=True,
                    confidence=1.0,
                    metadata={"phase": "postcheck", "filtered": False, "crisis_bypass": True},
                ).to_dict()
            ],
        }

    filtered_response = final_response
    needs_filtering = False

    for harmful, safe_replacement in _HARMFUL_REPLACEMENTS.items():
        # Case-insensitive replacement using word boundaries
        pattern = re.compile(rf'\b{re.escape(harmful)}\b', re.IGNORECASE)
        if pattern.search(filtered_response):
            needs_filtering = True
            filtered_response = pattern.sub(safe_replacement, filtered_response)

    if needs_filtering:
        logger.warning(
            "safety_postcheck_filtering_applied",
            original_length=len(final_response),
            filtered_length=len(filtered_response),
        )

    return {
        "final_response": filtered_response,
        "processing_phase": ProcessingPhase.COMPLETED.value,
        "agent_results": [
            AgentResult(
                agent_type=AgentType.SAFETY,
                success=True,
                confidence=0.9,
                metadata={"phase": "postcheck", "filtered": needs_filtering},
            ).to_dict()
        ],
    }


def route_after_safety(state: OrchestratorState) -> Literal["crisis_handler", "memory_retrieval"]:
    """Route based on safety pre-check results."""
    safety_flags = state.get("safety_flags", {})
    crisis_detected = safety_flags.get("crisis_detected", False)
    risk_level = str(safety_flags.get("risk_level", "NONE")).upper()
    requires_escalation = safety_flags.get("requires_escalation", False)

    route_to_crisis = crisis_detected or risk_level in ("HIGH", "CRITICAL") or requires_escalation
    destination = "crisis_handler" if route_to_crisis else "memory_retrieval"

    logger.info(
        "routing_decision",
        destination=destination,
        crisis_detected=crisis_detected,
        risk_level=risk_level,
        requires_escalation=requires_escalation,
    )
    return destination


def route_to_agents(state: OrchestratorState) -> list[str]:
    """Route to selected agents for parallel processing."""
    selected_agents = state.get("selected_agents", [])
    if not selected_agents:
        return ["chat_agent"]
    agent_node_map = {
        "safety": "safety_agent",
        "chat": "chat_agent",
        "diagnosis": "diagnosis_agent",
        "therapy": "therapy_agent",
        "personality": "personality_agent",
        "assessment": "assessment_agent",
        "emotion": "emotion_agent",
    }
    nodes = []
    for agent in selected_agents:
        node_name = agent_node_map.get(agent, "chat_agent")
        if node_name not in nodes:
            nodes.append(node_name)
    return nodes if nodes else ["chat_agent"]


def route_after_safety_agent(state: OrchestratorState) -> Literal["crisis_handler", "aggregator"]:
    """Route based on safety agent assessment results.

    If the safety agent detects HIGH or CRITICAL risk, route to crisis handler.
    Otherwise, continue to aggregation.
    """
    safety_flags = state.get("safety_flags", {})
    crisis_detected = safety_flags.get("crisis_detected", False)
    risk_level = str(safety_flags.get("risk_level", "NONE")).upper()
    requires_escalation = safety_flags.get("requires_escalation", False)

    route_to_crisis = crisis_detected or risk_level in ("HIGH", "CRITICAL") or requires_escalation
    destination = "crisis_handler" if route_to_crisis else "aggregator"

    logger.info(
        "safety_agent_routing_decision",
        destination=destination,
        crisis_detected=crisis_detected,
        risk_level=risk_level,
        requires_escalation=requires_escalation,
    )
    return destination


def style_applicator_node(state: OrchestratorState) -> dict[str, Any]:
    """Style applicator node - applies personality-driven style to aggregated response."""
    response = state.get("final_response", "")
    personality_style = state.get("personality_style", {})
    if not response or not personality_style:
        return {"styled_response": response}

    warmth = personality_style.get("warmth", 0.7)

    styled = response
    if warmth > 0.7 and not any(w in styled.lower() for w in ["i hear", "i understand", "that sounds"]):
        styled = "I appreciate you sharing that. " + styled

    logger.info("style_applicator_complete", has_personality=bool(personality_style))
    return {
        "styled_response": styled,
        "final_response": styled,
        "processing_phase": ProcessingPhase.RESPONSE_GENERATION.value,
    }


def _with_diagnosis_dialogue(
    node: Callable[[OrchestratorState], Awaitable[dict[str, Any]]],
) -> Callable[[OrchestratorState], Awaitable[dict[str, Any]]]:
    """Carry the diagnosis phase and symptoms from one diagnosis turn of a thread to the next.

    The agent reads and writes them in ``metadata``, which belongs to one turn. A turn that writes
    neither (a fallback) leaves the dialogue as it was.
    """
    async def diagnosis_node(state: OrchestratorState) -> dict[str, Any]:
        dialogue = state.get("diagnosis_dialogue") or {}
        update = await node({**state, "metadata": {**dialogue, **state.get("metadata", {})}})
        written = {k: v for k, v in update.get("metadata", {}).items() if k in DIAGNOSIS_DIALOGUE_KEYS}
        return {**update, "diagnosis_dialogue": {**dialogue, **written}} if written else update

    return diagnosis_node


@dataclass
class _ThreadLock:
    """A thread's lock and the number of turns that hold it or wait for it."""
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    users: int = 0


class OrchestratorGraphBuilder:
    """
    Builds the LangGraph state machine for multi-agent orchestration.
    Configures nodes, edges, and checkpointing for the orchestrator.
    """

    def __init__(
        self,
        settings: GraphBuilderSettings | None = None,
        postgres_connection_string: str | None = None,
    ) -> None:
        self._settings = settings or GraphBuilderSettings()
        self._supervisor_settings = SupervisorSettings()
        self._postgres_conn_str = postgres_connection_string
        self._checkpointer = self._create_checkpointer()
        self._graph = None
        self._compiled = None
        self._thread_locks: dict[str, _ThreadLock] = {}

    def _create_checkpointer(self) -> Any:
        """Create appropriate checkpointer based on configuration."""
        if not self._settings.enable_checkpointing:
            return None
        if self._postgres_conn_str and _POSTGRES_CHECKPOINT_AVAILABLE:
            logger.info("using_postgres_checkpointer")
            return AsyncPostgresSaver.from_conn_string(self._postgres_conn_str)
        if self._postgres_conn_str and not _POSTGRES_CHECKPOINT_AVAILABLE:
            logger.warning(
                "postgres_checkpointer_unavailable",
                msg="langgraph-checkpoint-postgres not installed, falling back to in-memory",
            )
        import os
        if os.environ.get("ENVIRONMENT", "development").lower() == "production":
            logger.warning(
                "in_memory_checkpointer_in_production",
                msg="InMemorySaver loses state on restart. Install langgraph-checkpoint-postgres for durable checkpointing.",
            )
        return InMemorySaver()

    def build(self) -> StateGraph:
        """
        Build the orchestrator state graph.

        Returns:
            Configured StateGraph instance
        """
        use_safety_service = self._settings.use_safety_service_precheck
        logger.info(
            "building_orchestrator_graph",
            checkpointing=self._settings.enable_checkpointing,
            use_safety_service_precheck=use_safety_service,
        )
        agent_nodes = _import_agent_nodes()
        builder = StateGraph(OrchestratorState)
        # Safety precheck: use full Safety Service or local rule-based check
        if use_safety_service:
            builder.add_node("safety_precheck", agent_nodes["safety"])
        else:
            builder.add_node("safety_precheck", safety_precheck_node)
        builder.add_node("memory_retrieval", memory_retrieval_node)
        builder.add_node(
            "supervisor",
            SupervisorAgent(
                self._supervisor_settings,
                llm_client=get_supervisor_llm_client(),
            ).process,
        )
        builder.add_node("crisis_handler", crisis_handler_node)
        # Agent nodes: real service HTTP clients
        builder.add_node("chat_agent", agent_nodes["chat"])
        builder.add_node("diagnosis_agent", _with_diagnosis_dialogue(agent_nodes["diagnosis"]))
        builder.add_node("therapy_agent", agent_nodes["therapy"])
        builder.add_node("personality_agent", agent_nodes["personality"])
        builder.add_node("safety_agent", agent_nodes["safety"])
        builder.add_node("assessment_agent", agent_nodes["assessment"])
        builder.add_node("emotion_agent", agent_nodes["emotion"])
        builder.add_node("aggregator", aggregator_node)
        builder.add_node("style_applicator", style_applicator_node)
        builder.add_node("safety_postcheck", safety_postcheck_node)
        # Edges
        builder.add_edge(START, "safety_precheck")
        builder.add_conditional_edges("safety_precheck", route_after_safety, ["crisis_handler", "memory_retrieval"])
        builder.add_edge("memory_retrieval", "supervisor")
        builder.add_edge("crisis_handler", "safety_postcheck")
        builder.add_conditional_edges("supervisor", route_to_agents, ["chat_agent", "diagnosis_agent", "therapy_agent", "personality_agent", "safety_agent", "assessment_agent", "emotion_agent"])
        builder.add_edge("chat_agent", "aggregator")
        builder.add_edge("diagnosis_agent", "aggregator")
        builder.add_edge("therapy_agent", "aggregator")
        builder.add_edge("personality_agent", "aggregator")
        builder.add_edge("assessment_agent", "aggregator")
        builder.add_edge("emotion_agent", "aggregator")
        # Safety agent has conditional routing: crisis -> crisis_handler, otherwise -> aggregator
        builder.add_conditional_edges("safety_agent", route_after_safety_agent, ["crisis_handler", "aggregator"])
        builder.add_edge("aggregator", "style_applicator")
        builder.add_edge("style_applicator", "safety_postcheck")
        builder.add_edge("safety_postcheck", END)
        self._graph = builder
        logger.info("orchestrator_graph_built", node_count=14)
        return builder

    def compile(self) -> Any:
        """
        Compile the graph with checkpointer.

        Returns:
            Compiled graph ready for execution
        """
        if self._graph is None:
            self.build()
        self._compiled = self._graph.compile(checkpointer=self._checkpointer)
        logger.info("orchestrator_graph_compiled", checkpointing_enabled=self._checkpointer is not None)
        return self._compiled

    def get_compiled_graph(self) -> Any:
        """Get the compiled graph, building if necessary."""
        if self._compiled is None:
            self.compile()
        return self._compiled

    def get_checkpointer(self) -> Any:
        """Get the checkpointer instance (InMemorySaver or AsyncPostgresSaver)."""
        return self._checkpointer

    @asynccontextmanager
    async def _thread_lock(self, thread_id: str) -> AsyncIterator[None]:
        """Hold ``thread_id`` for one turn. Not reentrant, and per process.

        The entry is dropped when its last user leaves. ``lock.locked()`` cannot decide that: it reads
        False while a released lock's waiter is still waking up, and a new turn would then get a second lock.
        """
        entry = self._thread_locks.setdefault(thread_id, _ThreadLock())
        entry.users += 1
        try:
            async with entry.lock:
                yield
        finally:
            entry.users -= 1
            if entry.users == 0:
                del self._thread_locks[thread_id]

    async def invoke(self, state: OrchestratorState, thread_id: str | None = None) -> OrchestratorState:
        """
        Run one turn of the graph. Turns on the same thread run one at a time.

        Args:
            state: Initial orchestrator state
            thread_id: Optional thread ID for checkpointing

        Returns:
            Final orchestrator state
        """
        graph = self.get_compiled_graph()
        thread_id = thread_id or state.get("thread_id", "default")
        config = {"configurable": {"thread_id": thread_id}}
        async with self._thread_lock(thread_id):
            result = await graph.ainvoke(build_turn_input(state), config=config)
        # Outside the lock: a slow publish must not hold back the thread's next message.
        await self._maybe_emit_crisis_event(result)
        return result

    async def _maybe_emit_crisis_event(self, result: OrchestratorState) -> None:
        """M1-gate R2 (P0): emit a crisis event when the graph flags a crisis so the
        notification service alerts an on-call clinician.

        On the default chat path (``use_safety_service_precheck=False``) the safety
        service is never called, so without this the orchestrator shows the user
        crisis resources but no clinician is ever notified — the escalation pipeline
        is unreachable via the primary ingress. Published to the EventBus, the
        KafkaEventBridge forwards it onto ``safety.crisis.detected``.
        """
        flags = result.get("safety_flags", {}) or {}
        if not flags.get("crisis_detected"):
            return
        try:
            from uuid import UUID, uuid4
            from ..events import EventFactory, get_event_bus
            user_id = result.get("user_id")
            session_id = result.get("session_id")
            event = EventFactory.crisis_detected(
                session_id=UUID(str(session_id)) if session_id else uuid4(),
                user_id=UUID(str(user_id)) if user_id else uuid4(),
                risk_level=str(flags.get("risk_level", "HIGH")),
                crisis_type=flags.get("crisis_type"),
            )
            await get_event_bus().publish(event)
            logger.info("orchestrator_crisis_event_emitted", risk_level=str(flags.get("risk_level")))
        except Exception as e:
            # Never let escalation-emit failure crash the user-facing crisis response.
            logger.error("crisis_event_emit_failed", error=str(e))

    def invoke_sync(self, state: OrchestratorState, thread_id: str | None = None) -> OrchestratorState:
        """
        Synchronously invoke the graph.

        Args:
            state: Initial orchestrator state
            thread_id: Optional thread ID for checkpointing

        Returns:
            Final orchestrator state
        """
        graph = self.get_compiled_graph()
        config = {"configurable": {"thread_id": thread_id or state.get("thread_id", "default")}}
        result = graph.invoke(state, config=config)
        return result
