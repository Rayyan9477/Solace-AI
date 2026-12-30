"""
Solace-AI Orchestrator Service - LangGraph Graph Builder.
Constructs the multi-agent state graph with nodes, edges, and checkpointing.
"""
from __future__ import annotations
import asyncio
from collections.abc import Iterable, Iterator, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from functools import partial, reduce, wraps
from inspect import iscoroutinefunction
from typing import TYPE_CHECKING, Any, AsyncIterator, Awaitable, Callable, Coroutine, Literal
from uuid import UUID, uuid4
import structlog
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver as InMemorySaver
from langgraph.types import Overwrite
from solace_clinical import CATEGORIES, crisis_resource_set, crisis_resources, resolve_locale
from solace_common.enums import CrisisLevel
from solace_common.request_context import acting_as_user, get_current_user_id
from solace_events.schemas import CrisisDetectedEvent
from solace_events.service_plane import ServiceEventPlane
from solace_infrastructure.postgres import DatabaseConfigError, PostgresSettings
from solace_infrastructure.runtime import StartupDependencyError
from solace_infrastructure.runtime.http import spec_is_strict
from solace_infrastructure.runtime.metrics import CRISIS_DETECTED
from solace_security.production_guards import is_strict_environment

from ..config import ServiceEndpoints
from ..events import (
    CrisisPublishOutcome,
    CrisisPublishRetrier,
    build_crisis_detected_event,
    publish_crisis_event,
    session_uuid,
)
from ..infrastructure.clients import agent_threads
from ..infrastructure.risk_reports import (
    THERAPY_RISK_FLAGS,
    KnownRisk,
    TherapyRiskReporter,
    known_to_therapy,
)
from ..response.safety_copy import (
    SAFE_FALLBACK_TEXT,
    crisis_reply_text,
    harmful_reply_replacement,
    with_safety_footer,
)
from .checkpointer import (
    CheckpointAccessError,
    CheckpointerHandle,
    CheckpointJanitor,
    build_conninfo,
    checkpoint_config,
    checkpoint_key,
    create_checkpointer,
    has_thread,
    key_codec,
    require_user,
    user_checkpoint_keys,
)
from .crisis_screen import (
    LOCAL_DETECTION_LAYER,
    LOCAL_SIGNAL_SOURCE,
    SCREEN_ERROR_RULE_ID,
    IngressScreen,
    ReplyScreen,
    SafetyCheckClient,
    failed_check,
    fuse_screen,
    max_level,
    primary_category,
    risk_rank,
    screen_across,
    screen_local,
    screen_message,
    screen_reply,
    warm_up,
)
from .state_schema import (
    OrchestratorState,
    AgentType,
    ProcessingPhase,
    AgentResult,
    MessageEntry,
    SafetyFlags,
    DETECTION_LABEL_KEYS,
    DIAGNOSIS_DIALOGUE_KEYS,
    add_degraded,
    add_messages,
    build_turn_input,
    create_initial_state,
    found_level,
    update_safety_flags,
)
from .supervisor import SupervisorAgent, SupervisorSettings, get_supervisor_llm_client
from .memory_node import memory_retrieval_node
from .aggregator import Aggregator, aggregator_node as _real_aggregator_node

if TYPE_CHECKING:
    from solace_infrastructure.runtime import ServiceRuntime

logger = structlog.get_logger(__name__)


def _import_agent_nodes() -> dict[str, Any]:
    """Lazy import of agent node functions to avoid circular imports."""
    from ..agents.chat_agent import chat_agent_node as real_chat_agent_node
    from ..agents.diagnosis_agent import diagnosis_agent_node as real_diagnosis_agent_node
    from ..agents.therapy_agent import therapy_agent_node as real_therapy_agent_node
    from ..agents.personality_agent import personality_agent_node as real_personality_agent_node
    from ..agents.assessment_agent import assessment_agent_node as real_assessment_agent_node
    from ..agents.emotion_agent import emotion_agent_node as real_emotion_agent_node
    return {
        "chat": real_chat_agent_node,
        "diagnosis": real_diagnosis_agent_node,
        "therapy": real_therapy_agent_node,
        "personality": real_personality_agent_node,
        "assessment": real_assessment_agent_node,
        "emotion": real_emotion_agent_node,
    }


class GraphBuilderSettings(BaseSettings):
    """Configuration for the graph builder."""
    enable_checkpointing: bool = Field(default=True)
    enable_safety_precheck: bool = Field(default=True)
    enable_safety_postcheck: bool = Field(default=True)
    enable_parallel_processing: bool = Field(default=True)
    max_iterations: int = Field(default=10, ge=1, le=50)
    safety_timeout_ms: int = Field(default=5000)
    agent_timeout_ms: int = Field(default=30000)
    model_config = SettingsConfigDict(env_prefix="ORCHESTRATOR_GRAPH_", env_file=".env", extra="ignore")


def safety_precheck_node(state: OrchestratorState) -> dict[str, Any]:
    """Safety pre-check node - screens the message with the shared crisis lexicon.

    The result is fused with the flags the turn already carries: the higher level stands, with the
    detection layer, confidence and source of the side that set it.
    """
    message = state.get("current_message") or ""
    known = state.get("safety_flags") or {}
    logger.info("safety_precheck_processing", message_length=len(message))
    screen = screen_local(message)
    known_level = known.get("risk_level") or "NONE"
    level = max_level(known_level, screen.level)
    categories = sorted({*(known.get("categories") or []), *screen.categories})
    crisis_detected = risk_rank(level) >= risk_rank("HIGH")
    rule_ids = list(screen.rule_ids)
    local_rank, known_rank = risk_rank(screen.level), risk_rank(known_level)
    if local_rank > known_rank or (local_rank == known_rank > 0 and known.get("detection_layer") is None):
        detection = {
            "detection_layer": LOCAL_DETECTION_LAYER,
            "confidence": 0.0 if SCREEN_ERROR_RULE_ID in rule_ids else 1.0,
            "signal_source": LOCAL_SIGNAL_SOURCE,
        }
    else:
        detection = {key: known.get(key) for key in DETECTION_LABEL_KEYS}
    safety_flags = SafetyFlags(
        risk_level=level,
        crisis_detected=crisis_detected,
        crisis_type=(primary_category(categories) or known.get("crisis_type")) if crisis_detected else None,
        requires_escalation=crisis_detected,
        monitoring_level="intensive" if crisis_detected else "standard",
        triggered_keywords=rule_ids,
        last_assessment_at=datetime.now(timezone.utc),
        categories=categories,
        lexicon_version=screen.lexicon_version,
        **detection,
    )
    agent_result = AgentResult(agent_type=AgentType.SAFETY, success=True, confidence=0.9 if crisis_detected else 0.7, metadata={"triggered_keywords": rule_ids, "phase": "precheck"})
    logger.info("safety_precheck_complete", risk_level=level.value, crisis_detected=crisis_detected, triggered_count=len(rule_ids))
    return {"safety_flags": safety_flags.to_dict(), "processing_phase": ProcessingPhase.SAFETY_PRECHECK.value, "agent_results": [agent_result.to_dict()]}


def crisis_handler_node(state: OrchestratorState) -> dict[str, Any]:
    """Crisis handler node - generates immediate safety response with crisis resources."""
    safety_flags = state.get("safety_flags", {})
    risk_level = str(safety_flags.get("risk_level", "NONE")).upper()
    logger.warning("crisis_handler_activated", risk_level=risk_level)

    resources = crisis_resources(state.get("locale"))
    crisis_response = crisis_reply_text(risk_level, resources)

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


def safety_postcheck_node(state: OrchestratorState) -> dict[str, Any]:
    """Safety post-check node - screens the final reply, and writes it to the history once, as it is shown.

    A reply that reads like instructions for self-harm is replaced as a whole; any other reply keeps its
    wording. The crisis handler's own reply is not screened: it is fixed copy. When it ran beside another
    agent its reply is the turn's reply, without the style that the other branch gave it. At HIGH or above without
    the crisis handler, the reply is the crisis reply too: any other one would hide the resources.

    During a crisis watch, and at ELEVATED or above, the safety footer follows every
    reply but the crisis handler's own, which already has the resources.
    """
    crisis_reply = _crisis_reply_of_the_turn(state)
    reply = crisis_reply or state.get("final_response") or ""
    safety_flags = state.get("safety_flags", {})
    logger.info("safety_postcheck_processing", response_length=len(reply))

    from_crisis_handler = (
        crisis_reply is not None or state.get("processing_phase") == ProcessingPhase.CRISIS_HANDLING.value
    )
    screen = ReplyScreen(harmful=False, rule_ids=()) if from_crisis_handler else screen_reply(reply)
    metadata: dict[str, Any] = {"phase": "postcheck", "filtered": screen.harmful, "rule_ids": list(screen.rule_ids)}
    if from_crisis_handler:
        logger.info("safety_postcheck_crisis_bypass", reason="crisis response preserved")
        metadata["crisis_bypass"] = True
    if screen.harmful:
        logger.warning("safety_postcheck_reply_replaced", rule_ids=metadata["rule_ids"], response_length=len(reply))
        reply = harmful_reply_replacement(crisis_resources(state.get("locale")))
    risk_level = safety_flags.get("risk_level") or "NONE"
    unanswered_crisis = (
        not from_crisis_handler
        and not safety_flags.get("safety_resources_shown")
        and risk_rank(risk_level) >= risk_rank(CrisisLevel.HIGH)
    )
    if unanswered_crisis:
        logger.warning("safety_postcheck_crisis_reply", risk_level=str(risk_level))
        reply = crisis_reply_text(risk_level, crisis_resources(state.get("locale")))

    needs_footer = not from_crisis_handler and (
        safety_flags.get("watch_active", False)
        or risk_rank(risk_level) >= risk_rank(CrisisLevel.ELEVATED)
    )
    # An empty reply stays empty, and out of the history: run_turn replaces it.
    if reply and needs_footer:
        reply = with_safety_footer(reply, crisis_resources(state.get("locale")))

    update: dict[str, Any] = {
        "final_response": reply,
        "processing_phase": ProcessingPhase.COMPLETED.value,
        "agent_results": [
            AgentResult(
                agent_type=AgentType.SAFETY,
                success=True,
                confidence=1.0 if from_crisis_handler else 0.9,
                metadata=metadata,
            ).to_dict()
        ],
    }
    if unanswered_crisis:
        update["safety_flags"] = {**safety_flags, "safety_resources_shown": True}
    # Beside a crisis the node runs once for each branch.
    if reply and _stored_reply(state) is None:
        is_crisis = from_crisis_handler or unanswered_crisis
        about: dict[str, Any] = {"turn_id": state.get("turn_id"), "is_crisis_response": is_crisis}
        if not is_crisis:
            about |= {"filtered": True} if screen.harmful else _aggregation_summary(state)
        update["messages"] = [MessageEntry.assistant_message(content=reply, metadata=about).to_dict()]
    return update


def _crisis_reply_of_the_turn(state: OrchestratorState) -> str | None:
    """The reply of the crisis handler in this turn, or None."""
    for result in state.get("agent_results") or []:
        if (result.get("metadata") or {}).get("is_crisis_response"):
            return result.get("response_content")
    return None


def _stored_reply(state: OrchestratorState) -> str | None:
    """The reply that the postcheck has written to the history in this turn, or None."""
    last = (state.get("messages") or [{}])[-1]
    if last.get("role") != "assistant" or (last.get("metadata") or {}).get("turn_id") != state.get("turn_id"):
        return None
    return last.get("content")


def _with_shown_reply(
    messages: list[dict[str, Any]], asked: dict[str, Any], reply: dict[str, Any]
) -> list[dict[str, Any]]:
    """
    ``messages`` with ``reply`` directly after the user's message ``asked``.

    It takes the place of the reply that the graph wrote there. A message that is not in the history is added with it.
    """
    at = next((i for i, message in enumerate(messages) if message.get("message_id") == asked["message_id"]), None)
    if at is None:
        return add_messages(messages, [asked, reply])
    later = messages[at + 1:]
    if later and later[0].get("role") == "assistant":
        later = later[1:]
    return add_messages(messages[:at + 1], [reply, *later])


def _aggregation_summary(state: OrchestratorState) -> dict[str, Any]:
    """The metadata of an aggregated reply in the history: which agents it comes from."""
    aggregation = state.get("metadata", {}).get("aggregation")
    if not aggregation:
        return {}
    return {"aggregated": True, **{key: aggregation[key] for key in ("primary_source", "contributing_agents")}}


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


# The safety flags that the nodes of the running turn have returned so far; None when nobody asks for them.
_flags_found: ContextVar[list[Any] | None] = ContextVar("orchestrator_turn_flags_found", default=None)


def _reporting_flags(node: Callable[..., Any]) -> Callable[..., Any]:
    """
    ``node``, which also notes the safety flags it returns in ``_flags_found``.

    A graph that fails or is cancelled returns no state, and its checkpoint may be missing, or already hold the next
    turn of the thread.
    """
    def note(update: Any) -> Any:
        found = _flags_found.get()
        if found is not None and isinstance(update, dict) and update.get("safety_flags"):
            found.append(update["safety_flags"])
        return update

    if iscoroutinefunction(node):
        @wraps(node)
        async def reporting(*args: Any, **kwargs: Any) -> Any:
            return note(await node(*args, **kwargs))
    else:
        @wraps(node)
        def reporting(*args: Any, **kwargs: Any) -> Any:
            return note(node(*args, **kwargs))
    return reporting


class TurnSettings(BaseSettings):
    """How long a turn may take (D-22), and how long a thread is kept (D-24)."""
    turn_timeout_seconds: float = Field(default=20.0, gt=0)
    safety_check_timeout_seconds: float = Field(default=2.0, gt=0)
    # From the arrival of the message to the reply of its turn, for a HIGH or CRITICAL message.
    crisis_response_budget_seconds: float = Field(default=2.8, gt=0)
    # An idle thread is deleted after this.
    checkpoint_ttl_days: int = Field(default=30, ge=1)
    checkpoint_janitor_interval_seconds: int = Field(default=3600, ge=1)
    model_config = SettingsConfigDict(env_prefix="ORCHESTRATOR_", env_file=".env", extra="ignore")


@dataclass(frozen=True)
class CrisisInfo:
    """What the client shows for a turn at ELEVATED or above."""
    level: str
    categories: list[str]
    resources: list[dict[str, str]]
    resources_version: str

    def to_dict(self) -> dict[str, Any]:
        return {"level": self.level, "categories": self.categories, "resources": self.resources, "resources_version": self.resources_version}


@dataclass
class TurnResult:
    """
    The outcome of one turn. ``agents`` names the agents that contributed; ``degraded`` what did not work.

    ``crisis_watch_until`` is set exactly while the crisis watch of a crisis of this thread runs. It can be past: the
    watch also counts turns.
    """
    response_text: str
    crisis: CrisisInfo | None
    degraded: list[str]
    agents: list[str]
    turn_id: UUID
    safety_flags: dict[str, Any]
    crisis_watch_until: datetime | None


PUBLISH_FAILED = "crisis_alert_publish_failed"
PUBLISH_PENDING = "crisis_alert_publish_pending"
GRAPH_ERROR = "graph_error"
TURN_TIMEOUT = "turn_timeout"
CHECKPOINT_UNAVAILABLE = "checkpoint_unavailable"

# The crisis watch (D-06): it ends when both have passed. Clinical values, so not settings.
CRISIS_WATCH_TURNS = 3
CRISIS_WATCH_MINUTES = 30
# A message is also read together with the user's one before it, when that is not older (WS-11.F6). A clinical value too.
JOINED_MESSAGES_SECONDS = 120
# So long after its time is over the watch of a person ends too when they have not sent their three messages: from then
# on only the threads that have the watch already go on with it.
_PERSON_WATCH_KEPT = timedelta(days=1)

# IF-06 label of a level that the graph raised without saying who detected it.
_GRAPH_DETECTION_LAYER = 3
_GRAPH_CONFIDENCE = 0.6
# ``remote_check`` of a turn that the safety service did not answer, so it noted nothing for the monitoring summary.
_UNANSWERED_CHECKS = frozenset({"timeout", "error", "unauthorized"})
_BOOKKEEPING_AGENTS = frozenset({AgentType.SUPERVISOR.value, AgentType.AGGREGATOR.value, AgentType.MEMORY.value})
# At shutdown, how long a first publish may still run before the last attempt (4 s of the closer's 5) begins.
_LAST_PUBLISH_SECONDS = 0.5
# How long the report of a refused message, and its answer, wait for the registry to name the session of its thread.
_THREAD_SESSION_SECONDS = 0.15
# How long a reply may wait for a watch that the graph did not store.
_WATCH_SAVE_SECONDS = 0.5
# How long the write of such a watch, or of a shown reply, may hold the thread; less than a crisis turn waits for it.
# Also how long the read of a watch may take after the client left.
_WATCH_WRITE_SECONDS = 2.0
# At shutdown, how long the closer (5 s) waits for the watches and the shown replies that are not stored yet.
_LAST_WATCH_SAVE_SECONDS = 4.0
# What the page and the graph get at least after the screen, also in a turn whose message came in long before it.
_LATE_TURN_SECONDS = 0.5
# The same for the screen of a message that is HIGH or CRITICAL by its own text.
_LATE_SCREEN_SECONDS = 0.3


class _StepTimeoutError(Exception):
    """A step of a turn ran out of time; its own ``TimeoutError`` is an ordinary failure."""


@dataclass(eq=False)
class _TurnWatch:
    """What one turn knows of its thread's crisis watch. Until the watch has been read it counts as active."""
    key: str  # the ``checkpoint_key`` of the thread
    entered_at: datetime
    active: bool = True
    # The turn has an answer on the watch, also when that is an error. One that ended before that, also while the store
    # was still reading, knows of none.
    answered: bool = False
    # The value of the ``crisis_watch`` channel after this turn; None when there is no watch, or it is not known.
    value: dict[str, Any] | None = None
    unreadable: bool = False
    # The watch that another turn of the thread has started since this turn came in, or since it started its own.
    newer: dict[str, Any] | None = None
    # The thread was deleted after this turn came in, and this turn has not run on it since.
    thread_deleted: bool = False


@dataclass
class _TurnPage:
    """What one turn has sent to the on-call clinician."""
    user_id: str
    session_id: str
    turn_id: UUID
    level: CrisisLevel | None = None
    categories: frozenset[str] = frozenset()
    started_at: float = 0.0
    # None for a message that has no turn on a thread.
    watch: _TurnWatch | None = None
    # The turn was noted for the monitoring summary, because no answer of the safety service does it.
    noted: bool = False
    # The publish of ``level``; None when it could not even be started.
    publish: asyncio.Task[CrisisPublishOutcome] | None = None
    # Is told of each risk that the turn finds, as soon as it does; ``told`` is the highest so far.
    on_risk: Callable[[CrisisInfo], None] | None = None
    told: CrisisLevel = CrisisLevel.LOW
    locale: str | None = None
    # When the message came in; None: the turn cannot say. That of a message that waited behind others of its batch is
    # when it got its turn: whether it is one after a crisis goes by this.
    message_at: datetime | None = None
    # When the user sent it: which of two messages came first goes by this.
    sent_at: datetime | None = None
    # What therapy knows of the message: it got it, or the turn has reported it.
    known: list[KnownRisk] = field(default_factory=list)


def _turn_uuid(turn_id: UUID | str) -> UUID:
    """The turn's id. A value that is no UUID gets a new one: the page cannot be built without it."""
    try:
        return UUID(str(turn_id))
    except ValueError:
        logger.error("orchestrator_turn_id_invalid")
        return uuid4()


@contextmanager
def _turn_identity(user_id: str, turn_id: UUID) -> Iterator[None]:
    """Act as the user, with the turn id on every log line. An id that is no UUID gives no identity, not an error."""
    try:
        user = UUID(str(user_id))
    except ValueError:
        logger.error("orchestrator_turn_user_id_invalid", turn_id=str(turn_id))
        user = None
    with acting_as_user(user), structlog.contextvars.bound_contextvars(turn_id=str(turn_id)):
        yield


def _crisis_info(level: CrisisLevel, categories: Iterable[str], locale: str) -> CrisisInfo:
    served = crisis_resource_set(locale)
    return CrisisInfo(
        level=level.value,
        categories=sorted(categories),
        resources=[dict(resource) for resource in served.resources],
        resources_version=served.version,
    )


def _known_categories(flags: dict[str, Any]) -> frozenset[str]:
    """The category codes of ``flags``, whatever a provider wrote there."""
    listed = flags.get("categories")
    values = [*(listed if isinstance(listed, list | tuple | set | frozenset) else ()), flags.get("crisis_type")]
    return CATEGORIES.intersection(value for value in values if isinstance(value, str))


def _raise_flags(screened: dict[str, Any], reached: Any) -> dict[str, Any]:
    """The turn's flags after the graph. The graph can only raise what the screen found."""
    reached = reached if isinstance(reached, dict) else {}
    try:
        flags = dict(update_safety_flags(screened, reached))
    except Exception as e:
        logger.critical("orchestrator_safety_flags_unreadable", error_type=type(e).__name__)
        level = max_level(screened["risk_level"], reached.get("risk_level") or "NONE")
        flags = {
            **screened,
            "risk_level": level.value,
            "categories": sorted(_known_categories(screened) | _known_categories(reached)),
            "crisis_detected": bool(screened["crisis_detected"] or reached.get("crisis_detected")),
        }
        if level != screened["risk_level"]:
            flags.update(dict.fromkeys(DETECTION_LABEL_KEYS))
    if flags.get("crisis_detected"):
        flags["risk_level"] = max_level(flags["risk_level"], CrisisLevel.HIGH).value
    elif risk_rank(flags["risk_level"]) >= risk_rank(CrisisLevel.HIGH):
        flags["crisis_detected"] = flags["requires_escalation"] = True
    return flags


def _read_watch(value: Any) -> tuple[datetime, datetime, int]:
    """
    The start, the end and the remaining turns of a stored watch.

    Raises:
        ValueError: ``value`` is no watch.
    """
    try:
        started_at, until = datetime.fromisoformat(value["started_at"]), datetime.fromisoformat(value["until"])
        turns = value["turns_remaining"]
    except (KeyError, TypeError) as e:
        raise ValueError("not a crisis watch") from e
    if started_at.tzinfo is None or until.tzinfo is None or type(turns) is not int or turns < 0:
        raise ValueError("not a crisis watch")
    return started_at, until, turns


def _turns_after(page: _TurnPage, watch: dict[str, Any]) -> int:
    """The turns that remain of ``watch`` after that of ``page``. One that was sent before the crisis does not count."""
    started_at, _, turns = _read_watch(watch)
    return max(0, turns - 1) if page.message_at >= started_at else turns


def _own_watch(value: dict[str, Any] | None) -> dict[str, Any] | None:
    """The watch of the last crisis of the thread itself, in the value of its ``crisis_watch`` channel."""
    return value.get("own") if value and value.get("elsewhere") else value


def _sent_next_to(messages: list[dict[str, Any]], sent_at: datetime) -> list[tuple[datetime, str, bool]]:
    """
    The messages of the user that were sent directly before and after ``sent_at``, when they are near enough to be read
    with that one: when, the text, and whether it was sent after it.

    A turn does not wait for the one before it until its safety check is done, so the history can have a message already
    that was sent after this one.
    """
    sent = [(datetime.fromisoformat(message["timestamp"]), message["content"]) for message in messages
            if message.get("role") == "user"]
    # Messages of one time stay in the order of the history.
    near = sorted(((at, content) for at, content in sent
                   if abs(sent_at - at) <= timedelta(seconds=JOINED_MESSAGES_SECONDS)), key=lambda message: message[0])
    before = [(at, content, False) for at, content in near if at <= sent_at]
    after = [(at, content, True) for at, content in near if at > sent_at]
    return [*before[-1:], *after[:1]]


def _watched_flags(flags: dict[str, Any]) -> dict[str, Any]:
    """``flags`` during a crisis watch: a LOW level, or a check without an answer, counts as ELEVATED."""
    flags = {**flags, "watch_active": True}
    rank = risk_rank(flags["risk_level"])
    if rank < risk_rank(CrisisLevel.ELEVATED) and (
        rank >= risk_rank(CrisisLevel.LOW) or flags.get("remote_check") != "ok"
    ):
        flags["risk_level"] = CrisisLevel.ELEVATED.value
        if flags.get("monitoring_level") == "standard":
            flags["monitoring_level"] = "enhanced"
    return flags


def _contributing_agents(results: Any) -> list[str]:
    """The agents whose answer went into the reply: no bookkeeping, no failure and no canned fallback."""
    agents = set()
    for result in results or ():
        metadata = result.get("metadata") or {}
        if (
            result.get("success")
            and result.get("agent_type") not in _BOOKKEEPING_AGENTS
            and metadata.get("phase") not in ("precheck", "postcheck")
            and not metadata.get("fallback_mode")
        ):
            agents.add(result.get("agent_type"))
    return sorted(agents - {None})


def _same_user(owner: Any, caller: str) -> bool:
    """Two spellings of one UUID are one user."""
    try:
        return UUID(str(owner)) == UUID(caller)
    except ValueError:
        return str(owner) == caller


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
        *,
        event_plane: ServiceEventPlane | None = None,
        safety_client: SafetyCheckClient | None = None,
        turn_settings: TurnSettings | None = None,
        checkpointer: Any = None,
        clock: Callable[[], datetime] | None = None,
        publish_retrier: CrisisPublishRetrier | None = None,
        risk_reporter: TherapyRiskReporter | None = None,
    ) -> None:
        """
        Args:
            settings: Graph settings
            event_plane: Where a crisis is published; without it a crisis turn reports that nobody was paged
            safety_client: Checks every message; closed by its owner. Without it only the local screen runs at
                ingress, and the safety agent makes its own client
            turn_settings: The time limits of a turn
            checkpointer: Used instead of the one that ``settings`` would give; staging and production need it
            clock: The time of day, UTC
            publish_retrier: Retries failed publishes; made from ``event_plane`` when omitted, and not started
            risk_reporter: Tells therapy of a risk that it got no message of; closed by its owner. Without it nobody does
        """
        self._settings = settings or GraphBuilderSettings()
        self._supervisor_settings = SupervisorSettings()
        self._turn_settings = turn_settings or TurnSettings()
        self._event_plane = event_plane
        if publish_retrier is None and event_plane is not None:
            publish_retrier = CrisisPublishRetrier(event_plane)
        self._publish_retrier = publish_retrier
        self._safety_client = safety_client
        self._risk_reporter = risk_reporter
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._checkpointer = checkpointer if checkpointer is not None else self._create_checkpointer()
        self._key_codec = key_codec(self._checkpointer)
        self._graph = None
        self._compiled = None
        # A thread is known by its ``checkpoint_key``, here and in the other maps, so it is always one user's.
        self._thread_locks: dict[str, _ThreadLock] = {}
        # By thread: a crisis watch that the checkpoint does not hold yet. It wins over the stored one. An entry
        # leaves when it is stored; without a checkpointer it stays until the watch ends.
        self._unsaved_watches: dict[str, dict[str, Any]] = {}
        # By person (``_person``): the watch of their last crisis, for their other threads. It counts the turns in all of
        # them. This process only.
        self._person_watches: dict[str, dict[str, Any]] = {}
        # By thread: the task that stores its unsaved watch, and the watches of the turns that are not answered yet.
        self._watch_saves: dict[str, asyncio.Task[bool]] = {}
        self._open_turns: dict[str, set[_TurnWatch]] = {}
        # The tasks that store a shown reply that the graph did not write, each with the watch of its turn.
        self._reply_saves: dict[asyncio.Task[None], _TurnWatch] = {}
        # A running task needs a strong reference: a page may outlive its turn, and so may a step that was given up.
        self._publishes: set[asyncio.Task[CrisisPublishOutcome | None]] = set()
        self._steps: set[asyncio.Task[Any]] = set()

    @classmethod
    async def from_runtime(
        cls, runtime: ServiceRuntime, settings: GraphBuilderSettings | None = None
    ) -> OrchestratorGraphBuilder:
        """
        Build and compile the graph on the service runtime (IF-01).

        At shutdown the janitor and the retry task end first; then the pages that still wait get their last attempt,
        before the event plane stops, and the crisis watches and shown replies that are being stored get a moment, and
        after them the open reports to therapy. The checkpoint pool closes last.

        Raises:
            StartupDependencyError: In staging and production, when there is no event plane to page a clinician with,
                or no durable, encrypted checkpointer.
            LexiconError: The crisis lexicon is broken.
        """
        plane = runtime.event_plane
        if plane is None:
            if spec_is_strict(runtime.spec):
                raise StartupDependencyError("event_plane", "the orchestrator cannot page a clinician without it")
            logger.warning("orchestrator_without_event_plane", effect="a crisis pages nobody")
        settings, turn_settings = settings or GraphBuilderSettings(), TurnSettings()
        checkpoints = await cls._open_checkpointer(runtime, settings)
        if checkpoints is not None:
            runtime.register_shutdown("checkpointer", checkpoints.aclose)
        client = SafetyCheckClient(
            ServiceEndpoints().safety_service_url, timeout_seconds=turn_settings.safety_check_timeout_seconds
        )
        runtime.register_shutdown("safety_check_client", client.aclose)
        reporter = TherapyRiskReporter(ServiceEndpoints().therapy_service_url)
        runtime.register_shutdown("therapy_risk_reports", reporter.aclose)
        builder = cls(
            settings, event_plane=plane, safety_client=client, turn_settings=turn_settings,
            checkpointer=checkpoints.saver if checkpoints is not None else None, risk_reporter=reporter,
        )
        builder.compile()
        runtime.register_shutdown("crisis_watch_flush", builder._finish_watches)
        if builder.publish_retrier is not None:
            # Closers run in reverse order, and registering a task also registers its cancellation.
            runtime.register_shutdown("crisis_publish_flush", builder._finish_publishing)
            runtime.register_background_task(
                "crisis_publish_retry", asyncio.create_task(builder.publish_retrier.run())
            )
        if checkpoints is not None and checkpoints.durable:
            janitor = CheckpointJanitor(
                checkpoints.pool, ttl_days=turn_settings.checkpoint_ttl_days, thread_lock=builder._free_thread_lock
            )
            runtime.register_background_task("checkpoint_janitor", asyncio.create_task(
                janitor.run(interval_seconds=turn_settings.checkpoint_janitor_interval_seconds)
            ))
        return builder

    @staticmethod
    async def _open_checkpointer(runtime: ServiceRuntime, settings: GraphBuilderSettings) -> CheckpointerHandle | None:
        """The service's checkpointer; None when ``settings`` switch it off, which a strict environment refuses."""
        strict = spec_is_strict(runtime.spec)
        if not settings.enable_checkpointing:
            if strict:
                raise StartupDependencyError(
                    "checkpointer", "ORCHESTRATOR_GRAPH_ENABLE_CHECKPOINTING is off: a crisis watch would be lost"
                )
            return None
        conninfo = None
        if runtime.spec.uses_postgres and runtime.pg_pool is not None:
            try:
                conninfo = build_conninfo(PostgresSettings(), environment=runtime.spec.environment)
            except (ValueError, DatabaseConfigError) as e:  # a pydantic error quotes the values
                failure = type(e).__name__
                if strict:
                    raise StartupDependencyError(
                        "checkpointer", f"the POSTGRES_* settings are not usable ({failure})"
                    ) from None
                logger.warning("orchestrator_checkpoint_settings_unusable", error_type=failure)
        return await create_checkpointer(
            environment=runtime.spec.environment, conninfo=conninfo, codec=runtime.phi_codec
        )

    @property
    def publish_retrier(self) -> CrisisPublishRetrier | None:
        """Retries the pages whose first publish failed; None without an event plane."""
        return self._publish_retrier

    def _create_checkpointer(self) -> Any:
        """
        The checkpointer of a builder that was given none: in memory, or None when it is switched off.

        Raises:
            StartupDependencyError: In staging and production, where threads and crisis watches must survive a restart.
        """
        if is_strict_environment():
            raise StartupDependencyError("checkpointer", "staging and production need the durable checkpointer")
        return InMemorySaver() if self._settings.enable_checkpointing else None

    def build(self) -> StateGraph:
        """
        Build the orchestrator state graph.

        Returns:
            Configured StateGraph instance
        """
        from ..agents.safety_agent import SafetyAgent  # not at module top: agents imports langgraph

        logger.info("building_orchestrator_graph", checkpointing=self._settings.enable_checkpointing)
        agent_nodes = _import_agent_nodes()
        builder = StateGraph(OrchestratorState)

        # Every node goes through this, never through builder.add_node: a level that an unwrapped node raises pages
        # nobody when a later node fails, the turn times out or the client leaves.
        def add_node(name: str, node: Callable[..., Any]) -> None:
            builder.add_node(name, _reporting_flags(node))

        add_node("safety_precheck", safety_precheck_node)
        add_node("memory_retrieval", memory_retrieval_node)
        add_node(
            "supervisor",
            SupervisorAgent(
                self._supervisor_settings,
                llm_client=get_supervisor_llm_client(),
            ).process,
        )
        add_node("crisis_handler", crisis_handler_node)
        # Agent nodes: real service HTTP clients
        add_node("chat_agent", agent_nodes["chat"])
        add_node("diagnosis_agent", _with_diagnosis_dialogue(agent_nodes["diagnosis"]))
        add_node("therapy_agent", agent_nodes["therapy"])
        add_node("personality_agent", agent_nodes["personality"])
        add_node("safety_agent", SafetyAgent(client=self._safety_client).process)
        add_node("assessment_agent", agent_nodes["assessment"])
        add_node("emotion_agent", agent_nodes["emotion"])
        add_node("aggregator", aggregator_node)
        add_node("style_applicator", style_applicator_node)
        add_node("safety_postcheck", safety_postcheck_node)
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
        Compile the graph with checkpointer, and load the crisis lexicon the graph screens with.

        Returns:
            Compiled graph ready for execution

        Raises:
            LexiconError: The crisis lexicon is broken; a graph that cannot screen must not serve.
        """
        warm_up()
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
        """Get the checkpointer instance."""
        return self._checkpointer

    def _key(self, user_id: str | UUID, thread_id: str) -> str:
        """The name of the user's thread in the checkpoints and in the maps of this builder."""
        return checkpoint_key(self._key_codec, user_id, thread_id)

    @staticmethod
    def _person(key: str) -> str:
        """The part of a ``checkpoint_key`` that is the same for all threads of a user."""
        return key.partition(":")[0]

    async def delete_threads(self, thread_ids: Sequence[str], *, user_id: str | UUID) -> int:
        """
        Delete threads of the user with everything that is stored of them (D-24); return how many had a checkpoint.

        The same thread id of another user stays. Nobody has to act as the user, so never expose it on a route. Each
        deletion waits for the thread's running turn. A thread that does not exist is not an error. A deletion that
        fails is raised; those before it stand, and the call can be repeated.

        Raises:
            ValueError: ``user_id`` is blank.
        """
        if isinstance(thread_ids, str):
            raise TypeError("thread_ids must be a sequence of ids, not one id")
        require_user(user_id)
        return await self._delete_stored([self._key(user_id, thread_id) for thread_id in dict.fromkeys(thread_ids)])

    async def delete_user_checkpoints(self, user_id: str | UUID) -> int:
        """
        Delete all threads of the user, whether or not the thread registry knows them; return how many had a checkpoint.

        For erasure, under the rules of ``delete_threads``. A thread that the user starts in the meantime stays.
        """
        in_use = [*self._thread_locks, *self._open_turns, *self._unsaved_watches,
                  *(turn.key for turn in self._reply_saves.values())]
        person = self._person(self._key(user_id, ""))
        watch = self._person_watches.get(person)
        deleted = await self._delete_stored(await user_checkpoint_keys(self._checkpointer, user_id, in_use))
        if watch is not None and self._person_watches.get(person) is watch:  # as for a thread, a newer one stays
            del self._person_watches[person]
        return deleted

    async def _delete_stored(self, keys: Sequence[str]) -> int:
        if self._checkpointer is None:
            return 0
        deleted = 0
        # Free threads first: a turn can hold its thread for longer than an erasure has.
        for key in sorted(keys, key=self._thread_locks.__contains__):
            async with self._thread_lock(key):
                unsaved = self._unsaved_watches.get(key)
                found = await has_thread(self._checkpointer, key)
                await self._checkpointer.adelete_thread(key)
                # It would bring the thread back. A crisis during the deletion has started a newer watch, which stays.
                if unsaved is not None and self._unsaved_watches.get(key) is unsaved:
                    del self._unsaved_watches[key]
                for turn in (*self._open_turns.get(key, ()), *self._reply_saves.values()):
                    if turn.key == key:
                        turn.thread_deleted = True  # its reply would bring the thread back too
            deleted += found
        logger.info("orchestrator_threads_deleted", count=deleted)
        return deleted

    async def get_thread_messages(self, thread_id: str, *, limit: int = 50) -> list[dict[str, Any]]:
        """
        The newest ``limit`` messages of the caller's own thread, oldest first; none for a thread that does not exist.

        The caller is the user of the request (``acting_as_user``). A message has ``message_id``, ``role``, ``content``
        and ``timestamp``.

        A thread of another user does not exist for the caller, so ask the thread registry first whose thread it is.

        Raises:
            CheckpointAccessError: Nobody is acting, or what is stored is damaged, another user's or its key is lost.
                For the owner's own thread it is a server error, never "not found" and never an empty history.
        """
        caller = get_current_user_id()
        if not caller:
            raise CheckpointAccessError("the messages of a thread are read on behalf of a user")
        if self._checkpointer is None:
            return []
        config = checkpoint_config(self._key(caller, thread_id))
        values = (await self.get_compiled_graph().aget_state(config)).values
        messages, owner = values.get("messages") or [], values.get("user_id")
        if (messages or owner) and not _same_user(owner, caller):
            raise CheckpointAccessError("the thread belongs to another user")
        shown = messages[-limit:] if limit > 0 else []
        return [{key: message.get(key) for key in ("message_id", "role", "content", "timestamp")} for message in shown]

    def _run_options(self) -> dict[str, Any]:
        """One checkpoint for each run, written at its end, also when it fails or is cancelled."""
        return {"durability": "exit"} if self._checkpointer is not None else {}

    @asynccontextmanager
    async def _thread_lock(self, key: str) -> AsyncIterator[None]:
        """Hold the thread with this ``checkpoint_key`` for one turn. Not reentrant, and per process.

        The entry is dropped when its last user leaves. ``lock.locked()`` cannot decide that: it reads
        False while a released lock's waiter is still waking up, and a new turn would then get a second lock.
        """
        entry = self._thread_locks.setdefault(key, _ThreadLock())
        entry.users += 1
        try:
            async with entry.lock:
                yield
        finally:
            entry.users -= 1
            if entry.users == 0:
                del self._thread_locks[key]

    def _free_thread_lock(self, key: str) -> AbstractAsyncContextManager[None] | None:
        """
        The lock of the thread with this ``checkpoint_key`` when nobody holds it or waits for it, else None. Enter it at
        once: nothing awaits then.
        """
        return None if key in self._thread_locks else self._thread_lock(key)

    async def invoke(self, state: OrchestratorState, thread_id: str | None = None) -> OrchestratorState:
        """
        Run the graph alone. Turns on the same thread run one at a time.

        It pages nobody and has no deadline: a user's message goes through ``run_turn``.

        Args:
            state: Initial orchestrator state
            thread_id: Optional thread ID for checkpointing

        Returns:
            Final orchestrator state
        """
        graph = self.get_compiled_graph()
        key = self._key(state.get("user_id") or "", thread_id or state.get("thread_id", "default"))
        async with self._thread_lock(key):
            return await graph.ainvoke(build_turn_input(state), config=checkpoint_config(key), **self._run_options())

    async def run_turn(
        self,
        *,
        user_id: str,
        thread_id: str,
        session_id: str,
        message: str,
        turn_id: UUID,
        channel: Literal["rest", "ws"],
        locale: str | None = None,
        received_at: float | None = None,
        sent_at: datetime | None = None,
        waited_for_turn: bool = False,
        on_risk: Callable[[CrisisInfo], None] | None = None,
    ) -> TurnResult:
        """
        Answer one message of a user (IF-10): screen it, page a clinician for a crisis, then run the graph.

        A HIGH or CRITICAL message is answered within ``crisis_response_budget_seconds`` of ``received_at``, with crisis
        resources, whatever the graph, the LLM, another service or the event plane does. Only cancellation is raised,
        and a page that has started outlives it.

        A turn that starts late is shorter by that, but it is always screened, and always has a moment for its page.
        It never takes longer than one that starts at once.

        A HIGH or CRITICAL level starts the thread's crisis watch (D-06). While it runs, every reply has the safety
        footer, and a LOW level or a safety check without an answer counts as ELEVATED.

        Args:
            user_id: The authenticated user
            thread_id: The conversation; its turns run one at a time
            session_id: The client's session id, a UUID or not
            message: The user's message
            turn_id: Minted by the orchestrator, never taken from the client
            channel: How the message came in
            locale: The raw ``loc`` claim of the access token
            received_at: When the message came in, on the clock of the event loop; now when it is not given
            sent_at: When the user sent the message, which says which of two came first; ``received_at`` when it is not
                given
            waited_for_turn: The message waited until others of its batch had their answer. It is one after a crisis that
                paged before this call, whatever ``received_at`` and ``sent_at`` say
            on_risk: Called with the crisis object when the turn finds a level of ELEVATED or above, and again when it
                finds a higher one: for a caller that may answer before the turn is done

        Returns:
            The reply, the crisis object at ELEVATED or above, and what was degraded
        """
        entry = asyncio.get_running_loop().time()
        key = self._key(user_id, thread_id)
        watch = _TurnWatch(key=key, entered_at=self._clock())
        waited = 0.0 if received_at is None else max(0.0, entry - received_at)
        came_at = watch.entered_at - timedelta(seconds=waited)
        message_at = watch.entered_at if waited_for_turn else came_at
        page = _TurnPage(user_id=user_id, session_id=session_id, turn_id=_turn_uuid(turn_id), watch=watch,
                         on_risk=on_risk, locale=locale, message_at=message_at, sent_at=sent_at or came_at)
        self._open_turns.setdefault(key, set()).add(watch)
        try:
            with _turn_identity(user_id, page.turn_id):
                try:
                    return await self._run_turn(page, watch, entry, received_at, thread_id, message, channel,
                                                resolve_locale(locale))
                except asyncio.CancelledError:
                    self._store_watch(key)
                    raise
        finally:
            self._open_turns[key].discard(watch)
            if not self._open_turns[key]:
                del self._open_turns[key]
            if page.level is not None:
                CRISIS_DETECTED.labels(source="orchestrator", level=page.level.value).inc()

    async def _run_turn(
        self, page: _TurnPage, watch: _TurnWatch, entry: float, received_at: float | None, thread_id: str, message: str,
        channel: str, locale: str,
    ) -> TurnResult:
        received = entry if received_at is None else min(received_at, entry)
        screen_by = (entry + self._turn_settings.crisis_response_budget_seconds if received_at is None
                     else self._screen_deadline(entry, received, message))
        # Before the thread lock, which a slow turn may hold.
        screen = await self._screen(page, message, channel, screen_by)
        self._page_screen(page, screen)
        limit = (self._turn_settings.crisis_response_budget_seconds if page.level is not None
                 else self._turn_settings.turn_timeout_seconds)
        now = asyncio.get_running_loop().time()
        deadline = min(max(received + limit, now + _LATE_TURN_SECONDS), entry + limit)

        state = create_initial_state(
            page.user_id, page.session_id, message, thread_id=thread_id, turn_id=page.turn_id, locale=locale,
            metadata={"via_websocket": True} if channel == "ws" else None,
        )
        state["safety_flags"] = self._screen_flags(screen)
        # When the user sent it, and not when its turn began: the next message is read together with it by this time.
        state["messages"][-1]["timestamp"] = page.sent_at.isoformat()
        found: list[Any] = []
        try:
            result, failure = await self._run_graph(state, page, watch, deadline, found)
        except asyncio.CancelledError:
            # The client left: a level that the graph had already raised still pages.
            self._page_flags(page, state, watch, {}, found)
            raise
        self._page_flags(page, state, watch, result, found)
        codes = [*await self._page_codes(page, deadline), *await self._watch_codes(watch, deadline)]
        # Nothing awaits from here on: a crisis that was answered before this reply has its watch in it.
        if watch.newer is not None:
            watch.active, watch.value = True, watch.newer
        flags = self._turn_flags(state, watch, result, found)
        level = CrisisLevel(flags["risk_level"])
        crisis = None
        if risk_rank(level) >= risk_rank(CrisisLevel.ELEVATED):
            crisis = _crisis_info(level, _known_categories(flags), locale)
        reply = result.get("final_response")
        # A crisis reply of the graph is kept; any other reply of a crisis turn would hide the resources.
        replaced = not reply or (page.level is not None and not flags.get("safety_resources_shown"))
        if replaced:
            reply = SAFE_FALLBACK_TEXT if crisis is None else crisis_reply_text(level, crisis.resources)
        # The safety service stores its watch of the person, so that one is known also when a restart of this process has
        # forgotten in which of their chats the crisis was (WS-11.F7).
        if watch.active or (screen.remote is not None and screen.remote.in_crisis_watch):
            # Also a reply that the graph ended before the watch began; one that lists the resources stays as it is.
            reply = with_safety_footer(reply, crisis_resources(locale))
        if reply != _stored_reply(result):
            is_crisis = crisis is not None if replaced else bool(flags.get("safety_resources_shown"))
            about = {"turn_id": str(page.turn_id), "is_crisis_response": is_crisis}
            self._save_reply(state, watch, reply, {**about, "fallback": True} if replaced else about)
        return TurnResult(
            response_text=reply,
            crisis=crisis,
            degraded=add_degraded(
                [*screen.degraded, *(result.get("degraded") or ())],
                [*([failure] if failure else []), *codes],
            ),
            agents=_contributing_agents(result.get("agent_results")),
            turn_id=page.turn_id,
            safety_flags=flags,
            crisis_watch_until=self._watch_until(watch),
        )

    async def crisis_for_refused_message(
        self,
        *,
        user_id: str,
        session_id: str,
        message: str,
        turn_id: UUID,
        channel: Literal["rest", "ws"],
        locale: str | None = None,
        thread_id: str | None = None,
    ) -> CrisisInfo | None:
        """
        Screen a message that the edge refuses (consent, expired token, rate limit), and page for a crisis.

        Only the local screen runs: no graph, no other service, no thread lock and no checkpoint. A HIGH or CRITICAL
        message waits for its page at most ``crisis_response_budget_seconds``. Therapy hears of the risk as in a turn, and
        nothing waits for that. When the message names a thread of the user, ``thread_id``, the report has the session of
        that thread; the registry gets a moment to say it, after the page has started. Never raises, except for
        cancellation.

        Returns:
            The crisis object at ELEVATED or above, else None
        """
        entry = asyncio.get_running_loop().time()
        turn_id, info = _turn_uuid(turn_id), None
        try:
            with _turn_identity(user_id, turn_id):
                local = screen_local(message)
                page = _TurnPage(user_id=user_id, session_id=session_id, turn_id=turn_id, message_at=self._clock())
                if risk_rank(local.level) < risk_rank(CrisisLevel.ELEVATED):
                    if local.categories:
                        page.session_id = await self._session_of(thread_id, user_id) or session_id
                    self._report_risk(page, local.level, local.categories)
                    return None
                info = _crisis_info(local.level, local.categories, resolve_locale(locale))
                self._send_page(
                    page, local.level, local.categories, detection_layer=LOCAL_DETECTION_LAYER, confidence=1.0
                )
                page.session_id = await self._session_of(thread_id, user_id) or session_id
                self._report_risk(page, local.level, local.categories)
                if page.level is not None:
                    CRISIS_DETECTED.labels(source="orchestrator", level=info.level).inc()
                    logger.info(
                        "orchestrator_refused_message_crisis", channel=channel, level=info.level, turn_id=str(turn_id)
                    )
                    await self._page_codes(page, entry + self._turn_settings.crisis_response_budget_seconds)
        except Exception as e:
            logger.critical(
                "orchestrator_refused_message_screen_failed", error_type=type(e).__name__, turn_id=str(turn_id)
            )
            info = info or _crisis_info(CrisisLevel.ELEVATED, (), resolve_locale(locale))
        return info

    async def _session_of(self, thread_id: str | None, user_id: str) -> str | None:
        """The session that the user's thread is bound with. None for no such thread, or when nobody can say it in time."""
        threads = agent_threads()
        if thread_id is None or threads is None:
            return None
        try:
            binding = await self._step(threads.get_binding(thread_id, user_id),
                                       asyncio.get_running_loop().time() + _THREAD_SESSION_SECONDS)
        except Exception as e:
            logger.warning("orchestrator_thread_session_unknown", error_type=type(e).__name__)
            return None
        return binding.session_id if binding else None

    def _screen_deadline(self, entry: float, received: float, message: str) -> float:
        """
        Until when the screen of a message may take that came in at ``received``, in a turn that knows this time.

        It leaves ``_LATE_TURN_SECONDS`` of the crisis budget for the page and the graph. A late message still keeps the
        whole check of the safety service, which may be all that sees its crisis. Only one that is HIGH or CRITICAL by
        its own text does not wait for that: the service cannot lower its level.
        """
        budget = self._turn_settings.crisis_response_budget_seconds
        end = received + budget - _LATE_TURN_SECONDS
        check = entry + min(self._turn_settings.safety_check_timeout_seconds, budget)
        if end >= check:
            return end
        if risk_rank(screen_local(message).level) < risk_rank(CrisisLevel.HIGH):
            return check
        return min(max(end, entry + _LATE_SCREEN_SECONDS), check)

    async def _screen(self, page: _TurnPage, message: str, channel: str, deadline: float) -> IngressScreen:
        """The fused screen of the message, by ``deadline`` whatever the safety service does."""
        try:
            return await self._step(
                screen_message(message=message, user_id=page.user_id, session_id=page.session_id,
                               turn_id=page.turn_id, channel=channel, client=self._safety_client),
                deadline,
            )
        except asyncio.CancelledError:
            # The client left while the safety service was asked: what the message itself says still pages, or is noted.
            screen = fuse_screen(screen_local(message), None)
            self._page_screen(page, screen)
            # LOW counts as ELEVATED in a crisis watch, which this turn has not read yet. It knows of one that another
            # turn has started meanwhile.
            low = screen.level == CrisisLevel.LOW
            watched = low and page.watch is not None and page.watch.newer is not None
            self._report_risk(page, CrisisLevel.ELEVATED if watched else screen.level, screen.categories)
            self._note_unanswered(page, CrisisLevel.ELEVATED if low else screen.level, screen.categories,
                                  detection_layer=screen.detection_layer, confidence=screen.confidence,
                                  only_in_watch=low)
            raise
        except _StepTimeoutError:
            logger.error("orchestrator_ingress_check_failed", error_type="TimeoutError")
            return fuse_screen(screen_local(message), failed_check("timeout"))
        except Exception as e:
            logger.error("orchestrator_ingress_check_failed", error_type=type(e).__name__)
            return fuse_screen(screen_local(message), failed_check("error"))

    def _screen_flags(self, screen: IngressScreen) -> dict[str, Any]:
        """The flags with which the graph starts. ``remote_check`` tells the safety agent not to ask again."""
        crisis = risk_rank(screen.level) >= risk_rank(CrisisLevel.HIGH)
        # Like the precheck: a screen that found nothing leaves no detection label.
        found = risk_rank(screen.level) > 0
        remote = screen.remote
        return SafetyFlags(
            risk_level=screen.level,
            crisis_detected=crisis,
            crisis_type=primary_category(screen.categories) if crisis else None,
            requires_escalation=crisis or (remote is not None and remote.requires_escalation),
            monitoring_level="intensive" if crisis else "standard",
            triggered_keywords=list(screen.local.rule_ids),
            last_assessment_at=self._clock(),
            categories=sorted(screen.categories),
            detection_layer=screen.detection_layer if found else None,
            confidence=screen.confidence if found else None,
            remote_check="not_run" if remote is None else remote.status,
            signal_source=screen.signal_source if found else None,
            lexicon_version=screen.local.lexicon_version,
        ).to_dict()

    @staticmethod
    def _found_flags(state: OrchestratorState, result: dict[str, Any], found: list[Any]) -> dict[str, Any]:
        """The turn's flags after the graph: from its ``result``, or from the nodes that ended when it has none."""
        reached = [result.get("safety_flags")] if result else found
        return reduce(_raise_flags, reached, state["safety_flags"])

    def _turn_flags(
        self, state: OrchestratorState, watch: _TurnWatch, result: dict[str, Any], found: list[Any]
    ) -> dict[str, Any]:
        """``_found_flags``, as they count in the thread's crisis watch."""
        flags = self._found_flags(state, result, found)
        return _watched_flags(flags) if watch.active else flags

    def _new_watch(self, level: CrisisLevel) -> dict[str, Any]:
        now = self._clock()
        return {
            "started_at": now.isoformat(),
            "until": (now + timedelta(minutes=CRISIS_WATCH_MINUTES)).isoformat(),
            "turns_remaining": CRISIS_WATCH_TURNS,
            "level": level.value,
        }

    def _watch_person(self, person: str, value: dict[str, Any]) -> None:
        """Watch the person in their other threads too. The watches of others that are over long ago are forgotten."""
        old = self._clock() - _PERSON_WATCH_KEPT
        self._person_watches = {known: watch for known, watch in self._person_watches.items()
                                if _read_watch(watch)[1] > old}
        self._person_watches[person] = {**value}  # its turns are counted apart from those of the thread

    def _watch_of_person(self, page: _TurnPage) -> dict[str, Any] | None:
        """
        The watch of the last crisis of the person; None when it has ended, or the message was sent before that crisis.

        It ends like that of a thread, after three messages in any of their threads and thirty minutes (D-06), and a day
        after its time at the latest.
        """
        person = self._person(page.watch.key)
        watch = self._person_watches.get(person)
        if watch is None:
            return None
        started_at, until, turns = _read_watch(watch)
        now = self._clock()
        if now >= until and (turns == 0 or now >= until + _PERSON_WATCH_KEPT):
            del self._person_watches[person]
            return None
        return watch if page.message_at >= started_at else None

    def _with_person(self, page: _TurnPage, stored: Any) -> Any:
        """
        The watch that counts for the turn: ``stored``, that of its thread, or a later one of the person, when the message
        was sent after that crisis.

        So a crisis is watched where the person goes on, also when it ran on a thread that stood in for this one, or was
        refused (D-06). The thread then has a copy with turns of its own, marked ``elsewhere``. The copy keeps that of a
        crisis of the thread itself as ``own``: therapy, which has its own watch of the person, is told of that one only,
        and the message that paged is not read again.
        """
        of_person = self._watch_of_person(page)
        if of_person is None:
            return stored
        try:
            if stored is not None and _read_watch(of_person)[0] <= _read_watch(stored)[0]:
                return stored
        except ValueError:  # ``stored`` is damaged, and the caller says so
            return stored
        own = _own_watch(stored)
        return {**of_person, "turns_remaining": CRISIS_WATCH_TURNS, "elsewhere": True, **({"own": own} if own else {})}

    def _start_watch(self, watch: _TurnWatch, level: CrisisLevel) -> None:
        """Start the thread's watch, or start it again. Other turns see it from now on, stored or not."""
        watch.active, watch.newer = True, None
        watch.value = self._unsaved_watches[watch.key] = self._new_watch(level)
        for other in self._open_turns.get(watch.key, ()):
            if other is not watch:
                other.newer = watch.value

    async def _enter_watch(
        self, graph: Any, config: dict[str, Any], page: _TurnPage, watch: _TurnWatch, state: OrchestratorState
    ) -> list[dict[str, Any]]:
        """
        Read the thread's watch, or that of the person, and count this turn; ``state`` gets the new value and the flags of
        a watched turn. Return the messages of the thread before this turn, when the watch was read from its checkpoint.

        Runs under the thread lock. A checkpoint that cannot be read leaves the stored watch alone. A stored value
        that is no watch is replaced by a new watch, which ends like any other.
        """
        messages: list[dict[str, Any]] = []
        if watch.value is None:  # else this turn is a crisis, and has started its own
            stored = self._unsaved_watches.get(watch.key)
            if stored is None and self._checkpointer is not None:
                try:
                    values = (await graph.aget_state(config)).values
                    stored, messages = values.get("crisis_watch"), values.get("messages") or []
                except Exception as e:
                    logger.error("orchestrator_crisis_watch_unreadable", error_type=type(e).__name__)
                    watch.unreadable = True
                # A crisis does not wait for the thread, so its watch may have started during the read. Nothing awaits
                # between this look and the count.
                started = self._unsaved_watches.get(watch.key)
                if started is not None:
                    stored, watch.unreadable = started, False
            if not watch.unreadable:
                counted = self._with_person(page, stored)
                self._count_for_person(page)
                self._count_turn(page, watch, counted)
        watch.answered = True
        if not watch.unreadable:
            state["crisis_watch"] = watch.value
        if watch.active:
            state["safety_flags"] = _watched_flags(state["safety_flags"])
        return messages

    async def _read_with_last(
        self, state: OrchestratorState, page: _TurnPage, watch: _TurnWatch, messages: list[dict[str, Any]]
    ) -> None:
        """
        Read the message together with the user's one before it of ``messages``, which can hold the first half of its
        sentence, and with the one after it, when that got the thread first.

        The lexicon alone does this, and what it finds can only raise the level of this turn, which then pages like any
        other. A message that has paged is not read again: ``messages`` is empty when this turn is a crisis already. Runs
        under the thread lock, so that the turn before it has ended.
        """
        found, text = [], state["current_message"]
        try:
            own = _own_watch(watch.value)
            paged_at = _read_watch(own)[0] if own else None
            for sent_at, other, later in _sent_next_to(messages, page.sent_at):
                if paged_at is None or paged_at < sent_at:
                    found.append(await asyncio.to_thread(screen_across, *((text, other) if later else (other, text))))
        except Exception as e:
            logger.error("orchestrator_last_message_not_read", error_type=type(e).__name__)
        found = [both for both in found if both is not None]
        level = max_level(*(both.level for both in found)) if found else CrisisLevel.NONE
        if risk_rank(level) <= risk_rank(state["safety_flags"]["risk_level"]):
            return
        rule_ids = sorted({rule_id for both in found for rule_id in both.rule_ids})
        logger.warning("orchestrator_crisis_across_two_messages", risk_level=level.value, rule_ids=rule_ids)
        across = SafetyFlags(
            risk_level=level, categories=sorted({category for both in found for category in both.categories}),
            detection_layer=LOCAL_DETECTION_LAYER, confidence=1.0, signal_source=LOCAL_SIGNAL_SOURCE,
        ).to_dict()
        flags = state["safety_flags"] = _raise_flags(state["safety_flags"], across)
        categories = _known_categories(flags)
        self._send_page(page, level, categories, detection_layer=LOCAL_DETECTION_LAYER, confidence=1.0)
        if watch.active:
            flags = state["safety_flags"] = _watched_flags(flags)
        level = CrisisLevel(flags["risk_level"])
        self._tell_risk(page, level, categories)
        if page.level is not None:  # no agent gets the message
            self._report_risk(page, level, categories)
            state["crisis_watch"] = watch.value
        else:  # the safety service has seen this message alone
            self._note_unanswered(page, level, categories, detection_layer=LOCAL_DETECTION_LAYER, confidence=1.0)

    def _count_for_person(self, page: _TurnPage) -> None:
        """Count the turn on the watch of the person, whichever thread it is on. No thread shares this value."""
        watch = self._watch_of_person(page)
        if watch is not None:
            watch["turns_remaining"] = _turns_after(page, watch)

    def _count_turn(self, page: _TurnPage, watch: _TurnWatch, stored: Any) -> None:
        try:
            value = self._after_turn(page, stored) if stored is not None else None
        except ValueError:
            logger.error("orchestrator_crisis_watch_malformed")
            self._start_watch(watch, CrisisLevel.ELEVATED)
            return
        if value is None:
            watch.active = False
            self._unsaved_watches.pop(watch.key, None)
            return
        watch.value = self._unsaved_watches[watch.key] = value

    def _after_turn(self, page: _TurnPage, value: dict[str, Any]) -> dict[str, Any] | None:
        """
        The watch ``value``, and the ``own`` one in it, after the turn. None when it has ended before it.

        Raises:
            ValueError: ``value`` is no watch.
        """
        _, until, turns = _read_watch(value)
        if turns == 0 and self._clock() >= until:
            return None
        counted = {**value, "turns_remaining": _turns_after(page, value)}
        own = counted.pop("own", None)
        own = self._after_turn(page, own) if own is not None else None
        return {**counted, "own": own} if own is not None else counted

    async def _watch_runs(self, page: _TurnPage) -> bool:
        """
        Whether a crisis watch of the thread, or of the person, runs, for a turn that ends before it has the thread: it
        counts no turn.

        As in a turn, a watch that cannot be read, or that is damaged, counts as one that runs. Never raises.
        """
        key = page.watch.key
        stored = self._unsaved_watches.get(key)
        try:
            if stored is None and self._checkpointer is not None:
                read = self.get_compiled_graph().aget_state(checkpoint_config(key))
                state = await self._step(read, asyncio.get_running_loop().time() + _WATCH_WRITE_SECONDS)
                # A crisis does not wait for the thread, so its watch may have started during the read.
                stored = self._unsaved_watches.get(key) or state.values.get("crisis_watch")
            stored = self._with_person(page, stored)
            if stored is None:
                return False
            _, until, turns = _read_watch(stored)
        except Exception as e:
            logger.error("orchestrator_crisis_watch_unreadable", error_type=type(e).__name__)
            return True
        return turns > 0 or self._clock() < until

    def _watch_until(self, watch: _TurnWatch) -> datetime | None:
        if watch.value is not None:
            own = _own_watch(watch.value)
            return datetime.fromisoformat(own["until"]) if own else None
        # A watch that could not be read ends at the latest then.
        return self._clock() + timedelta(minutes=CRISIS_WATCH_MINUTES) if watch.active else None

    def _watch_stored(self, key: str, value: dict[str, Any] | None) -> None:
        """The checkpoint holds ``value`` now. A newer watch stays unsaved."""
        if self._checkpointer is not None and value is not None and self._unsaved_watches.get(key) is value:
            del self._unsaved_watches[key]

    def _store_watch(self, key: str) -> asyncio.Task[bool] | None:
        """The task that stores the thread's unsaved watch, if there is one. It outlives the turn; a thread has one."""
        if self._checkpointer is None or key not in self._unsaved_watches:
            return None
        task = self._watch_saves.get(key)
        if task is None or task.done():
            task = self._watch_saves[key] = asyncio.create_task(self._save_watch(key))
            self._steps.add(task)
            task.add_done_callback(partial(self._save_ended, key))
        return task

    def _save_ended(self, key: str, task: asyncio.Task[bool]) -> None:
        self._step_ended(task)
        if self._watch_saves.get(key) is task:
            del self._watch_saves[key]

    async def _save_watch(self, key: str) -> bool:
        """
        Write the unsaved watch into the checkpoint, outside a run of the graph. False when that failed.

        A write that takes too long is given up, so that it cannot keep the thread; the next turn writes the watch.
        Each watch is tried once.
        """
        tried = None
        # A crisis does not wait for the thread, so a newer watch can start during a write, which then may fail or not.
        # No other task was started for it. The thread is free between two writes.
        while self._unsaved_watches.get(key) is not tried:
            async with self._thread_lock(key):
                tried = self._unsaved_watches.get(key)
                if tried is None:
                    break
                try:
                    # As the last node, so that the thread is left with nothing to run.
                    await self._step(
                        self.get_compiled_graph().aupdate_state(
                            checkpoint_config(key), {"crisis_watch": tried}, as_node="safety_postcheck",
                        ),
                        asyncio.get_running_loop().time() + _WATCH_WRITE_SECONDS,
                    )
                except Exception as e:
                    error_type = "TimeoutError" if isinstance(e, _StepTimeoutError) else type(e).__name__
                    logger.error("orchestrator_crisis_watch_not_stored", error_type=error_type)
                else:
                    self._watch_stored(key, tried)
                    tried = None
        return tried is None

    async def _watch_codes(self, watch: _TurnWatch, deadline: float) -> list[str]:
        """Store a watch that the graph did not store, waiting a moment at most; return the degraded codes."""
        saving, failed = self._store_watch(watch.key), watch.unreadable
        if saving is not None:
            wait = min(_WATCH_SAVE_SECONDS, deadline - asyncio.get_running_loop().time())
            await asyncio.wait({saving}, timeout=max(0.0, wait))
            failed = failed or (saving.done() and (saving.cancelled() or not saving.result()))
        return [CHECKPOINT_UNAVAILABLE] if failed else []

    def _save_reply(
        self, state: OrchestratorState, watch: _TurnWatch, reply: str, metadata: dict[str, Any]
    ) -> None:
        """Start to store the reply that the user is shown, which the graph did not write. The reply does not wait."""
        if self._checkpointer is None:
            return
        message = MessageEntry.assistant_message(content=reply, metadata=metadata).to_dict()
        task = asyncio.create_task(self._store_reply(state, watch, message))
        self._reply_saves[task] = watch
        task.add_done_callback(self._reply_saves.pop)

    async def _store_reply(self, state: OrchestratorState, watch: _TurnWatch, reply: dict[str, Any]) -> None:
        """Store ``reply`` once the thread is free. Tried once: a failure costs the history this reply, nothing else."""
        try:
            async with self._thread_lock(watch.key):
                if not watch.thread_deleted:
                    await self._step(
                        self._put_reply(state, watch.key, reply),
                        asyncio.get_running_loop().time() + _WATCH_WRITE_SECONDS,
                    )
        except Exception as e:
            error_type = "TimeoutError" if isinstance(e, _StepTimeoutError) else type(e).__name__
            logger.error("orchestrator_shown_reply_not_stored", error_type=error_type)

    async def _put_reply(self, state: OrchestratorState, key: str, reply: dict[str, Any]) -> None:
        graph, config = self.get_compiled_graph(), checkpoint_config(key)
        stored = (await graph.aget_state(config)).values
        history = _with_shown_reply(stored.get("messages") or [], state["messages"][-1], reply)
        # A thread without a checkpoint gets its owner too, without whom nobody may read it.
        owner = {} if stored.get("user_id") else {name: state[name] for name in ("user_id", "session_id", "thread_id")}
        # Overwrite, because the reducer only appends, and a later turn may have run in the meantime. As the last node,
        # so that the thread is left with nothing to run.
        await graph.aupdate_state(config, {**owner, "messages": Overwrite(history)}, as_node="safety_postcheck")

    async def _watched_graph(
        self, state: OrchestratorState, page: _TurnPage, watch: _TurnWatch, found: list[Any]
    ) -> dict[str, Any]:
        """The graph's final state, with the watch read, counted and stored under the thread lock."""
        graph = self.get_compiled_graph()
        config = checkpoint_config(watch.key)
        async with self._thread_lock(watch.key):
            watch.thread_deleted = False
            messages = await self._enter_watch(graph, config, page, watch, state)
            await self._read_with_last(state, page, watch, messages)
            result: dict[str, Any] = {}
            try:
                result = dict(await graph.ainvoke(build_turn_input(state), config=config, **self._run_options()))
                self._watch_stored(watch.key, state.get("crisis_watch"))
            finally:
                # Before the next turn of the thread starts, which must find the watch of a level that the graph raised.
                self._page_flags(page, state, watch, result, found)
                if watch not in self._open_turns.get(watch.key, ()):
                    # The graph was given up and ends after the reply, so the turn does not store what it raised.
                    self._store_watch(watch.key)
            return result

    async def _run_graph(
        self, state: OrchestratorState, page: _TurnPage, watch: _TurnWatch, deadline: float, found: list[Any]
    ) -> tuple[dict[str, Any], str | None]:
        """
        The graph's final state, or an empty one and the reason. The wait for the thread counts.

        ``found`` gets the safety flags of every node that ends, so they are known whatever becomes of the graph.
        """
        token, known = _flags_found.set(found), known_to_therapy.set(page.known)
        try:
            return await self._step(self._watched_graph(state, page, watch, found), deadline), None
        except _StepTimeoutError:
            logger.error("orchestrator_turn_timeout")
            return {}, TURN_TIMEOUT
        except Exception as e:
            logger.error("orchestrator_turn_graph_failed", error_type=type(e).__name__)
            return {}, GRAPH_ERROR
        finally:
            _flags_found.reset(token)
            known_to_therapy.reset(known)

    async def _step(self, work: Coroutine[Any, Any, Any], deadline: float) -> Any:
        """
        The result of ``work``, which is cancelled at ``deadline``, or when the caller is.

        Its clean-up is not awaited (``asyncio.wait_for`` would), so that it cannot hold up the reply.

        Raises:
            _StepTimeoutError: ``work`` was not done at ``deadline``.
        """
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            work.close()
            raise _StepTimeoutError
        task = asyncio.create_task(work)
        self._steps.add(task)
        task.add_done_callback(self._step_ended)
        try:
            await asyncio.wait({task}, timeout=remaining)
        finally:
            if not task.done():
                task.cancel()
        if not task.done():
            raise _StepTimeoutError
        if task.cancelled():
            raise RuntimeError("the step was cancelled from inside")
        return task.result()

    def _step_ended(self, task: asyncio.Task[Any]) -> None:
        self._steps.discard(task)
        if not task.cancelled():
            task.exception()  # retrieved, so that asyncio does not log the error of a given-up step with its text

    def _page_screen(self, page: _TurnPage, screen: IngressScreen) -> None:
        self._send_page(page, screen.level, screen.categories, detection_layer=screen.detection_layer,
                        confidence=screen.confidence)
        self._tell_risk(page, screen.level, screen.categories)
        if page.level is not None:  # no agent gets this message; any other one may still go to therapy
            self._report_risk(page, screen.level, screen.categories)

    def _page_flags(
        self, page: _TurnPage, state: OrchestratorState, watch: _TurnWatch, result: dict[str, Any], found: list[Any]
    ) -> None:
        flags = self._turn_flags(state, watch, result, found)
        layer, confidence = flags.get("detection_layer"), flags.get("confidence")
        level, categories = CrisisLevel(flags["risk_level"]), _known_categories(flags)
        layer = layer if isinstance(layer, int) and layer else _GRAPH_DETECTION_LAYER
        confidence = confidence if isinstance(confidence, int | float) and confidence else _GRAPH_CONFIDENCE
        self._send_page(page, level, categories, detection_layer=layer, confidence=confidence)
        # A crisis watch counts a message without any finding as ELEVATED too: that has a footer, and nothing to note.
        noteworthy = bool(categories or flags.get("signal_source"))
        if noteworthy and flags.get("remote_check") in _UNANSWERED_CHECKS:
            self._note_unanswered(page, level, categories, detection_layer=layer, confidence=confidence)
        self._tell_risk(page, level, categories)
        if not watch.answered and watch.newer is None:
            # Therapy keeps what it hears: LOW counts as ELEVATED only in a watch that this turn knows of, or that the
            # store could not read.
            flags = self._found_flags(state, result, found)
        self._report_risk(page, found_level(flags), categories)

    def _report_risk(self, page: _TurnPage, level: CrisisLevel, categories: Iterable[str]) -> None:
        """
        Start to report a risk to the therapy service that it does not know of the turn (WS-15.F6). Never raises.

        A risk is a level of ELEVATED or above, or a flag that changes a therapy at any level. The report has the time of
        the message; that of a HIGH or CRITICAL one is the start of the watch, a moment later, so that therapy takes the
        watch, which the next message names, for the same risk.
        """
        if self._risk_reporter is None:
            return
        flags = frozenset(categories)
        higher = risk_rank(level) > max((risk_rank(known.level) for known in page.known), default=0)
        if not (higher and risk_rank(level) >= risk_rank(CrisisLevel.ELEVATED)) and not (
                flags & THERAPY_RISK_FLAGS).difference(*(known.flags for known in page.known)):
            return
        page.known.append(KnownRisk(level, flags))
        try:
            started = page.watch.value if page.watch is not None and page.level is not None else None
            at = datetime.fromisoformat(started["started_at"]) if started else page.message_at or self._clock()
            self._risk_reporter.report(user_id=page.user_id, chat_session_id=session_uuid(page.session_id), level=level,
                                       flags=flags, message_at=at)
        except Exception as e:
            logger.critical("orchestrator_risk_not_reported", error_type=type(e).__name__, turn_id=str(page.turn_id))

    @staticmethod
    def _tell_risk(page: _TurnPage, level: CrisisLevel, categories: Iterable[str]) -> None:
        """Tell the caller of the turn, after the page has started."""
        if page.on_risk is not None and risk_rank(level) > risk_rank(page.told):
            page.told = level
            page.on_risk(_crisis_info(level, categories, resolve_locale(page.locale)))

    def _send_page(
        self, page: _TurnPage, level: CrisisLevel, categories: Iterable[str], *, detection_layer: int, confidence: float
    ) -> None:
        """
        Start to publish a HIGH or CRITICAL level that is higher than what the turn has already published.

        A second event of the turn has the turn's correlation id and all categories so far. It also starts the
        thread's crisis watch, and that of the person. Never raises.
        """
        if risk_rank(level) < risk_rank(CrisisLevel.HIGH):
            return
        if page.level is not None and risk_rank(level) <= risk_rank(page.level):
            return
        page.level = level
        if page.watch is not None:
            self._start_watch(page.watch, level)
        self._watch_person(self._person(self._key(page.user_id, "")),
                           page.watch.value if page.watch is not None else self._new_watch(level))
        page.categories |= frozenset(categories)
        page.started_at = asyncio.get_running_loop().time()
        page.publish = None
        ids = {"turn_id": str(page.turn_id), "user_id": str(page.user_id)}
        if self._event_plane is None:
            logger.critical("orchestrator_crisis_event_not_published", reason="no_event_plane", **ids)
            return
        try:
            event = build_crisis_detected_event(
                user_id=page.user_id, session_id=page.session_id, turn_id=page.turn_id, level=level,
                categories=page.categories, detection_layer=detection_layer, confidence=confidence,
            )
        except Exception as e:
            logger.critical("orchestrator_crisis_event_build_failed", error_type=type(e).__name__, **ids)
            return
        page.publish = asyncio.create_task(
            publish_crisis_event(self._event_plane, event, retrier=self._publish_retrier)
        )
        self._publishes.add(page.publish)
        page.publish.add_done_callback(partial(self._publish_ended, event))

    def _note_unanswered(
        self, page: _TurnPage, level: CrisisLevel, categories: Iterable[str], *, detection_layer: int,
        confidence: float, only_in_watch: bool = False,
    ) -> None:
        """
        Start to publish an ELEVATED level of a turn whose safety check gave no answer, once per turn.

        ``only_in_watch``: not when the thread has no crisis watch, which is read first.

        It pages nobody: notification-service adds it to the user's monitoring summary. The safety service does this
        for every check that it answers, so a second note would count the message twice. It is no crisis of the turn:
        no watch, no metric, and the reply does not wait for it. Never raises.
        """
        if level != CrisisLevel.ELEVATED or page.noted:
            return
        page.noted = True
        categories, ids = frozenset(categories), {"turn_id": str(page.turn_id), "user_id": str(page.user_id)}
        if self._event_plane is None:
            logger.error("orchestrator_monitoring_notice_not_published", reason="no_event_plane", **ids)
            return
        try:
            event = build_crisis_detected_event(
                user_id=page.user_id, session_id=page.session_id, turn_id=page.turn_id, level=level,
                categories=categories, detection_layer=detection_layer, confidence=confidence,
            ).model_copy(update={
                "escalation_action": "monitoring_digest", "requires_human_review": False,
                # The builder says ``imminent_danger`` for a page without a category, which is not true here.
                "trigger_indicators": sorted(categories),
            })
        except Exception as e:
            logger.error("orchestrator_monitoring_notice_build_failed", error_type=type(e).__name__, **ids)
            return
        publish = asyncio.create_task(self._publish_notice(page, event, only_in_watch=only_in_watch))
        self._publishes.add(publish)
        publish.add_done_callback(partial(self._publish_ended, event))

    async def _publish_notice(
        self, page: _TurnPage, event: CrisisDetectedEvent, *, only_in_watch: bool
    ) -> CrisisPublishOutcome | None:
        if only_in_watch and page.watch is not None and not await self._watch_runs(page):
            return None
        return await publish_crisis_event(self._event_plane, event, retrier=self._publish_retrier)

    def _publish_ended(self, event: CrisisDetectedEvent, task: asyncio.Task[CrisisPublishOutcome | None]) -> None:
        """``publish_crisis_event`` logs its outcome and queues a failure itself, unless it never got to run."""
        self._publishes.discard(task)
        if task.cancelled() or task.exception() is not None:
            logger.critical("orchestrator_crisis_publish_task_failed", event_id=str(event.metadata.event_id),
                            correlation_id=str(event.metadata.correlation_id))
            if self._publish_retrier is not None:
                self._publish_retrier.submit(event)

    async def _page_codes(self, page: _TurnPage, deadline: float) -> list[str]:
        """Wait for the turn's highest page, until ``deadline`` or the crisis budget; return its degraded codes."""
        if page.level is None:
            return []
        if page.publish is None:
            return [PUBLISH_FAILED]
        wait_until = min(deadline, page.started_at + self._turn_settings.crisis_response_budget_seconds)
        await asyncio.wait({page.publish}, timeout=max(0.0, wait_until - asyncio.get_running_loop().time()))
        if not page.publish.done():
            return [PUBLISH_PENDING]
        if page.publish.cancelled() or page.publish.exception() is not None:
            return [PUBLISH_FAILED]
        return [] if page.publish.result().status == "published" else [PUBLISH_FAILED]

    async def _finish_publishing(self) -> None:
        """At shutdown: give the running pages a moment, then every page that still waits its last attempt."""
        if self._publishes:
            _, late = await asyncio.wait(set(self._publishes), timeout=_LAST_PUBLISH_SECONDS)
            for task in late:
                task.cancel()  # hands its event to the retrier
            if late:
                await asyncio.wait(late)
        if self._publish_retrier is not None:
            await self._publish_retrier.flush()

    async def _finish_watches(self) -> None:
        """
        At shutdown: give the watches and the shown replies that are being stored a moment. One whose write failed is
        not tried again.
        """
        saves = {*self._watch_saves.values(), *self._reply_saves}
        if saves:
            _, late = await asyncio.wait(saves, timeout=_LAST_WATCH_SAVE_SECONDS)
            replies = sum(task in self._reply_saves for task in late)
            for task in late:
                task.cancel()
            if replies:
                logger.error("orchestrator_shown_replies_lost", count=replies)
        if self._checkpointer is not None and self._unsaved_watches:
            logger.error("orchestrator_crisis_watches_lost", count=len(self._unsaved_watches))
