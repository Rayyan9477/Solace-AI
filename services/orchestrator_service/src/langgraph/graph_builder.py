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
    create_checkpointer,
    has_thread,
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
    build_turn_input,
    create_initial_state,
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


def safety_postcheck_node(state: OrchestratorState) -> dict[str, Any]:
    """Safety post-check node - screens the final reply, and writes it to the history as it is shown.

    A reply that reads like instructions for self-harm is replaced as a whole; any other reply keeps its
    wording. The crisis handler's own reply is not screened: it is fixed copy. When it ran beside another
    agent its reply is the turn's reply, without the style that the other branch gave it.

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

    needs_footer = not from_crisis_handler and (
        safety_flags.get("watch_active", False)
        or risk_rank(safety_flags.get("risk_level") or "NONE") >= risk_rank(CrisisLevel.ELEVATED)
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
    # The crisis handler writes its own message.
    if reply and not from_crisis_handler:
        about = {"filtered": True} if screen.harmful else _aggregation_summary(state)
        update["messages"] = [MessageEntry.assistant_message(content=reply, metadata=about).to_dict()]
    return update


def _crisis_reply_of_the_turn(state: OrchestratorState) -> str | None:
    """The reply that the crisis handler wrote to the history after the turn's user message, or None."""
    for message in reversed(state.get("messages") or []):
        if message.get("role") == "user":
            return None
        if (message.get("metadata") or {}).get("is_crisis_response"):
            return message.get("content")
    return None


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
    # From the entry of the turn to its reply, for a HIGH or CRITICAL message.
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

    ``crisis_watch_until`` is set exactly while the crisis watch runs. It can be past: the watch also counts turns.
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

# IF-06 label of a level that the graph raised without saying who detected it.
_GRAPH_DETECTION_LAYER = 3
_GRAPH_CONFIDENCE = 0.6
_BOOKKEEPING_AGENTS = frozenset({AgentType.SUPERVISOR.value, AgentType.AGGREGATOR.value, AgentType.MEMORY.value})
# At shutdown, how long a first publish may still run before the last attempt (4 s of the closer's 5) begins.
_LAST_PUBLISH_SECONDS = 0.5
# How long a reply may wait for a watch that the graph did not store.
_WATCH_SAVE_SECONDS = 0.5
# How long the write of such a watch may hold the thread; less than a crisis turn waits for it.
_WATCH_WRITE_SECONDS = 2.0
# At shutdown, how long the closer (5 s) waits for the watches that are not stored yet.
_LAST_WATCH_SAVE_SECONDS = 4.0


class _StepTimeoutError(Exception):
    """A step of a turn ran out of time; its own ``TimeoutError`` is an ordinary failure."""


@dataclass(eq=False)
class _TurnWatch:
    """What one turn knows of its thread's crisis watch. Until the watch has been read it counts as active."""
    thread_id: str
    entered_at: datetime
    active: bool = True
    # The value of the ``crisis_watch`` channel after this turn; None when there is no watch, or it is not known.
    value: dict[str, Any] | None = None
    unreadable: bool = False
    # The watch that another turn of the thread has started since this turn came in, or since it started its own.
    newer: dict[str, Any] | None = None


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
    # The publish of ``level``; None when it could not even be started.
    publish: asyncio.Task[CrisisPublishOutcome] | None = None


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
        """
        self._settings = settings or GraphBuilderSettings()
        self._supervisor_settings = SupervisorSettings()
        self._turn_settings = turn_settings or TurnSettings()
        self._event_plane = event_plane
        if publish_retrier is None and event_plane is not None:
            publish_retrier = CrisisPublishRetrier(event_plane)
        self._publish_retrier = publish_retrier
        self._safety_client = safety_client
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._checkpointer = checkpointer if checkpointer is not None else self._create_checkpointer()
        self._graph = None
        self._compiled = None
        self._thread_locks: dict[str, _ThreadLock] = {}
        # By thread: a crisis watch that the checkpoint does not hold yet. It wins over the stored one. An entry
        # leaves when it is stored; without a checkpointer it stays until the watch ends.
        self._unsaved_watches: dict[str, dict[str, Any]] = {}
        # By thread: the task that stores its unsaved watch, and the watches of the turns that are not answered yet.
        self._watch_saves: dict[str, asyncio.Task[bool]] = {}
        self._open_turns: dict[str, set[_TurnWatch]] = {}
        # A running task needs a strong reference: a page may outlive its turn, and so may a step that was given up.
        self._publishes: set[asyncio.Task[CrisisPublishOutcome]] = set()
        self._steps: set[asyncio.Task[Any]] = set()

    @classmethod
    async def from_runtime(
        cls, runtime: ServiceRuntime, settings: GraphBuilderSettings | None = None
    ) -> OrchestratorGraphBuilder:
        """
        Build and compile the graph on the service runtime (IF-01).

        At shutdown the janitor and the retry task end first; then the pages that still wait get their last attempt,
        before the event plane stops, and the crisis watches that are being stored get a moment. The checkpoint pool
        closes after them.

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
        builder = cls(
            settings, event_plane=plane, safety_client=client, turn_settings=turn_settings,
            checkpointer=checkpoints.saver if checkpoints is not None else None,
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

    async def delete_threads(self, thread_ids: Sequence[str]) -> int:
        """
        Delete the threads with everything that is stored of them (D-24); return how many of them had a checkpoint.

        It asks for no owner, so the caller must know that the threads are the user's: never expose it on a route. Each
        deletion waits for the thread's running turn. A thread that does not exist is not an error. A deletion that
        fails is raised; those before it stand, and the call can be repeated.
        """
        if isinstance(thread_ids, str):
            raise TypeError("thread_ids must be a sequence of ids, not one id")
        if self._checkpointer is None:
            return 0
        deleted = 0
        for thread_id in dict.fromkeys(thread_ids):
            async with self._thread_lock(thread_id):
                unsaved = self._unsaved_watches.get(thread_id)
                found = await has_thread(self._checkpointer, thread_id)
                await self._checkpointer.adelete_thread(thread_id)
                # It would bring the thread back. A crisis during the deletion has started a newer watch, which stays.
                if unsaved is not None and self._unsaved_watches.get(thread_id) is unsaved:
                    del self._unsaved_watches[thread_id]
            deleted += found
        logger.info("orchestrator_threads_deleted", count=deleted)
        return deleted

    async def get_thread_messages(self, thread_id: str, *, limit: int = 50) -> list[dict[str, Any]]:
        """
        The newest ``limit`` messages of the caller's own thread, oldest first; none for a thread that does not exist.

        The caller is the user of the request (``acting_as_user``). A message has ``message_id``, ``role``, ``content``
        and ``timestamp``.

        Raises:
            CheckpointAccessError: Nobody is acting, the thread is another user's, or it is damaged or its key is lost.
                The cipher cannot tell these apart: ask the thread registry first whose thread it is. For the owner's
                own thread it is a server error, never "not found" and never an empty history.
        """
        caller = get_current_user_id()
        if not caller:
            raise CheckpointAccessError("the messages of a thread are read on behalf of a user")
        if self._checkpointer is None:
            return []
        values = (await self.get_compiled_graph().aget_state({"configurable": {"thread_id": thread_id}})).values
        messages, owner = values.get("messages") or [], values.get("user_id")
        if (messages or owner) and not _same_user(owner, caller):
            raise CheckpointAccessError("the thread belongs to another user")
        shown = messages[-limit:] if limit > 0 else []
        return [{key: message.get(key) for key in ("message_id", "role", "content", "timestamp")} for message in shown]

    def _run_options(self) -> dict[str, Any]:
        """One checkpoint for each run, written at its end, also when it fails or is cancelled."""
        return {"durability": "exit"} if self._checkpointer is not None else {}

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

    def _free_thread_lock(self, thread_id: str) -> AbstractAsyncContextManager[None] | None:
        """The thread's lock when nobody holds it or waits for it, else None. Enter it at once: nothing awaits then."""
        return None if thread_id in self._thread_locks else self._thread_lock(thread_id)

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
        thread_id = thread_id or state.get("thread_id", "default")
        config = {"configurable": {"thread_id": thread_id}}
        async with self._thread_lock(thread_id):
            return await graph.ainvoke(build_turn_input(state), config=config, **self._run_options())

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
    ) -> TurnResult:
        """
        Answer one message of a user (IF-10): screen it, page a clinician for a crisis, then run the graph.

        A HIGH or CRITICAL message is answered within ``crisis_response_budget_seconds`` of this call, with crisis
        resources, whatever the graph, the LLM, another service or the event plane does. Only cancellation is raised,
        and a page that has started outlives it.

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

        Returns:
            The reply, the crisis object at ELEVATED or above, and what was degraded
        """
        entry = asyncio.get_running_loop().time()
        watch = _TurnWatch(thread_id=thread_id, entered_at=self._clock())
        page = _TurnPage(user_id=user_id, session_id=session_id, turn_id=_turn_uuid(turn_id), watch=watch)
        self._open_turns.setdefault(thread_id, set()).add(watch)
        try:
            with _turn_identity(user_id, page.turn_id):
                try:
                    return await self._run_turn(page, watch, entry, message, channel, resolve_locale(locale))
                except asyncio.CancelledError:
                    self._store_watch(thread_id)
                    raise
        finally:
            self._open_turns[thread_id].discard(watch)
            if not self._open_turns[thread_id]:
                del self._open_turns[thread_id]
            if page.level is not None:
                CRISIS_DETECTED.labels(source="orchestrator", level=page.level.value).inc()

    async def _run_turn(
        self, page: _TurnPage, watch: _TurnWatch, entry: float, message: str, channel: str, locale: str
    ) -> TurnResult:
        budget = self._turn_settings.crisis_response_budget_seconds
        # Before the thread lock, which a slow turn may hold.
        screen = await self._screen(page, message, channel, entry + budget)
        self._page_screen(page, screen)
        deadline = entry + (budget if page.level is not None else self._turn_settings.turn_timeout_seconds)

        state = create_initial_state(
            page.user_id, page.session_id, message, thread_id=watch.thread_id, turn_id=page.turn_id, locale=locale,
            metadata={"via_websocket": True} if channel == "ws" else None,
        )
        state["safety_flags"] = self._screen_flags(screen)
        found: list[Any] = []
        try:
            result, failure = await self._run_graph(state, page, watch, deadline, found)
        except asyncio.CancelledError:
            # The client left: a level that the graph had already raised still pages.
            self._page_flags(page, self._turn_flags(state, watch, {}, found))
            raise
        self._page_flags(page, self._turn_flags(state, watch, result, found))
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
        if not reply or (page.level is not None and not flags.get("safety_resources_shown")):
            reply = SAFE_FALLBACK_TEXT if crisis is None else crisis_reply_text(level, crisis.resources)
        if watch.active:
            # Also a reply that the graph ended before the watch began; one that lists the resources stays as it is.
            reply = with_safety_footer(reply, crisis_resources(locale))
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
    ) -> CrisisInfo | None:
        """
        Screen a message that the edge refuses (consent, expired token, rate limit), and page for a crisis.

        Only the local screen runs: no graph, no other service, no thread lock and no checkpoint. A HIGH or CRITICAL
        message waits for its page at most ``crisis_response_budget_seconds``. Never raises, except for cancellation.

        Returns:
            The crisis object at ELEVATED or above, else None
        """
        entry = asyncio.get_running_loop().time()
        turn_id, info = _turn_uuid(turn_id), None
        try:
            with _turn_identity(user_id, turn_id):
                local = screen_local(message)
                if risk_rank(local.level) < risk_rank(CrisisLevel.ELEVATED):
                    return None
                info = _crisis_info(local.level, local.categories, resolve_locale(locale))
                page = _TurnPage(user_id=user_id, session_id=session_id, turn_id=turn_id)
                self._send_page(
                    page, local.level, local.categories, detection_layer=LOCAL_DETECTION_LAYER, confidence=1.0
                )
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

    async def _screen(self, page: _TurnPage, message: str, channel: str, deadline: float) -> IngressScreen:
        """The fused screen of the message, by ``deadline`` whatever the safety service does."""
        try:
            return await self._step(
                screen_message(message=message, user_id=page.user_id, session_id=page.session_id,
                               turn_id=page.turn_id, channel=channel, client=self._safety_client),
                deadline,
            )
        except asyncio.CancelledError:
            # The client left while the safety service was asked: what the message itself says still pages.
            self._page_screen(page, fuse_screen(screen_local(message), None))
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
    def _turn_flags(
        state: OrchestratorState, watch: _TurnWatch, result: dict[str, Any], found: list[Any]
    ) -> dict[str, Any]:
        """The turn's flags after the graph: from its ``result``, or from the nodes that ended when it has none."""
        reached = [result.get("safety_flags")] if result else found
        flags = reduce(_raise_flags, reached, state["safety_flags"])
        return _watched_flags(flags) if watch.active else flags

    def _start_watch(self, watch: _TurnWatch, level: CrisisLevel) -> None:
        """Start the thread's watch, or start it again. Other turns see it from now on, stored or not."""
        now = self._clock()
        watch.active, watch.newer = True, None
        watch.value = self._unsaved_watches[watch.thread_id] = {
            "started_at": now.isoformat(),
            "until": (now + timedelta(minutes=CRISIS_WATCH_MINUTES)).isoformat(),
            "turns_remaining": CRISIS_WATCH_TURNS,
            "level": level.value,
        }
        for other in self._open_turns.get(watch.thread_id, ()):
            if other is not watch:
                other.newer = watch.value

    async def _enter_watch(self, graph: Any, config: dict[str, Any], watch: _TurnWatch, state: OrchestratorState) -> None:
        """
        Read the thread's watch and count this turn; ``state`` gets the new value and the flags of a watched turn.

        Runs under the thread lock. A checkpoint that cannot be read leaves the stored watch alone. A stored value
        that is no watch is replaced by a new watch, which ends like any other.
        """
        if watch.value is None:  # else this turn is a crisis, and has started its own
            stored = self._unsaved_watches.get(watch.thread_id)
            if stored is None and self._checkpointer is not None:
                try:
                    stored = (await graph.aget_state(config)).values.get("crisis_watch")
                except Exception as e:
                    logger.error("orchestrator_crisis_watch_unreadable", error_type=type(e).__name__)
                    watch.unreadable = True
                # A crisis does not wait for the thread, so its watch may have started during the read. Nothing awaits
                # between this look and the count.
                started = self._unsaved_watches.get(watch.thread_id)
                if started is not None:
                    stored, watch.unreadable = started, False
            if not watch.unreadable:
                self._count_turn(watch, stored)
        if not watch.unreadable:
            state["crisis_watch"] = watch.value
        if watch.active:
            state["safety_flags"] = _watched_flags(state["safety_flags"])

    def _count_turn(self, watch: _TurnWatch, stored: Any) -> None:
        if stored is None:
            watch.active = False
            return
        try:
            started_at, until, turns = _read_watch(stored)
        except ValueError:
            logger.error("orchestrator_crisis_watch_malformed")
            self._start_watch(watch, CrisisLevel.ELEVATED)
            return
        if turns == 0 and self._clock() >= until:
            watch.active = False
            self._unsaved_watches.pop(watch.thread_id, None)
            return
        # A message that was sent before the crisis is not one of the turns after it.
        left = max(0, turns - 1) if watch.entered_at >= started_at else turns
        watch.value = self._unsaved_watches[watch.thread_id] = {**stored, "turns_remaining": left}

    def _watch_until(self, watch: _TurnWatch) -> datetime | None:
        if watch.value is not None:
            return datetime.fromisoformat(watch.value["until"])
        # A watch that could not be read ends at the latest then.
        return self._clock() + timedelta(minutes=CRISIS_WATCH_MINUTES) if watch.active else None

    def _watch_stored(self, thread_id: str, value: dict[str, Any] | None) -> None:
        """The checkpoint holds ``value`` now. A newer watch stays unsaved."""
        if self._checkpointer is not None and value is not None and self._unsaved_watches.get(thread_id) is value:
            del self._unsaved_watches[thread_id]

    def _store_watch(self, thread_id: str) -> asyncio.Task[bool] | None:
        """The task that stores the thread's unsaved watch, if there is one. It outlives the turn; a thread has one."""
        if self._checkpointer is None or thread_id not in self._unsaved_watches:
            return None
        task = self._watch_saves.get(thread_id)
        if task is None or task.done():
            task = self._watch_saves[thread_id] = asyncio.create_task(self._save_watch(thread_id))
            self._steps.add(task)
            task.add_done_callback(partial(self._save_ended, thread_id))
        return task

    def _save_ended(self, thread_id: str, task: asyncio.Task[bool]) -> None:
        self._step_ended(task)
        if self._watch_saves.get(thread_id) is task:
            del self._watch_saves[thread_id]

    async def _save_watch(self, thread_id: str) -> bool:
        """
        Write the unsaved watch into the checkpoint, outside a run of the graph. False when that failed.

        A write that takes too long is given up, so that it cannot keep the thread; the next turn writes the watch.
        Each watch is tried once.
        """
        tried = None
        # A crisis does not wait for the thread, so a newer watch can start during a write, which then may fail or not.
        # No other task was started for it. The thread is free between two writes.
        while self._unsaved_watches.get(thread_id) is not tried:
            async with self._thread_lock(thread_id):
                tried = self._unsaved_watches.get(thread_id)
                if tried is None:
                    break
                try:
                    # As the last node, so that the thread is left with nothing to run.
                    await self._step(
                        self.get_compiled_graph().aupdate_state(
                            {"configurable": {"thread_id": thread_id}}, {"crisis_watch": tried},
                            as_node="safety_postcheck",
                        ),
                        asyncio.get_running_loop().time() + _WATCH_WRITE_SECONDS,
                    )
                except Exception as e:
                    error_type = "TimeoutError" if isinstance(e, _StepTimeoutError) else type(e).__name__
                    logger.error("orchestrator_crisis_watch_not_stored", error_type=error_type)
                else:
                    self._watch_stored(thread_id, tried)
                    tried = None
        return tried is None

    async def _watch_codes(self, watch: _TurnWatch, deadline: float) -> list[str]:
        """Store a watch that the graph did not store, waiting a moment at most; return the degraded codes."""
        saving, failed = self._store_watch(watch.thread_id), watch.unreadable
        if saving is not None:
            wait = min(_WATCH_SAVE_SECONDS, deadline - asyncio.get_running_loop().time())
            await asyncio.wait({saving}, timeout=max(0.0, wait))
            failed = failed or (saving.done() and (saving.cancelled() or not saving.result()))
        return [CHECKPOINT_UNAVAILABLE] if failed else []

    async def _watched_graph(
        self, state: OrchestratorState, page: _TurnPage, watch: _TurnWatch, found: list[Any]
    ) -> dict[str, Any]:
        """The graph's final state, with the watch read, counted and stored under the thread lock."""
        graph = self.get_compiled_graph()
        config = {"configurable": {"thread_id": watch.thread_id}}
        async with self._thread_lock(watch.thread_id):
            await self._enter_watch(graph, config, watch, state)
            result: dict[str, Any] = {}
            try:
                result = dict(await graph.ainvoke(build_turn_input(state), config=config, **self._run_options()))
                self._watch_stored(watch.thread_id, state.get("crisis_watch"))
            finally:
                # Before the next turn of the thread starts, which must find the watch of a level that the graph raised.
                self._page_flags(page, self._turn_flags(state, watch, result, found))
                if watch not in self._open_turns.get(watch.thread_id, ()):
                    # The graph was given up and ends after the reply, so the turn does not store what it raised.
                    self._store_watch(watch.thread_id)
            return result

    async def _run_graph(
        self, state: OrchestratorState, page: _TurnPage, watch: _TurnWatch, deadline: float, found: list[Any]
    ) -> tuple[dict[str, Any], str | None]:
        """
        The graph's final state, or an empty one and the reason. The wait for the thread counts.

        ``found`` gets the safety flags of every node that ends, so they are known whatever becomes of the graph.
        """
        token = _flags_found.set(found)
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

    def _page_flags(self, page: _TurnPage, flags: dict[str, Any]) -> None:
        layer, confidence = flags.get("detection_layer"), flags.get("confidence")
        self._send_page(
            page, CrisisLevel(flags["risk_level"]), _known_categories(flags),
            detection_layer=layer if isinstance(layer, int) and layer else _GRAPH_DETECTION_LAYER,
            confidence=confidence if isinstance(confidence, int | float) and confidence else _GRAPH_CONFIDENCE,
        )

    def _send_page(
        self, page: _TurnPage, level: CrisisLevel, categories: Iterable[str], *, detection_layer: int, confidence: float
    ) -> None:
        """
        Start to publish a HIGH or CRITICAL level that is higher than what the turn has already published.

        A second event of the turn has the turn's correlation id and all categories so far. It also starts the
        thread's crisis watch. Never raises.
        """
        if risk_rank(level) < risk_rank(CrisisLevel.HIGH):
            return
        if page.level is not None and risk_rank(level) <= risk_rank(page.level):
            return
        page.level = level
        if page.watch is not None:
            self._start_watch(page.watch, level)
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

    def _publish_ended(self, event: CrisisDetectedEvent, task: asyncio.Task[CrisisPublishOutcome]) -> None:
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
        """At shutdown: give the watches that are being stored a moment. One whose write failed is not tried again."""
        if self._watch_saves:
            _, late = await asyncio.wait(set(self._watch_saves.values()), timeout=_LAST_WATCH_SAVE_SECONDS)
            for task in late:
                task.cancel()
        if self._checkpointer is not None and self._unsaved_watches:
            logger.error("orchestrator_crisis_watches_lost", count=len(self._unsaved_watches))
