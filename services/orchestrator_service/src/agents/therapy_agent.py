"""
Solace-AI Orchestrator Service - Therapy Agent.
Coordinates with the Therapy Service for evidence-based therapeutic interventions.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5
import httpx
import structlog
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from solace_clinical import DEFAULT_LOCALE, UNDETERMINED_LOCALE, crisis_resources, served_locale
from solace_clinical.resources import FALLBACK_RESOURCES

from ..events import session_uuid
from ..infrastructure.clients import (
    agent_client,
    agent_node_budget,
    fallback_reason,
    idempotency_key,
    invalid_settings,
    record_fallback,
)
from ..infrastructure.risk_reports import note_known_to_therapy
from ..langgraph.crisis_screen import max_level
from ..langgraph.state_schema import (
    OrchestratorState,
    AgentType,
    AgentResult,
    found_level,
)
from ..response.safety_copy import safety_footer
from .provider_sessions import (
    ProviderRisk,
    answer_body,
    conversation_history,
    reason_codes,
    store_provider_session,
    thread_binding,
)

logger = structlog.get_logger(__name__)

_THERAPY_SERVICE = "therapy-service"
# SESSION_NOT_FOUND, also when the provider has just ended the session after a long pause (WS-15.F3), and
# TREATMENT_PLAN_NOT_FOUND after a restart of the provider: only a new session helps.
_SESSION_LOST_STATUSES = (404, 409)


class TherapySessionLost(Exception):  # noqa: N818 - says what happened, like ThreadNotOwned
    """The provider did not know a session that it had just started."""


class SessionPhase(str, Enum):
    """Phases in a therapy session, as the provider writes them."""
    PRE_SESSION = "pre_session"
    OPENING = "opening"
    WORKING = "working"
    CLOSING = "closing"
    POST_SESSION = "post_session"
    CRISIS = "crisis"


class TherapyModality(str, Enum):
    """Therapeutic modalities available, as the provider writes them."""
    CBT = "cbt"
    DBT = "dbt"
    ACT = "act"
    MI = "mi"
    MINDFULNESS = "mindfulness"
    SFBT = "sfbt"
    PSYCHOEDUCATION = "psychoeducation"


class TechniqueCategory(str, Enum):
    """Categories of therapeutic techniques, as the provider writes them."""
    COGNITIVE_RESTRUCTURING = "cognitive_restructuring"
    BEHAVIORAL_ACTIVATION = "behavioral_activation"
    EXPOSURE = "exposure"
    MINDFULNESS_SKILL = "mindfulness_skill"
    DISTRESS_TOLERANCE = "distress_tolerance"
    EMOTION_REGULATION = "emotion_regulation"
    INTERPERSONAL = "interpersonal"
    VALUES_WORK = "values_work"
    RELAXATION = "relaxation"
    PROBLEM_SOLVING = "problem_solving"
    THOUGHT_RECORDS = "thought_records"
    DEFUSION = "defusion"
    ACCEPTANCE = "acceptance"


def _known[E: Enum](kind: type[E], value: Any) -> E | None:
    """The member of ``kind``, or None: a value that is new to us must not cost the user the reply."""
    try:
        return kind(value)
    except ValueError:
        return None


class TherapyAgentSettings(BaseSettings):
    """Configuration for the therapy agent."""
    # The peer URL that every service reads; the agent's own prefix does not apply to it.
    service_url: str = Field(
        default="http://localhost:8006",
        validation_alias=AliasChoices("SERVICE_THERAPY_SERVICE_URL", "service_url"),
    )
    default_modality: str = Field(default="CBT")
    enable_homework: bool = Field(default=True)
    model_config = SettingsConfigDict(
        env_prefix="ORCHESTRATOR_THERAPY_AGENT_",
        env_file=".env",
        extra="ignore"
    )


@dataclass
class TechniqueDTO:
    """Therapeutic technique data."""
    technique_id: str
    name: str
    modality: TherapyModality | None
    category: TechniqueCategory | None
    description: str
    duration_minutes: int = 15
    requires_homework: bool = False
    contraindications: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TechniqueDTO:
        return cls(technique_id=data.get("technique_id", str(uuid4())), name=data.get("name", ""), modality=_known(TherapyModality, data.get("modality")), category=_known(TechniqueCategory, data.get("category")), description=data.get("description", ""), duration_minutes=data.get("duration_minutes", 15), requires_homework=data.get("requires_homework", False), contraindications=data.get("contraindications", []))

    def to_dict(self) -> dict[str, Any]:
        return {"technique_id": self.technique_id, "name": self.name, "modality": self.modality.value if self.modality else None, "category": self.category.value if self.category else None, "description": self.description, "duration_minutes": self.duration_minutes, "requires_homework": self.requires_homework, "contraindications": self.contraindications}


@dataclass
class HomeworkDTO:
    """Homework assignment data."""
    homework_id: str
    title: str
    description: str
    technique_id: str
    due_date: str | None = None
    completed: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HomeworkDTO:
        return cls(homework_id=data.get("homework_id", str(uuid4())), title=data.get("title", ""), description=data.get("description", ""), technique_id=data.get("technique_id", ""), due_date=data.get("due_date"), completed=data.get("completed", False))

    def to_dict(self) -> dict[str, Any]:
        return {"homework_id": self.homework_id, "title": self.title, "description": self.description, "technique_id": self.technique_id, "due_date": self.due_date, "completed": self.completed}


@dataclass
class TherapyResponse:
    """Response from therapy service."""
    response_text: str
    current_phase: SessionPhase
    technique_applied: TechniqueDTO | None
    homework_assigned: list[HomeworkDTO]
    safety_alerts: list[str]
    next_steps: list[str]
    processing_time_ms: float

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TherapyResponse:
        """
        Read an answer of the provider.

        Raises:
            AttributeError, TypeError, ValueError: It has no text, or a part that cannot be read.
        """
        text, technique_data = data.get("response_text"), data.get("technique_applied")
        if not isinstance(text, str):
            raise TypeError("the reply of the therapy service has no text")
        return cls(response_text=text, current_phase=_known(SessionPhase, data.get("current_phase")) or SessionPhase.WORKING, technique_applied=TechniqueDTO.from_dict(technique_data) if technique_data else None, homework_assigned=[HomeworkDTO.from_dict(h) for h in data.get("homework_assigned", [])], safety_alerts=data.get("safety_alerts", []), next_steps=data.get("next_steps", []), processing_time_ms=float(data.get("processing_time_ms", 0.0)))


class TherapyServiceClient:
    """The calls to the Therapy Service. The transport, with its token and its limits, is ``agent_client``."""

    async def start_session(
        self, user_id: str, treatment_plan_id: str, *, idempotency_key: str | None = None
    ) -> httpx.Response:
        """Start a session. The context stays empty: the orchestrator asserts no diagnosis (D-30)."""
        return await agent_client(_THERAPY_SERVICE).post_json(
            "/api/v1/therapy/sessions/start",
            {"user_id": user_id, "treatment_plan_id": treatment_plan_id, "context": {}},
            user_id=user_id,
            idempotency_key=idempotency_key,
        )

    async def process_message(
        self,
        session_id: str,
        user_id: str,
        message: str,
        conversation_history: list[dict[str, str]],
        *,
        locale: str = DEFAULT_LOCALE,
        chat_session_id: str | None = None,
        risk_level: str | None = None,
        crisis_watch: dict[str, Any] | None = None,
        crisis_watch_unknown: bool = False,
        idempotency_key: str | None = None,
    ) -> httpx.Response:
        """Send a message to a session. Any answer is returned: a failure can carry the risk of the message.

        ``chat_session_id`` is the id under which the memory service has the turns of the chat, ``risk_level`` what the
        turn's safety check found, ``crisis_watch`` the running watch of the thread, and ``crisis_watch_unknown`` says that
        nobody could read whether one runs (WS-15.F5)."""
        # REV-31: the therapy service mounts its router under /api/v1/therapy
        # (main.py include_router prefix). The bare /sessions/... path 404'd, and
        # the orchestrator silently degraded to a canned therapy reply.
        return await agent_client(_THERAPY_SERVICE).post_json(
            f"/api/v1/therapy/sessions/{session_id}/message",
            {
                "session_id": session_id,
                "user_id": user_id,
                "message": message,
                "conversation_history": conversation_history,
                "locale": locale,
                "chat_session_id": chat_session_id,
                "risk_level": risk_level,
                "crisis_watch": crisis_watch,
                "crisis_watch_unknown": crisis_watch_unknown,
            },
            user_id=user_id,
            idempotency_key=idempotency_key,
        )

    async def get_techniques(self, modality: str | None = None) -> list[TechniqueDTO]:
        """Get available therapeutic techniques. No user is involved, so the token names none."""
        response = await agent_client(_THERAPY_SERVICE).get_json(
            "/api/v1/therapy/techniques", params={"modality": modality} if modality else {}
        )
        response.raise_for_status()
        return [TechniqueDTO.from_dict(t) for t in response.json()]


def _uuid(value: Any) -> UUID | None:
    try:
        return UUID(str(value))
    except ValueError:
        return None


def _running_watch(state: OrchestratorState) -> dict[str, Any] | None:
    """
    The thread's crisis watch as the provider reads it; None when none runs.

    The graph answers a crisis without the provider, so with the calm messages after it this is all that the provider
    hears of the crisis.

    Raises:
        ValueError: A watch runs, but nobody can say which: it could not be read, or it is damaged.
    """
    if not (state.get("safety_flags") or {}).get("watch_active"):
        return None
    watch: dict[str, Any] = state.get("crisis_watch") or {}
    try:
        times = {name: datetime.fromisoformat(watch[name]) for name in ("started_at", "until")}
        turns = watch["turns_remaining"]
    except (KeyError, TypeError) as e:
        raise ValueError("not a crisis watch") from e
    if any(time.tzinfo is None for time in times.values()) or type(turns) is not int or turns < 0:
        raise ValueError("not a crisis watch")
    return {"level": max_level("ELEVATED", watch.get("level")).value,
            **{name: time.isoformat() for name, time in times.items()}, "turns_left": turns}


def _with_our_list(reply: str, locale: str | None) -> str:
    """
    ``reply`` with the crisis resources as this service lists them.

    The provider lists them when it knows of a risk, and the graph adds them to each reply in a crisis watch and at
    ELEVATED, unless it finds its own list there. So the user would read every contact twice.
    """
    served = served_locale(locale)  # nothing is served here, so the counter of served fallbacks must not move
    resources = FALLBACK_RESOURCES if served == UNDETERMINED_LOCALE else crisis_resources(served)
    listed = "\n".join(f"• {resource['name']}: {resource['contact']}" for resource in resources)
    return reply.replace(listed, safety_footer(resources).partition("\n")[2])


def _session_is_lost(response: httpx.Response, body: Any) -> bool:
    """Until WS-15.11 the provider answers 200 without a text for a session, or a plan, that it does not know."""
    if response.status_code in _SESSION_LOST_STATUSES:
        return True
    if not response.is_success or not isinstance(body, dict):
        return False
    text = body.get("response_text")
    return text is None or (isinstance(text, str) and not text.strip())


class _TherapyTurn:
    """One turn with the provider: the session of the thread, and the risk that the answers name."""

    def __init__(self, client: TherapyServiceClient, state: OrchestratorState) -> None:
        self._client = client
        self._state = state
        self._user_id = str(UUID(state.get("user_id", "")))
        treatment = state.get("active_treatment")
        self._treatment: dict[str, Any] = treatment if isinstance(treatment, dict) else {}
        self.risk = ProviderRisk("therapy", ("safety_alerts", "risk_categories"))
        self._found = found_level(state.get("safety_flags") or {})
        self._degraded: list[str] = []
        # What the turn changes in the state, whether or not it ends with a reply.
        self.update: dict[str, Any] = {}

    async def converse(self) -> TherapyResponse:
        """
        The provider's reply to the current message, in the session of the thread.

        A lost session is replaced once, and the message sent again.

        Raises:
            TherapySessionLost: The new session was lost as well.
            Exception: No session could be started, or the message got no reply that can be read.
        """
        session_id = await self._session_of_the_thread() or await self._start("start")
        response, body = await self._send(session_id)
        if _session_is_lost(response, body):
            logger.warning("therapy_session_lost", status_code=response.status_code)
            await self._forget()  # first, so that a start that fails does not leave the dead id
            response, body = await self._send(await self._start("restart"))
            if _session_is_lost(response, body):
                await self._forget()
                raise TherapySessionLost
        response.raise_for_status()
        result = TherapyResponse.from_dict(body)
        note_known_to_therapy(max_level(self._found, self.risk.level), self.risk.categories)
        result.response_text = _with_our_list(result.response_text, self._state.get("locale"))
        if result.current_phase is SessionPhase.POST_SESSION:
            await self._forget()
        return result

    async def _session_of_the_thread(self) -> UUID | None:
        """The session that the registry names, else the one of the last checkpoint."""
        binding = await thread_binding(self._state)
        known = _uuid(self._treatment.get("therapy_session_id"))
        session_id = (binding.therapy_session_id if binding else None) or known
        if session_id is None:
            return None
        plan_id = _uuid(self._treatment.get("treatment_plan_id")) if session_id == known else None
        self._activate(session_id, plan_id)
        return session_id

    async def _start(self, operation: str) -> UUID:
        response = await self._client.start_session(
            self._user_id, self._default_plan_id(), idempotency_key=idempotency_key(self._state, "therapy", operation)
        )
        response.raise_for_status()
        started = response.json()
        session_id = UUID(started["session_id"])
        self._activate(session_id, _uuid(started.get("treatment_plan_id")))
        await store_provider_session(self._state, "therapy", session_id)
        return session_id

    async def _send(self, session_id: UUID) -> tuple[httpx.Response, Any]:
        try:
            watch, unknown = _running_watch(self._state), False
        except ValueError:
            watch, unknown = None, True  # the graph counts it as running, for this message
        response = await self._client.process_message(
            session_id=str(session_id),
            user_id=self._user_id,
            message=self._state.get("current_message", ""),
            conversation_history=conversation_history(self._state),
            locale=self._state.get("locale") or DEFAULT_LOCALE,  # resolved when the turn began (D-29)
            chat_session_id=str(session_uuid(str(self._state.get("session_id", "")))),  # as the memory node stores it
            risk_level=self._found.value,
            crisis_watch=watch,
            crisis_watch_unknown=unknown,
            idempotency_key=idempotency_key(self._state, "therapy", "message"),
        )
        body = answer_body(response)
        # Before anything that can fail: the risk must not depend on the rest of the answer.
        self.risk.note(body)
        self._degraded += reason_codes(body)
        return response, body

    @property
    def degraded(self) -> list[str]:
        """What the answers say that they did without, such as llm_unavailable; also those of a failure."""
        return list(dict.fromkeys(self._degraded))

    async def _forget(self) -> None:
        self.update["active_treatment"] = None
        await store_provider_session(self._state, "therapy", None)

    def _activate(self, session_id: UUID, plan_id: UUID | None) -> None:
        self.update["active_treatment"] = {
            "therapy_session_id": str(session_id),
            "treatment_plan_id": str(plan_id or self._default_plan_id()),
        }

    def _default_plan_id(self) -> str:
        """The user's plan: always the same id, so that it survives this process."""
        return str(uuid5(NAMESPACE_URL, f"solace:therapy-plan:{self._user_id}"))


class TherapyAgent:
    """
    Therapy coordination agent for the orchestrator.
    Coordinates with Therapy Service for evidence-based interventions.
    """

    def __init__(self, settings: TherapyAgentSettings | None = None) -> None:
        self._settings = settings or TherapyAgentSettings()
        self._client = TherapyServiceClient()
        self._session_count = 0

    async def process(self, state: OrchestratorState) -> dict[str, Any]:
        """
        Process state and provide therapeutic response.
        This is the main LangGraph node function.

        Args:
            state: Current orchestrator state

        Returns:
            State updates dictionary
        """
        self._session_count += 1
        user_id = state.get("user_id", "")
        message = state.get("current_message", "")
        intent = state.get("intent", "general_chat")
        memory_context = state.get("memory_context", {})

        logger.info(
            "therapy_agent_processing",
            user_id=user_id,
            message_length=len(message),
            intent=intent,
            has_memory_context=bool(memory_context),
            context_tokens=memory_context.get("total_tokens", 0) if memory_context else 0,
        )
        turn: _TherapyTurn | None = None
        try:
            async with agent_node_budget():
                turn = _TherapyTurn(self._client, state)
                result = await turn.converse()
            return {**self._build_state_update(result, turn.risk.categories), **self._found_by(turn)}
        except Exception as e:
            logger.error("therapy_agent_error", error_type=type(e).__name__)
            found = self._found_by(turn) if turn else {}
            fallback = self._build_fallback_response(message, intent, e)
            return {**fallback, **found, "degraded": [*found.get("degraded", []), *fallback["degraded"]]}

    @staticmethod
    def _found_by(turn: _TherapyTurn) -> dict[str, Any]:
        """The state updates of a turn that do not depend on its reply."""
        update = {**turn.update, "degraded": turn.degraded} if turn.degraded else turn.update
        flags = turn.risk.safety_flags()
        if flags is None:
            return update
        logger.warning("therapy_agent_risk_reported", risk_level=flags["risk_level"], categories=flags["categories"])
        return {**update, "safety_flags": flags}

    def _build_state_update(self, result: TherapyResponse, alert_codes: list[str]) -> dict[str, Any]:
        """Build state update from therapy response. ``alert_codes`` stand for its alerts, which can be free text."""
        technique_data = result.technique_applied.to_dict() if result.technique_applied else None
        homework_data = [h.to_dict() for h in result.homework_assigned]
        agent_result = AgentResult(
            agent_type=AgentType.THERAPY,
            success=True,
            response_content=result.response_text,
            confidence=0.85,
            processing_time_ms=result.processing_time_ms,
            metadata={
                "session_phase": result.current_phase.value,
                "technique_applied": technique_data,
                "homework_count": len(result.homework_assigned),
                "safety_alerts": alert_codes,
                "next_steps": result.next_steps,
            },
        )
        logger.info(
            "therapy_agent_complete",
            phase=result.current_phase.value,
            technique_applied=technique_data is not None,
            homework_assigned=len(result.homework_assigned),
        )
        state_update: dict[str, Any] = {
            "agent_results": [agent_result.to_dict()],
        }
        if homework_data:
            state_update["metadata"] = {
                "assigned_homework": homework_data,
            }
        return state_update

    def _build_fallback_response(self, message: str, intent: str, error: Exception | None = None) -> dict[str, Any]:
        """Build fallback response when Therapy Service is unavailable. ``error`` is counted, and degrades the turn."""
        response = self._generate_fallback_content(message, intent)
        agent_result = AgentResult(
            agent_type=AgentType.THERAPY,
            success=True,
            response_content=response,
            confidence=0.6,
            metadata={"fallback_mode": True, "intent": intent},
        )
        logger.warning("therapy_agent_fallback_used", intent=intent)
        return {
            **({"degraded": [record_fallback("therapy", fallback_reason(error))]} if error else {}),
            "agent_results": [agent_result.to_dict()],
        }

    def _generate_fallback_content(self, message: str, intent: str) -> str:
        """Generate fallback therapeutic content based on intent."""
        message_lower = message.lower()
        if intent == "emotional_support":
            return self._emotional_support_response(message_lower)
        if intent == "coping_strategy":
            return self._coping_strategy_response(message_lower)
        if intent == "treatment_inquiry":
            return self._treatment_inquiry_response(message_lower)
        return self._general_therapy_response(message_lower)

    def _emotional_support_response(self, message: str) -> str:
        """Generate emotional support response."""
        if any(word in message for word in ["anxious", "worried", "scared"]):
            return (
                "It sounds like you're experiencing some anxiety right now. "
                "That's a really difficult feeling to sit with. One thing that can help "
                "is to take a moment to ground yourself - notice five things you can see "
                "around you right now. This can help bring you back to the present moment."
            )
        if any(word in message for word in ["sad", "down", "depressed"]):
            return (
                "I hear that you're feeling down right now. Those feelings are valid, "
                "and it takes courage to acknowledge them. Sometimes when we feel low, "
                "even small acts of self-care can make a difference. "
                "Is there something gentle you could do for yourself today?"
            )
        return (
            "It sounds like you're going through a difficult time. "
            "I want you to know that your feelings are valid and you don't have to "
            "face this alone. What matters most to you right now?"
        )

    def _coping_strategy_response(self, message: str) -> str:
        """Generate coping strategy response."""
        if any(word in message for word in ["stress", "overwhelmed"]):
            return (
                "When feeling overwhelmed, it can help to break things down into smaller, "
                "manageable steps. Try this: write down one small thing you can do right now, "
                "just one step. Sometimes taking that first small action can help reduce "
                "the feeling of being overwhelmed."
            )
        return (
            "Building coping skills takes practice, and it's great that you're thinking "
            "about this. One evidence-based technique is the STOP skill: Stop what you're "
            "doing, Take a step back, Observe your thoughts and feelings, and then "
            "Proceed mindfully. Would you like to try this together?"
        )

    def _treatment_inquiry_response(self, message: str) -> str:
        """Generate treatment inquiry response."""
        return (
            "There are several evidence-based approaches that can help with what you're "
            "experiencing. Cognitive Behavioral Therapy (CBT) focuses on the connection "
            "between thoughts, feelings, and behaviors. Mindfulness-based approaches help "
            "you relate differently to difficult thoughts and feelings. "
            "Would you like to explore any of these approaches further?"
        )

    def _general_therapy_response(self, message: str) -> str:
        """Generate general therapeutic response."""
        return (
            "Thank you for sharing that with me. It takes courage to open up about "
            "what you're experiencing. I'm here to support you in exploring these "
            "feelings and finding ways to move forward. "
            "What feels most important to focus on right now?"
        )

    def get_statistics(self) -> dict[str, Any]:
        """Get agent statistics."""
        return {
            "total_sessions": self._session_count,
            "service_url": self._settings.service_url,
            "homework_enabled": self._settings.enable_homework,
            "default_modality": self._settings.default_modality,
        }


_cached_therapy_agent: TherapyAgent | None = None


async def therapy_agent_node(state: OrchestratorState) -> dict[str, Any]:
    """
    LangGraph node function for therapy agent processing.

    It never fails the graph, not even with an invalid setting: the replies of the other agents would be lost with it.

    Args:
        state: Current orchestrator state

    Returns:
        State updates dictionary
    """
    global _cached_therapy_agent
    try:
        if _cached_therapy_agent is None:
            _cached_therapy_agent = TherapyAgent()
        return await _cached_therapy_agent.process(state)
    except Exception as e:
        logger.error("therapy_agent_node_failed", error_type=type(e).__name__, invalid_settings=invalid_settings(e))
        # With the declared defaults, whatever the environment says.
        agent = TherapyAgent(TherapyAgentSettings.model_construct())
        return agent._build_fallback_response(state.get("current_message", ""), state.get("intent", "general_chat"), e)
