"""
Solace-AI Orchestrator Service - Diagnosis Agent.
Coordinates with the Diagnosis Service, one session for each thread. The turn gets symptoms and risk only: hypotheses and
the provider's texts are neither shown nor kept (D-30).
"""
from __future__ import annotations
import asyncio
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum
from typing import Any, Literal
from uuid import UUID, uuid4
import httpx
import structlog
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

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
from .provider_sessions import (
    ProviderRisk,
    answer_body,
    conversation_history,
    reason_codes,
    store_provider_session,
    thread_binding,
)

logger = structlog.get_logger(__name__)

_DIAGNOSIS_SERVICE = "diagnosis-service"
# How long anybody waits for the end of a session. The provider drops one that is never ended.
END_SECONDS = 2.0
MAX_CALM_SESSIONS = 10_000

# The sessions whose last message was assessed without a crisis, with their number of assessments, oldest first. Only
# these are ended for an absent user: the provider's crisis watch lives in the session, and the binding has no phase.
# This works in one orchestrator process only: a message that another one still assesses, or that failed there, does not
# change the binding. Before a second worker or replica runs, the registry must hold a mark from before each assessment.
_calm_after: dict[UUID, int] = {}


class DiagnosisSessionRefused(Exception):  # noqa: N818 - says what happened, like ThreadNotOwned
    """The provider does not let this user use the session (403)."""


class DiagnosisPhase(str, Enum):
    """Phases in the diagnosis conversation, as the provider writes them."""
    RAPPORT = "rapport"
    HISTORY = "history"
    ASSESSMENT = "assessment"
    DIAGNOSIS = "diagnosis"
    CLOSURE = "closure"
    CRISIS = "crisis"


class SymptomType(str, Enum):
    """Types of symptoms, as the provider writes them."""
    POSITIVE = "positive"
    NEGATIVE = "negative"
    COGNITIVE = "cognitive"
    BEHAVIORAL = "behavioral"
    SOMATIC = "somatic"
    EMOTIONAL = "emotional"


from solace_common.enums import SeverityLevel  # noqa: E402


class DiagnosisAgentSettings(BaseSettings):
    """Configuration for the diagnosis agent."""
    # The peer URL that every service reads; the agent's own prefix does not apply to it.
    service_url: str = Field(
        default="http://localhost:8004",
        validation_alias=AliasChoices("SERVICE_DIAGNOSIS_SERVICE_URL", "service_url"),
    )
    enable_differential: bool = Field(default=True)
    enable_reasoning_chain: bool = Field(default=True)
    min_confidence_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    # The successful assessments of one provider session; then the next message starts another one.
    session_max_turns: int = Field(
        default=12, ge=1,
        validation_alias=AliasChoices("ORCHESTRATOR_DIAGNOSIS_SESSION_MAX_TURNS", "session_max_turns"),
    )
    model_config = SettingsConfigDict(
        env_prefix="ORCHESTRATOR_DIAGNOSIS_AGENT_",
        env_file=".env",
        extra="ignore"
    )


@dataclass
class SymptomDTO:
    """Symptom data from diagnosis assessment."""
    symptom_id: str
    name: str
    description: str
    symptom_type: SymptomType
    severity: SeverityLevel
    confidence: float
    onset: str | None = None
    duration: str | None = None
    frequency: str | None = None
    triggers: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SymptomDTO:
        return cls(symptom_id=data.get("symptom_id", str(uuid4())), name=data.get("name", ""), description=data.get("description", ""), symptom_type=SymptomType(data.get("symptom_type", "emotional")), severity=SeverityLevel(data.get("severity", "MILD")), confidence=float(data.get("confidence", 0.5)), onset=data.get("onset"), duration=data.get("duration"), frequency=data.get("frequency"), triggers=data.get("triggers", []))

    def to_dict(self) -> dict[str, Any]:
        return {"symptom_id": self.symptom_id, "name": self.name, "description": self.description, "symptom_type": self.symptom_type.value, "severity": self.severity.value, "confidence": self.confidence, "onset": self.onset, "duration": self.duration, "frequency": self.frequency, "triggers": self.triggers}


@dataclass
class HypothesisDTO:
    """Diagnostic hypothesis from differential diagnosis."""
    hypothesis_id: str
    name: str
    confidence: float
    dsm5_code: str | None = None
    icd11_code: str | None = None
    criteria_met: list[str] = field(default_factory=list)
    criteria_missing: list[str] = field(default_factory=list)
    supporting_evidence: list[str] = field(default_factory=list)
    contra_evidence: list[str] = field(default_factory=list)
    severity: SeverityLevel = SeverityLevel.MILD

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HypothesisDTO:
        return cls(hypothesis_id=data.get("hypothesis_id", str(uuid4())), name=data.get("name", ""), confidence=float(data.get("confidence", 0.0)), dsm5_code=data.get("dsm5_code"), icd11_code=data.get("icd11_code"), criteria_met=data.get("criteria_met", []), criteria_missing=data.get("criteria_missing", []), supporting_evidence=data.get("supporting_evidence", []), contra_evidence=data.get("contra_evidence", []), severity=SeverityLevel(data.get("severity", "MILD")))

    def to_dict(self) -> dict[str, Any]:
        return {"hypothesis_id": self.hypothesis_id, "name": self.name, "confidence": self.confidence, "dsm5_code": self.dsm5_code, "icd11_code": self.icd11_code, "criteria_met": self.criteria_met, "criteria_missing": self.criteria_missing, "supporting_evidence": self.supporting_evidence, "contra_evidence": self.contra_evidence, "severity": self.severity.value}


@dataclass
class DifferentialDTO:
    """Differential diagnosis result."""
    primary: HypothesisDTO | None = None
    alternatives: list[HypothesisDTO] = field(default_factory=list)
    ruled_out: list[str] = field(default_factory=list)
    missing_info: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DifferentialDTO:
        primary_data = data.get("primary")
        return cls(primary=HypothesisDTO.from_dict(primary_data) if primary_data else None, alternatives=[HypothesisDTO.from_dict(h) for h in data.get("alternatives", [])], ruled_out=data.get("ruled_out", []), missing_info=data.get("missing_info", []))

    def to_dict(self) -> dict[str, Any]:
        return {"primary": self.primary.to_dict() if self.primary else None, "alternatives": [h.to_dict() for h in self.alternatives], "ruled_out": self.ruled_out, "missing_info": self.missing_info}


def _readable_symptoms(listed: list[Any]) -> list[SymptomDTO]:
    """The symptoms that can be read. The provider would refuse any other one (422), with each later message."""
    symptoms = []
    for data in listed:
        try:
            symptom = SymptomDTO.from_dict(data)
            UUID(symptom.symptom_id)
        except (AttributeError, TypeError, ValueError):
            continue
        if isinstance(symptom.name, str):
            symptoms.append(symptom)
    if len(symptoms) < len(listed):
        logger.warning("diagnosis_symptoms_not_read", count=len(listed) - len(symptoms))
    return symptoms


def _restated(known: SymptomDTO, said: SymptomDTO) -> SymptomDTO:
    """A known symptom that is named again, as the provider merges it: the higher severity, and the details it lacked."""
    details = {name: getattr(known, name) or getattr(said, name) for name in ("onset", "duration", "frequency", "triggers")}
    return replace(known, severity=max(known.severity, said.severity, key=list(SeverityLevel).index), **details)


def _phase(value: Any) -> DiagnosisPhase | None:
    """The phase, or None: a value that is new to us must not cost the turn its signals."""
    try:
        return DiagnosisPhase(value)
    except ValueError:
        return None


@dataclass
class AssessmentResult:
    """The signals of an assessment. What it says in words, and its hypotheses, are not read (D-30)."""
    # Only what the message added: the provider keeps the rest itself.
    extracted_symptoms: list[SymptomDTO]
    confidence_score: float
    current_phase: DiagnosisPhase | None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AssessmentResult:
        """
        Read an answer of the provider.

        Raises:
            AttributeError, TypeError, ValueError: It has no list of symptoms, or a confidence that is no number.
        """
        listed = data.get("extracted_symptoms")
        if not isinstance(listed, list):
            raise TypeError("the answer of the diagnosis service has no symptoms")
        return cls(extracted_symptoms=_readable_symptoms(listed), confidence_score=float(data.get("confidence_score", 0.0)), current_phase=_phase(data.get("phase")))


class DiagnosisServiceClient:
    """The calls to the Diagnosis Service. The transport, with its token and its limits, is ``agent_client``."""

    async def start_session(self, user_id: str, *, idempotency_key: str | None = None) -> httpx.Response:
        """Start a session."""
        return await agent_client(_DIAGNOSIS_SERVICE).post_json(
            "/api/v1/diagnosis/session/start", {"user_id": user_id}, user_id=user_id, idempotency_key=idempotency_key
        )

    async def assess(
        self,
        user_id: str,
        session_id: str,
        message: str,
        conversation_history: list[dict[str, str]],
        existing_symptoms: list[dict[str, Any]] | None = None,
        current_phase: str = DiagnosisPhase.RAPPORT.value,
        *,
        idempotency_key: str | None = None,
    ) -> httpx.Response:
        """Have a message assessed in a session. Any answer is returned: a failure can carry the risk of the message."""
        # REV-31: diagnosis service mounts under /api/v1/diagnosis (main.py). The
        # bare /assess path 404'd (sibling assessment_agent already used the prefix).
        return await agent_client(_DIAGNOSIS_SERVICE).post_json(
            "/api/v1/diagnosis/assess",
            {
                "user_id": user_id,
                "session_id": session_id,
                "message": message,
                "conversation_history": conversation_history,
                "existing_symptoms": existing_symptoms or [],
                "current_phase": current_phase,
            },
            user_id=user_id,
            idempotency_key=idempotency_key,
        )

    async def end_session(self, user_id: str, session_id: str, *, idempotency_key: str | None = None) -> httpx.Response:
        """End a session, without the summary: it names a hypothesis (D-30)."""
        return await agent_client(_DIAGNOSIS_SERVICE).post_json(
            "/api/v1/diagnosis/session/end",
            {"user_id": user_id, "session_id": session_id, "generate_summary": False},
            user_id=user_id,
            idempotency_key=idempotency_key,
        )

    async def extract_symptoms(
        self,
        message: str,
        conversation_history: list[dict[str, Any]],
        user_id: str | None = None,
    ) -> list[SymptomDTO]:
        """Extract symptoms from message without full assessment, on behalf of ``user_id`` when given."""
        response = await agent_client(_DIAGNOSIS_SERVICE).post_json(
            "/api/v1/diagnosis/extract-symptoms",
            {"message": message, "conversation_history": conversation_history},
            user_id=user_id,
        )
        response.raise_for_status()
        return [SymptomDTO.from_dict(s) for s in response.json().get("symptoms", [])]


async def _end_session(state: OrchestratorState, user_id: str, session_id: UUID, *, key: str | None = None) -> None:
    """
    Forget the session of the thread, then end it at the provider. Never raises.

    In this order, so that a message that comes meanwhile starts a session, and an end that fails leaves no dead id.
    """
    _calm_after.pop(session_id, None)
    await store_provider_session(state, "diagnosis", None, diagnosis_turns=0)
    try:
        # Not the limit of the client, which counts as a failure of the provider: after a few slow ends nobody would
        # ask it about a message.
        async with asyncio.timeout(END_SECONDS):
            response = await DiagnosisServiceClient().end_session(user_id, str(session_id), idempotency_key=key)
        response.raise_for_status()
    except Exception as e:
        logger.warning("diagnosis_session_not_ended", error_type=type(e).__name__)


async def end_provider_sessions(thread_id: str, user_id: str) -> None:
    """
    End the diagnosis session of a thread that its user has left. Never raises, and takes ``END_SECONDS`` at most.

    A session stays, until its user comes back or the provider drops it, unless this process knows that the last message
    that it sent there was calm, and no other process has had one assessed since (see ``_calm_after`` for what that
    misses). The therapy session goes on too: the active treatment stays with the thread.
    """
    state = OrchestratorState(thread_id=thread_id, user_id=user_id)
    try:
        async with asyncio.timeout(END_SECONDS):
            binding = await thread_binding(state)
            if binding is None or binding.diagnosis_session_id is None:
                return
            if _calm_after.get(binding.diagnosis_session_id) != binding.diagnosis_turns:
                logger.info("diagnosis_session_left_open")
                return
            await _end_session(state, binding.user_id, binding.diagnosis_session_id)
    except TimeoutError:
        logger.warning("diagnosis_session_not_ended", error_type="TimeoutError")


class DiagnosisTurn:
    """One turn with the provider: the session of the thread, and what the answers say about the message."""

    def __init__(self, state: OrchestratorState, max_turns: int, *, operation: str = "assess") -> None:
        """``operation`` names the assessment in its idempotency key."""
        self._client = DiagnosisServiceClient()
        self._state = state
        self._user_id = str(UUID(state.get("user_id", "")))
        self._max_turns = max_turns
        self._operation = operation
        known = state.get("metadata", {}).get("existing_symptoms") or []
        self._symptoms = _readable_symptoms(known)
        self._phase = DiagnosisPhase.RAPPORT
        self._assessed = 0  # messages of this session, with a successful assessment
        self._risk = ProviderRisk("diagnosis", ("safety_flags", "risk_categories"))
        self._degraded: list[str] = []
        self.result: AssessmentResult | None = None

    async def assess(self) -> None:
        """
        Have the current message assessed, in the session of the thread; ``result`` holds the outcome.

        A lost session is replaced once, and the message sent again: only that starts the provider's crisis watch.

        Raises:
            DiagnosisSessionRefused: The session is not this user's, or the provider refuses the user.
            Exception: No session could be started, the message got no answer that can be read, or the node's time was
                over. ``result`` stands when that came after the assessment.
        """
        session_id = await self._session_of_the_thread() or await self._start("start")
        response, body = await self._send(session_id)
        if response.status_code == 404:
            logger.warning("diagnosis_session_lost")
            await self._forget()  # first, so that a start that fails does not leave the dead id
            session_id = await self._start("restart")
            response, body = await self._send(session_id)
            if response.status_code == 404:
                await self._forget()
        if response.status_code == 403:
            raise DiagnosisSessionRefused
        response.raise_for_status()
        self._keep(AssessmentResult.from_dict(body))
        await self._store_or_end(session_id)

    def update(self) -> dict[str, Any]:
        """The state updates of the turn, whether or not the message was assessed."""
        update: dict[str, Any] = {}
        if self.result:
            update["metadata"] = {
                "diagnosis_phase": self._phase.value,
                "existing_symptoms": [s.to_dict() for s in self._symptoms],
            }
        if self._degraded:
            update["degraded"] = list(dict.fromkeys(self._degraded))
        if flags := self._risk.safety_flags():
            logger.warning("diagnosis_risk_reported", risk_level=flags["risk_level"], categories=flags["categories"])
            update["safety_flags"] = flags
        return update

    def signals(self) -> dict[str, Any]:
        """What the result of an agent says about the assessment."""
        return {"symptoms_count": len(self.result.extracted_symptoms), "phase": self._phase.value} if self.result else {}

    async def _session_of_the_thread(self) -> UUID | None:
        binding = await thread_binding(self._state)
        if binding is None or binding.diagnosis_session_id is None:
            return None
        _calm_after.pop(binding.diagnosis_session_id, None)  # until the answer to this message
        self._assessed = binding.diagnosis_turns
        if self._assessed:  # else the state still has the phase of the session before
            self._phase = _phase(self._state.get("metadata", {}).get("diagnosis_phase")) or self._phase
        return binding.diagnosis_session_id

    async def _start(self, operation: str) -> UUID:
        response = await self._client.start_session(self._user_id, idempotency_key=self._key(operation))
        response.raise_for_status()
        started = response.json()
        session_id = UUID(started["session_id"])
        self._phase, self._assessed = _phase(started.get("initial_phase")) or DiagnosisPhase.RAPPORT, 0
        await store_provider_session(self._state, "diagnosis", session_id, diagnosis_turns=0)
        return session_id

    async def _send(self, session_id: UUID) -> tuple[httpx.Response, Any]:
        response = await self._client.assess(
            user_id=self._user_id,
            session_id=str(session_id),
            message=self._state.get("current_message", ""),
            conversation_history=conversation_history(self._state),
            existing_symptoms=[s.to_dict() for s in self._symptoms],
            current_phase=self._phase.value,
            idempotency_key=self._key(self._operation),
        )
        body = answer_body(response)
        # Before anything that can fail: the risk must not depend on the rest of the answer.
        self._risk.note(body)
        self._degraded += reason_codes(body)
        return response, body

    def _keep(self, result: AssessmentResult) -> None:
        self.result = result
        self._phase = result.current_phase or self._phase
        self._assessed += 1
        # A new session of the provider knows none of them, so a symptom can come again milder or without its details.
        merged: dict[str, SymptomDTO] = {}
        for symptom in [*self._symptoms, *result.extracted_symptoms]:
            name = symptom.name.lower()
            merged[name] = _restated(merged[name], symptom) if name in merged else symptom
        self._symptoms = list(merged.values())

    async def _store_or_end(self, session_id: UUID) -> None:
        """Keep the session for the next message, unless it is over. A crisis holds it: its watch lives in there."""
        in_crisis = self._phase is DiagnosisPhase.CRISIS or self._risk.is_crisis
        if not in_crisis and (self._assessed >= self._max_turns or self._phase is DiagnosisPhase.CLOSURE):
            await _end_session(self._state, self._user_id, session_id, key=self._key("end"))
            return
        await store_provider_session(self._state, "diagnosis", session_id, diagnosis_turns=self._assessed)
        if not in_crisis:
            _calm_after[session_id] = self._assessed
            if len(_calm_after) > MAX_CALM_SESSIONS:
                del _calm_after[next(iter(_calm_after))]

    async def _forget(self) -> None:
        await store_provider_session(self._state, "diagnosis", None, diagnosis_turns=0)

    def _key(self, operation: str) -> str | None:
        return idempotency_key(self._state, "diagnosis", operation)


def without_provider(agent: str, error: Exception, update: dict[str, Any]) -> dict[str, Any]:
    """The ``update`` of a turn whose message nobody has assessed: counted, and with the code of ``agent``."""
    return {**update, "degraded": [*update.get("degraded", []), record_fallback(agent, fallback_reason(error))]}


class DiagnosisAgent:
    """
    Diagnosis coordination agent for the orchestrator.
    Coordinates with Diagnosis Service for symptoms and risk; it has no reply of its own.
    """

    def __init__(self, settings: DiagnosisAgentSettings | None = None) -> None:
        self._settings = settings or DiagnosisAgentSettings()
        self._assessment_count = 0

    async def process(self, state: OrchestratorState) -> dict[str, Any]:
        """
        Process state and perform diagnostic assessment.
        This is the main LangGraph node function.

        Args:
            state: Current orchestrator state

        Returns:
            State updates dictionary
        """
        self._assessment_count += 1
        message = state.get("current_message", "")
        logger.info(
            "diagnosis_agent_processing",
            user_id=state.get("user_id", ""),
            message_length=len(message),
        )
        turn: DiagnosisTurn | None = None
        try:
            async with agent_node_budget():
                turn = DiagnosisTurn(state, self._settings.session_max_turns)
                await turn.assess()
        except Exception as e:
            logger.error("diagnosis_agent_error", error_type=type(e).__name__)
            update = turn.update() if turn else {}
            if turn is None or turn.result is None:
                refused = isinstance(e, DiagnosisSessionRefused)
                failed = self._build_failed_result("session_refused") if refused else self._build_fallback_response(message)
                return {**failed, **without_provider("diagnosis", e, update)}
        return {**self._build_result(turn), **turn.update()}

    @staticmethod
    def _build_failed_result(error: str) -> dict[str, Any]:
        """The result of a message that nobody has assessed, and that no other try would help."""
        return {"agent_results": [AgentResult(agent_type=AgentType.DIAGNOSIS, success=False, error=error).to_dict()]}

    @staticmethod
    def _build_result(turn: DiagnosisTurn) -> dict[str, Any]:
        """The result of an assessed message. It has no text: the other agents of the turn answer the user (D-30)."""
        signals = turn.signals()
        logger.info("diagnosis_agent_complete", **signals)
        agent_result = AgentResult(
            agent_type=AgentType.DIAGNOSIS,
            success=True,
            response_content=None,
            confidence=turn.result.confidence_score if turn.result else 0.0,
            metadata=signals,
        )
        return {"agent_results": [agent_result.to_dict()]}

    def _build_fallback_response(self, message: str) -> dict[str, Any]:
        """Build fallback response when Diagnosis Service is unavailable."""
        symptom_indicators = [
            "feeling", "sleep", "appetite", "energy", "mood",
            "anxious", "depressed", "worried", "tired", "sad",
        ]
        message_lower = message.lower()
        detected_indicators = [ind for ind in symptom_indicators if ind in message_lower]
        if detected_indicators:
            response = (
                "Based on what you've shared, it sounds like you're experiencing "
                "some changes in how you're feeling. Could you tell me more about "
                "when these feelings started and how they've been affecting your daily life?"
            )
        else:
            response = (
                "I'd like to understand more about what you're going through. "
                "Can you share more about how you've been feeling lately?"
            )
        agent_result = AgentResult(
            agent_type=AgentType.DIAGNOSIS,
            success=True,
            response_content=response,
            confidence=0.5,
            metadata={"fallback_mode": True, "detected_indicators": detected_indicators},
        )
        logger.warning(
            "diagnosis_agent_fallback_used",
            indicators_found=len(detected_indicators),
        )
        return {
            "agent_results": [agent_result.to_dict()],
        }

    def get_statistics(self) -> dict[str, Any]:
        """Get agent statistics."""
        return {
            "total_assessments": self._assessment_count,
            "service_url": self._settings.service_url,
            "differential_enabled": self._settings.enable_differential,
        }


_cached_diagnosis_agent: DiagnosisAgent | None = None


async def diagnosis_agent_node(state: OrchestratorState) -> dict[str, Any]:
    """
    LangGraph node function for diagnosis agent processing.

    It never fails the graph, not even with an invalid setting: the replies of the other agents would be lost with it.

    Args:
        state: Current orchestrator state

    Returns:
        State updates dictionary
    """
    global _cached_diagnosis_agent
    try:
        if _cached_diagnosis_agent is None:
            _cached_diagnosis_agent = DiagnosisAgent()
        return await _cached_diagnosis_agent.process(state)
    except Exception as e:
        logger.error("diagnosis_agent_node_failed", error_type=type(e).__name__, invalid_settings=invalid_settings(e))
        # With the declared defaults, whatever the environment says.
        agent = DiagnosisAgent(DiagnosisAgentSettings.model_construct())
        return {**agent._build_fallback_response(state.get("current_message", "")), **without_provider("diagnosis", e, {})}
