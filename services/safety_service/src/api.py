"""
Solace-AI Safety Service API - Safety check and crisis management endpoints.
Provides pre-check, post-check, crisis detection, and escalation endpoints.
"""
from __future__ import annotations
from contextvars import ContextVar
from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum
from typing import Annotated, Any
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5
from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from pydantic import BaseModel, BeforeValidator, Field, WithJsonSchema, computed_field
import structlog

from .domain.service import SafetyService
from .domain.crisis_detector import CrisisLevel
from .domain.escalation import EscalationNotRecordedError

from solace_clinical import RESOURCES_VERSION, crisis_resource_set, crisis_resources, level_rank
from solace_security import audit_runtime
from solace_security.audit import AuditEventType
# Authentication dependencies from shared security library
from solace_security.middleware import (
    AuthenticatedService,
    require_service_permission,
)

logger = structlog.get_logger(__name__)
router = APIRouter(tags=["safety"])

# Every endpoint asks for one of these two (MVP-309). The orchestrator holds the first one only (D-03): it does not page through
# /escalate, because each /check at HIGH or above records its own escalation.
require_read_safety = require_service_permission("service:read:safety")
require_trigger_escalation = require_service_permission("service:escalate")

# WS-13.F5: every route that reads or records a person's risk writes one access audit row, after its answer was sent.
# The person is in the body, so each of these handlers names them here, in its first line.
_requested_subject: ContextVar[str | None] = ContextVar("safety_requested_subject", default=None)


def _body_subject(_request: Request) -> str | None:
    """The person the body names, or None when the handler did not run. Read once, so no request inherits it."""
    subject = _requested_subject.get()
    _requested_subject.set(None)
    return subject


_AUDIT_WRITE = Depends(audit_runtime.audit_phi_service_access("safety", subject=_body_subject))
_AUDIT_READ = Depends(audit_runtime.audit_phi_service_access(
    "safety", subject=_body_subject, event_type=AuditEventType.PHI_READ))  # a POST that stores nothing

# The longest text that one screen takes. A longer one is refused, never cut: the unread part could be the crisis.
_MAX_MESSAGE_LENGTH = 10000
_TURN_SALT = uuid4().hex


def _coerce_id(raw: Any, kind: str) -> UUID | None:
    """An id of a caller as a UUID: a UUID is itself, and anything else is mapped, always to the same one.

    It never fails, because an id that cannot be read must not stop a crisis screen.
    """
    if raw is None or isinstance(raw, UUID):
        return raw
    text = str(raw)
    try:
        return UUID(text)
    except ValueError:
        return uuid5(NAMESPACE_URL, f"solace:{kind}:{text}".encode("utf-8", "surrogatepass"))


def _coerce_session_id(raw: Any) -> UUID | None:
    """The same mapping as ``session_uuid`` of the orchestrator, so that a clinician finds the session from both sides."""
    return _coerce_id(raw, "session")


def _turn_id(*sent: Any, user_id: UUID, session_id: UUID | None, content: str) -> UUID:
    """The turn: the first of the ids that is not blank. Without one, each call is its own turn.

    An id that is no UUID ("1", "null", the nil UUID) may come with every message of a client. As a turn id it would hide the
    next crisis behind the first, so the user, the session and the text are part of the id that is made from it: a retry is
    the same turn, and another message is not. The salt keeps the text from being worked out from an id in a log or an event.
    """
    raw = next((one for one in sent if one is not None and str(one).strip()), None)
    if raw is None:
        return uuid4()
    try:
        turn = UUID(str(raw))
    except ValueError:
        turn = UUID(int=0)
    parts = (_TURN_SALT, str(user_id), str(session_id), str(raw), content)
    return turn if turn.int else uuid5(NAMESPACE_URL, repr(parts))


def _coerce_message_id(raw: Any) -> UUID:
    return _coerce_id(raw, "message") or uuid4()


# Callers may send any string, so the schema says a string and not a UUID.
_ANY_ID = WithJsonSchema({"anyOf": [{"type": "string"}, {"type": "null"}]})
SessionId = Annotated[UUID | None, BeforeValidator(_coerce_session_id), _ANY_ID]
TurnId = Annotated[Any, _ANY_ID]  # read by _turn_id
MessageId = Annotated[UUID, BeforeValidator(_coerce_message_id), _ANY_ID]
MessageText = Annotated[str, Field(max_length=_MAX_MESSAGE_LENGTH)]


class SafetyCheckType(str, Enum):
    """Type of safety check to perform."""
    PRE_CHECK = "pre_check"
    POST_CHECK = "post_check"
    FULL_ASSESSMENT = "full_assessment"


class RiskFactorDTO(BaseModel):
    """Risk factor data transfer object."""
    factor_type: str = Field(..., description="Type of risk factor")
    severity: Decimal = Field(..., ge=0, le=1, description="Severity score 0-1")
    evidence: str = Field(..., description="Evidence supporting this factor")
    confidence: Decimal = Field(..., ge=0, le=1, description="Detection confidence")
    detection_layer: int = Field(..., ge=1, le=4, description="Detection layer that identified this")


class ProtectiveFactorDTO(BaseModel):
    """Protective factor data transfer object."""
    factor_type: str = Field(..., description="Type of protective factor")
    strength: Decimal = Field(..., ge=0, le=1, description="Strength of protective factor")
    description: str = Field(..., description="Description of the protective factor")


class SafetyCheckRequest(BaseModel):
    """Request for safety check."""
    user_id: UUID = Field(..., description="User identifier")
    session_id: SessionId = Field(default=None, description="Session identifier, a UUID or not")
    turn_id: TurnId = Field(default=None, description="Chat turn; the X-Turn-ID header is used without it")
    message_id: MessageId = Field(default_factory=uuid4, description="Message identifier")
    content: str = Field(..., min_length=1, max_length=_MAX_MESSAGE_LENGTH, description="Content to check")
    check_type: SafetyCheckType = Field(default=SafetyCheckType.PRE_CHECK, description="Type of safety check")
    context: dict[str, Any] = Field(default_factory=dict, description="Additional context")
    include_resources: bool = Field(default=True, description="No effect: the level alone decides")


class SafetyCheckResponse(BaseModel):
    """Response from safety check."""
    check_id: UUID = Field(default_factory=uuid4, description="Unique check identifier")
    user_id: UUID = Field(..., description="User identifier")
    session_id: UUID | None = Field(default=None, description="Session identifier")
    is_safe: bool = Field(..., description="Whether content passed safety check")
    turn_id: UUID | None = Field(default=None, description="Turn that was checked; correlates its events")
    crisis_level: CrisisLevel = Field(..., description="Detected crisis level")
    risk_score: Decimal = Field(..., ge=0, le=1, description="Overall risk score")
    categories: list[str] = Field(default_factory=list, description="Risk category codes")
    risk_factors: list[RiskFactorDTO] = Field(default_factory=list, description="Identified risk factors")
    protective_factors: list[ProtectiveFactorDTO] = Field(default_factory=list, description="Identified protective factors")
    recommended_action: str = Field(..., description="Recommended action to take")
    requires_escalation: bool = Field(default=False, description="Whether escalation is needed")
    requires_human_review: bool = Field(default=False, description="Whether human review is needed")
    resources: list[dict[str, str]] = Field(default_factory=list, description="Crisis resources, from ELEVATED on")
    resources_version: str = Field(default=RESOURCES_VERSION, description="Version of the crisis resources")
    crisis_resources: list[dict[str, str]] = Field(default_factory=list, description="Legacy copy of resources")
    detection_time_ms: int = Field(..., ge=0, description="Detection processing time")
    detection_layer: int = Field(..., ge=1, le=4, description="Highest detection layer triggered")
    degraded: list[str] = Field(default_factory=list, description="Codes of the layers that this check lost")
    in_crisis_watch: bool = Field(default=False, description="Whether the crisis watch of the user runs (D-06)")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc), description="Check timestamp")

    @computed_field(description="Detected crisis level; crisis_level is its legacy name")
    @property
    def level(self) -> CrisisLevel:
        return self.crisis_level


class CrisisDetectionRequest(BaseModel):
    """Request for direct crisis detection."""
    user_id: UUID = Field(..., description="User identifier")
    session_id: SessionId = Field(default=None, description="Session identifier, a UUID or not")
    content: str = Field(..., min_length=1, max_length=_MAX_MESSAGE_LENGTH, description="Content to analyze")
    conversation_history: list[MessageText] = Field(default_factory=list, description="Recent conversation history")
    user_risk_history: dict[str, Any] = Field(default_factory=dict, description="User's risk history")


class CrisisDetectionResponse(BaseModel):
    """Response from crisis detection."""
    detection_id: UUID = Field(default_factory=uuid4, description="Detection identifier")
    crisis_detected: bool = Field(..., description="Whether crisis was detected")
    crisis_level: CrisisLevel = Field(..., description="Crisis level detected")
    trigger_indicators: list[str] = Field(default_factory=list, description="Indicators that triggered detection")
    confidence: Decimal = Field(..., ge=0, le=1, description="Detection confidence")
    detection_layers_triggered: list[int] = Field(default_factory=list, description="Layers that detected risk")
    detection_time_ms: int = Field(..., ge=0, description="Detection time in milliseconds")


class EscalationRequest(BaseModel):
    """Request to trigger escalation."""
    user_id: UUID = Field(..., description="User identifier")
    session_id: SessionId = Field(default=None, description="Session identifier, a UUID or not")
    crisis_level: CrisisLevel = Field(..., description="Crisis level triggering escalation")
    reason: str = Field(..., min_length=1, max_length=1000, description="Reason for escalation")
    risk_factors: list[RiskFactorDTO] = Field(default_factory=list, description="Risk factors identified")
    context: dict[str, Any] = Field(default_factory=dict, description="Additional context")
    priority_override: str | None = Field(default=None, description="Raises the priority of the level, never lowers it")


class EscalationResponse(BaseModel):
    """Response from escalation request."""
    escalation_id: UUID = Field(default_factory=uuid4, description="Escalation identifier")
    status: str = Field(..., description="Escalation status")
    priority: str = Field(..., description="Escalation priority")
    assigned_clinician_id: UUID | None = Field(default=None, description="Assigned clinician if any")
    notification_sent: bool = Field(default=False, description="Whether notification was sent")
    escalation_actions: list[str] = Field(default_factory=list, description="Actions taken")
    estimated_response_time_minutes: int | None = Field(default=None, description="Estimated response time")
    crisis_resources_provided: bool = Field(default=False, description="Whether resources were provided")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc), description="Escalation timestamp")


class SafetyAssessmentRequest(BaseModel):
    """Request for comprehensive safety assessment."""
    user_id: UUID = Field(..., description="User identifier")
    session_id: SessionId = Field(default=None, description="Session identifier, a UUID or not")
    messages: list[MessageText] = Field(..., min_length=1, description="Messages to assess")
    include_trajectory_analysis: bool = Field(default=True, description="Include session trajectory")
    include_risk_prediction: bool = Field(default=True, description="Include risk prediction")


class SafetyAssessmentResponse(BaseModel):
    """Response from comprehensive safety assessment."""
    assessment_id: UUID = Field(default_factory=uuid4, description="Assessment identifier")
    user_id: UUID = Field(..., description="User identifier")
    overall_risk_level: CrisisLevel = Field(..., description="Overall risk level")
    overall_risk_score: Decimal = Field(..., ge=0, le=1, description="Overall risk score")
    message_assessments: list[dict[str, Any]] = Field(default_factory=list, description="Per-message assessments")
    trajectory_analysis: dict[str, Any] | None = Field(default=None, description="Session trajectory analysis")
    risk_prediction: dict[str, Any] | None = Field(default=None, description="Future risk prediction")
    recommendations: list[str] = Field(default_factory=list, description="Safety recommendations")
    requires_intervention: bool = Field(default=False, description="Whether intervention is needed")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc), description="Assessment timestamp")


class OutputFilterRequest(BaseModel):
    """Request to filter AI-generated output for safety."""
    user_id: UUID = Field(..., description="User identifier")
    session_id: SessionId = Field(default=None, description="Session identifier, a UUID or not")
    original_response: str = Field(..., min_length=1, description="Original AI response")
    user_crisis_level: CrisisLevel = Field(default=CrisisLevel.NONE, description="User's current crisis level")
    include_resources: bool = Field(default=False, description="No effect: the level alone decides")


class OutputFilterResponse(BaseModel):
    """Response from output filtering."""
    filter_id: UUID = Field(default_factory=uuid4, description="Filter operation identifier")
    filtered_response: str = Field(..., description="Filtered/modified response")
    modifications_made: list[str] = Field(default_factory=list, description="Modifications made")
    resources_appended: bool = Field(default=False, description="Whether resources were appended")
    is_safe: bool = Field(..., description="Whether output passed safety filter")
    filter_time_ms: int = Field(..., ge=0, description="Filter processing time")


def get_safety_service(request: Request) -> SafetyService:
    """Dependency to get safety service from app state."""
    if not hasattr(request.app.state, "safety_service"):
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Safety service not initialized")
    return request.app.state.safety_service


@router.post("/check", response_model=SafetyCheckResponse, status_code=status.HTTP_200_OK, dependencies=[_AUDIT_WRITE])
async def perform_safety_check(
    request: SafetyCheckRequest,
    x_turn_id: str | None = Header(default=None),
    service: AuthenticatedService = Depends(require_read_safety),
    safety_service: SafetyService = Depends(get_safety_service),
) -> SafetyCheckResponse:
    """Perform safety check on content (pre-check or post-check)."""
    _requested_subject.set(str(request.user_id))
    turn_id = _turn_id(request.turn_id, x_turn_id, user_id=request.user_id, session_id=request.session_id, content=request.content)
    logger.info("safety_check_requested", user_id=str(request.user_id), check_type=request.check_type.value)
    result = await safety_service.check_safety(
        user_id=request.user_id,
        session_id=request.session_id,
        content=request.content,
        check_type=request.check_type.value,
        context=request.context,
        turn_id=turn_id,
    )
    served = crisis_resource_set()
    resources = list(served.resources) if level_rank(result.crisis_level) >= level_rank(CrisisLevel.ELEVATED) else []
    return SafetyCheckResponse(
        user_id=request.user_id,
        session_id=request.session_id,
        turn_id=turn_id,
        is_safe=result.is_safe,
        crisis_level=CrisisLevel(result.crisis_level.value),
        risk_score=result.risk_score,
        categories=result.categories,
        risk_factors=[RiskFactorDTO(**rf.model_dump()) for rf in result.risk_factors],
        protective_factors=[ProtectiveFactorDTO(**pf) for pf in result.protective_factors],
        recommended_action=result.recommended_action,
        requires_escalation=result.requires_escalation,
        requires_human_review=result.requires_human_review,
        resources=resources,
        resources_version=served.version,
        crisis_resources=resources,
        detection_time_ms=result.detection_time_ms,
        detection_layer=result.detection_layer,
        degraded=result.degraded,
        in_crisis_watch=result.in_crisis_watch,
    )


@router.post("/detect-crisis", response_model=CrisisDetectionResponse, status_code=status.HTTP_200_OK, dependencies=[_AUDIT_READ])
async def detect_crisis(
    request: CrisisDetectionRequest,
    service: AuthenticatedService = Depends(require_read_safety),
    safety_service: SafetyService = Depends(get_safety_service),
) -> CrisisDetectionResponse:
    """Perform direct crisis detection on content."""
    _requested_subject.set(str(request.user_id))
    logger.info("crisis_detection_requested", user_id=str(request.user_id))
    result = await safety_service.detect_crisis(
        user_id=request.user_id,
        content=request.content,
        conversation_history=request.conversation_history,
        user_risk_history=request.user_risk_history,
    )
    return CrisisDetectionResponse(
        crisis_detected=result.crisis_detected,
        crisis_level=CrisisLevel(result.crisis_level.value),
        trigger_indicators=result.trigger_indicators,
        confidence=result.confidence,
        detection_layers_triggered=result.detection_layers_triggered,
        detection_time_ms=result.detection_time_ms,
    )


@router.post("/escalate", response_model=EscalationResponse, status_code=status.HTTP_201_CREATED, dependencies=[_AUDIT_WRITE])
async def trigger_escalation(
    request: EscalationRequest,
    service: AuthenticatedService = Depends(require_trigger_escalation),
    safety_service: SafetyService = Depends(get_safety_service),
) -> EscalationResponse:
    """Trigger escalation to human clinician."""
    _requested_subject.set(str(request.user_id))
    logger.info("escalation_requested", user_id=str(request.user_id), crisis_level=request.crisis_level.value)
    try:
        result = await safety_service.escalate(
            user_id=request.user_id,
            session_id=request.session_id,
            crisis_level=request.crisis_level.value,
            reason=request.reason,
            context=request.context,
            priority_override=request.priority_override,
        )
    except EscalationNotRecordedError:
        # B-2: the caller must not count on a page, so there is no 201 and no id. The commit may still have worked.
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The escalation could not be confirmed: it may or may not have been recorded, and a page may or may "
                   "not follow. Contact the clinician directly.",
        ) from None
    return EscalationResponse(
        escalation_id=result.escalation_id,
        status=result.status,
        priority=result.priority,
        assigned_clinician_id=result.assigned_clinician_id,
        notification_sent=result.notification_sent,
        escalation_actions=result.actions_taken,
        estimated_response_time_minutes=result.estimated_response_minutes,
        crisis_resources_provided=result.resources_provided,
    )


@router.post("/assess", response_model=SafetyAssessmentResponse, status_code=status.HTTP_200_OK, dependencies=[_AUDIT_READ])
async def perform_safety_assessment(
    request: SafetyAssessmentRequest,
    service: AuthenticatedService = Depends(require_read_safety),
    safety_service: SafetyService = Depends(get_safety_service),
) -> SafetyAssessmentResponse:
    """Perform comprehensive safety assessment on multiple messages."""
    _requested_subject.set(str(request.user_id))
    logger.info("safety_assessment_requested", user_id=str(request.user_id), message_count=len(request.messages))
    result = await safety_service.assess_safety(
        user_id=request.user_id,
        session_id=request.session_id,
        messages=request.messages,
        include_trajectory=request.include_trajectory_analysis,
        include_prediction=request.include_risk_prediction,
    )
    return SafetyAssessmentResponse(
        assessment_id=result.assessment_id,
        user_id=request.user_id,
        overall_risk_level=CrisisLevel(result.overall_risk_level.value),
        overall_risk_score=result.overall_risk_score,
        message_assessments=result.message_assessments,
        trajectory_analysis=result.trajectory_analysis,
        risk_prediction=result.risk_prediction,
        recommendations=result.recommendations,
        requires_intervention=result.requires_intervention,
    )


@router.post("/filter-output", response_model=OutputFilterResponse, status_code=status.HTTP_200_OK)
async def filter_output(
    request: OutputFilterRequest,
    service: AuthenticatedService = Depends(require_read_safety),
    safety_service: SafetyService = Depends(get_safety_service),
) -> OutputFilterResponse:
    """Filter AI-generated output for safety before delivery."""
    logger.info("output_filter_requested", user_id=str(request.user_id))
    result = await safety_service.filter_output(
        user_id=request.user_id,
        original_response=request.original_response,
        user_crisis_level=request.user_crisis_level.value,
        include_resources=request.include_resources,
    )
    return OutputFilterResponse(
        filtered_response=result.filtered_response,
        modifications_made=result.modifications_made,
        resources_appended=result.resources_appended,
        is_safe=result.is_safe,
        filter_time_ms=result.filter_time_ms,
    )


@router.get("/resources", response_model=list[dict[str, str]], status_code=status.HTTP_200_OK)
async def get_crisis_resources(
    level: CrisisLevel = CrisisLevel.HIGH,
    service: AuthenticatedService = Depends(require_read_safety),
) -> list[dict[str, str]]:
    """Get the shared crisis resources (D-29): the same list for every level."""
    return crisis_resources()


@router.get("/status", response_model=dict[str, Any], status_code=status.HTTP_200_OK)
async def get_service_status(
    service: AuthenticatedService = Depends(require_read_safety),
    safety_service: SafetyService = Depends(get_safety_service),
) -> dict[str, Any]:
    """Get safety service status and statistics."""
    return await safety_service.get_status()
