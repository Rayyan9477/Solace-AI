"""
Solace-AI Diagnosis Service API - Diagnosis and assessment endpoints.
Provides endpoints for AMIE-inspired 4-step reasoning diagnostic operations.
"""
from __future__ import annotations
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any
from uuid import UUID, uuid4
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
import structlog

from .domain.models import DiagnosisHistoryUnavailable, DiagnosisSessionForbidden, DiagnosisSessionNotFound
from .domain.service import DiagnosisService
from .schemas import (
    DiagnosisPhase, SeverityLevel,
    AssessmentRequest, AssessmentResponse,
    SymptomExtractionRequest, SymptomExtractionResponse,
    DifferentialRequest, DifferentialResponse,
    SessionStartRequest, SessionStartResponse,
    SessionEndRequest, SessionEndResponse,
    DiagnosisHistoryRequest, DiagnosisHistoryResponse,
    SymptomDTO, HypothesisDTO, DifferentialDTO,
)

from solace_security import audit_runtime
from solace_security.audit import AuditEventType
from solace_security.audit_runtime import audit, bounded, route_uuid
# Authentication dependencies from shared security library
from solace_security.middleware import (
    AuthenticatedUser,
    AuthenticatedService,
    authorize_subject,
    get_current_user,
    get_current_user_optional,
    require_roles,
    require_permissions,
    require_service_permission,
)
from solace_security import Permission
from solace_security.service_auth import ServicePermission

logger = structlog.get_logger(__name__)
router = APIRouter(tags=["diagnosis"])


def get_diagnosis_service(request: Request) -> DiagnosisService:
    """Dependency to get diagnosis service from app state."""
    if not hasattr(request.app.state, "diagnosis_service"):
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail="Diagnosis service not initialized")
    return request.app.state.diagnosis_service


def _turn_id(request: Request) -> UUID:
    """The turn id of the runtime middleware (also in the logs), else the ``X-Turn-ID`` header, else a new one."""
    for value in (getattr(request.state, "turn_id", None), request.headers.get("X-Turn-ID")):
        try:
            return UUID(str(value))
        except ValueError:
            continue
    return uuid4()


def _session_refused(error: DiagnosisSessionNotFound | DiagnosisSessionForbidden) -> HTTPException:
    """The 404 or 403 of a session that the caller cannot use. ``degraded`` is in the body only if the page of the
    refused turn was lost."""
    if isinstance(error, DiagnosisSessionNotFound):
        code, detail = status.HTTP_404_NOT_FOUND, {
            "code": "SESSION_NOT_FOUND", "message": "Diagnosis session not found"}
    else:
        code, detail = status.HTTP_403_FORBIDDEN, {
            "code": "USER_ID_MISMATCH", "message": "Session belongs to another user"}
    return HTTPException(status_code=code, detail={**detail, "degraded": error.degraded} if error.degraded else detail)


def _is_self(current_user: AuthenticatedUser, user_id: UUID) -> bool:
    """Whether the caller is this user. A service acting for them is: it carries the user's id."""
    return route_uuid(current_user.user_id) == str(user_id)


@dataclass
class PhiAccess:
    """Whose data the running request asks for, and in which session. The route fills in what the path does not say.

    A user and a session that nobody has compared stand together only while the caller is not let in: that row says what
    they asked for."""

    subject_user_id: str | None = None
    session_id: str | None = None


def _audit_phi(event_type: AuditEventType, resource_type: str) -> Callable[..., AsyncIterator[PhiAccess]]:
    """A dependency that writes one audit row for each request to a PHI route (MVP-091, IF-14).

    It follows ``solace_security.audit_runtime.audit_phi_access``: the same actor, outcome and details, and a reply is
    sent before the row is written (an error reply waits a second at most). That one cannot name the session, and the
    row of a refused request for a foreign session is of no use without it. The therapy service has the same one.

    Take it before the other dependencies of the route, or a refusal by one of them leaves no row. The row holds ids and
    codes only. Its subject is the person whose data the request asks for, as far as the route knows; else it stays
    empty. A session id in the body is the word of the client. Once the caller is let in, the row holds it next to the
    user of the body only if the session has turned out to be theirs: the row would read as access to it for them.
    """

    async def dependency(
        request: Request, response: Response, current_user: AuthenticatedUser = Depends(get_current_user),
    ) -> AsyncIterator[PhiAccess]:
        # A text in the path that is no id could say anything, and the trail holds ids only.
        access = PhiAccess(*(route_uuid(request.path_params.get(name)) for name in ("user_id", "session_id")))
        route = request.scope["route"]
        status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
        try:
            yield access
            status_code = response.status_code or route.status_code
        except BaseException as e:  # a cancelled request too: the data may have been read
            status_code = audit_runtime._status_of(e)
            raise
        finally:
            details: dict[str, str | int | bool] = {
                "method": request.method, "route": route.path, "status_code": status_code,
            }
            via_service = None
            if current_user.is_service_token:  # a user token can carry this name in its own claims
                via_service = current_user.via_service or current_user.metadata.get("via_service")
            if via_service:
                details["via_service"] = via_service
                if access.subject_user_id != current_user.user_id:  # else the subject column names the user
                    details["on_behalf_of"] = current_user.user_id
            await bounded(audit(
                event_type,
                actor_id=via_service or current_user.user_id,
                actor_type="service" if via_service else "user",
                action=f"{request.method} {route.path}",
                outcome=audit_runtime._outcome_of(status_code),
                resource_type=resource_type,
                resource_id=access.session_id,
                subject_user_id=access.subject_user_id,
                details=details,
            ))

    return dependency


_READS_SESSION = Depends(_audit_phi(AuditEventType.PHI_READ, "diagnosis_session"))
_WRITES_SESSION = Depends(_audit_phi(AuditEventType.PHI_WRITE, "diagnosis_session"))
_READS_RECORDS = Depends(_audit_phi(AuditEventType.PHI_READ, "diagnosis_records"))
_DELETES_RECORDS = Depends(_audit_phi(AuditEventType.PHI_DELETE, "diagnosis_records"))


async def _authorize_session_of(
    user_id: UUID, session_id: UUID, access: PhiAccess, current_user: AuthenticatedUser,
) -> None:
    """Authorize against the user in the body (D-21). The session in the body can still be another person's: until the
    service has found that it is not, the row names the user alone, also when the call fails or is cancelled."""
    access.subject_user_id, access.session_id = str(user_id), str(session_id)
    await authorize_subject(current_user, user_id)
    access.session_id = None


async def _was_erased(diagnosis_service: DiagnosisService, patient: UUID) -> bool:
    """Whether a patient was erased, for somebody else who asks for their data. While nobody can say it, that person is
    shown nothing (503)."""
    try:
        return await diagnosis_service.is_erased(patient, must_know=True)
    except Exception as e:
        logger.warning("diagnosis_erasure_marker_not_read", error_type=type(e).__name__)
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail={
            "code": "SESSION_STORE_UNAVAILABLE", "message": "The data cannot be shown right now"}) from e


async def _owned_session(
    session_id: UUID, access: PhiAccess, current_user: AuthenticatedUser, diagnosis_service: DiagnosisService,
) -> dict[str, Any]:
    """The state of the session, once the caller may reach its owner (D-21); then the owner is the RLS user.

    The owner is known only after the lookup, so nothing of the state may leave the service before this returns. The
    refusal is the one of any other foreign session (IF-11). A lookup of the assignment that fails raises, and lets
    nobody in. An erased caller has no session and learns nothing of one, and an owner who was erased while the
    assignment was looked up is not shown, nor is one of whom nobody can say it (WS-16.13): 503."""
    caller = route_uuid(current_user.user_id)
    try:
        state = await diagnosis_service.get_session_state(session_id=session_id, user_id=None)
    except DiagnosisSessionNotFound as e:
        if caller is not None:
            await diagnosis_service.is_erased(UUID(caller))  # this worker then forgets them
        raise _session_refused(e) from e
    access.subject_user_id = state["user_id"]
    try:
        await authorize_subject(current_user, state["user_id"])
    except HTTPException as e:
        if caller is not None and await diagnosis_service.is_erased(UUID(caller)):
            access.subject_user_id = None
            raise _session_refused(DiagnosisSessionNotFound(session_id)) from e
        raise _session_refused(DiagnosisSessionForbidden(session_id)) from e
    if caller != str(state["user_id"]) and await _was_erased(diagnosis_service, UUID(str(state["user_id"]))):
        access.subject_user_id = None
        raise _session_refused(DiagnosisSessionNotFound(session_id))
    return state


@router.post("/assess", response_model=AssessmentResponse, status_code=status.HTTP_200_OK)
async def perform_assessment(
    request: AssessmentRequest,
    http_request: Request,
    access: PhiAccess = _WRITES_SESSION,
    current_user: AuthenticatedUser = Depends(get_current_user),
    diagnosis_service: DiagnosisService = Depends(get_diagnosis_service),
) -> AssessmentResponse:
    """Perform full 4-step Chain-of-Reasoning diagnostic assessment."""
    await _authorize_session_of(request.user_id, request.session_id, access, current_user)
    logger.info("assessment_requested", user_id=str(request.user_id),
                session_id=str(request.session_id), authenticated_user=str(current_user.user_id))
    try:
        result = await diagnosis_service.assess(
            user_id=request.user_id,
            session_id=request.session_id,
            message=request.message,
            conversation_history=request.conversation_history,
            existing_symptoms=request.existing_symptoms,
            current_phase=request.current_phase,
            current_differential=request.current_differential,
            user_context=request.user_context,
            turn_id=_turn_id(http_request),
        )
    except (DiagnosisSessionNotFound, DiagnosisSessionForbidden) as e:
        access.subject_user_id, access.session_id = None, str(request.session_id)  # not one of this user's
        raise _session_refused(e) from e
    if "session_store_unavailable" not in result.degraded:  # else a crisis was answered, and nobody knows whose it is
        access.session_id = str(request.session_id)
    return AssessmentResponse(
        assessment_id=result.assessment_id,
        user_id=request.user_id,
        session_id=request.session_id,
        phase=result.phase,
        extracted_symptoms=result.extracted_symptoms,
        differential=result.differential,
        reasoning_chain=result.reasoning_chain,
        next_question=result.next_question,
        response_text=result.response_text,
        confidence_score=result.confidence_score,
        safety_flags=result.safety_flags,
        processing_time_ms=result.processing_time_ms,
        risk_level=result.risk_level,
        risk_categories=result.risk_categories,
        degraded=result.degraded,
    )


@router.post("/extract-symptoms", response_model=SymptomExtractionResponse, status_code=status.HTTP_200_OK)
async def extract_symptoms(
    request: SymptomExtractionRequest,
    http_request: Request,
    access: PhiAccess = _WRITES_SESSION,
    current_user: AuthenticatedUser = Depends(get_current_user),
    diagnosis_service: DiagnosisService = Depends(get_diagnosis_service),
) -> SymptomExtractionResponse:
    """Extract symptoms from conversation without full assessment."""
    access.subject_user_id = str(request.user_id)  # and no session: nothing here checks whose it is
    await authorize_subject(current_user, request.user_id)
    logger.info("symptom_extraction_requested", user_id=str(request.user_id),
                session_id=str(request.session_id), authenticated_user=str(current_user.user_id))
    try:
        result = await diagnosis_service.extract_symptoms(
            user_id=request.user_id,
            session_id=request.session_id,
            message=request.message,
            conversation_history=request.conversation_history,
            existing_symptoms=request.existing_symptoms,
            turn_id=_turn_id(http_request),
        )
    except DiagnosisSessionNotFound as e:  # the user was erased
        raise _session_refused(e) from e
    return SymptomExtractionResponse(
        extraction_id=result.extraction_id,
        user_id=request.user_id,
        extracted_symptoms=result.extracted_symptoms,
        updated_symptoms=result.updated_symptoms,
        temporal_info=result.temporal_info,
        contextual_factors=result.contextual_factors,
        risk_indicators=result.risk_indicators,
        extraction_time_ms=result.extraction_time_ms,
        risk_level=result.risk_level,
        risk_categories=result.risk_categories,
        degraded=result.degraded,
    )


@router.post("/differential", response_model=DifferentialResponse, status_code=status.HTTP_200_OK)
async def generate_differential(
    request: DifferentialRequest,
    access: PhiAccess = _WRITES_SESSION,
    current_user: AuthenticatedUser = Depends(get_current_user),
    diagnosis_service: DiagnosisService = Depends(get_diagnosis_service),
) -> DifferentialResponse:
    """Generate differential diagnosis from symptoms."""
    access.subject_user_id = str(request.user_id)  # and no session: nothing here checks whose it is
    await authorize_subject(current_user, request.user_id)
    logger.info("differential_requested", user_id=str(request.user_id),
                session_id=str(request.session_id), authenticated_user=str(current_user.user_id))
    result = await diagnosis_service.generate_differential(
        user_id=request.user_id,
        session_id=request.session_id,
        symptoms=request.symptoms,
        user_history=request.user_history,
        current_differential=request.current_differential,
    )
    return DifferentialResponse(
        differential_id=result.differential_id,
        user_id=request.user_id,
        differential=result.differential,
        hitop_scores=result.hitop_scores,
        recommended_questions=result.recommended_questions,
        generation_time_ms=result.generation_time_ms,
    )


@router.post("/session/start", response_model=SessionStartResponse, status_code=status.HTTP_201_CREATED)
async def start_session(
    request: SessionStartRequest,
    access: PhiAccess = _WRITES_SESSION,
    current_user: AuthenticatedUser = Depends(get_current_user),
    diagnosis_service: DiagnosisService = Depends(get_diagnosis_service),
) -> SessionStartResponse:
    """Start a new diagnosis session."""
    access.subject_user_id = str(request.user_id)
    await authorize_subject(current_user, request.user_id)
    logger.info("session_start_requested", user_id=str(request.user_id),
                authenticated_user=str(current_user.user_id))
    try:
        result = await diagnosis_service.start_session(
            user_id=request.user_id,
            session_type=request.session_type,
            initial_context=request.initial_context,
            previous_session_id=request.previous_session_id,
        )
    except DiagnosisSessionNotFound as e:  # the user was erased
        raise _session_refused(e) from e
    access.session_id = str(result.session_id)
    return SessionStartResponse(
        session_id=result.session_id,
        user_id=request.user_id,
        session_number=result.session_number,
        initial_phase=result.initial_phase,
        greeting=result.greeting,
        loaded_context=result.loaded_context,
    )


@router.post("/session/end", response_model=SessionEndResponse, status_code=status.HTTP_200_OK)
async def end_session(
    request: SessionEndRequest,
    access: PhiAccess = _WRITES_SESSION,
    current_user: AuthenticatedUser = Depends(get_current_user),
    diagnosis_service: DiagnosisService = Depends(get_diagnosis_service),
) -> SessionEndResponse:
    """End a diagnosis session and optionally generate summary."""
    await _authorize_session_of(request.user_id, request.session_id, access, current_user)
    logger.info("session_end_requested", user_id=str(request.user_id),
                session_id=str(request.session_id), authenticated_user=str(current_user.user_id))
    try:
        result = await diagnosis_service.end_session(
            user_id=request.user_id,
            session_id=request.session_id,
            generate_summary=request.generate_summary,
        )
    except (DiagnosisSessionNotFound, DiagnosisSessionForbidden) as e:
        access.subject_user_id, access.session_id = None, str(request.session_id)  # not one of this user's
        raise _session_refused(e) from e
    access.session_id = str(request.session_id)
    return SessionEndResponse(
        session_id=request.session_id,
        user_id=request.user_id,
        duration_minutes=result.duration_minutes,
        messages_exchanged=result.messages_exchanged,
        final_differential=result.final_differential,
        summary=result.summary,
        recommendations=result.recommendations,
    )


@router.post("/history", response_model=DiagnosisHistoryResponse, status_code=status.HTTP_200_OK)
async def get_diagnosis_history(
    request: DiagnosisHistoryRequest,
    access: PhiAccess = _READS_RECORDS,
    current_user: AuthenticatedUser = Depends(get_current_user),
    diagnosis_service: DiagnosisService = Depends(get_diagnosis_service),
) -> DiagnosisHistoryResponse:
    """Get diagnosis history for longitudinal tracking."""
    access.subject_user_id = str(request.user_id)
    await authorize_subject(current_user, request.user_id)
    if not _is_self(current_user, request.user_id):
        await _was_erased(diagnosis_service, request.user_id)  # this worker then forgets them, and the history is empty
    logger.info("history_requested", user_id=str(request.user_id),
                authenticated_user=str(current_user.user_id))
    try:
        result = await diagnosis_service.get_history(
            user_id=request.user_id,
            limit=request.limit,
            include_symptoms=request.include_symptoms,
            include_differentials=request.include_differentials,
        )
    except DiagnosisHistoryUnavailable as e:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail={
            "code": "HISTORY_UNAVAILABLE", "message": "Diagnosis history is temporarily unavailable"}) from e
    return DiagnosisHistoryResponse(
        user_id=request.user_id,
        sessions=result.sessions,
        symptom_trends=result.symptom_trends,
        longitudinal_patterns=result.longitudinal_patterns,
    )


@router.get("/session/{session_id}/state", response_model=dict[str, Any], status_code=status.HTTP_200_OK)
async def get_session_state(
    session_id: UUID,
    access: PhiAccess = _READS_SESSION,
    current_user: AuthenticatedUser = Depends(get_current_user),
    diagnosis_service: DiagnosisService = Depends(get_diagnosis_service),
) -> dict[str, Any]:
    """Get current state of a diagnosis session."""
    logger.info("session_state_requested", session_id=str(session_id),
                authenticated_user=str(current_user.user_id))
    return await _owned_session(session_id, access, current_user, diagnosis_service)


@router.post("/challenge/{session_id}", response_model=dict[str, Any], status_code=status.HTTP_200_OK)
async def challenge_hypothesis(
    session_id: UUID,
    hypothesis_id: UUID,
    access: PhiAccess = _WRITES_SESSION,
    current_user: AuthenticatedUser = Depends(get_current_user),
    diagnosis_service: DiagnosisService = Depends(get_diagnosis_service),
) -> dict[str, Any]:
    """Trigger Devil's Advocate challenge for a specific hypothesis."""
    logger.info("challenge_requested", session_id=str(session_id), hypothesis_id=str(hypothesis_id),
                authenticated_user=str(current_user.user_id))
    owner = (await _owned_session(session_id, access, current_user, diagnosis_service))["user_id"]
    try:
        result = await diagnosis_service.challenge_hypothesis(
            session_id=session_id,
            hypothesis_id=hypothesis_id,
            user_id=owner,
        )
    except (DiagnosisSessionNotFound, DiagnosisSessionForbidden) as e:
        raise _session_refused(e) from e
    return {
        "session_id": str(session_id),
        "hypothesis_id": str(hypothesis_id),
        "challenges": result.challenges,
        "alternative_hypotheses": result.alternatives,
        "counter_questions": result.counter_questions,
        "bias_flags": result.bias_flags,
        "degraded": result.degraded,
    }


@router.get("/status", response_model=dict[str, Any], status_code=status.HTTP_200_OK)
async def get_service_status(
    diagnosis_service: DiagnosisService = Depends(get_diagnosis_service),
    _service: AuthenticatedService = Depends(require_service_permission(ServicePermission.READ_DIAGNOSIS.value)),
) -> dict[str, Any]:
    """Get diagnosis service status and statistics.

    REV-09: gated behind service auth so operational internals are not exposed
    to unauthenticated callers. The service needs ``service:read:diagnosis`` (MVP-314).
    """
    return await diagnosis_service.get_status()


@router.delete("/user/{user_id}", status_code=status.HTTP_204_NO_CONTENT, response_class=Response)
async def delete_user_data(
    user_id: UUID,
    access: PhiAccess = _DELETES_RECORDS,
    current_user: AuthenticatedUser = Depends(get_current_user),
    diagnosis_service: DiagnosisService = Depends(get_diagnosis_service),
) -> Response:
    """Delete all diagnosis data for a user (GDPR compliance).

    Only the user may (D-21). An assignment is for care, so ``authorize_subject`` must not decide here, and an admin
    erases an account through the user service."""
    if not _is_self(current_user, user_id):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN,
                            detail={"code": "SUBJECT_FORBIDDEN", "message": "Not permitted for this user"})
    logger.info("user_data_deletion_requested", user_id=str(user_id),
                authenticated_user=str(current_user.user_id))
    await diagnosis_service.delete_user_data(user_id=user_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
