"""
Solace-AI Therapy Service API - Therapy session and intervention endpoints.
Provides endpoints for evidence-based therapeutic interventions with CBT/DBT/ACT/MI modalities.
"""
from __future__ import annotations
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any
from uuid import UUID, uuid4
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import TypeAdapter, ValidationError
import structlog

from solace_clinical import crisis_resources, level_rank

from .domain.models import SessionEndResult, SessionStartResult, TherapyMessageResult
from .domain.service import TherapyOrchestrator, screen_therapy_message, shown_locale
from .infrastructure.redis_session_repository import SessionPersistConflict
from .schemas import (
    RiskLevel, SessionPhase, TherapyModality, TechniqueDTO, HomeworkDTO,
    SessionStartRequest, SessionStartResponse,
    MessageRequest, TherapyResponse,
    RiskReport, RiskReportResponse,
    SessionEndRequest, SessionSummaryDTO,
    SessionStateDTO, TreatmentPlanDTO,
)

from solace_common.request_context import get_correlation_headers

from solace_security import audit_runtime
from solace_security.audit import AuditEventType
from solace_security.audit_runtime import audit, bounded
# Authentication dependencies from shared security library
from solace_security.auth import TokenType
from solace_security.middleware import (
    AuthenticatedUser,
    AuthenticatedService,
    get_current_user,
    get_current_user_optional,
    require_roles,
    require_permissions,
    require_service_permission,
)
from solace_security.service_auth import ServiceIdentity, ServicePermission, forwarded_auth_headers


logger = structlog.get_logger(__name__)
router = APIRouter(tags=["therapy"])
# Mounted under ``/api/v1/internal``, which the edge never routes.
internal_router = APIRouter(tags=["internal"])

# The status and the text of each domain failure that the caller can act on (IF-11). Any other code is a 500.
_FAILURES: dict[str, tuple[int, str]] = {
    "SESSION_NOT_FOUND": (status.HTTP_404_NOT_FOUND, "Session not found"),
    "USER_ID_MISMATCH": (status.HTTP_403_FORBIDDEN, "Session belongs to another user"),
    "TREATMENT_PLAN_NOT_FOUND": (status.HTTP_409_CONFLICT, "Treatment plan not found"),
}
# The domain found these after it saw that the session is the caller's. Any other failure says nothing of the owner.
_FAILURES_OF_THE_OWNER = frozenset({"TREATMENT_PLAN_NOT_FOUND"})
_OTHER_FAILURE = (status.HTTP_500_INTERNAL_SERVER_ERROR, "The therapy service could not complete the request")


def _raise_for_failure(
    result: SessionStartResult | TherapyMessageResult | SessionEndResult, *, locale: str | None = None,
) -> None:
    """Raise the HTTP error of a result that did not succeed; its ``error`` text never leaves the service.

    A failed turn at ELEVATED or above, or in the crisis watch (D-06), still names its risk and the crisis resources
    of ``locale`` in ``detail``, and every failed turn says what it did without, such as a page that was not published.
    """
    if result.success:
        return
    code = result.error_code or "INTERNAL_ERROR"
    status_code, text = _FAILURES.get(code, _OTHER_FAILURE)
    detail: dict[str, Any] = {"code": code, "message": text}
    if isinstance(result, TherapyMessageResult) and (
            result.crisis_watch or level_rank(result.risk_level) >= level_rank(RiskLevel.ELEVATED)):
        detail.update(risk_level=result.risk_level.value, risk_categories=result.risk_categories,
                      resources=crisis_resources(locale))
    if isinstance(result, TherapyMessageResult) and result.degraded:
        detail["degraded"] = result.degraded
    logger.warning("therapy_request_failed", error_code=code, status_code=status_code)
    raise HTTPException(status_code=status_code, detail=detail)


def _unanswered_message(status_code: int, text: str, message: str, locale: str) -> HTTPException:
    """The error of a message that the domain gave no result for. At ELEVATED or above it names the risk and the
    crisis resources of ``locale``, like a failed result. The domain answers such a message itself, so this is the
    last line."""
    screen = screen_therapy_message(message)
    if level_rank(screen.level) < level_rank(RiskLevel.ELEVATED):
        return HTTPException(status_code=status_code, detail=text)
    return HTTPException(status_code=status_code, detail={
        "code": "INTERNAL_ERROR", "message": text, "risk_level": screen.level.value,
        "risk_categories": sorted(screen.categories), "resources": crisis_resources(locale)})


def _session_busy(session_id: UUID) -> HTTPException:
    """New turns overtook every try to remove the session. It is live, and the caller can try again."""
    logger.warning("session_removal_overtaken", session_id=str(session_id))
    return HTTPException(status.HTTP_409_CONFLICT, detail={
        "code": "SESSION_BUSY", "message": "The session is still in use. Try again"})


def get_therapy_orchestrator(request: Request) -> TherapyOrchestrator:
    """Dependency to get therapy orchestrator from app state."""
    if not hasattr(request.app.state, "therapy_orchestrator"):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Therapy orchestrator not initialized"
        )
    return request.app.state.therapy_orchestrator


def _turn_id(request: Request) -> UUID:
    """The turn id of the runtime middleware (also in the logs), else the ``X-Turn-ID`` header, else a new one."""
    for value in (getattr(request.state, "turn_id", None), request.headers.get("X-Turn-ID")):
        try:
            return UUID(str(value))
        except ValueError:
            continue
    return uuid4()


def _outbound_headers(request: Request, current_user: AuthenticatedUser) -> dict[str, str]:
    """Headers for the memory call: the inbound obo token is forwarded, a user's own access token never is (IF-04)."""
    if current_user.token_type == TokenType.SERVICE:
        return forwarded_auth_headers(request)
    return get_correlation_headers()


def message_locale(current_user: AuthenticatedUser, request: MessageRequest) -> str:
    """The locale whose crisis resources the user is shown (D-29).

    A service that acts for the user relays the claim of the user's own token, which its token does not carry; without
    one it is en-US. A direct caller has the claim, and its request only refines it: never to another country.
    A locale without resources of its own is ``und``, so that no log line names it.
    """
    if current_user.via_service:
        return shown_locale(request.locale)
    return shown_locale(current_user.locale, requested=request.locale)


_PATH_ID = TypeAdapter(UUID)  # the parser that FastAPI uses for an id in a path


def _path_id(request: Request, name: str) -> str | None:
    """The canonical id in the path. None for a text that is no id: it could say anything, and the trail holds ids only."""
    try:
        return str(_PATH_ID.validate_python(request.path_params.get(name)))
    except ValidationError:
        return None


@dataclass
class PhiAccess:
    """Whose data the running request asks for, and in which session. The route fills in what the path does not say."""

    subject_user_id: str | None = None
    session_id: str | None = None

    def names_user(self, user_id: UUID, current_user: AuthenticatedUser) -> None:
        """The body names ``user_id``. That is the caller's own word, so it counts only when it is another user."""
        if str(user_id) != current_user.user_id:
            self.subject_user_id = str(user_id)

    def had_result(self, result: TherapyMessageResult | SessionEndResult, user_id: UUID) -> None:
        """The domain served ``user_id``, or refused after it saw that the session is theirs."""
        if result.success or result.error_code in _FAILURES_OF_THE_OWNER:
            self.subject_user_id = str(user_id)


def _audit_phi(event_type: AuditEventType, resource_type: str) -> Callable[..., AsyncIterator[PhiAccess]]:
    """A dependency that writes one audit row for each request to a PHI route (MVP-091, IF-14).

    It follows ``solace_security.audit_runtime.audit_phi_access``: the same actor, outcome and details, and a reply is
    sent before the row is written (an error reply waits a second at most). That one cannot name the session, and the
    row of a refused request for a foreign session is of no use without it.

    Take it before the other dependencies of the route, or a refusal by one of them leaves no row. The row holds ids and
    codes only. Its subject is the other user whom the request names, or the owner once the route knows them; else it
    stays empty. A refused or failed request for a session that may be another person's never names the caller: the row
    would read as access to their own data.
    """

    async def dependency(
        request: Request, response: Response, current_user: AuthenticatedUser = Depends(get_current_user),
    ) -> AsyncIterator[PhiAccess]:
        access = PhiAccess(_path_id(request, "user_id"), _path_id(request, "session_id"))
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


_READS_SESSION = Depends(_audit_phi(AuditEventType.PHI_READ, "therapy_session"))
_WRITES_SESSION = Depends(_audit_phi(AuditEventType.PHI_WRITE, "therapy_session"))
_DELETES_SESSION = Depends(_audit_phi(AuditEventType.PHI_DELETE, "therapy_session"))
_READS_RECORDS = Depends(_audit_phi(AuditEventType.PHI_READ, "therapy_records"))
_WRITES_RECORDS = Depends(_audit_phi(AuditEventType.PHI_WRITE, "therapy_records"))
_DELETES_RECORDS = Depends(_audit_phi(AuditEventType.PHI_DELETE, "therapy_records"))


@router.post("/sessions/start", response_model=SessionStartResponse, status_code=status.HTTP_201_CREATED)
async def start_session(
    request: SessionStartRequest,
    access: PhiAccess = _WRITES_SESSION,
    current_user: AuthenticatedUser = Depends(get_current_user),
    orchestrator: TherapyOrchestrator = Depends(get_therapy_orchestrator),
) -> SessionStartResponse:
    """
    Start a new therapy session.

    Initializes session state, loads treatment plan, performs safety checks,
    and generates initial greeting with suggested agenda.
    """
    access.subject_user_id = str(request.user_id)
    logger.info(
        "session_start_requested",
        user_id=str(request.user_id),
        treatment_plan_id=str(request.treatment_plan_id)
    )
    # Enforce ownership: user can only start sessions for themselves
    if str(request.user_id) != current_user.user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cannot start sessions for other users",
        )

    try:
        result = await orchestrator.start_session(
            user_id=request.user_id,
            treatment_plan_id=request.treatment_plan_id,
            context=request.context,
        )
        _raise_for_failure(result)
        access.session_id = str(result.session_id)

        logger.info(
            "session_started",
            session_id=str(result.session_id),
            session_number=result.session_number
        )

        return SessionStartResponse(
            session_id=result.session_id,
            user_id=request.user_id,
            treatment_plan_id=result.treatment_plan_id,
            session_number=result.session_number,
            current_phase=SessionPhase.OPENING,
            initial_message=result.initial_message,
            suggested_agenda=result.suggested_agenda,
        )

    except HTTPException:
        raise
    except ValidationError as e:  # a ValueError, but raised by the service's own models: a server fault
        logger.error("session_start_error", error_type=type(e).__name__, user_id=str(request.user_id))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to start therapy session"
        )
    except ValueError as e:
        logger.warning("session_start_failed", error_type=type(e).__name__, user_id=str(request.user_id))
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid request")
    except Exception as e:
        logger.error("session_start_error", error_type=type(e).__name__, user_id=str(request.user_id))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to start therapy session"
        )


@router.post("/sessions/{session_id}/message", response_model=TherapyResponse, status_code=status.HTTP_200_OK)
async def process_message(
    session_id: UUID,
    request: MessageRequest,
    http_request: Request,
    access: PhiAccess = _WRITES_SESSION,
    current_user: AuthenticatedUser = Depends(get_current_user),
    orchestrator: TherapyOrchestrator = Depends(get_therapy_orchestrator),
) -> TherapyResponse:
    """
    Process user message in therapy session.

    Executes full therapeutic intervention pipeline: safety check, technique selection,
    intervention delivery, and response generation with appropriate modality.
    """
    access.names_user(request.user_id, current_user)
    if session_id != request.session_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Session ID mismatch"
        )
    # Enforce ownership: user can only send messages as themselves
    if str(request.user_id) != current_user.user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cannot send messages as another user",
        )

    logger.info(
        "message_received",
        session_id=str(session_id),
        message_length=len(request.message)
    )
    locale = message_locale(current_user, request)

    try:
        result = await orchestrator.process_message(
            session_id=session_id,
            user_id=request.user_id,
            message=request.message,
            conversation_history=request.conversation_history,
            turn_id=_turn_id(http_request),
            outbound_headers=_outbound_headers(http_request, current_user),
            locale=locale,
            reported_risk=request.risk_level,
            chat_session_id=request.chat_session_id,
            reported_watch=request.crisis_watch,
            watch_unknown=request.crisis_watch_unknown,
        )
        access.had_result(result, request.user_id)

        if result.safety_alerts:
            logger.warning(
                "safety_alerts_triggered",
                session_id=str(session_id),
                alert_count=len(result.safety_alerts)
            )
        _raise_for_failure(result, locale=locale)

        logger.info(
            "message_processed",
            session_id=str(session_id),
            phase=result.current_phase.value,
            technique_applied=result.technique_applied is not None,
            processing_time_ms=result.processing_time_ms
        )

        return TherapyResponse(
            session_id=session_id,
            user_id=request.user_id,
            response_text=result.response_text,
            current_phase=result.current_phase,
            technique_applied=result.technique_applied,
            homework_assigned=result.homework_assigned,
            safety_alerts=result.safety_alerts,
            next_steps=result.next_steps,
            processing_time_ms=result.processing_time_ms,
            risk_level=result.risk_level,
            risk_categories=result.risk_categories,
            degraded=result.degraded,
        )

    except HTTPException:
        raise
    except ValidationError as e:  # a ValueError, but raised by the service's own models: a server fault
        logger.error("message_processing_error", error_type=type(e).__name__, session_id=str(session_id))
        raise _unanswered_message(
            status.HTTP_500_INTERNAL_SERVER_ERROR, "Failed to process therapy message", request.message, locale)
    except ValueError as e:
        logger.warning("message_processing_failed", error_type=type(e).__name__, session_id=str(session_id))
        raise _unanswered_message(status.HTTP_400_BAD_REQUEST, "Invalid request", request.message, locale)
    except Exception as e:
        logger.error("message_processing_error", error_type=type(e).__name__, session_id=str(session_id))
        raise _unanswered_message(
            status.HTTP_500_INTERNAL_SERVER_ERROR, "Failed to process therapy message", request.message, locale)


@router.post("/sessions/{session_id}/end", response_model=SessionSummaryDTO, status_code=status.HTTP_200_OK)
async def end_session(
    session_id: UUID,
    request: SessionEndRequest,
    access: PhiAccess = _WRITES_SESSION,
    current_user: AuthenticatedUser = Depends(get_current_user),
    orchestrator: TherapyOrchestrator = Depends(get_therapy_orchestrator),
) -> SessionSummaryDTO:
    """
    End therapy session and generate summary.

    Transitions to post-session phase, generates session summary with techniques used,
    skills practiced, insights, and homework assignments.
    """
    access.names_user(request.user_id, current_user)
    if session_id != request.session_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Session ID mismatch"
        )
    # Enforce ownership: user can only end their own sessions
    if str(request.user_id) != current_user.user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cannot end sessions for other users",
        )

    logger.info(
        "session_end_requested",
        session_id=str(session_id),
        user_id=str(request.user_id),
        generate_summary=request.generate_summary
    )

    try:
        result = await orchestrator.end_session(
            session_id=session_id,
            user_id=request.user_id,
            generate_summary=request.generate_summary,
        )
        access.had_result(result, request.user_id)
        _raise_for_failure(result)
        # Without a summary the session has ended all the same: the caller learns which one, and for how long.
        summary = result.summary or SessionSummaryDTO(
            session_id=session_id,
            user_id=request.user_id,
            session_number=result.session_number,
            duration_minutes=result.duration_minutes,
        )

        logger.info(
            "session_ended",
            session_id=str(session_id),
            duration_minutes=result.duration_minutes,
            techniques_count=len(summary.techniques_used)
        )

        return summary

    except HTTPException:
        raise
    except ValidationError as e:  # a ValueError, but raised by the service's own models: a server fault
        logger.error("session_end_error", error_type=type(e).__name__, session_id=str(session_id))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to end therapy session"
        )
    except ValueError as e:
        logger.warning("session_end_failed", error_type=type(e).__name__, session_id=str(session_id))
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid request")
    except SessionPersistConflict:
        raise _session_busy(session_id)
    except Exception as e:
        logger.error("session_end_error", error_type=type(e).__name__, session_id=str(session_id))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to end therapy session"
        )


@router.get("/sessions/{session_id}/state", response_model=SessionStateDTO, status_code=status.HTTP_200_OK)
async def get_session_state(
    session_id: UUID,
    access: PhiAccess = _READS_SESSION,
    current_user: AuthenticatedUser = Depends(get_current_user),
    orchestrator: TherapyOrchestrator = Depends(get_therapy_orchestrator),
) -> SessionStateDTO:
    """
    Get current state of therapy session.

    Returns current phase, mood rating, agenda items, topics covered,
    skills practiced, and risk level.
    """
    logger.info("session_state_requested", session_id=str(session_id))

    try:
        state = await orchestrator.get_session_state(session_id=session_id)

        if state is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Session not found"
            )

        access.subject_user_id = str(state.user_id)
        # Enforce ownership: user can only view their own session state
        if str(state.user_id) != current_user.user_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Cannot access another user's session",
            )

        return state

    except HTTPException:
        raise
    except Exception as e:
        logger.error("session_state_error", error_type=type(e).__name__, session_id=str(session_id))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve session state"
        )


@router.get("/sessions/{session_id}/treatment-plan", response_model=TreatmentPlanDTO, status_code=status.HTTP_200_OK)
async def get_treatment_plan(
    session_id: UUID,
    access: PhiAccess = _READS_SESSION,
    current_user: AuthenticatedUser = Depends(get_current_user),
    orchestrator: TherapyOrchestrator = Depends(get_therapy_orchestrator),
) -> TreatmentPlanDTO:
    """
    Get treatment plan for active session.

    Returns treatment plan including diagnosis, modality, phase,
    sessions completed, and skills acquired.
    """
    logger.info("treatment_plan_requested", session_id=str(session_id))

    try:
        plan = await orchestrator.get_treatment_plan(session_id=session_id)

        if plan is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Treatment plan not found for session"
            )

        access.subject_user_id = str(plan.user_id)
        # Enforce ownership: user can only view their own treatment plan
        if str(plan.user_id) != current_user.user_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access denied: not your session",
            )

        return plan

    except HTTPException:
        raise
    except Exception as e:
        logger.error("treatment_plan_error", error_type=type(e).__name__, session_id=str(session_id))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve treatment plan"
        )


@router.post("/sessions/{session_id}/homework", response_model=dict[str, Any], status_code=status.HTTP_201_CREATED)
async def assign_homework(
    session_id: UUID,
    homework: HomeworkDTO,
    access: PhiAccess = _WRITES_SESSION,
    current_user: AuthenticatedUser = Depends(get_current_user),
    orchestrator: TherapyOrchestrator = Depends(get_therapy_orchestrator),
) -> dict[str, Any]:
    """
    Assign homework to session.

    Manually assign homework assignment with technique reference,
    description, and due date.
    """
    logger.info("homework_assignment_requested", session_id=str(session_id), homework_id=str(homework.homework_id))

    try:
        success = await orchestrator.assign_homework(
            session_id=session_id,
            homework=homework,
            user_id=current_user.user_id,
        )

        if not success:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Session not found"
            )

        access.subject_user_id = current_user.user_id  # only the owner gets this far
        logger.info("homework_assigned", session_id=str(session_id), homework_id=str(homework.homework_id))

        return {
            "session_id": str(session_id),
            "homework_id": str(homework.homework_id),
            "assigned": True,
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error("homework_assignment_error", error_type=type(e).__name__, session_id=str(session_id))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to assign homework"
        )


@router.get("/techniques", response_model=list[TechniqueDTO], status_code=status.HTTP_200_OK)
async def list_techniques(
    modality: TherapyModality | None = None,
    orchestrator: TherapyOrchestrator = Depends(get_therapy_orchestrator),
) -> list[TechniqueDTO]:
    """
    List available therapeutic techniques.

    Optionally filter by modality (CBT, DBT, ACT, MI, MINDFULNESS).
    Returns technique metadata including contraindications.
    """
    logger.info("techniques_list_requested", modality=modality.value if modality else None)

    try:
        techniques = await orchestrator.list_techniques(modality=modality)
        return techniques

    except Exception as e:
        logger.error("techniques_list_error", error_type=type(e).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve techniques"
        )


@router.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT, response_class=Response)
async def delete_session(
    session_id: UUID,
    access: PhiAccess = _DELETES_SESSION,
    current_user: AuthenticatedUser = Depends(get_current_user),
    orchestrator: TherapyOrchestrator = Depends(get_therapy_orchestrator),
) -> Response:
    """
    Delete therapy session data.

    Removes session from active sessions and clears session state.
    For compliance and privacy purposes.
    """
    logger.info("session_deletion_requested", session_id=str(session_id))

    try:
        # Enforce ownership: user can only delete their own sessions
        owner = await orchestrator.get_session_owner(session_id=session_id)
        if owner is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Session not found",
            )
        access.subject_user_id = str(owner)
        if str(owner) != current_user.user_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access denied: not your session",
            )

        await orchestrator.delete_session(session_id=session_id)
        logger.info("session_deleted", session_id=str(session_id))
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    except HTTPException:
        raise
    except SessionPersistConflict:
        raise _session_busy(session_id)
    except Exception as e:
        logger.error("session_deletion_error", error_type=type(e).__name__, session_id=str(session_id))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete session"
        )


@router.delete("/users/{user_id}", response_model=dict[str, Any], status_code=status.HTTP_200_OK)
async def erase_user_data(
    user_id: UUID,
    _access: PhiAccess = _DELETES_RECORDS,
    current_user: AuthenticatedUser = Depends(get_current_user),
    orchestrator: TherapyOrchestrator = Depends(get_therapy_orchestrator),
) -> dict[str, Any]:
    """
    GDPR right-to-erasure (REV-17): erase ALL of a user's therapy data.

    Deletes every treatment plan, therapy session, outcome measure, and durable
    Redis session state for the user. Self-or-admin gated. Fail-loud: if any
    store fails, a partial erasure is reported as 409 (never as success).
    """
    logger.info("user_data_erasure_requested", user_id=str(user_id))
    # Enforce ownership: a user may erase only their own data, unless admin with MFA (D-08).
    if str(user_id) != current_user.user_id and not current_user.has_role_with_mfa(
        "admin", "superadmin"
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cannot erase another user's data",
        )

    try:
        report = await orchestrator.erase_user_data(user_id=user_id)
    except RuntimeError as e:
        logger.error("user_data_erasure_unconfigured", user_id=str(user_id), error_type=type(e).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Data erasure is not available",
        )
    except Exception as e:  # ErasureIncomplete and any other failure
        # A partial erasure must NEVER be reported as a successful erasure.
        report = getattr(e, "report", None)  # ErasureIncomplete: the names of the stores that failed
        logger.error("user_data_erasure_incomplete", user_id=str(user_id), error_type=type(e).__name__,
                     failed_stores=sorted(getattr(report, "failed", {})))
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="User data erasure incomplete; some stores failed",
        )

    logger.info(
        "user_data_erased",
        user_id=str(user_id),
        total_deleted=report.total_deleted,
        stores=list(report.deleted),
    )
    return {
        "user_id": str(user_id),
        "complete": report.complete,
        "deleted": report.deleted,
        "total_deleted": report.total_deleted,
    }


@router.get("/status", response_model=dict[str, Any], status_code=status.HTTP_200_OK)
async def get_service_status(
    orchestrator: TherapyOrchestrator = Depends(get_therapy_orchestrator),
    _service: AuthenticatedService = Depends(require_service_permission(ServicePermission.READ_THERAPY.value)),
) -> dict[str, Any]:
    """
    Get therapy service status and statistics.

    Returns operational status, active sessions, and processing statistics.
    """
    return await orchestrator.get_status()


@router.get("/users/{user_id}/progress", response_model=dict[str, Any], status_code=status.HTTP_200_OK)
async def get_user_progress(
    user_id: UUID,
    _access: PhiAccess = _READS_RECORDS,
    current_user: AuthenticatedUser = Depends(get_current_user),
    orchestrator: TherapyOrchestrator = Depends(get_therapy_orchestrator),
) -> dict[str, Any]:
    """
    Get user's therapy progress summary.

    Returns session counts, techniques used, total minutes, and engagement metrics.
    Used by User Service to aggregate user progress data.
    """
    logger.info("user_progress_requested", user_id=str(user_id))
    # Enforce ownership: user can only view their own progress
    if str(user_id) != current_user.user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cannot access other user's progress",
        )

    try:
        progress = await orchestrator.get_user_progress(user_id=user_id)
        return progress

    except Exception as e:
        logger.error("user_progress_error", error_type=type(e).__name__, user_id=str(user_id))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve user progress"
        )


@internal_router.post("/risk-reports", response_model=RiskReportResponse, status_code=status.HTTP_200_OK)
async def report_risk(
    report: RiskReport,
    access: PhiAccess = _WRITES_RECORDS,
    current_user: AuthenticatedUser = Depends(get_current_user),
    _service: AuthenticatedService = Depends(require_service_permission(ServicePermission.WRITE_THERAPY.value)),
    orchestrator: TherapyOrchestrator = Depends(get_therapy_orchestrator),
) -> RiskReportResponse:
    """
    Take a risk that the orchestrator saw in a message that therapy did not get (WS-15.F6).

    Only the orchestrator may call it, on behalf of the user whom the report names. No answer of this route is a 404,
    which tells the caller that this service does not know the route: 410 (``USER_ERASED``) refuses the report of an
    erased user, and 503 asks for another try.
    """
    access.subject_user_id = str(report.user_id)
    if current_user.via_service != ServiceIdentity.ORCHESTRATOR.value or str(report.user_id) != current_user.user_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Cannot report a risk of this user")
    try:
        outcome = await orchestrator.take_risk_report(
            report.user_id, report.chat_session_id, report.level, report.flags, report.message_at)
    except Exception as e:
        logger.error("risk_report_error", error_type=type(e).__name__)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to take the report") from None
    logger.info("risk_report_taken", outcome=outcome)
    if outcome == "erased":
        raise HTTPException(status_code=status.HTTP_410_GONE, detail={
            "code": "USER_ERASED", "message": "The user was erased"})
    if outcome == "not_stored":
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="The report could not be stored")
    return RiskReportResponse()
