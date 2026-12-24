"""
Solace-AI Personality Service - REST API Endpoints.
Personality detection, profile management, and style adaptation endpoints.
"""
from __future__ import annotations
from collections.abc import AsyncIterator
from contextvars import ContextVar
from typing import Annotated
from uuid import UUID
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import TypeAdapter, ValidationError
import structlog

from .schemas import (
    DetectPersonalityRequest, DetectPersonalityResponse,
    GetStyleRequest, GetStyleResponse,
    AdaptResponseRequest, AdaptResponseResponse,
    GetProfileResponse, UpdateProfileRequest, UpdateProfileResponse,
    ErrorResponse, ErrorDetail,
)
from .domain.errors import ProfileErasedError, ProfilePersistenceError
from .domain.service import PersonalityOrchestrator

from solace_infrastructure.gdpr import ErasureIncomplete

from solace_security.middleware import (
    AuthenticatedUser,
    AuthenticatedService,
    get_current_user,
    get_current_service,
    require_service_permission,
)
from solace_security.service_auth import ServicePermission
from solace_security import Role, audit_runtime
from solace_common.request_context import reset_current_user_id, set_current_user_id

logger = structlog.get_logger(__name__)
router = APIRouter(tags=["personality"])


def get_orchestrator(request: Request) -> PersonalityOrchestrator:
    """Get personality orchestrator from app state."""
    if not hasattr(request.app.state, "personality_orchestrator"):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Personality service not initialized",
        )
    return request.app.state.personality_orchestrator


OrchestratorDep = Annotated[PersonalityOrchestrator, Depends(get_orchestrator)]


# WS-18.F1: every route that reads, writes or deletes a person's personality data writes one access audit row.
# A route that takes the person from its body names them here, as the first line of its handler.
_requested_subject: ContextVar[str | None] = ContextVar("personality_requested_subject", default=None)
_PATH_USER_ID = TypeAdapter(UUID)


def _body_subject(_request: Request) -> str | None:
    """The person the body asked for, or None when the handler did not run. Read once, so no request inherits it."""
    subject = _requested_subject.get()
    _requested_subject.set(None)
    return subject


def _path_subject(request: Request) -> str | None:
    """The person in the path, as the handler reads it: FastAPI also takes ``urn:uuid:<id>`` and ``{<id>}``.

    A text that is no id goes on as it is: the audit writer does not store it, only that it was no id.
    """
    raw = request.path_params.get("user_id")
    try:
        return str(_PATH_USER_ID.validate_python(raw))
    except ValidationError:
        return raw


async def _audit_service_access(
    request: Request, response: Response, service: AuthenticatedService = Depends(get_current_service),
) -> AsyncIterator[None]:
    """``audit_phi_access`` for a route behind a service token, which has no user principal to depend on.

    Status and outcome follow the shared dependency. The actor is the calling service; ``on_behalf_of`` names the
    user of an on-behalf-of token when the subject column does not.
    """
    route = request.scope.get("route")
    status_code = 500
    try:
        yield
        status_code = response.status_code or getattr(route, "status_code", None) or 200
    except BaseException as exc:  # a cancelled request too: the data may have been read
        status_code = audit_runtime._status_of(exc)
        raise
    finally:
        template = getattr(route, "path", None) or audit_runtime._UNMATCHED_ROUTE
        details: dict[str, str | int | bool] = {
            "method": request.method, "route": template, "status_code": status_code,
        }
        subject = _body_subject(request)
        if service.on_behalf_of:
            details["via_service"] = service.service_name
            if audit_runtime._uuid_or_none(subject) != service.on_behalf_of:  # else the subject column names them
                details["on_behalf_of"] = service.on_behalf_of
        await audit_runtime.bounded(audit_runtime.audit(
            audit_runtime.AuditEventType.PHI_WRITE,  # every service route is a POST
            actor_id=service.service_name,
            actor_type="service",
            action=f"{request.method} {template}",
            outcome=audit_runtime._outcome_of(status_code),
            resource_type="personality",
            subject_user_id=subject,
            details=details,
        ))


_AUDIT_SERVICE = Depends(_audit_service_access)
_AUDIT_USER_PATH = Depends(audit_runtime.audit_phi_access("personality", subject=_path_subject))

# WS-18.8: the permissions come from the matrix of solace_security, never from the caller's token.
_READER = Depends(require_service_permission(ServicePermission.READ_PERSONALITY.value))
_WRITER = Depends(require_service_permission(ServicePermission.WRITE_PERSONALITY.value))


def _require_acting_user(service: AuthenticatedService | None, user_id: UUID) -> None:
    """Refuse an on-behalf-of call for another person than the one it acts for (D-03).

    A call that acts for nobody is a service's own: its permission is enough. ``None`` is a direct call of a handler.
    """
    on_behalf_of = getattr(service, "on_behalf_of", None)
    if on_behalf_of is not None and on_behalf_of != str(user_id):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="user_id does not match the acting user",
        )


def _store_unavailable() -> HTTPException:
    """The answer to a ProfilePersistenceError, which the domain service has already logged."""
    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="Personality store unavailable",
    )


def _user_erased() -> HTTPException:
    """The answer to a ProfileErasedError. A 4xx: a caller must not try again."""
    return HTTPException(status_code=status.HTTP_410_GONE, detail="User data has been erased")


@router.post(
    "/detect",
    dependencies=[_AUDIT_SERVICE],
    response_model=DetectPersonalityResponse,
    status_code=status.HTTP_200_OK,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid request"},
        403: {"model": ErrorResponse, "description": "Not permitted, or not the acting user"},
        410: {"model": ErrorResponse, "description": "User data has been erased"},
        422: {"model": ErrorResponse, "description": "Validation error"},
        503: {"model": ErrorResponse, "description": "Service unavailable"},
    },
    summary="Detect personality traits from text",
    description="Analyze text to detect Big Five (OCEAN) personality traits using ensemble methods.",
)
async def detect_personality(
    request: DetectPersonalityRequest,
    orchestrator: OrchestratorDep,
    service: AuthenticatedService = _WRITER,
) -> DetectPersonalityResponse:
    """Detect personality traits from user text."""
    _requested_subject.set(str(request.user_id))
    _require_acting_user(service, request.user_id)
    logger.info("personality_detection_request", user_id=str(request.user_id), text_length=len(request.text))
    # C.2 RLS: this is a service-to-service call (get_current_service sets no user
    # GUC), but it reads/writes personality_* rows scoped to request.user_id. Publish
    # that user into the request context so the DB layer sets app.current_user_id and
    # RLS admits the row (INSERT WITH CHECK and SELECT/UPDATE USING).
    # P2-7: capture the token and reset in finally so the request-scoped GUC does not
    # rely solely on asyncio task boundaries (a reused task/thread would leak it).
    token = set_current_user_id(str(request.user_id))
    try:
        response = await orchestrator.detect_personality(request)
        return response
    except ValueError as e:
        logger.warning("personality_detection_validation_error", error_type=type(e).__name__)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid request")
    except ProfileErasedError:
        raise _user_erased() from None
    except ProfilePersistenceError:
        raise _store_unavailable() from None
    except Exception as e:
        logger.error("personality_detection_failed", error_type=type(e).__name__)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Personality detection failed")
    finally:
        reset_current_user_id(token)


@router.post(
    "/style",
    dependencies=[_AUDIT_SERVICE],
    response_model=GetStyleResponse,
    status_code=status.HTTP_200_OK,
    responses={
        403: {"model": ErrorResponse, "description": "Not permitted, or not the acting user"},
        404: {"model": ErrorResponse, "description": "Profile not found"},
        503: {"model": ErrorResponse, "description": "Service unavailable"},
    },
    summary="Get communication style parameters",
    description="Get personality-adapted communication style parameters for a user.",
)
async def get_style(
    request: GetStyleRequest,
    orchestrator: OrchestratorDep,
    service: AuthenticatedService = _READER,
) -> GetStyleResponse:
    """Get style parameters for user."""
    _requested_subject.set(str(request.user_id))
    _require_acting_user(service, request.user_id)
    logger.info("style_request", user_id=str(request.user_id))
    # C.2 RLS: set the per-user GUC so RLS admits this user's personality rows
    # (SELECT is filtered by the same policy as writes).
    # P2-7: reset the request-scoped GUC in finally (see /detect).
    token = set_current_user_id(str(request.user_id))
    try:
        response = await orchestrator.get_style(request)
        return response
    except ProfilePersistenceError:
        raise _store_unavailable() from None
    except Exception as e:
        logger.error("style_retrieval_failed", error_type=type(e).__name__)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Style retrieval failed")
    finally:
        reset_current_user_id(token)


@router.post(
    "/adapt",
    dependencies=[_AUDIT_SERVICE],
    response_model=AdaptResponseResponse,
    status_code=status.HTTP_200_OK,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid request"},
        403: {"model": ErrorResponse, "description": "Not permitted, or not the acting user"},
        503: {"model": ErrorResponse, "description": "Service unavailable"},
    },
    summary="Adapt response to personality",
    description="Adapt a response to match user personality and communication preferences.",
)
async def adapt_response(
    request: AdaptResponseRequest,
    orchestrator: OrchestratorDep,
    service: AuthenticatedService = _READER,
) -> AdaptResponseResponse:
    """Adapt response content to user personality."""
    _requested_subject.set(str(request.user_id))
    _require_acting_user(service, request.user_id)
    logger.info("adapt_request", user_id=str(request.user_id), base_length=len(request.base_response))
    # C.2 RLS: set the per-user GUC so RLS admits this user's personality rows.
    # P2-7: reset the request-scoped GUC in finally (see /detect).
    token = set_current_user_id(str(request.user_id))
    try:
        response = await orchestrator.adapt_response(request)
        return response
    except ValueError as e:
        logger.warning("adapt_validation_error", error_type=type(e).__name__)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid request")
    except ProfilePersistenceError:
        raise _store_unavailable() from None
    except Exception as e:
        logger.error("adapt_failed", error_type=type(e).__name__)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Response adaptation failed")
    finally:
        reset_current_user_id(token)


@router.get(
    "/profile/{user_id}",
    dependencies=[_AUDIT_USER_PATH],
    response_model=GetProfileResponse,
    status_code=status.HTTP_200_OK,
    responses={
        404: {"model": ErrorResponse, "description": "Profile not found"},
        503: {"model": ErrorResponse, "description": "Service unavailable"},
    },
    summary="Get user personality profile",
    description="Retrieve the personality profile for a user including OCEAN scores and style parameters.",
)
async def get_profile(
    user_id: UUID,
    orchestrator: OrchestratorDep,
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> GetProfileResponse:
    """Get user personality profile."""
    logger.info("profile_request", user_id=str(user_id))
    # Enforce ownership: user can only view their own profile
    if str(user_id) != str(current_user.user_id):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cannot access another user's profile",
        )
    try:
        profile = await orchestrator.get_profile(user_id)
    except ProfilePersistenceError:
        raise _store_unavailable() from None
    if profile is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Profile not found for user {user_id}",
        )
    return GetProfileResponse(profile=profile, exists=True)


@router.post(
    "/profile/update",
    dependencies=[_AUDIT_SERVICE],
    response_model=UpdateProfileResponse,
    status_code=status.HTTP_200_OK,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid request"},
        403: {"model": ErrorResponse, "description": "Not permitted, or not the acting user"},
        410: {"model": ErrorResponse, "description": "User data has been erased"},
        503: {"model": ErrorResponse, "description": "Service unavailable"},
    },
    summary="Update personality profile",
    description="Update a user's personality profile with new assessment data.",
)
async def update_profile(
    request: UpdateProfileRequest,
    orchestrator: OrchestratorDep,
    service: AuthenticatedService = _WRITER,
) -> UpdateProfileResponse:
    """Update user personality profile."""
    _requested_subject.set(str(request.user_id))
    _require_acting_user(service, request.user_id)
    logger.info("profile_update_request", user_id=str(request.user_id), source=request.source.value)
    # C.2 RLS: set the per-user GUC so RLS shows and accepts this user's row; reset in finally (see /detect).
    token = set_current_user_id(str(request.user_id))
    try:
        current_profile = await orchestrator.get_profile(request.user_id)
        previous_version = current_profile.version if current_profile else 0
        # B-3: honor the submitted OCEAN scores directly instead of synthesizing a
        # placeholder text (which fell below min_text_length and dragged toward 0.5).
        updated_profile = await orchestrator.update_profile_from_scores(
            request.user_id, request.ocean_scores, request.source
        )
        if updated_profile is None:
            updated_profile = await orchestrator.get_profile(request.user_id)
    except ValueError as e:
        logger.warning("profile_update_validation_error", error_type=type(e).__name__)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid request") from None
    except ProfileErasedError:
        raise _user_erased() from None
    except ProfilePersistenceError:
        raise _store_unavailable() from None
    finally:
        reset_current_user_id(token)
    changed_traits = []
    if current_profile and updated_profile:
        for trait in updated_profile.dominant_traits:
            if trait not in current_profile.dominant_traits:
                changed_traits.append(trait)
    return UpdateProfileResponse(
        user_id=request.user_id,
        previous_version=previous_version,
        new_version=updated_profile.version if updated_profile else 1,
        changed_traits=changed_traits,
        update_reason="external_assessment",
    )


@router.delete(
    "/user/{user_id}",
    dependencies=[_AUDIT_USER_PATH],
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    responses={
        403: {"model": ErrorResponse, "description": "Cannot delete another user's data"},
        500: {"model": ErrorResponse, "description": "Erasure incomplete"},
        503: {"model": ErrorResponse, "description": "Service unavailable"},
    },
    summary="Erase all personality data for a user",
    description="GDPR right-to-erasure (REV-17): purge the user's in-memory profile "
                "cache and all persistent personality records. Self-or-admin only.",
)
async def delete_user_data(
    user_id: UUID,
    orchestrator: OrchestratorDep,
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> Response:
    """Delete all personality data for a user (GDPR compliance, REV-17)."""
    # Only allow self-deletion or admin deletion (mirrors memory/diagnosis services).
    if str(user_id) != str(current_user.user_id) and Role.ADMIN not in current_user.roles:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cannot delete other user's data without admin role",
        )
    logger.info(
        "user_data_deletion_requested",
        user_id=str(user_id),
        authenticated_user=str(current_user.user_id),
    )
    try:
        await orchestrator.delete_user_data(user_id)
    except ErasureIncomplete as e:
        # Fail loud: a partial erasure is never reported as success.
        logger.error(
            "user_data_erasure_incomplete",
            user_id=str(user_id),
            failed_stores=sorted(e.failed),
            error_type=type(e).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="User data erasure incomplete",
        )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get(
    "/status",
    status_code=status.HTTP_200_OK,
    summary="Get service status",
    description="Retrieve personality service status and operational statistics.",
)
async def get_status(
    orchestrator: OrchestratorDep,
    _service: AuthenticatedService = _READER,
) -> dict:
    """Get service status and statistics.

    REV-09: gated behind a service permission (no unauthenticated operational leak).
    """
    return await orchestrator.get_status()


@router.get(
    "/traits",
    status_code=status.HTTP_200_OK,
    summary="Get available personality traits",
    description="List all available Big Five personality traits with descriptions.",
)
async def list_traits() -> dict:
    """List available personality traits."""
    return {
        "traits": [
            {
                "name": "openness",
                "description": "Intellectual curiosity, creativity, preference for novelty",
                "high_indicators": ["curious", "imaginative", "open to new experiences"],
                "low_indicators": ["practical", "conventional", "prefer routine"],
            },
            {
                "name": "conscientiousness",
                "description": "Organization, dependability, self-discipline",
                "high_indicators": ["organized", "reliable", "goal-oriented"],
                "low_indicators": ["flexible", "spontaneous", "less structured"],
            },
            {
                "name": "extraversion",
                "description": "Sociability, assertiveness, positive emotions",
                "high_indicators": ["outgoing", "energetic", "talkative"],
                "low_indicators": ["reserved", "introspective", "prefer solitude"],
            },
            {
                "name": "agreeableness",
                "description": "Cooperation, trust, empathy toward others",
                "high_indicators": ["cooperative", "trusting", "helpful"],
                "low_indicators": ["competitive", "skeptical", "challenging"],
            },
            {
                "name": "neuroticism",
                "description": "Emotional instability, anxiety, moodiness",
                "high_indicators": ["anxious", "moody", "emotionally reactive"],
                "low_indicators": ["calm", "emotionally stable", "resilient"],
            },
        ],
        "model": "Big Five (OCEAN)",
        "score_range": {"min": 0.0, "max": 1.0},
    }


@router.get(
    "/styles",
    status_code=status.HTTP_200_OK,
    summary="Get available communication styles",
    description="List all available communication style types with descriptions.",
)
async def list_styles() -> dict:
    """List available communication styles."""
    return {
        "styles": [
            {"name": "analytical", "description": "Detail-oriented, logical, systematic approach"},
            {"name": "expressive", "description": "Enthusiastic, emotional, relationship-focused"},
            {"name": "driver", "description": "Direct, results-oriented, decisive"},
            {"name": "amiable", "description": "Supportive, patient, diplomatic"},
            {"name": "balanced", "description": "Adaptable, moderate across all dimensions"},
        ],
        "parameters": [
            {"name": "warmth", "range": [0.0, 1.0], "description": "Emotional warmth level"},
            {"name": "structure", "range": [0.0, 1.0], "description": "Response organization level"},
            {"name": "complexity", "range": [0.0, 1.0], "description": "Conceptual abstraction level"},
            {"name": "directness", "range": [0.0, 1.0], "description": "Communication directness"},
            {"name": "energy", "range": [0.0, 1.0], "description": "Response energy level"},
            {"name": "validation_level", "range": [0.0, 1.0], "description": "Emotional validation emphasis"},
        ],
    }
