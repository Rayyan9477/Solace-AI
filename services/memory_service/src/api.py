"""
Solace-AI Memory Service API - Memory CRUD and query endpoints.
Provides endpoints for 5-tier memory operations, context assembly, and consolidation.
"""
from __future__ import annotations
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any
from uuid import UUID
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
import structlog

from .domain.models import MemoryPersistenceError, SessionOwnershipError
from .domain.service import MemoryService
from .schemas import (
    MemoryTier, RetentionCategory, MemoryRecordDTO,
    StoreMemoryRequest, StoreMemoryResponse,
    RetrieveMemoryRequest, RetrieveMemoryResponse,
    ContextAssemblyRequest, ContextAssemblyResponse,
    SessionStartRequest, SessionStartResponse,
    SessionEndRequest, SessionEndResponse,
    AddMessageRequest, AddMessageResponse,
    ConsolidationRequest, ConsolidationResponse,
    UserProfileRequest, UserProfileResponse,
)

from solace_infrastructure.gdpr import ErasureIncomplete
from solace_security.audit import AuditEventType
from solace_security.audit_runtime import audit_phi_access, route_uuid
from solace_security.middleware import (
    AuthenticatedUser,
    AuthenticatedService,
    can_access_subject,
    get_current_user,
    get_current_user_optional,
    require_roles,
    require_permissions,
    require_service_permission,
    set_subject_context,
)
from solace_security import Role, Permission
from solace_security.service_auth import ServicePermission

logger = structlog.get_logger(__name__)
router = APIRouter(tags=["memory"])

# Whose memory the running request asked for, as the access check saw it: that is the id the audit names.
_requested_subject: ContextVar[str | None] = ContextVar("memory_requested_subject", default=None)

# The session of somebody else that the running request named and was refused (WS-13.F6)
_foreign_session: ContextVar[str | None] = ContextVar("memory_foreign_session", default=None)


def _audited_subject(request: Request) -> str | None:
    """The patient of the request, also when it was refused; None when it never named one.

    Always the canonical id. The path decides only when the handler never ran, and it is read as the
    route reads it, so the caller cannot choose a spelling that leaves the patient out of the row, and a
    text that the route refuses names nobody. The value is taken, not read: another request in the same
    task must not find it.
    """
    checked = _requested_subject.get()
    _requested_subject.set(None)
    if checked is not None:
        return checked
    return route_uuid(request.path_params.get("user_id"))


def _audited_session(_request: Request) -> str | None:
    """The session of somebody else that the request named, else None. Taken, not read, as in ``_audited_subject``."""
    session_id = _foreign_session.get()
    _foreign_session.set(None)
    return session_id


# Metadata that only this API writes, on what staff store about a patient
_STAFF_MARKS = frozenset({"author", "about_session"})

# On every route with a subject, first in its list: a refusal by an earlier dependency would leave no row.
_AUDITED = [Depends(audit_phi_access("memory", subject=_audited_subject, resource_id=_audited_session))]
# A read that is sent as a POST: the method alone would record a write.
_AUDITED_READ = [Depends(audit_phi_access("memory", subject=_audited_subject, event_type=AuditEventType.PHI_READ))]


def get_memory_service(request: Request) -> MemoryService:
    """Dependency to get memory service from app state."""
    if not hasattr(request.app.state, "memory_service"):
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail="Memory service not initialized")
    return request.app.state.memory_service


async def _authorize(current_user: AuthenticatedUser, subject_user_id: UUID) -> None:
    """403 unless the caller may reach the subject's memory (D-21); then the subject is the RLS user.

    The subject themself may, and a clinician who is assigned to them or answered their crisis; an admin
    may not. Await it first in a handler, before any log line or service call. A failed lookup raises:
    it never lets anybody in. Never use it for a deletion, see ``_authorize_deletion``.
    """
    subject = str(subject_user_id)
    _requested_subject.set(subject)
    if not await can_access_subject(current_user, subject):
        raise _forbidden()
    set_subject_context(subject)


def _authorize_deletion(current_user: AuthenticatedUser, subject_user_id: UUID) -> None:
    """403 unless the caller is the subject or an admin with MFA (D-08); then the subject is the RLS user.

    An assigned clinician passes ``can_access_subject`` for every verb, so it does not decide here.
    """
    subject = str(subject_user_id)
    _requested_subject.set(subject)
    if subject != str(current_user.user_id) and not current_user.has_role_with_mfa(Role.ADMIN.value):
        raise _forbidden()
    set_subject_context(subject)


def _forbidden() -> HTTPException:
    return HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Cannot access another user's memory")


def _is_subject(current_user: AuthenticatedUser, subject_user_id: UUID) -> bool:
    """Whether the caller is the subject. A service acting for them is: it carries the subject's id."""
    try:
        return UUID(current_user.user_id) == subject_user_id
    except ValueError:
        return False


def _require_own_message(current_user: AuthenticatedUser, subject_user_id: UUID) -> None:
    """403 when somebody other than the subject sends a message, an assigned clinician included.

    It would read as the subject's own words in the chat context and in the crisis history.
    """
    if not _is_subject(current_user, subject_user_id):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN,
                            detail="Only the user, or a service acting for them, may add a message")


def _without_staff_marks(metadata: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in metadata.items() if key not in _STAFF_MARKS}


def _as_staff_note(request: StoreMemoryRequest) -> tuple[UUID | None, dict[str, Any]]:
    """The session and the metadata of what somebody other than the subject stores.

    Every turn of a session without the role "assistant" reads as the subject's own words, in the chat
    context too. So such a note claims no speaker, is refused in the working memory, and in the session
    memory it is no turn: the session it is about is a mark only.
    """
    if request.tier is MemoryTier.WORKING_MEMORY:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN,
                            detail="Only the user, or a service acting for them, may write to the working memory")
    metadata = {key: value for key, value in _without_staff_marks(request.metadata).items() if key != "role"}
    metadata["author"] = "staff"
    if request.tier is not MemoryTier.SESSION_MEMORY or request.session_id is None:
        return request.session_id, metadata
    return None, {**metadata, "about_session": str(request.session_id)}


def _require_service_for_assistant_role(current_user: AuthenticatedUser, role: str) -> None:
    """403 when somebody other than a service, acting for the user, sends a message as the assistant.

    What the assistant wrote is left out of the crisis history, so a user's own token must not be
    able to label a disclosure that way.
    """
    if role != "user" and current_user.via_service is None:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN,
                            detail="Only a service may add an assistant message")


@contextmanager
def _foreign_session_as_404(session_id: UUID) -> Iterator[None]:
    """Answer 404 for another user's session: a 403 would confirm that it exists.

    Its audit row names the session and no patient (WS-13.F6, as in therapy and diagnosis): with the user of the body it
    would read as a refusal of that person's own memory. These routes have no user in the path, so None is nobody.
    """
    try:
        yield
    except SessionOwnershipError:
        _requested_subject.set(None)
        _foreign_session.set(str(session_id))
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found") from None


@contextmanager
def _store_unavailable_as_503() -> Iterator[None]:
    """Answer 503 when a store failed, also during an erasure; the caller learns nothing about the cause."""
    try:
        yield
    except (MemoryPersistenceError, ErasureIncomplete):
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail="Memory store unavailable") from None


@router.post("/store", response_model=StoreMemoryResponse, dependencies=_AUDITED, status_code=status.HTTP_201_CREATED)
async def store_memory(
    request: StoreMemoryRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    memory_service: MemoryService = Depends(get_memory_service),
) -> StoreMemoryResponse:
    """Store a memory record to the specified tier."""
    await _authorize(current_user, request.user_id)
    if _is_subject(current_user, request.user_id):
        session_id, metadata = request.session_id, _without_staff_marks(request.metadata)
    else:
        session_id, metadata = _as_staff_note(request)
    logger.info("store_memory_requested", user_id=str(request.user_id), tier=request.tier.value,
                authenticated_user=str(current_user.user_id))
    with _store_unavailable_as_503():
        result = await memory_service.store_memory(
            user_id=request.user_id, session_id=session_id, content=request.content,
            content_type=request.content_type, tier=request.tier.value,
            retention_category=request.retention_category.value,
            importance_score=request.importance_score, metadata=metadata,
        )
    return StoreMemoryResponse(
        record_id=result.record_id, user_id=request.user_id,
        tier=MemoryTier(result.tier), stored=result.stored,
        storage_time_ms=result.storage_time_ms,
    )


@router.post("/retrieve", response_model=RetrieveMemoryResponse,
             dependencies=_AUDITED_READ, status_code=status.HTTP_200_OK)
async def retrieve_memories(
    request: RetrieveMemoryRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    memory_service: MemoryService = Depends(get_memory_service),
) -> RetrieveMemoryResponse:
    """Retrieve memories based on query and filters."""
    await _authorize(current_user, request.user_id)
    logger.info("retrieve_memories_requested", user_id=str(request.user_id),
                query_present=request.query is not None, query_length=len(request.query or ""),
                authenticated_user=str(current_user.user_id))
    with _store_unavailable_as_503():
        result = await memory_service.retrieve_memories(
            user_id=request.user_id, session_id=request.session_id,
            tiers=[t.value for t in request.tiers] if request.tiers else None,
            query=request.query, limit=request.limit,
            min_importance=request.min_importance, time_range_hours=request.time_range_hours,
        )
    records = [MemoryRecordDTO(
        record_id=r.record_id, user_id=r.user_id, session_id=r.session_id,
        tier=MemoryTier(r.tier), content=r.content, content_type=r.content_type,
        retention_category=RetentionCategory(r.retention_category),
        importance_score=r.importance_score, metadata=r.metadata, created_at=r.created_at,
    ) for r in result.records]
    return RetrieveMemoryResponse(
        user_id=request.user_id, records=records, total_found=result.total_found,
        retrieval_time_ms=result.retrieval_time_ms,
        tiers_searched=[MemoryTier(t) for t in result.tiers_searched],
    )


@router.post("/context", response_model=ContextAssemblyResponse,
             dependencies=_AUDITED_READ, status_code=status.HTTP_200_OK)
async def assemble_context(
    request: ContextAssemblyRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    memory_service: MemoryService = Depends(get_memory_service),
) -> ContextAssemblyResponse:
    """Assemble context for LLM within token budget."""
    await _authorize(current_user, request.user_id)
    logger.info("context_assembly_requested", user_id=str(request.user_id),
                token_budget=request.token_budget, authenticated_user=str(current_user.user_id))
    with _store_unavailable_as_503():
        result = await memory_service.assemble_context(
            user_id=request.user_id, session_id=request.session_id,
            current_message=request.current_message, token_budget=request.token_budget,
            include_safety=request.include_safety_context,
            include_therapeutic=request.include_therapeutic_context,
            retrieval_query=request.retrieval_query, priority_topics=request.priority_topics,
            summarize_previous=request.summarize_previous,
        )
    return ContextAssemblyResponse(
        context_id=result.context_id, user_id=request.user_id,
        assembled_context=result.assembled_context, total_tokens=result.total_tokens,
        token_breakdown=result.token_breakdown, sources_used=result.sources_used,
        assembly_time_ms=result.assembly_time_ms, retrieval_count=result.retrieval_count,
    )


@router.post("/session/start", response_model=SessionStartResponse,
             dependencies=_AUDITED, status_code=status.HTTP_201_CREATED)
async def start_session(
    request: SessionStartRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    memory_service: MemoryService = Depends(get_memory_service),
) -> SessionStartResponse:
    """Start a new session for user."""
    await _authorize(current_user, request.user_id)
    logger.info("session_start_requested", user_id=str(request.user_id),
                authenticated_user=str(current_user.user_id))
    with _store_unavailable_as_503():
        result = await memory_service.start_session(
            user_id=request.user_id, session_type=request.session_type,
            initial_context=request.initial_context,
        )
    return SessionStartResponse(
        session_id=result.session_id, user_id=request.user_id,
        session_number=result.session_number,
        previous_session_summary=result.previous_session_summary,
        user_profile_loaded=result.user_profile_loaded,
    )


@router.post("/session/end", response_model=SessionEndResponse, dependencies=_AUDITED, status_code=status.HTTP_200_OK)
async def end_session(
    request: SessionEndRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    memory_service: MemoryService = Depends(get_memory_service),
) -> SessionEndResponse:
    """End a session and optionally trigger consolidation."""
    await _authorize(current_user, request.user_id)
    logger.info("session_end_requested", user_id=str(request.user_id),
                session_id=str(request.session_id), authenticated_user=str(current_user.user_id))
    with _store_unavailable_as_503(), _foreign_session_as_404(request.session_id):
        result = await memory_service.end_session(
            user_id=request.user_id, session_id=request.session_id,
            trigger_consolidation=request.trigger_consolidation,
            include_summary=request.include_summary,
        )
    return SessionEndResponse(
        session_id=request.session_id, user_id=request.user_id,
        message_count=result.message_count, duration_minutes=result.duration_minutes,
        summary=result.summary, consolidation_triggered=result.consolidation_triggered,
        key_topics=result.key_topics,
    )


@router.post("/session/message", response_model=AddMessageResponse,
             dependencies=_AUDITED, status_code=status.HTTP_201_CREATED)
async def add_message(
    request: AddMessageRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    memory_service: MemoryService = Depends(get_memory_service),
) -> AddMessageResponse:
    """Add a message to the current session."""
    await _authorize(current_user, request.user_id)
    _require_service_for_assistant_role(current_user, request.role)
    _require_own_message(current_user, request.user_id)
    logger.info("add_message_requested", user_id=str(request.user_id),
                session_id=str(request.session_id), role=request.role,
                authenticated_user=str(current_user.user_id))
    with _store_unavailable_as_503(), _foreign_session_as_404(request.session_id):
        result = await memory_service.add_message(
            user_id=request.user_id, session_id=request.session_id,
            role=request.role, content=request.content,
            emotion_detected=request.emotion_detected,
            importance_override=request.importance_override, metadata=_without_staff_marks(request.metadata),
        )
    return AddMessageResponse(
        message_id=result.message_id, session_id=request.session_id,
        stored_to_tier=MemoryTier(result.stored_to_tier),
        working_memory_updated=result.working_memory_updated,
        storage_time_ms=result.storage_time_ms,
    )


@router.post("/consolidate", response_model=ConsolidationResponse,
             dependencies=_AUDITED, status_code=status.HTTP_200_OK)
async def trigger_consolidation(
    request: ConsolidationRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    memory_service: MemoryService = Depends(get_memory_service),
) -> ConsolidationResponse:
    """Trigger memory consolidation pipeline for a session."""
    await _authorize(current_user, request.user_id)
    logger.info("consolidation_requested", user_id=str(request.user_id),
                session_id=str(request.session_id), authenticated_user=str(current_user.user_id))
    with _store_unavailable_as_503(), _foreign_session_as_404(request.session_id):
        result = await memory_service.consolidate(
            user_id=request.user_id, session_id=request.session_id,
            extract_facts=request.extract_facts, generate_summary=request.generate_summary,
            update_knowledge_graph=request.update_knowledge_graph, apply_decay=request.apply_decay,
        )
    return ConsolidationResponse(
        consolidation_id=result.consolidation_id, session_id=request.session_id,
        summary_generated=result.summary_generated, facts_extracted=result.facts_extracted,
        knowledge_nodes_updated=result.knowledge_nodes_updated,
        memories_decayed=result.memories_decayed, memories_archived=result.memories_archived,
        consolidation_time_ms=result.consolidation_time_ms,
    )


@router.get("/profile/{user_id}", response_model=UserProfileResponse,
            dependencies=_AUDITED, status_code=status.HTTP_200_OK)
async def get_user_profile(
    user_id: UUID,
    include_knowledge_graph: bool = False,
    include_session_history: bool = True,
    session_limit: int = Query(default=10, ge=1, le=50),
    current_user: AuthenticatedUser = Depends(get_current_user),
    memory_service: MemoryService = Depends(get_memory_service),
) -> UserProfileResponse:
    """Get user profile from memory."""
    await _authorize(current_user, user_id)
    logger.info("user_profile_requested", user_id=str(user_id), authenticated_user=str(current_user.user_id))
    with _store_unavailable_as_503():
        result = await memory_service.get_user_profile(
            user_id=user_id, include_knowledge_graph=include_knowledge_graph,
            include_session_history=include_session_history, session_limit=session_limit,
        )
    return UserProfileResponse(
        user_id=user_id, total_sessions=result.total_sessions,
        first_session_date=result.first_session_date,
        last_session_date=result.last_session_date,
        profile_facts=result.profile_facts, knowledge_graph=result.knowledge_graph,
        recent_sessions=result.recent_sessions,
        therapeutic_context=result.therapeutic_context,
    )


@router.get("/status", response_model=dict[str, Any], status_code=status.HTTP_200_OK)
async def get_service_status(
    memory_service: MemoryService = Depends(get_memory_service),
    _service: AuthenticatedService = Depends(require_service_permission(ServicePermission.READ_MEMORY.value)),
) -> dict[str, Any]:
    """Get memory service status and statistics.

    REV-09: gated behind service auth (no unauthenticated operational leak); the calling
    service must be granted ``service:read:memory``.
    """
    with _store_unavailable_as_503():
        return await memory_service.get_status()


@router.delete("/user/{user_id}",
               dependencies=_AUDITED, status_code=status.HTTP_204_NO_CONTENT, response_class=Response)
async def delete_user_data(
    user_id: UUID,
    current_user: AuthenticatedUser = Depends(get_current_user),
    memory_service: MemoryService = Depends(get_memory_service),
) -> Response:
    """Delete all memory data for a user (GDPR compliance)."""
    _authorize_deletion(current_user, user_id)
    logger.info("user_data_deletion_requested", user_id=str(user_id),
                authenticated_user=str(current_user.user_id))
    with _store_unavailable_as_503():
        await memory_service.delete_user_data(user_id=user_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
