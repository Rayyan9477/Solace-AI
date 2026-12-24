"""
Solace-AI User Service - internal (service-to-service) REST endpoints (IF-08).

``internal_router`` is mounted at ``/api/v1/internal`` by ``main.ROUTERS``. Every route needs a service token
whose service is granted ``service:read:oncall``; a user token never reaches a handler (MVP-103).
"""
from __future__ import annotations

from dataclasses import asdict
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from solace_security import audit_runtime
from solace_security.audit import AuditEventType, AuditOutcome
from solace_security.middleware import (
    AuthenticatedService,
    get_current_service,
    require_service_permission,
)
from solace_security.service_auth import ServicePermission

from .api_deps import get_user_service
from .domain.service import UserService

internal_router = APIRouter(
    tags=["Internal"],
    dependencies=[Depends(require_service_permission(ServicePermission.READ_ONCALL_ROSTER.value))],
)


class ClinicianContactResponse(BaseModel):
    """How to reach one clinician."""
    user_id: UUID
    display_name: str
    email: str
    phone_e164: str | None
    role: str
    is_backup: bool = Field(..., description="Paged after the primaries")


class OnCallRosterResponse(BaseModel):
    """The clinicians on call, primaries first."""
    clinicians: list[ClinicianContactResponse]


class CareTeamResponse(BaseModel):
    """A patient's clinicians; the patient's own details are null without ``crisis_contact`` consent."""
    user_id: UUID
    display_name: str | None
    contact_email: str | None
    contact_phone_e164: str | None
    crisis_contact_consent: bool
    clinicians: list[ClinicianContactResponse]


@internal_router.get("/clinicians/on-call", response_model=OnCallRosterResponse)
async def get_on_call_roster(user_service: UserService = Depends(get_user_service)) -> OnCallRosterResponse:
    """The on-call roster. A failed read is a 5xx, never an empty list."""
    roster = await user_service.get_on_call_roster()
    return OnCallRosterResponse(clinicians=[ClinicianContactResponse(**asdict(c)) for c in roster])


@internal_router.get(
    "/users/{user_id}/care-team",
    response_model=CareTeamResponse,
    responses={404: {"description": 'Unknown or deleted user: ``{"code": "USER_NOT_FOUND"}``'}},
)
async def get_care_team(
    user_id: UUID,
    background_tasks: BackgroundTasks,
    service: AuthenticatedService = Depends(get_current_service),
    user_service: UserService = Depends(get_user_service),
) -> CareTeamResponse | JSONResponse:
    """A patient's care team. A failed read of the clinicians is a 5xx, never an empty list."""
    team = await user_service.get_care_team(user_id)
    # Written after the answer was sent: the pager gives up after 3 s, and must never wait for the audit trail.
    background_tasks.add_task(
        audit_runtime.audit,
        AuditEventType.PHI_READ,
        actor_id=service.service_name,
        actor_type="service",
        action="GET /api/v1/internal/users/{user_id}/care-team",
        outcome=AuditOutcome.DENIED if team is None else AuditOutcome.SUCCESS,
        resource_type="care_team",
        subject_user_id=str(user_id),
        details={"status_code": status.HTTP_404_NOT_FOUND if team is None else status.HTTP_200_OK},
    )
    if team is None:
        # Not an HTTPException: that would nest the code under "detail", and the pager's contract has it at the
        # top level, where a missing route's 404 cannot be mistaken for it.
        return JSONResponse({"code": "USER_NOT_FOUND"}, status_code=status.HTTP_404_NOT_FOUND)
    return CareTeamResponse(**asdict(team))
