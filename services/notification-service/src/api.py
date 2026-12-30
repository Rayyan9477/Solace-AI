"""
Solace-AI Notification Service - REST API Endpoints.

FastAPI router for notification management including sending, templates, and health checks.

Architecture Layer: Interface/Adapter
Principles: REST, Input Validation, Structured Responses
"""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Annotated, Any, Literal, Optional
from urllib.parse import parse_qs
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Request, Response, status, Depends
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import AfterValidator, AwareDatetime, BaseModel, ConfigDict, Field
import structlog
from solace_common.enums import CrisisLevel
from solace_infrastructure.runtime.metrics import AUDIT_WRITE_FAILURES
from solace_security.audit import AuditEventType, AuditOutcome
from solace_security.audit_runtime import audit, audit_phi_access, bounded, route_uuid
from solace_security.middleware import (
    AuthenticatedUser,
    AuthenticatedService,
    get_current_user,
    require_mfa_for_roles,
    require_roles,
    require_service_permission,
)
from solace_security import Role
from solace_security.service_auth import ServicePermission

from .domain import (
    NotificationService,
    NotificationRequest,
    NotificationResult,
    NotificationRecipient,
    NotificationPriority,
    NotificationStatus,
    TemplateType,
    ChannelType,
    TemplateNotFoundError,
    TemplateRenderError,
)
from .domain.ack_pages import ACK_RESPONSE_HEADERS, render_confirm_page, render_result_page, render_unavailable_page
from .domain.alert_page import ALERT_PAGE, ALERT_PAGE_HEADERS
from .domain.channels import _validate_email_address
from .domain.episodes import AckOutcome, CrisisEpisode
from .infrastructure.crisis_alert_repository import CrisisAlertRepository, Refused

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/api/v1/notifications", tags=["notifications"])
crisis_router = APIRouter(prefix="/api/v1/notifications/crisis-alerts", tags=["crisis-alerts"])

# Far above any real number of open crises: the list is newest first, so a low limit would hide the oldest ones.
CRISIS_ALERT_LIST_LIMIT = 1000
# Half of the second a response waits for its audit row, so a slow lookup leaves time for the row.
AUDIT_LOOKUP_TIMEOUT_SECONDS = 0.5
# For the rows of all patients in one list. A stop of the service waits for them, and has 60 s for everything.
SHOWN_PATIENTS_AUDIT_SECONDS = 30.0

# Singleton registry to avoid per-request instantiation
_template_registry = None


def _get_template_registry():
    global _template_registry
    if _template_registry is None:
        from .domain import TemplateRegistry
        _template_registry = TemplateRegistry()
    return _template_registry


class SendNotificationRequest(BaseModel):
    """API request to send a notification."""
    template_type: str = Field(..., description="Template type to use")
    recipients: list[dict[str, Any]] = Field(..., min_length=1, description="List of recipients")
    channels: list[str] = Field(default=["email"], description="Delivery channels")
    variables: dict[str, Any] = Field(default_factory=dict, description="Template variables")
    priority: str = Field(default="normal", description="Notification priority")
    correlation_id: str | None = Field(default=None, description="Correlation ID for tracing")

    model_config = {"json_schema_extra": {
        "example": {
            "template_type": "welcome",
            "recipients": [{"email": "user@example.com", "name": "John Doe"}],
            "channels": ["email"],
            "variables": {"display_name": "John", "getting_started_link": "https://app.solace-ai.com/start"},
            "priority": "normal",
        }
    }}


def _sendable_address(value: str) -> str:
    """The address as it is; ``ValueError`` when no mail could reach it.

    Not ``EmailStr``: it turns an international domain into Unicode, which the channel refuses, and it refuses the
    reserved domains, although user-service decides who may register (USER_EMAIL_ALLOW_SPECIAL_USE_TLDS). The limits of
    the RFCs are checked here only: the channel also sends the crisis pages, and there the relay decides.
    """
    local, _, domain = value.rpartition("@")
    malformed = len(local) > 64 or any(not label or label.startswith("-") or label.endswith("-") for label in domain.split("."))
    if malformed or not _validate_email_address(value):
        raise ValueError("not an address that mail can be sent to")
    return value


class SendEmailRequest(BaseModel):
    """API request to send a single email."""
    to_email: Annotated[str, AfterValidator(_sendable_address)] = Field(..., description="Recipient email address")
    template_type: str = Field(..., description="Template type to use")
    variables: dict[str, Any] = Field(default_factory=dict, description="Template variables")
    priority: str = Field(default="normal", description="Notification priority")


class SendSMSRequest(BaseModel):
    """API request to send a single SMS."""
    to_phone: str = Field(..., min_length=10, description="Recipient phone number")
    template_type: str = Field(..., description="Template type to use")
    variables: dict[str, Any] = Field(default_factory=dict, description="Template variables")
    priority: str = Field(default="normal", description="Notification priority")


class SendPushRequest(BaseModel):
    """API request to send a single push notification."""
    device_token: str = Field(..., min_length=10, description="Device token")
    template_type: str = Field(..., description="Template type to use")
    variables: dict[str, Any] = Field(default_factory=dict, description="Template variables")
    priority: str = Field(default="normal", description="Notification priority")


class NotificationResponse(BaseModel):
    """API response for notification operations."""
    request_id: str
    status: str
    template_type: str
    total_recipients: int
    successful_deliveries: int
    failed_deliveries: int
    processed_at: str
    processing_time_ms: float
    error_message: str | None = None


class TemplateInfo(BaseModel):
    """Template information response."""
    template_type: str
    name: str
    description: str
    required_variables: list[str]
    is_active: bool


class ChannelInfo(BaseModel):
    """Channel information response."""
    channel_type: str
    status: str
    is_available: bool


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    timestamp: str
    channels: dict[str, bool]


def _get_notification_service(request: Request) -> NotificationService:
    """Dependency: the notification service the lifespan composed on ``app.state``.

    Raises:
        HTTPException: 503 when the lifespan has not (or no longer) set the service.
    """
    service = getattr(request.app.state, "notification_service", None)
    if service is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "notification service not initialized")
    return service


def _result_to_response(result: NotificationResult) -> NotificationResponse:
    """Convert NotificationResult to API response."""
    return NotificationResponse(
        request_id=str(result.request_id),
        status=result.status.value,
        template_type=result.template_type.value,
        total_recipients=result.total_recipients,
        successful_deliveries=result.successful_deliveries,
        failed_deliveries=result.failed_deliveries,
        processed_at=result.processed_at.isoformat(),
        processing_time_ms=result.processing_time_ms,
        error_message=result.error_message,
    )


def _parse_template_type(template_type: str) -> TemplateType:
    """Parse and validate template type string."""
    try:
        return TemplateType(template_type)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid template type: {template_type}. Valid types: {[t.value for t in TemplateType]}",
        )


def _parse_channel_type(channel: str) -> ChannelType:
    """Parse and validate channel type string. ``webhook`` has no target field and no channel: it is refused."""
    if channel == ChannelType.WEBHOOK.value:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Unsupported channel type: {channel}")
    try:
        return ChannelType(channel)
    except ValueError:
        valid = [c.value for c in ChannelType if c is not ChannelType.WEBHOOK]
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid channel type: {channel}. Valid types: {valid}",
        )


def _parse_priority(priority: str) -> NotificationPriority:
    """Parse and validate priority string."""
    try:
        return NotificationPriority(priority)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid priority: {priority}. Valid values: {[p.value for p in NotificationPriority]}",
        )


# The caller of the send routes: a service that holds the permission. The grant comes from the matrix in
# solace_security, never from the token, and only user-service has it (D-03, D-28).
_require_sender = require_service_permission(ServicePermission.WRITE_NOTIFICATION.value)


def _delivery_response(result: NotificationResult, http_request: Request) -> NotificationResponse | JSONResponse:
    """202 when at least one delivery succeeded, else 502 ``DELIVERY_FAILED`` without the reason.

    The request id is the one the runtime accepted: the raw header could hold anything.
    """
    if result.successful_deliveries > 0:
        return _result_to_response(result)
    return JSONResponse(status_code=status.HTTP_502_BAD_GATEWAY, content={"error": {
        "code": "DELIVERY_FAILED",
        "message": "Notification delivery failed",
        "request_id": getattr(http_request.state, "request_id", None),
    }})


@router.post("/send", response_model=NotificationResponse, status_code=status.HTTP_202_ACCEPTED)
async def send_notification(
    request: SendNotificationRequest,
    http_request: Request,
    caller: AuthenticatedService = Depends(_require_sender),
    service: NotificationService = Depends(_get_notification_service),
) -> NotificationResponse | JSONResponse:
    """
    Send a notification to multiple recipients across channels.

    Supports email, SMS, and push notification channels.
    Requires a service with service:write:notification. 502 when no delivery succeeded.
    """
    template_type = _parse_template_type(request.template_type)
    channels = [_parse_channel_type(c) for c in request.channels]
    priority = _parse_priority(request.priority)
    logger.info("api_send_notification", template=template_type.value,
                recipients=len(request.recipients), service=caller.service_name)

    recipients = [
        NotificationRecipient(
            user_id=UUID(r["user_id"]) if r.get("user_id") else None,
            email=r.get("email"),
            phone=r.get("phone"),
            device_token=r.get("device_token"),
            name=r.get("name"),
        )
        for r in request.recipients
    ]

    notification_request = NotificationRequest(
        template_type=template_type,
        recipients=recipients,
        channels=channels,
        variables=request.variables,
        priority=priority,
        correlation_id=UUID(request.correlation_id) if request.correlation_id else None,
        metadata={"kind": "api_send"},
    )

    result = await service.send_notification(notification_request)
    return _delivery_response(result, http_request)


@router.post("/email", response_model=NotificationResponse, status_code=status.HTTP_202_ACCEPTED)
async def send_email(
    request: SendEmailRequest,
    http_request: Request,
    caller: AuthenticatedService = Depends(_require_sender),
    service: NotificationService = Depends(_get_notification_service),
) -> NotificationResponse | JSONResponse:
    """Send a single email notification. Requires a service with service:write:notification. 502 when it was not delivered."""
    template_type = _parse_template_type(request.template_type)
    priority = _parse_priority(request.priority)
    logger.info("api_send_email", template=template_type.value, recipients=1, service=caller.service_name)

    result = await service.send_email(
        to_email=request.to_email,
        template_type=template_type,
        variables=request.variables,
        priority=priority,
        metadata={"kind": "api_email"},
    )
    return _delivery_response(result, http_request)


@router.post("/sms", response_model=NotificationResponse, status_code=status.HTTP_202_ACCEPTED)
async def send_sms(
    request: SendSMSRequest,
    http_request: Request,
    caller: AuthenticatedService = Depends(_require_sender),
    service: NotificationService = Depends(_get_notification_service),
) -> NotificationResponse | JSONResponse:
    """Send a single SMS notification. Requires a service with service:write:notification. 502 when it was not delivered."""
    template_type = _parse_template_type(request.template_type)
    priority = _parse_priority(request.priority)
    logger.info("api_send_sms", template=template_type.value, recipients=1, service=caller.service_name)

    result = await service.send_sms(
        to_phone=request.to_phone,
        template_type=template_type,
        variables=request.variables,
        priority=priority,
        metadata={"kind": "api_sms"},
    )
    return _delivery_response(result, http_request)


@router.post("/push", response_model=NotificationResponse, status_code=status.HTTP_202_ACCEPTED)
async def send_push(
    request: SendPushRequest,
    http_request: Request,
    caller: AuthenticatedService = Depends(_require_sender),
    service: NotificationService = Depends(_get_notification_service),
) -> NotificationResponse | JSONResponse:
    """Send a single push notification. Requires a service with service:write:notification. 502 when it was not delivered."""
    template_type = _parse_template_type(request.template_type)
    priority = _parse_priority(request.priority)
    logger.info("api_send_push", template=template_type.value, recipients=1, service=caller.service_name)

    result = await service.send_push(
        device_token=request.device_token,
        template_type=template_type,
        variables=request.variables,
        priority=priority,
        metadata={"kind": "api_push"},
    )
    return _delivery_response(result, http_request)


@router.get("/templates", response_model=list[TemplateInfo])
async def list_templates(
    current_user: AuthenticatedUser = Depends(get_current_user),
    service: NotificationService = Depends(_get_notification_service),
) -> list[TemplateInfo]:
    """List all available notification templates. Requires authentication."""
    registry = _get_template_registry()
    templates = registry.list_templates()

    return [
        TemplateInfo(
            template_type=t.template_type.value,
            name=t.name,
            description=t.description,
            required_variables=t.required_variables,
            is_active=t.is_active,
        )
        for t in templates
    ]


@router.get("/templates/{template_type}", response_model=TemplateInfo)
async def get_template(
    template_type: str,
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> TemplateInfo:
    """Get details of a specific template. Requires authentication."""
    registry = _get_template_registry()

    parsed_type = _parse_template_type(template_type)
    try:
        template = registry.get_template(parsed_type)
    except TemplateNotFoundError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Template not found")

    return TemplateInfo(
        template_type=template.template_type.value,
        name=template.name,
        description=template.description,
        required_variables=template.required_variables,
        is_active=template.is_active,
    )


@router.get("/channels", response_model=list[ChannelInfo], dependencies=[Depends(require_mfa_for_roles("admin"))])
async def list_channels(
    current_user: AuthenticatedUser = Depends(get_current_user),
    service: NotificationService = Depends(_get_notification_service),
) -> list[ChannelInfo]:
    """List all configured notification channels. Requires admin role and a second factor."""
    if Role.ADMIN not in current_user.roles:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Admin role required to view channel configuration")
    from .domain import ChannelStatus
    channels = service.channel_registry.list_channels()

    return [
        ChannelInfo(
            channel_type=channel_type.value,
            status=status.value,
            is_available=status in (ChannelStatus.ACTIVE, ChannelStatus.DEGRADED),
        )
        for channel_type, status in channels
    ]


@router.get("/health", response_model=HealthResponse)
async def health_check(
    service: NotificationService = Depends(_get_notification_service),
) -> HealthResponse:
    """Report the channels the service holds. A channel's health is its configuration: nothing probes the relay."""
    channel_health = await service.channel_registry.health_check_all()

    overall_status = "healthy" if any(channel_health.values()) else "unhealthy"

    return HealthResponse(
        status=overall_status,
        timestamp=datetime.now(timezone.utc).isoformat(),
        channels={ct.value: healthy for ct, healthy in channel_health.items()},
    )


class CrisisAlertInfo(BaseModel):
    """One crisis alert as clinicians see it. No name, address or message text."""
    alert_id: UUID
    user_id: UUID
    opened_at: datetime
    max_level: str
    status: str
    page_count: int
    sources: list[str]
    categories: list[str]
    acknowledged_at: datetime | None

    model_config = {"from_attributes": True}


class CrisisAlertList(BaseModel):
    """The crisis alerts in one status, newest first."""
    alerts: list[CrisisAlertInfo]


class AcknowledgeRequest(BaseModel):
    """What the clinician saw. An unknown field is refused, so that a misspelt ``level`` is never left out unseen."""
    model_config = ConfigDict(extra="forbid")

    level: CrisisLevel = Field(default=None, description="The level of the alert as it was shown. Clients should send it.")


class ResolveRequest(AcknowledgeRequest):
    """What the clinician saw of the alert that they close."""

    crisis_at: AwareDatetime = Field(
        default=None, description="The time of the latest crisis, as the refusal ALERT_NEWER_CRISIS gave it.")


def _crisis_alerts(request: Request) -> CrisisAlertRepository:
    """The episode store the lifespan composed on ``app.state``.

    Raises:
        HTTPException: 503 when the lifespan has not (or no longer) set the store.
    """
    alerts = getattr(request.app.state, "crisis_alerts", None)
    if alerts is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "crisis alert store not initialized")
    return alerts


def _now(request: Request) -> datetime:
    clock = getattr(request.app.state, "clock", None)
    return clock() if clock is not None else datetime.now(timezone.utc)


# One object each, so that a route which also asks for the caller checks them once.
_require_alert_staff = require_roles("clinician", "admin")
_require_alert_staff_mfa = require_mfa_for_roles("clinician", "admin")


def _clinician_id(
    caller: AuthenticatedUser = Depends(_require_alert_staff),
    _: AuthenticatedUser = Depends(_require_alert_staff_mfa),
) -> UUID:
    """Dependency: the id of the clinician or admin who calls; 403 for everybody else and without a UUID.

    It needs a second factor (D-08). The refusal is a 403: a 401 would log the clinician out during an incident. The
    link routes must never depend on this.
    """
    try:
        return UUID(caller.user_id)
    except ValueError:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "A clinician account is required") from None


def _log_acknowledged(alert_id: UUID, via: Literal["link", "api"]) -> None:
    logger.info("crisis_alert_acknowledged", alert_ref=str(alert_id)[:8], via=via)


async def _audit_change(action: Literal["acknowledge", "resolve"], alert_id: UUID, *, actor_id: str,
                        actor_type: Literal["user", "system"], subject: UUID | None, confirmed: bool = True) -> None:
    """One audit row (IF-14) for a change that was made. Ids only: the link itself is never written.

    A change that is not ``confirmed`` may have been made. Its row is a write and not an acknowledgement, so that the
    count of those stays right.
    """
    await audit(
        AuditEventType.CRISIS_ALERT_ACKNOWLEDGED if confirmed else AuditEventType.PHI_WRITE,
        actor_id=actor_id, actor_type=actor_type, action=action,
        outcome=AuditOutcome.SUCCESS if confirmed else AuditOutcome.ERROR, resource_type="crisis_alert",
        resource_id=str(alert_id), subject_user_id=None if subject is None else str(subject),
        **({} if confirmed else {"details": {"reason_code": "change_unconfirmed"}}))


@asynccontextmanager
async def _audited_if_unconfirmed(row: Callable[[], Awaitable[None]]) -> AsyncIterator[None]:
    """Around the store call of a change, and nothing else: when it raises, or the request is cancelled in it, the change
    may be stored and no later request tells so. ``row`` is then written, before the error goes on and for a second at
    most (WS-13.F6)."""
    try:
        yield
    except BaseException:
        await bounded(row())
        raise


async def _look_up_episode(alert_id: UUID, alerts: CrisisAlertRepository) -> CrisisEpisode | None:
    """The alert that was just changed, read for its patient. A failed or slow lookup is None, never an error."""
    try:
        async with asyncio.timeout(AUDIT_LOOKUP_TIMEOUT_SECONDS):
            return await alerts.get(alert_id)
    except Exception as exc:
        logger.warning("crisis_alert_audit_subject_unknown", alert_ref=str(alert_id)[:8], error_type=type(exc).__name__)
        return None


async def _audit_clinician_change(action: Literal["acknowledge", "resolve"], alert_id: UUID, *, clinician_id: UUID,
                                  lookup: Awaitable[CrisisEpisode | None], confirmed: bool = True) -> None:
    """As ``_audit_change``, for a route that knows only the alert. Without an answer the row names no patient."""
    episode = await lookup
    await _audit_change(action, alert_id, actor_id=str(clinician_id), actor_type="user",
                        subject=None if episode is None else episode.user_id, confirmed=confirmed)


def _audit_actor(caller: AuthenticatedUser) -> tuple[dict[str, str], dict[str, str]]:
    """Who a row names: the caller, or the service that acts for them, as in ``audit_phi_access``. The second dict is for
    the details: it names both when a service acts."""
    via_service = (caller.via_service or caller.metadata.get("via_service")) if caller.is_service_token else None
    if not via_service:
        return {"actor_id": caller.user_id, "actor_type": "user"}, {}
    return ({"actor_id": via_service, "actor_type": "service"},
            {"via_service": via_service, "on_behalf_of": caller.user_id})


async def _audit_refusal(
    request: Request, caller: AuthenticatedUser = Depends(get_current_user),
) -> AsyncIterator[None]:
    """Dependency: a refusal leaves a DENIED row, before the answer and for a second at most. It must come first.

    Refusals are a 403, a confirmed level that is not the current one and a resolution while a crisis is not acknowledged.
    The row names the patient when the alert was read: for the last two, and for a caller who is the patient.

    It is a write and not an acknowledgement, so that the count of those stays right. What was done has its own row.
    """
    try:
        yield
    except HTTPException as exc:
        subject = getattr(request.state, "refused_about", None)
        if exc.status_code == status.HTTP_403_FORBIDDEN or subject is not None:
            route = request.scope["route"].path
            actor, acting_for = _audit_actor(caller)
            await bounded(audit(
                AuditEventType.PHI_WRITE, **actor, action=f"{request.method} {route}",
                outcome=AuditOutcome.DENIED, resource_type="crisis_alert",
                resource_id=route_uuid(request.path_params.get("alert_id")),
                subject_user_id=None if subject is None else str(subject),
                details={"method": request.method, "route": route, "status_code": exc.status_code, **acting_for}))
        raise


async def _audit_patients_shown(
    request: Request, caller: AuthenticatedUser = Depends(get_current_user),
) -> AsyncIterator[None]:
    """Dependency: one PHI_READ row for each alert that the handler left in ``request.state.alerts_shown``.

    It must come before ``audit_phi_access``: it then ends after it, so the answer goes out first, then the row of the
    request, then these. A request that is cancelled or fails before their turn counts them: they may have been shown.
    """
    try:
        yield
    except BaseException:
        if shown := getattr(request.state, "alerts_shown", ()):
            _report_rows_lost(len(shown))
        raise
    await _audit_each_shown(getattr(request.state, "alerts_shown", ()), *_audit_actor(caller))


async def _audit_each_shown(shown: Sequence[CrisisEpisode], actor: dict[str, str], details: dict[str, str]) -> None:
    """Write the rows one after the other: all services share one chain, and a process has two writes at a time.

    ``audit`` reports a row that it could not write. The rows that were not begun, because the limit passed or the
    process ends, are counted here.
    """
    not_begun = len(shown)
    try:
        async with asyncio.timeout(SHOWN_PATIENTS_AUDIT_SECONDS):
            for episode in shown:
                not_begun -= 1
                await audit(
                    AuditEventType.PHI_READ, **actor, action="list", outcome=AuditOutcome.SUCCESS,
                    resource_type="crisis_alert", resource_id=str(episode.alert_id),
                    subject_user_id=str(episode.user_id), details=details)
    except TimeoutError:
        pass
    finally:
        if not_begun:
            _report_rows_lost(not_begun)


def _report_rows_lost(count: int) -> None:
    """Count and log rows that never reached ``audit``, as it does for a row that it lost."""
    AUDIT_WRITE_FAILURES.labels(service="notification-service").inc(count)
    logger.critical("audit_write_failed", service="notification-service", event_type=AuditEventType.PHI_READ.value,
                    error_type="NotBegun", count=count)


def _refuse(request: Request, refused: Refused, code: str, message: str | None = None, *,
            status_code: int = status.HTTP_409_CONFLICT, **shown: Any) -> HTTPException:
    """The answer to a request by id that the store refused. The DENIED row of ``_audit_refusal`` names the patient."""
    request.state.refused_about = refused.user_id
    return HTTPException(status_code, {"code": code, **shown, **({} if message is None else {"message": message})})


def _own_alert(request: Request, refused: Refused) -> HTTPException:
    return _refuse(request, refused, "OWN_ALERT", "This alert is about you, so another clinician has to take it over.",
                   status_code=status.HTTP_403_FORBIDDEN)


def _not_resolved(request: Request, refused: Refused) -> HTTPException:
    """409: the alert is not what the caller saw, or it holds a crisis that nobody acknowledged. It says what to do."""
    if refused.outcome is AckOutcome.EXPIRED:
        return _refuse(request, refused, "ALERT_LEVEL_CHANGED",
                       "The alert is at another level. Check the patient. If the alert is open, acknowledge it at this level. "
                       "Then resolve it with this level.", level=refused.max_level)
    if refused.status == "open":
        return _refuse(request, refused, "ALERT_NEWER_CRISIS",
                       "Nobody has acknowledged the latest crisis of this alert. Check the patient, acknowledge the alert at "
                       "this level, then resolve it.", level=refused.max_level, crisis_at=None)
    return _refuse(request, refused, "ALERT_NEWER_CRISIS",
                   "There was another crisis after the acknowledgement. Check the patient, then resolve the alert again with "
                   "this crisis_at.", level=refused.max_level, crisis_at=refused.last_event_at.isoformat())


def _link_response(page: str, status_code: int = status.HTTP_200_OK) -> HTMLResponse:
    return HTMLResponse(page, status_code=status_code, headers=ACK_RESPONSE_HEADERS)


def _link_not_valid() -> HTMLResponse:
    return _link_response(render_result_page(AckOutcome.INVALID), status.HTTP_404_NOT_FOUND)


def _link_unavailable(exc: Exception) -> HTMLResponse:
    """503 in place of the runtime's JSON error, which would be sent without the headers of the link pages."""
    logger.error("crisis_alert_link_failed", error_type=type(exc).__name__)
    return _link_response(render_unavailable_page(), status.HTTP_503_SERVICE_UNAVAILABLE)


def _episode_response(episode: CrisisEpisode, *, refused: bool = False) -> HTMLResponse:
    """The confirm form of an open episode, or what already happened to it."""
    if episode.status == "acknowledged":
        return _link_response(render_result_page(AckOutcome.ALREADY_ACKNOWLEDGED, alert_id=episode.alert_id))
    if episode.status == "resolved":
        return _link_response(render_result_page(AckOutcome.ALREADY_RESOLVED))
    return _link_response(render_confirm_page(episode, refused=refused),
                          status.HTTP_409_CONFLICT if refused else status.HTTP_200_OK)


def _shown_level(body: bytes, episode: CrisisEpisode) -> str:
    """The level the clinician confirmed, or ``NONE``, which acknowledges nothing, when it is not the current one.

    A request without the field did not come from the form. It counts only while a single page was ever requested:
    the level cannot have risen then.
    """
    posted = parse_qs(body.decode("latin-1"), keep_blank_values=True).get("level")
    current = episode.pages_requested <= 1 if posted is None else posted == [episode.max_level]
    return episode.max_level if current else "NONE"


@crisis_router.get("/sign-in", response_class=HTMLResponse)
async def show_alert_page() -> HTMLResponse:
    """The page on which a clinician signs in, lists the alerts, and acknowledges and resolves one by its id (WS-13.F12).

    It is the same for everybody and needs no login: it only calls the routes that do. The path is public, so its requests
    are limited for each address, like the other crisis-alert routes without a login.
    """
    return HTMLResponse(ALERT_PAGE, headers=ALERT_PAGE_HEADERS)


# The link routes have no authentication: the one-time token is the credential (D-08). It is part of the URL, so neither
# the token nor the path may be logged or written into a page.
@crisis_router.get("/ack/{token}", response_class=HTMLResponse)
async def show_acknowledge_form(token: str, request: Request) -> HTMLResponse:
    """The page behind the link of a crisis page. It changes nothing: mail scanners follow links."""
    try:
        episode = await _crisis_alerts(request).peek_ack_token(token, now=_now(request))
    except Exception as exc:
        return _link_unavailable(exc)
    return _link_not_valid() if episode is None else _episode_response(episode)


@crisis_router.post("/ack/{token}", response_class=HTMLResponse)
async def acknowledge_by_link(token: str, request: Request) -> HTMLResponse:
    """Acknowledge the alert of the link. 409 with the form again when its level rose after the form was shown."""
    try:
        alerts, now = _crisis_alerts(request), _now(request)
        episode = await alerts.peek_ack_token(token, now=now)
        if episode is None:
            return _link_not_valid()
        shown_level = _shown_level(await request.body(), episode)
        async with _audited_if_unconfirmed(lambda: _audit_change(
                "acknowledge", episode.alert_id, actor_id="ack_link", actor_type="system", subject=episode.user_id,
                confirmed=False)):
            result = await alerts.acknowledge_with_token(token, now=now, shown_level=shown_level)
        if result.outcome in (AckOutcome.EXPIRED, AckOutcome.INVALID):
            # A link that still opens was refused only because of the level.
            episode = await alerts.peek_ack_token(token, now=now)
            return _link_not_valid() if episode is None else _episode_response(episode, refused=True)
    except Exception as exc:
        return _link_unavailable(exc)
    if result.outcome is AckOutcome.ACKNOWLEDGED:
        _log_acknowledged(episode.alert_id, "link")
        await bounded(_audit_change("acknowledge", episode.alert_id, actor_id="ack_link", actor_type="system",
                                    subject=episode.user_id))
    return _link_response(render_result_page(result.outcome, alert_id=episode.alert_id))


@crisis_router.get("", response_model=CrisisAlertList, dependencies=[
    Depends(_audit_patients_shown),
    Depends(audit_phi_access("crisis_alert", subject=lambda _request: None)),  # the request is about no single patient
])
async def list_crisis_alerts(
    request: Request,
    status_filter: Literal["open", "acknowledged"] = Query(alias="status"),
    clinician_id: UUID = Depends(_clinician_id),
    alerts: CrisisAlertRepository = Depends(_crisis_alerts),
) -> CrisisAlertList:
    """List the open or the acknowledged crisis alerts. Requires clinician or admin role and a second factor.

    The audit trail names every patient shown. An alert about the caller is left out: somebody else has to take it over.
    """
    episodes = [episode for episode in await alerts.list_episodes(statuses=[status_filter], limit=CRISIS_ALERT_LIST_LIMIT)
                if episode.user_id != clinician_id]
    shown = CrisisAlertList(alerts=[CrisisAlertInfo.model_validate(episode) for episode in episodes])
    request.state.alerts_shown = episodes  # last: a list that could not be built showed nobody
    return shown


@crisis_router.post("/{alert_id}/acknowledge", dependencies=[Depends(_audit_refusal)])
async def acknowledge_crisis_alert(
    request: Request,
    response: Response,
    alert_id: UUID,
    body: AcknowledgeRequest | None = None,
    clinician_id: UUID = Depends(_clinician_id),
    caller: AuthenticatedUser = Depends(_require_alert_staff),
    alerts: CrisisAlertRepository = Depends(_crisis_alerts),
    now: datetime = Depends(_now),
) -> dict[str, Any]:
    """Acknowledge an alert by id. Requires clinician or admin role and a second factor.

    ``user_id`` names the patient to the clinician whose acknowledgement the alert has: the page names nobody without
    the patient's consent, and this acknowledgement opens the record to them (D-21). It is null for an admin, for a
    clinician who came second, and when the lookup fails: the acknowledgement counts all the same.

    A repeat that names the patient changes nothing, so its row is a read.

    Clients should send ``level``, the level that was shown. When the alert is open at another level, nothing is
    acknowledged and the answer is 409 ``ALERT_LEVEL_CHANGED`` with the current level. Without ``level`` the alert is
    acknowledged at whatever level it has, and the ``X-Advice`` header of the answer asks for it.

    An alert that was acknowledged by link or by an admin names nobody. The first clinician who acknowledges it here is
    recorded, which gives the access to the patient (D-21); ``acknowledged_at`` stays the time of the first acknowledgement.
    An admin never gets that access, so an admin's acknowledgement ends the re-pages and leaves the place free (WS-13.F9).
    After a rise the place is free again: the clinician who had it acknowledges once more to keep the access.

    Nobody acknowledges the alert about themselves, also not an admin: 403 ``OWN_ALERT`` (WS-13.F10).
    """
    shown_level = None if body is None or body.level is None else body.level.value
    is_clinician = Role.CLINICIAN in caller.roles
    async with _audited_if_unconfirmed(lambda: _audit_clinician_change(
            "acknowledge", alert_id, clinician_id=clinician_id, lookup=_look_up_episode(alert_id, alerts), confirmed=False)):
        result = await alerts.acknowledge(alert_id, clinician_id=clinician_id if is_clinician else None, now=now,
                                          shown_level=shown_level, caller_id=clinician_id)
    if result.outcome is AckOutcome.OWN_ALERT:
        raise _own_alert(request, result)
    if result.outcome is AckOutcome.EXPIRED:
        raise _refuse(request, result, "ALERT_LEVEL_CHANGED", level=result.max_level)
    if result.outcome is AckOutcome.NOT_FOUND:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "ALERT_NOT_FOUND")
    if result.outcome is AckOutcome.ALREADY_RESOLVED:
        raise HTTPException(status.HTTP_409_CONFLICT, "ALERT_RESOLVED")
    lookup = asyncio.ensure_future(_look_up_episode(alert_id, alerts))  # one read for the audit row and the answer
    if result.outcome is AckOutcome.ACKNOWLEDGED:
        _log_acknowledged(alert_id, "api")
        await bounded(_audit_clinician_change("acknowledge", alert_id, clinician_id=clinician_id, lookup=lookup))
    episode = await lookup
    may_know = episode is not None and episode.acknowledged_by == clinician_id and is_clinician
    if may_know and result.outcome is not AckOutcome.ACKNOWLEDGED:
        await bounded(audit(
            AuditEventType.PHI_READ, actor_id=str(clinician_id), actor_type="user", action="acknowledge_repeat",
            outcome=AuditOutcome.SUCCESS, resource_type="crisis_alert", resource_id=str(alert_id),
            subject_user_id=str(episode.user_id)))
    if shown_level is None:
        response.headers["X-Advice"] = "Send 'level', the level that was shown, so that a later rise is not acknowledged unseen."
    return {"alert_id": alert_id, "status": "acknowledged", "acknowledged_at": result.at,
            "user_id": episode.user_id if may_know else None}


@crisis_router.post("/{alert_id}/resolve", dependencies=[Depends(_audit_refusal)])
async def resolve_crisis_alert(
    request: Request,
    response: Response,
    alert_id: UUID,
    body: ResolveRequest | None = None,
    clinician_id: UUID = Depends(_clinician_id),
    alerts: CrisisAlertRepository = Depends(_crisis_alerts),
    now: datetime = Depends(_now),
) -> dict[str, Any]:
    """Resolve an alert by id. Requires clinician or admin role and a second factor.

    A resolution ends every page and update about the alert, so it closes only what was seen (WS-13.F10). A refusal is a
    409 that changes nothing and says what to do in ``message``:

    - ``ALERT_LEVEL_CHANGED``: the alert is not at ``level``, the level that was shown. Clients should send it; without it
      the ``X-Advice`` header of the answer asks for it.
    - ``ALERT_NEWER_CRISIS``: there was a rise or another crisis that nobody acknowledged. An open alert is acknowledged
      first (``crisis_at`` is null). One that was acknowledged before is resolved with the ``crisis_at`` of this answer.

    Nobody resolves the alert about themselves, also not an admin: 403 ``OWN_ALERT``.
    """
    shown_level = None if body is None or body.level is None else body.level.value
    async with _audited_if_unconfirmed(lambda: _audit_clinician_change(
            "resolve", alert_id, clinician_id=clinician_id, lookup=_look_up_episode(alert_id, alerts), confirmed=False)):
        result = await alerts.resolve(alert_id, clinician_id=clinician_id, now=now, shown_level=shown_level,
                                      crisis_at=None if body is None else body.crisis_at)
    if result.outcome is AckOutcome.OWN_ALERT:
        raise _own_alert(request, result)
    if result.outcome in (AckOutcome.EXPIRED, AckOutcome.NEWER_CRISIS):
        raise _not_resolved(request, result)
    if result.outcome is AckOutcome.NOT_FOUND:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "ALERT_NOT_FOUND")
    if result.outcome is AckOutcome.RESOLVED:
        await bounded(_audit_clinician_change("resolve", alert_id, clinician_id=clinician_id,
                                              lookup=_look_up_episode(alert_id, alerts)))
    if shown_level is None:
        response.headers["X-Advice"] = "Send 'level', the level that was shown, so that a later rise is not resolved unseen."
    return {"alert_id": alert_id, "status": "resolved", "resolved_at": result.at}
