"""
Solace-AI Notification Service - REST API Endpoints.

FastAPI router for notification management including sending, templates, and health checks.

Architecture Layer: Interface/Adapter
Principles: REST, Input Validation, Structured Responses
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Optional
from urllib.parse import parse_qs
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Request, status, Depends
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, EmailStr
import structlog

try:
    from solace_security.middleware import (
        AuthenticatedUser,
        AuthenticatedService,
        get_current_user,
        get_current_user_optional,
        get_current_service,
        require_roles,
        require_permissions,
    )
    from solace_security import Role, Permission
except ImportError:
    import warnings as _warnings
    _warnings.warn("solace_security not installed; using stub auth middleware", stacklevel=2)

    from dataclasses import dataclass, field as _field
    from uuid import UUID as _UUID

    @dataclass
    class AuthenticatedUser:
        user_id: _UUID = None
        roles: list = _field(default_factory=list)

    @dataclass
    class AuthenticatedService:
        service_id: str = "stub"

    class _StubRole:
        ADMIN = "admin"
        CLINICIAN = "clinician"
        SERVICE = "service"
        PATIENT = "patient"

    class _StubPermission:
        pass

    Role = _StubRole
    Permission = _StubPermission

    async def get_current_user():
        raise NotImplementedError("solace_security is not installed")

    async def get_current_user_optional():
        return None

    async def get_current_service():
        raise NotImplementedError("solace_security is not installed")

    def require_roles(*roles):
        return get_current_user

    def require_permissions(*perms):
        return get_current_user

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
from .domain.episodes import AckOutcome, CrisisEpisode
from .infrastructure.crisis_alert_repository import CrisisAlertRepository

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/api/v1/notifications", tags=["notifications"])
crisis_router = APIRouter(prefix="/api/v1/notifications/crisis-alerts", tags=["crisis-alerts"])

# Far above any real number of open crises: the list is newest first, so a low limit would hide the oldest ones.
CRISIS_ALERT_LIST_LIMIT = 1000

# Singleton registries to avoid per-request instantiation
_template_registry = None
_channel_registry = None


def _get_template_registry():
    global _template_registry
    if _template_registry is None:
        from .domain import TemplateRegistry
        _template_registry = TemplateRegistry()
    return _template_registry


def _get_channel_registry():
    global _channel_registry
    if _channel_registry is None:
        from .domain import ChannelRegistry
        _channel_registry = ChannelRegistry()
    return _channel_registry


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


class SendEmailRequest(BaseModel):
    """API request to send a single email."""
    to_email: EmailStr = Field(..., description="Recipient email address")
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
    """Parse and validate channel type string."""
    try:
        return ChannelType(channel)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid channel type: {channel}. Valid types: {[c.value for c in ChannelType]}",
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


@router.post("/send", response_model=NotificationResponse, status_code=status.HTTP_202_ACCEPTED)
async def send_notification(
    request: SendNotificationRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    service: NotificationService = Depends(_get_notification_service),
) -> NotificationResponse:
    """
    Send a notification to multiple recipients across channels.

    Supports email, SMS, and push notification channels.
    Requires admin, clinician role, or notification:send permission.
    """
    # Only admins, clinicians, or services can send bulk notifications
    if Role.ADMIN not in current_user.roles and Role.CLINICIAN not in current_user.roles and Role.SERVICE not in current_user.roles:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Insufficient permissions to send notifications")
    logger.info("api_send_notification", template=request.template_type,
               recipients=len(request.recipients), authenticated_user=str(current_user.user_id))

    template_type = _parse_template_type(request.template_type)
    channels = [_parse_channel_type(c) for c in request.channels]
    priority = _parse_priority(request.priority)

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
    )

    result = await service.send_notification(notification_request)
    return _result_to_response(result)


@router.post("/email", response_model=NotificationResponse, status_code=status.HTTP_202_ACCEPTED)
async def send_email(
    request: SendEmailRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    service: NotificationService = Depends(_get_notification_service),
) -> NotificationResponse:
    """Send a single email notification. Requires admin, clinician, or service role."""
    if Role.ADMIN not in current_user.roles and Role.CLINICIAN not in current_user.roles and Role.SERVICE not in current_user.roles:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Insufficient permissions to send emails")
    logger.info("api_send_email", to=request.to_email, template=request.template_type,
                authenticated_user=str(current_user.user_id))

    template_type = _parse_template_type(request.template_type)
    priority = _parse_priority(request.priority)

    result = await service.send_email(
        to_email=request.to_email,
        template_type=template_type,
        variables=request.variables,
        priority=priority,
    )
    return _result_to_response(result)


@router.post("/sms", response_model=NotificationResponse, status_code=status.HTTP_202_ACCEPTED)
async def send_sms(
    request: SendSMSRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    service: NotificationService = Depends(_get_notification_service),
) -> NotificationResponse:
    """Send a single SMS notification. Requires admin, clinician, or service role."""
    if Role.ADMIN not in current_user.roles and Role.CLINICIAN not in current_user.roles and Role.SERVICE not in current_user.roles:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Insufficient permissions to send SMS")
    logger.info("api_send_sms", to=request.to_phone, template=request.template_type,
                authenticated_user=str(current_user.user_id))

    template_type = _parse_template_type(request.template_type)
    priority = _parse_priority(request.priority)

    result = await service.send_sms(
        to_phone=request.to_phone,
        template_type=template_type,
        variables=request.variables,
        priority=priority,
    )
    return _result_to_response(result)


@router.post("/push", response_model=NotificationResponse, status_code=status.HTTP_202_ACCEPTED)
async def send_push(
    request: SendPushRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    service: NotificationService = Depends(_get_notification_service),
) -> NotificationResponse:
    """Send a single push notification. Requires admin, clinician, or service role."""
    if Role.ADMIN not in current_user.roles and Role.CLINICIAN not in current_user.roles and Role.SERVICE not in current_user.roles:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Insufficient permissions to send push notifications")
    logger.info("api_send_push", template=request.template_type,
                authenticated_user=str(current_user.user_id))

    template_type = _parse_template_type(request.template_type)
    priority = _parse_priority(request.priority)

    result = await service.send_push(
        device_token=request.device_token,
        template_type=template_type,
        variables=request.variables,
        priority=priority,
    )
    return _result_to_response(result)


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


@router.get("/channels", response_model=list[ChannelInfo])
async def list_channels(
    current_user: AuthenticatedUser = Depends(get_current_user),
    service: NotificationService = Depends(_get_notification_service),
) -> list[ChannelInfo]:
    """List all configured notification channels. Requires admin role."""
    if Role.ADMIN not in current_user.roles:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Admin role required to view channel configuration")
    from .domain import ChannelStatus
    registry = _get_channel_registry()
    channels = registry.list_channels()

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
    """Check health of notification service and channels."""
    registry = _get_channel_registry()
    channel_health = await registry.health_check_all()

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


def _clinician_id(user: AuthenticatedUser = Depends(require_roles("clinician", "admin"))) -> UUID:
    """Dependency: the id of the clinician or admin who calls; 403 for everybody else and without a UUID."""
    try:
        return UUID(user.user_id)
    except ValueError:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "A clinician account is required") from None


def _log_acknowledged(alert_id: UUID, via: Literal["link", "api"]) -> None:
    logger.info("crisis_alert_acknowledged", alert_ref=str(alert_id)[:8], via=via)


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
        return _link_response(render_result_page(AckOutcome.ALREADY_ACKNOWLEDGED))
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
        result = await alerts.acknowledge_with_token(token, now=now, shown_level=shown_level)
        if result.outcome in (AckOutcome.EXPIRED, AckOutcome.INVALID):
            # A link that still opens was refused only because of the level.
            episode = await alerts.peek_ack_token(token, now=now)
            return _link_not_valid() if episode is None else _episode_response(episode, refused=True)
    except Exception as exc:
        return _link_unavailable(exc)
    if result.outcome is AckOutcome.ACKNOWLEDGED:
        _log_acknowledged(episode.alert_id, "link")
    return _link_response(render_result_page(result.outcome))


@crisis_router.get("", response_model=CrisisAlertList)
async def list_crisis_alerts(
    status_filter: Literal["open", "acknowledged"] = Query(alias="status"),
    _: UUID = Depends(_clinician_id),
    alerts: CrisisAlertRepository = Depends(_crisis_alerts),
) -> CrisisAlertList:
    """List the open or the acknowledged crisis alerts. Requires clinician or admin role."""
    episodes = await alerts.list_episodes(statuses=[status_filter], limit=CRISIS_ALERT_LIST_LIMIT)
    return CrisisAlertList(alerts=[CrisisAlertInfo.model_validate(episode) for episode in episodes])


@crisis_router.post("/{alert_id}/acknowledge")
async def acknowledge_crisis_alert(
    alert_id: UUID,
    clinician_id: UUID = Depends(_clinician_id),
    alerts: CrisisAlertRepository = Depends(_crisis_alerts),
    now: datetime = Depends(_now),
) -> dict[str, Any]:
    """Acknowledge an alert by id. Requires clinician or admin role."""
    result = await alerts.acknowledge(alert_id, clinician_id=clinician_id, now=now)
    if result.outcome is AckOutcome.NOT_FOUND:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "ALERT_NOT_FOUND")
    if result.outcome is AckOutcome.ALREADY_RESOLVED:
        raise HTTPException(status.HTTP_409_CONFLICT, "ALERT_RESOLVED")
    if result.outcome is AckOutcome.ACKNOWLEDGED:
        _log_acknowledged(alert_id, "api")
    return {"alert_id": alert_id, "status": "acknowledged", "acknowledged_at": result.at}


@crisis_router.post("/{alert_id}/resolve")
async def resolve_crisis_alert(
    alert_id: UUID,
    clinician_id: UUID = Depends(_clinician_id),
    alerts: CrisisAlertRepository = Depends(_crisis_alerts),
    now: datetime = Depends(_now),
) -> dict[str, Any]:
    """Resolve an alert by id. Requires clinician or admin role."""
    result = await alerts.resolve(alert_id, clinician_id=clinician_id, now=now)
    if result.outcome is AckOutcome.NOT_FOUND:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "ALERT_NOT_FOUND")
    return {"alert_id": alert_id, "status": "resolved", "resolved_at": result.at}
