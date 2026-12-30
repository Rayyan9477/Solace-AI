"""
Solace-AI Notification Service - Notification Orchestration.

Core service that orchestrates notification delivery across multiple channels.
Handles routing, templating, and delivery coordination.

Architecture Layer: Domain
Principles: Facade Pattern, Event-Driven, Async Processing
"""
from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Mapping
from datetime import datetime, timezone
from enum import Enum
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, field_validator
import structlog

from .templates import (
    TemplateType,
    TemplateRegistry,
    RenderedTemplate,
    TemplateNotFoundError,
    TemplateRenderError,
)
from .channels import (
    ChannelType,
    ChannelRegistry,
    DeliveryResult,
    EmailChannel,
    SMSChannel,
    PushChannel,
    EmailConfig,
    SMSConfig,
    PushConfig,
)

if TYPE_CHECKING:
    from ..infrastructure.delivery_repository import DeliveryClaim, DeliveryRepository

logger = structlog.get_logger(__name__)

# How long a send waits for each write of its delivery record. The caller of the send endpoints gives up after 10 s.
RECORD_TIMEOUT_SECONDS = 2.0
# When the last attempt of a send ends, counted from its beginning. The record comes after it, so the caller has its
# answer before those 10 s, and no later attempt can deliver what it was told has failed.
SEND_DEADLINE_SECONDS = 7.0


class NotificationPriority(str, Enum):
    """Notification priority levels."""
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    URGENT = "urgent"
    CRITICAL = "critical"


class NotificationStatus(str, Enum):
    """Notification processing status."""
    PENDING = "pending"
    PROCESSING = "processing"
    DELIVERED = "delivered"
    PARTIALLY_DELIVERED = "partially_delivered"
    FAILED = "failed"
    CANCELLED = "cancelled"


class NotificationRecipient(BaseModel):
    """Recipient information for notification delivery."""
    user_id: UUID | None = Field(default=None, description="User ID if registered user")
    email: str | None = Field(default=None, description="Email address")
    phone: str | None = Field(default=None, description="Phone number")
    device_token: str | None = Field(default=None, description="Push notification device token")
    name: str | None = Field(default=None, description="Display name")
    preferences: dict[str, Any] = Field(default_factory=dict, description="Channel preferences")

    @field_validator("email", mode="before")
    @classmethod
    def validate_email(cls, v: str | None) -> str | None:
        if v is not None:
            v = v.strip().lower()
        return v

    def get_channel_target(self, channel_type: ChannelType) -> str | None:
        """Get the target address for a specific channel."""
        mapping = {
            ChannelType.EMAIL: self.email,
            ChannelType.SMS: self.phone,
            ChannelType.PUSH: self.device_token,
        }
        return mapping.get(channel_type)


class NotificationRequest(BaseModel):
    """Request to send a notification."""
    request_id: UUID = Field(default_factory=uuid4, description="Unique request ID")
    template_type: TemplateType = Field(..., description="Template to use")
    recipients: list[NotificationRecipient] = Field(..., min_length=1, description="Recipients")
    channels: list[ChannelType] = Field(default_factory=lambda: [ChannelType.EMAIL], description="Channels to use")
    variables: dict[str, Any] = Field(default_factory=dict, description="Template variables")
    priority: NotificationPriority = Field(default=NotificationPriority.NORMAL)
    scheduled_at: datetime | None = Field(default=None, description="Scheduled delivery time")
    correlation_id: UUID | None = Field(default=None, description="Correlation ID for tracing")
    metadata: dict[str, Any] = Field(default_factory=dict)

    model_config = {"frozen": False}


class NotificationResult(BaseModel):
    """Result of notification processing."""
    request_id: UUID
    status: NotificationStatus
    template_type: TemplateType
    total_recipients: int
    successful_deliveries: int
    failed_deliveries: int
    delivery_results: list[DeliveryResult] = Field(default_factory=list)
    error_message: str | None = None
    processed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    processing_time_ms: float = 0.0


class NotificationService:
    """
    Core notification service orchestrating template rendering and multi-channel delivery.

    Provides a unified interface for sending notifications across email, SMS, and push.
    Handles template resolution, variable substitution, and parallel delivery.
    """
    def __init__(
        self,
        template_registry: TemplateRegistry,
        channel_registry: ChannelRegistry,
        *,
        deliveries: DeliveryRepository | None = None,
    ) -> None:
        self._templates = template_registry
        self._channels = channel_registry
        self._deliveries = deliveries
        logger.info("notification_service_initialized")

    @property
    def channel_registry(self) -> ChannelRegistry:
        """The registry of delivery channels."""
        return self._channels

    def render(self, template_type: TemplateType, variables: Mapping[str, Any]) -> RenderedTemplate:
        """Render a template without sending it.

        Raises:
            TemplateNotFoundError: no such template.
            TemplateRenderError: a required variable is missing or rendering failed.
        """
        return self._templates.render_template(template_type, dict(variables))

    async def deliver_one(
        self,
        channel_type: ChannelType,
        target: str,
        rendered: RenderedTemplate,
        *,
        timeout_seconds: float,
        metadata: Mapping[str, Any] | None = None,
    ) -> DeliveryResult:
        """Make exactly one delivery attempt to one target, bounded by ``timeout_seconds``.

        Never raises for a delivery outcome (a cancel still propagates). A failure has
        ``error_message`` set to an address-free token: an exception class name,
        ``ChannelNotConfigured`` or ``ChannelUnavailable``.
        """
        channel = self._channels.get_channel(channel_type)
        if channel is None:
            error = "ChannelNotConfigured"
        elif not channel.is_available:
            error = "ChannelUnavailable"
        else:
            try:
                # The channel bounds the attempt itself; the outer bound is a backstop.
                return await asyncio.wait_for(
                    channel.send(
                        target, rendered.subject, rendered.body, rendered.html_body, dict(metadata or {}),
                        max_attempts=1, attempt_timeout_seconds=timeout_seconds,
                    ),
                    timeout_seconds + 0.5,
                )
            except Exception as exc:
                error = type(exc).__name__
        logger.warning("notification_attempt_failed", channel=channel_type.value, error_type=error)
        return DeliveryResult(channel_type=channel_type, recipient=target, success=False, error_message=error)

    async def send_notification(self, request: NotificationRequest) -> NotificationResult:
        """
        Send a notification to all recipients across specified channels.

        With a delivery repository, every recipient and channel that is tried leaves one record. A recipient without a
        target for a requested channel counts as a failed delivery, so the status is never ``delivered`` then.

        Args:
            request: Notification request with template, recipients, and channels;
                ``metadata["kind"]`` names the kind of its delivery records

        Returns:
            NotificationResult with delivery status for each recipient/channel
        """
        start_time = datetime.now(timezone.utc)
        logger.info("notification_send_started",
                   request_id=str(request.request_id),
                   template=request.template_type.value,
                   recipients=len(request.recipients),
                   channels=[c.value for c in request.channels])

        try:
            rendered = self._templates.render_template(
                request.template_type,
                request.variables,
            )
        except (TemplateNotFoundError, TemplateRenderError) as e:
            logger.error("notification_template_error",
                        request_id=str(request.request_id), error=str(e))
            return NotificationResult(
                request_id=request.request_id,
                status=NotificationStatus.FAILED,
                template_type=request.template_type,
                total_recipients=len(request.recipients),
                successful_deliveries=0,
                failed_deliveries=len(request.recipients),
                error_message=str(e),
            )

        delivery_tasks = []
        without_target: list[ChannelType] = []
        for recipient in request.recipients:
            for channel_type in request.channels:
                target = recipient.get_channel_target(channel_type)
                if target:
                    delivery_tasks.append(
                        self._deliver_recorded(
                            channel_type=channel_type,
                            recipient=target,
                            rendered=rendered,
                            metadata={
                                "request_id": str(request.request_id),
                                "user_id": str(recipient.user_id) if recipient.user_id else None,
                                "priority": request.priority.value,
                                "template_type": request.template_type.value,
                            },
                            kind=str(request.metadata.get("kind", "api")),
                            subject_user_id=recipient.user_id,
                        )
                    )
                else:
                    without_target.append(channel_type)

        if not delivery_tasks:
            logger.warning("notification_no_valid_targets",
                          request_id=str(request.request_id))
            return NotificationResult(
                request_id=request.request_id,
                status=NotificationStatus.FAILED,
                template_type=request.template_type,
                total_recipients=len(request.recipients),
                successful_deliveries=0,
                failed_deliveries=len(request.recipients),
                error_message="No valid delivery targets found",
            )

        if without_target:
            logger.warning("notification_targets_missing", request_id=str(request.request_id),
                           channels=sorted({c.value for c in without_target}), missing=len(without_target))

        results = await asyncio.gather(*delivery_tasks, return_exceptions=True)
        delivery_results = []
        successful = 0
        failed = len(without_target)

        for result in results:
            if isinstance(result, DeliveryResult):
                delivery_results.append(result)
                if result.success:
                    successful += 1
                else:
                    failed += 1
            elif isinstance(result, Exception):
                failed += 1
                logger.error("notification_delivery_exception",
                           request_id=str(request.request_id), error_type=type(result).__name__)

        processing_time = (datetime.now(timezone.utc) - start_time).total_seconds() * 1000

        if successful == 0:
            status = NotificationStatus.FAILED
        elif failed == 0:
            status = NotificationStatus.DELIVERED
        else:
            status = NotificationStatus.PARTIALLY_DELIVERED

        logger.info("notification_send_completed",
                   request_id=str(request.request_id),
                   status=status.value,
                   successful=successful,
                   failed=failed,
                   processing_time_ms=processing_time)

        return NotificationResult(
            request_id=request.request_id,
            status=status,
            template_type=request.template_type,
            total_recipients=len(request.recipients),
            successful_deliveries=successful,
            failed_deliveries=failed,
            delivery_results=delivery_results,
            processing_time_ms=processing_time,
        )

    async def _deliver_recorded(
        self,
        channel_type: ChannelType,
        recipient: str,
        rendered: RenderedTemplate,
        metadata: dict[str, Any],
        *,
        kind: str,
        subject_user_id: UUID | None,
    ) -> DeliveryResult:
        """Deliver to one channel and keep one record of it: codes, ids and times, never the address or the body."""
        begun = time.monotonic()
        if self._deliveries is None:
            return await self._deliver_to_channel(channel_type, recipient, rendered, metadata, SEND_DEADLINE_SECONDS)
        claim: DeliveryClaim | None = await self._record(self._deliveries.claim(
            kind=kind, channel=channel_type.value, template_id=rendered.template_type.value,
            subject_user_id=subject_user_id))
        started = time.monotonic()
        try:
            result = await self._deliver_to_channel(channel_type, recipient, rendered, metadata,
                                                    SEND_DEADLINE_SECONDS - (started - begun))
        except Exception as exc:
            logger.error("notification_delivery_exception",
                       request_id=metadata["request_id"], error_type=type(exc).__name__)
            result = DeliveryResult(channel_type=channel_type, recipient=recipient, success=False,
                                    error_message=type(exc).__name__)
        if claim is not None:
            await self._record(self._deliveries.record_attempt(
                claim, delivered=result.success, error_code=result.error_message,
                duration_ms=int((time.monotonic() - started) * 1000), external_message_id=result.message_id))
        return result

    async def _record(self, write: Awaitable[Any]) -> Any:
        """Await one write of a delivery record; None when it fails or takes too long.

        It never raises: the record must not hold a message back, and an error after the message went out would make
        the caller send it again.
        """
        try:
            return await asyncio.wait_for(write, RECORD_TIMEOUT_SECONDS)
        except Exception as exc:
            logger.error("notification_record_failed", error_type=type(exc).__name__)
            return None

    async def _deliver_to_channel(
        self,
        channel_type: ChannelType,
        recipient: str,
        rendered: RenderedTemplate,
        metadata: dict[str, Any],
        timeout_seconds: float,
    ) -> DeliveryResult:
        """Deliver notification to a specific channel, with all its attempts, within ``timeout_seconds``."""
        channel = self._channels.get_channel(channel_type)
        if channel is None or not channel.is_available:
            error = "ChannelNotConfigured" if channel is None else "ChannelUnavailable"
            logger.warning("notification_channel_cannot_send", channel_type=channel_type.value, error_type=error)
            return DeliveryResult(channel_type=channel_type, recipient=recipient, success=False, error_message=error)

        return await channel.send(
            recipient=recipient,
            subject=rendered.subject,
            body=rendered.body,
            html_body=rendered.html_body,
            metadata=metadata,
            total_timeout_seconds=timeout_seconds,
        )

    async def send_email(
        self,
        to_email: str,
        template_type: TemplateType,
        variables: dict[str, Any],
        priority: NotificationPriority = NotificationPriority.NORMAL,
        metadata: dict[str, Any] | None = None,
    ) -> NotificationResult:
        """Convenience method for sending a single email."""
        request = NotificationRequest(
            template_type=template_type,
            recipients=[NotificationRecipient(email=to_email, name=variables.get("display_name"))],
            channels=[ChannelType.EMAIL],
            variables=variables,
            priority=priority,
            metadata=metadata or {},
        )
        return await self.send_notification(request)

    async def send_sms(
        self,
        to_phone: str,
        template_type: TemplateType,
        variables: dict[str, Any],
        priority: NotificationPriority = NotificationPriority.NORMAL,
        metadata: dict[str, Any] | None = None,
    ) -> NotificationResult:
        """Convenience method for sending a single SMS."""
        request = NotificationRequest(
            template_type=template_type,
            recipients=[NotificationRecipient(phone=to_phone, name=variables.get("display_name"))],
            channels=[ChannelType.SMS],
            variables=variables,
            priority=priority,
            metadata=metadata or {},
        )
        return await self.send_notification(request)

    async def send_push(
        self,
        device_token: str,
        template_type: TemplateType,
        variables: dict[str, Any],
        priority: NotificationPriority = NotificationPriority.NORMAL,
        metadata: dict[str, Any] | None = None,
    ) -> NotificationResult:
        """Convenience method for sending a single push notification."""
        request = NotificationRequest(
            template_type=template_type,
            recipients=[NotificationRecipient(device_token=device_token, name=variables.get("display_name"))],
            channels=[ChannelType.PUSH],
            variables=variables,
            priority=priority,
            metadata=metadata or {},
        )
        return await self.send_notification(request)

    async def send_clinician_alert(
        self,
        clinician_email: str,
        patient_name: str,
        patient_id: str,
        severity: str,
        alert_type: str,
        alert_details: str,
        dashboard_link: str,
    ) -> NotificationResult:
        """Send clinician alert notification."""
        return await self.send_email(
            to_email=clinician_email,
            template_type=TemplateType.CLINICIAN_ALERT,
            variables={
                "display_name": "Clinician",
                "severity": severity,
                "patient_name": patient_name,
                "patient_id": patient_id,
                "alert_type": alert_type,
                "alert_details": alert_details,
                "dashboard_link": dashboard_link,
            },
            priority=NotificationPriority.HIGH,
        )

    async def send_crisis_escalation(
        self,
        clinician_email: str,
        patient_name: str,
        patient_id: str,
        risk_level: str,
        assessment_summary: str,
        dashboard_link: str,
    ) -> NotificationResult:
        """Send crisis escalation notification."""
        return await self.send_email(
            to_email=clinician_email,
            template_type=TemplateType.CRISIS_ESCALATION,
            variables={
                "patient_name": patient_name,
                "patient_id": patient_id,
                "risk_level": risk_level,
                "assessment_summary": assessment_summary,
                "dashboard_link": dashboard_link,
            },
            priority=NotificationPriority.CRITICAL,
        )

    def get_available_channels(self) -> list[ChannelType]:
        """Get list of available channels."""
        return [c.channel_type for c in self._channels.get_available_channels()]

    def get_available_templates(self) -> list[TemplateType]:
        """Get list of available templates."""
        return [t.template_type for t in self._templates.list_templates()]


def create_notification_service(
    email_config: EmailConfig | None = None,
    sms_config: SMSConfig | None = None,
    push_config: PushConfig | None = None,
    *,
    deliveries: DeliveryRepository | None = None,
) -> NotificationService:
    """
    Factory function to create a configured NotificationService.

    Args:
        email_config: Email channel configuration
        sms_config: SMS channel configuration
        push_config: Push notification configuration
        deliveries: Where every attempt is recorded; None records nothing

    Returns:
        Configured NotificationService instance
    """
    template_registry = TemplateRegistry()
    channel_registry = ChannelRegistry()

    if email_config and email_config.enabled:
        channel_registry.register_channel(EmailChannel(email_config))

    if sms_config and sms_config.enabled:
        channel_registry.register_channel(SMSChannel(sms_config))

    if push_config and push_config.enabled:
        channel_registry.register_channel(PushChannel(push_config))

    return NotificationService(template_registry, channel_registry, deliveries=deliveries)
