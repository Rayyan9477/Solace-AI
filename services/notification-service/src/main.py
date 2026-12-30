"""
Solace-AI Notification Service - FastAPI Application.

Multi-channel notification service supporting email and SMS. Push is not supported yet (D-12).

The app is built by the shared IF-01 runtime (``create_service_app``), and the lifespan is
bracketed by ``service_runtime``. The runtime owns logging, the start-up guards, the Postgres
pool, Redis, the event plane, ``/live``, ``/ready``, ``/health``, ``/metrics``, the error
responses and the request middleware. This module composes the notification domain on top of it
and registers every service-owned stop with ``runtime.register_shutdown`` (WS-13.2, MVP-155,
MVP-287). Crisis pages start from the event plane: ``_start_crisis_consumer`` subscribes the
pager, and three sweeps retry the pages nobody got, re-page the alerts nobody acknowledged and mail the monitoring
digests (WS-13.8, WS-13.10). ``_start_erasure_consumer`` erases the users whose account is deleted (WS-13.14).

Architecture Layer: Infrastructure
Principles: 12-Factor App, Dependency Injection, Configuration Externalization
"""
from __future__ import annotations

import asyncio
import ipaddress
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID

import httpx
from fastapi import FastAPI
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
import structlog

from solace_infrastructure.runtime import (
    ServiceRuntimeSpec,
    StartupDependencyError,
    create_service_app,
    is_strict_environment,
    service_runtime,
)

from .api import crisis_router, router as notification_router

if TYPE_CHECKING:
    from solace_infrastructure.runtime.bootstrap import ServiceRuntime

    from .domain.alert_settings import AlertSettings
    from .domain.channels import ChannelRegistry
    from .domain.crisis_paging import CrisisPager, Notifier, Roster
    from .domain.monitoring import RiskDigest
    from .domain.service import NotificationService
    from .infrastructure.crisis_alert_repository import CrisisAlertRepository
    from .infrastructure.delivery_repository import DeliveryRepository

logger = structlog.get_logger(__name__)


class ServiceConfig(BaseSettings):
    """Service configuration."""
    name: str = Field(default="notification-service")
    env: Literal["development", "test", "staging", "production"] = Field(default="development")
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8003, ge=1, le=65535)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(default="INFO")

    model_config = SettingsConfigDict(env_prefix="NOTIFICATION_SERVICE_", env_file=".env", extra="ignore")


class EmailConfig(BaseSettings):
    """Email channel configuration."""
    enabled: bool = Field(default=True)
    smtp_host: str = Field(default="localhost")
    smtp_port: int = Field(default=587, ge=1, le=65535)
    smtp_username: str = Field(default="")
    smtp_password: str = Field(default="")
    smtp_tls_mode: Literal["starttls", "tls", "none"] = Field(default="starttls")
    from_email: str = Field(default="noreply@solace-ai.com")
    from_name: str = Field(default="Solace-AI")
    max_retries: int = Field(default=3, ge=0, le=10)
    timeout_seconds: float = Field(default=10.0, ge=1.0, le=300.0)

    model_config = SettingsConfigDict(env_prefix="EMAIL_", env_file=".env", extra="ignore")


class SMSConfig(BaseSettings):
    """SMS channel configuration (Twilio-compatible)."""
    enabled: bool = Field(default=False)
    provider_url: str = Field(default="https://api.twilio.com/2010-04-01")
    account_sid: str = Field(default="")
    auth_token: str = Field(default="")
    from_number: str = Field(default="")
    max_retries: int = Field(default=3, ge=0, le=10)
    timeout_seconds: float = Field(default=30.0, ge=1.0, le=300.0)

    model_config = SettingsConfigDict(env_prefix="SMS_", env_file=".env", extra="ignore")


class PushConfig(BaseSettings):
    """Push notification configuration (Firebase-compatible)."""
    enabled: bool = Field(default=False)
    firebase_url: str = Field(default="https://fcm.googleapis.com/fcm/send")
    server_key: str = Field(default="")
    project_id: str = Field(default="")
    max_retries: int = Field(default=3, ge=0, le=10)
    timeout_seconds: float = Field(default=30.0, ge=1.0, le=300.0)

    model_config = SettingsConfigDict(env_prefix="PUSH_", env_file=".env", extra="ignore")


class NotificationServiceSettings(BaseSettings):
    """Aggregate notification service settings."""
    service: ServiceConfig = Field(default_factory=ServiceConfig)
    email: EmailConfig = Field(default_factory=EmailConfig)
    sms: SMSConfig = Field(default_factory=SMSConfig)
    push: PushConfig = Field(default_factory=PushConfig)

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @staticmethod
    def load() -> "NotificationServiceSettings":
        """Load settings from environment."""
        return NotificationServiceSettings()


def _email_problem(email: EmailConfig) -> str | None:
    """Why the email channel cannot carry crisis alerts in strict, in fixed words; None when it can (C-5)."""
    from .domain.alert_settings import address_problem

    if not email.enabled:
        return "EMAIL_ENABLED is false: crisis alerts have no channel"
    if email.smtp_tls_mode == "none":
        return "EMAIL_SMTP_TLS_MODE none sends alerts in plaintext; use starttls or tls"
    if problem := address_problem(email.from_email):
        return f"EMAIL_FROM_EMAIL {problem}"
    host = email.smtp_host.strip().rstrip(".").lower()
    try:
        address = ipaddress.ip_address(host)
        local = address.is_loopback or address.is_unspecified
    except ValueError:
        local = host in ("", "localhost") or host.endswith(".localhost")
    if local:
        return "EMAIL_SMTP_HOST is blank or names this host"
    if host.partition(".")[0] == "mailhog":
        return "EMAIL_SMTP_HOST names the development mail catcher: no alert would reach a clinician"
    return None


def _sms_problem(sms: SMSConfig) -> str | None:
    """Why SMS is switched on but cannot send safely, naming the variables only; None when it can or is off (C-5)."""
    if not sms.enabled:
        return None
    needed = {"SMS_ACCOUNT_SID": sms.account_sid, "SMS_AUTH_TOKEN": sms.auth_token, "SMS_FROM_NUMBER": sms.from_number}
    missing = [name for name, value in needed.items() if not value.strip()]
    if missing:
        return f"SMS_ENABLED is true, but not set: {', '.join(missing)}"
    try:
        url = httpx.URL(sms.provider_url)
    except httpx.InvalidURL:
        url = httpx.URL()
    if url.scheme != "https" or not url.host:
        return "SMS_PROVIDER_URL is not an https address: the account token is sent to it"
    return None


def _create_notification_service(
    settings: NotificationServiceSettings, *, environment: str, deliveries: "DeliveryRepository | None" = None
) -> "NotificationService":
    """Create and configure the notification service, which records its sends in ``deliveries``.

    No push channel is registered: push is out of scope for the pilot (D-12).

    Raises:
        StartupDependencyError: a strict environment (``environment`` or the bare ``ENVIRONMENT``)
            with push switched on, or with an email channel that is disabled, unencrypted, without a sender or without a relay,
            or with SMS switched on without its account settings or an https provider.
    """
    strict = is_strict_environment(environment) or is_strict_environment()
    if settings.push.enabled:
        if strict:
            raise StartupDependencyError("push_channel", "push is out of scope for the pilot (D-12)")
        logger.warning("push_channel_not_supported", hint="PUSH_ENABLED is ignored (D-12)")
    if strict:
        if problem := _email_problem(settings.email):
            raise StartupDependencyError("email_channel", problem)
        if problem := _sms_problem(settings.sms):
            raise StartupDependencyError("sms_channel", problem)

    from .domain.channels import EmailConfig as DomainEmailConfig
    from .domain.channels import SMSConfig as DomainSMSConfig
    from .domain.service import create_notification_service

    email_config = DomainEmailConfig(
        enabled=settings.email.enabled,
        smtp_host=settings.email.smtp_host,
        smtp_port=settings.email.smtp_port,
        smtp_username=settings.email.smtp_username,
        smtp_password=settings.email.smtp_password,
        tls_mode=settings.email.smtp_tls_mode,
        from_email=settings.email.from_email,
        from_name=settings.email.from_name,
        max_retries=settings.email.max_retries,
        timeout_seconds=settings.email.timeout_seconds,
    ) if settings.email.enabled else None

    sms_config = DomainSMSConfig(
        enabled=settings.sms.enabled,
        provider_url=settings.sms.provider_url,
        account_sid=settings.sms.account_sid,
        auth_token=settings.sms.auth_token,
        from_number=settings.sms.from_number,
        max_retries=settings.sms.max_retries,
        timeout_seconds=settings.sms.timeout_seconds,
    ) if settings.sms.enabled else None

    return create_notification_service(
        email_config=email_config,
        sms_config=sms_config,
        deliveries=deliveries,
    )


SETTINGS = NotificationServiceSettings.load()

SPEC = ServiceRuntimeSpec(
    service_name="notification-service",
    environment=SETTINGS.service.env,
    version="1.0.0",
    log_level=SETTINGS.service.log_level,
    uses_postgres=True,
    uses_redis=True,
    event_plane="publish_consume",
    handles_phi=False,
    audited=True,
    rate_limited=True,
    edge=False,
    # What the Caddyfile publishes (WS-13.F11). The limits are for strangers: no request there needs more than a few
    # hundred bytes. The internal routes keep the default: a mail of another service can be long.
    public_paths=("/api/v1/notifications/crisis-alerts",),
    max_public_body_bytes=8_192,
)

# The readiness check that reports whether this service consumes the safety events at all. Whether that consumer
# polls and reaches the broker is part of the runtime's own ``event_plane`` check (CR-2).
SAFETY_CONSUMER_CHECK = "safety_consumer"
# The readiness check that reports a delivery-event bridge that failed to start (outside strict).
EVENT_BRIDGE_CHECK = "event_bridge"
# The readiness check that reports whether the email channel, which carries the crisis alerts, is configured.
CHANNELS_CHECK = "channels"


def _is_strict(settings: Any) -> bool:
    """Strict when the service's own environment OR the bare ``ENVIRONMENT`` is staging/production.

    A blank or non-strict ``NOTIFICATION_SERVICE_ENV`` under a strict bare ``ENVIRONMENT`` cannot
    switch the crisis-paging guards off while the runtime itself boots strict.
    """
    return is_strict_environment(getattr(settings.service, "env", "") or "") or is_strict_environment()


async def _event_bridge_unavailable() -> tuple[bool, str]:
    """Readiness check for a delivery-event bridge that did not start: never ready."""
    return False, "unavailable"


async def _start_event_bridge(runtime: "ServiceRuntime", initialize: Any) -> Any:
    """Start the delivery-event bridge on the runtime's pool.

    In a strict environment a start failure propagates (boot fails). Elsewhere (dev and test
    without a broker) it is logged by class name only and a critical readiness check keeps
    ``/ready`` at 503, so the service still boots and serves ``/live``.
    """
    if _is_strict(SETTINGS):
        return await initialize(postgres_pool=runtime.pg_pool)
    try:
        return await initialize(postgres_pool=runtime.pg_pool)
    except Exception as exc:
        logger.warning("notification_event_bridge_unavailable", error_type=type(exc).__name__)
        runtime.register_readiness_check(EVENT_BRIDGE_CHECK, _event_bridge_unavailable, critical=True)
        return None


async def _channels_check(registry: "ChannelRegistry") -> tuple[bool, str]:
    """Readiness check: an email channel is registered and available.

    This says the channel is configured. It does not probe the relay, so a relay outage does not show here; the
    delivery alerts are the outage signal.
    """
    from .domain.channels import ChannelType

    email = registry.get_channel(ChannelType.EMAIL)
    if email is not None and email.is_available:
        return True, "email"
    return False, "email unavailable"


def build_stores(runtime: "ServiceRuntime") -> "tuple[CrisisAlertRepository, DeliveryRepository]":
    """The episode and delivery stores on the runtime's pool.

    Without a pool they are in memory, in development and test only: a restart then loses every open crisis.

    Raises:
        StartupDependencyError: a strict environment without a Postgres pool.
    """
    from .infrastructure import crisis_alert_repository as alerts
    from .infrastructure import delivery_repository as deliveries

    if runtime.pg_pool is not None:
        return (alerts.PostgresCrisisAlertRepository(runtime.pg_pool),
                deliveries.PostgresDeliveryRepository(runtime.pg_pool))
    if _is_strict(SETTINGS):
        raise StartupDependencyError("notification_store", "postgres pool missing")
    logger.warning("notification_store_in_memory", hint="a restart loses every open crisis; development and test only")
    return alerts.InMemoryCrisisAlertRepository(), deliveries.InMemoryDeliveryRepository()


@dataclass(frozen=True)
class Alerting:
    """The parts that turn a safety event into a page or a digest."""

    episodes: "CrisisAlertRepository"
    deliveries: "DeliveryRepository"
    roster: "Roster"
    pager: "CrisisPager"
    digest: "RiskDigest"


def build_alerting(*, runtime: "ServiceRuntime", alert_settings: "AlertSettings", notifier: "Notifier",
                   episodes: "CrisisAlertRepository", deliveries: "DeliveryRepository") -> Alerting:
    """Compose the pager and the monitoring digest on one roster client and the given stores."""
    from solace_security.service_auth import service_auth_headers

    from .domain.crisis_paging import CrisisPager
    from .domain.monitoring import RiskDigest
    from .domain.recipients import RosterClient

    if runtime.service_tokens is None:  # never in strict: the runtime refuses to start
        logger.warning("roster_unauthenticated", hint="every roster lookup fails, so only the fallback mailbox is paged")
    roster = RosterClient(alert_settings.user_service_url, headers=lambda: service_auth_headers("user-service"))
    parts: dict[str, Any] = {"episodes": episodes, "deliveries": deliveries, "roster": roster, "notifier": notifier,
                             "settings": alert_settings}
    return Alerting(episodes=episodes, deliveries=deliveries, roster=roster, pager=CrisisPager(**parts),
                    digest=RiskDigest(**parts))


def _start_crisis_consumer(runtime: "ServiceRuntime", *, pager: "CrisisPager", digest: "RiskDigest") -> None:
    """Subscribe the pager and the digest to the safety events on the runtime's event plane.

    Outside strict the plane can be missing or disabled; the service then starts and is not ready.

    Raises:
        StartupDependencyError: a strict environment in which nothing would consume the crisis events.
    """
    from .consumers import NOTIFICATION_GROUP, register_safety_handlers

    plane = runtime.event_plane
    if plane is not None:
        register_safety_handlers(plane, pager=pager, digest=digest)

    def _subscribed() -> bool:
        return plane is not None and NOTIFICATION_GROUP in plane.consumer_groups()

    if not _subscribed() and _is_strict(SETTINGS):
        raise StartupDependencyError(SAFETY_CONSUMER_CHECK, "nothing consumes the crisis events: no enabled event plane")

    task_name = f"consumer:{NOTIFICATION_GROUP}"
    if plane is not None and (task := plane.long_running_tasks().get(task_name)) is not None:
        # The runtime registered the plane before this subscription. Closers run in reverse order, so the plane's own
        # stop comes again after the task: it lets a page in hand finish before the task is cancelled.
        runtime.register_background_task(task_name, task)
        runtime.register_shutdown("event_plane_drain", plane.stop)

    async def _ready() -> tuple[bool, str]:
        subscribed = _subscribed()
        return subscribed, "subscribed" if subscribed else "not consuming"

    runtime.register_readiness_check(SAFETY_CONSUMER_CHECK, _ready, critical=True)


def _require_pseudonym_salt() -> None:
    """Make one pseudonym, so that a missing or short search salt stops a strict start and not the first erasure.

    Raises:
        PHIConfigError: names ``ENCRYPTION_SEARCH_HASH_SALT``. In strict every later pseudonym is held to the same rule.
    """
    from solace_security.phi_codec import crisis_pseudonym

    crisis_pseudonym(UUID(int=0), strict=_is_strict(SETTINGS))


def _start_erasure_consumer(runtime: ServiceRuntime, *, episodes: CrisisAlertRepository,
                            deliveries: DeliveryRepository) -> None:
    """Erase here every user whose account is deleted (IF-16, D-24). Call it after ``_start_crisis_consumer``.

    It is a consumer group of its own, so neither of the two holds up the other. In strict the runtime does not start
    without an event plane.
    """
    from solace_infrastructure.gdpr.consumer import (
        erasure_group_id,
        register_user_erasure_consumer,
        watch_late_consumer,
    )
    from solace_security.phi_codec import crisis_pseudonym

    from .domain.erasure import build_notification_erasure

    if runtime.event_plane is None:
        logger.warning("user_erasure_not_consumed", hint="no event plane; development and test only")
        return
    erasure = build_notification_erasure(deliveries=deliveries, episodes=episodes, pseudonym=crisis_pseudonym)
    register_user_erasure_consumer(runtime.event_plane, service_name=SPEC.service_name, erasure=erasure)
    watch_late_consumer(runtime, erasure_group_id(SPEC.service_name))


def _start_sweeps(runtime: "ServiceRuntime", alerting: Alerting) -> dict[str, "asyncio.Task[None]"]:
    """Start the retry of undelivered pages, the re-pager and the monitoring digest; ``/live`` fails when one ends.

    On shutdown the mails in hand get ``SWEEP_STOP_SECONDS`` and no other is started. What is cut off or left stays
    pending in the store, and the first sweep of the next process sends it.
    """
    from .domain.crisis_paging import CRISIS_PAGE_RETRY_SWEEP_SECONDS
    from .domain.monitoring import RISK_DIGEST_SWEEP_SECONDS, SWEEP_STOP_SECONDS, run_periodic

    stop = asyncio.Event()
    # Often enough for a short NOTIFICATION_REPAGE_AFTER_SECONDS and for the gauge of the open alerts.
    repage_seconds = max(5.0, min(30.0, alerting.pager.settings.repage_after_seconds / 2))
    sweeps = {
        "risk_digest": (alerting.digest.send_due, RISK_DIGEST_SWEEP_SECONDS),
        "crisis_page_retry": (alerting.pager.retry_pending_pages, CRISIS_PAGE_RETRY_SWEEP_SECONDS),
        "crisis_repager": (alerting.pager.repage_due, repage_seconds),
    }
    tasks = {}
    for name, (sweep, seconds) in sweeps.items():
        tasks[name] = asyncio.create_task(run_periodic(
            name, partial(sweep, stopping=stop.is_set), interval_seconds=seconds, stop=stop), name=name)
        runtime.register_background_task(name, tasks[name])

    async def _drain() -> None:
        stop.set()
        _, unfinished = await asyncio.wait(tasks.values(), timeout=SWEEP_STOP_SECONDS)
        if unfinished:
            logger.warning("sweeps_cut_off", tasks=sorted(task.get_name() for task in unfinished),
                           hint="the mail in hand stays pending and can reach the same person twice")

    # After the tasks: closers run in reverse order, so the mail in hand is finished before a task is cancelled.
    runtime.register_shutdown("sweeps_drain", _drain)
    return tasks


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Compose the notification service inside the IF-01 runtime bracket."""
    async with service_runtime(app, SPEC) as runtime:
        logger.info("notification_service_starting",
                    service=SETTINGS.service.name,
                    env=SETTINGS.service.env,
                    email_enabled=SETTINGS.email.enabled,
                    sms_enabled=SETTINGS.sms.enabled,
                    push_enabled=SETTINGS.push.enabled)

        # REV-12: PHI-encryption exemption (documented). This service persists no
        # ClinicalBase entities: Postgres holds the event plane's tables, the crisis
        # episodes and the delivery records (ids, codes, times and address hashes).
        # configure_phi_encryption() only affects ClinicalBase, so
        # it is intentionally NOT configured here (least privilege: no PHI master key).
        # Enforced by tests/integration/test_phi_encryption_activation.py.
        from .domain.alert_settings import AlertSettings

        alert_settings = AlertSettings()
        alert_settings.validate_for(SPEC.environment)
        _require_pseudonym_salt()
        episodes, deliveries = build_stores(runtime)
        notification_service = _create_notification_service(
            SETTINGS, environment=SETTINGS.service.env, deliveries=deliveries)
        app.state.notification_service = notification_service
        # Not critical: a channel problem must never take the service that consumes the crisis events out of readiness.
        runtime.register_readiness_check(
            CHANNELS_CHECK, partial(_channels_check, notification_service.channel_registry), critical=False)

        # Kafka event bridge for notification delivery events, through the durable outbox on
        # the runtime's pool.
        from .events import get_event_publisher
        from .infrastructure.event_bridge import initialize_event_bridge

        event_bridge = await _start_event_bridge(runtime, initialize_event_bridge)
        if event_bridge is not None:
            runtime.register_shutdown("event_bridge", event_bridge.stop)
            get_event_publisher().register_callback(event_bridge.bridge_event)

        alerting = build_alerting(runtime=runtime, alert_settings=alert_settings, notifier=notification_service,
                                  episodes=episodes, deliveries=deliveries)
        app.state.pager = alerting.pager
        app.state.crisis_alerts = alerting.episodes
        app.state.deliveries = alerting.deliveries
        # Before the first scrape: the gauge starts at 0, which would say that no alert waits for an acknowledgement.
        await alerting.pager.count_unacknowledged()
        # Before the consumer and the sweeps: closers run in reverse order, and a page in hand can still start an SMS.
        runtime.register_shutdown("crisis_sms_drain", alerting.pager.end_texts)
        _start_crisis_consumer(runtime, pager=alerting.pager, digest=alerting.digest)
        _start_erasure_consumer(runtime, episodes=episodes, deliveries=deliveries)
        app.state.background_tasks = _start_sweeps(runtime, alerting)
        logger.info("notification_service_ready")
        yield


app = create_service_app(
    SPEC,
    lifespan=lifespan,
    routers=[(notification_router, ""), (crisis_router, "")],
    title="Solace-AI Notification Service",
)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.main:app",
        host=SETTINGS.service.host,
        port=SETTINGS.service.port,
        reload=SETTINGS.service.env == "development",
        log_level=SETTINGS.service.log_level.lower(),
    )
