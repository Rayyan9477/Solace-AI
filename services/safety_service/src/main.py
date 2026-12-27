"""
Solace-AI Safety Service - FastAPI Application Entry Point.
Always-active safety monitoring with crisis detection and escalation management.

The app is built by the shared IF-01 runtime (``create_service_app``), and the lifespan is
bracketed by ``service_runtime``. The runtime owns logging, the start-up guards, the Postgres
pool, Redis, ``/live``, ``/ready``, ``/health``, ``/metrics``, the error responses and the
request middleware, and the event plane, which is fatal in strict environments. This module composes the
safety domain on top of it and registers every service-owned stop with ``runtime.register_shutdown``, so the
crisis event bridge, the event publisher and the service are stopped on every exit (WS-12.1, MVP-088).
"""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import structlog
from fastapi import FastAPI
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from solace_infrastructure.runtime import (
    ServiceRuntime,
    ServiceRuntimeSpec,
    StartupDependencyError,
    create_service_app,
    is_strict_environment,
    service_runtime,
)

from .api import router

if TYPE_CHECKING:  # pragma: no cover - static typing only
    from services.shared.infrastructure import UnifiedLLMClient

    from .domain.escalation import EscalationRepository
    from .domain.service import SafetyService
    from .ml.llm_assessor import LLMAssessor

logger = structlog.get_logger(__name__)


class SafetyServiceAppSettings(BaseSettings):
    """Safety service application configuration."""
    service_name: str = Field(default="safety-service")
    version: str = Field(default="1.0.0")
    environment: str = Field(default="development")
    debug: bool = Field(default=False)
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8002)
    log_level: str = Field(default="INFO")
    request_timeout_ms: int = Field(default=30000)
    max_request_size_mb: int = Field(default=10)
    enable_metrics: bool = Field(default=True)
    enable_tracing: bool = Field(default=True)
    model_config = SettingsConfigDict(env_prefix="SAFETY_", env_file=".env", extra="ignore")


_SETTINGS = SafetyServiceAppSettings()

SPEC = ServiceRuntimeSpec(
    service_name="safety-service",
    environment=_SETTINGS.environment,
    version="1.0.0",
    log_level=_SETTINGS.log_level,
    debug=_SETTINGS.debug,
    uses_postgres=True,
    uses_redis=True,
    event_plane="publish_consume",
    handles_phi=True,
    audited=True,
    rate_limited=False,
    edge=False,
)

# The readiness check that reports a crisis event bridge that failed to start (outside strict).
EVENT_BRIDGE_CHECK = "event_bridge"
# The non-critical readiness check of the shared LLM client: without it the crisis lexicon decides.
LLM_CHECK = "llm"
# The background task that writes the crisis records which could not be written during their /check.
RECORD_RETRY_TASK = "safety_record_retry"
RECORD_RETRY_INTERVAL_SECONDS = 1.0


def _is_strict(settings: Any) -> bool:
    """Whether this process is strict, by the runtime's rule (WS121F1-CLO-1).

    Strict when the service's own environment (``SAFETY_ENVIRONMENT``) OR the bare
    ``ENVIRONMENT`` names staging or production. Every strictness decision in this module goes
    through here, so a blank or non-strict ``SAFETY_ENVIRONMENT`` under a strict bare
    ``ENVIRONMENT`` cannot switch the crisis-delivery and PHI guards off while the runtime
    itself boots strict.
    """
    return is_strict_environment(getattr(settings, "environment", "") or "") or is_strict_environment()


async def _event_bridge_unavailable() -> tuple[bool, str]:
    """Readiness check for a crisis event bridge that did not start: never ready."""
    return False, "unavailable"


def _wire_llm(runtime: ServiceRuntime, llm_client: UnifiedLLMClient) -> LLMAssessor | None:
    """Report the LLM client's readiness and build its assessor, or None when no LLM is available (CR-7)."""
    from .ml.llm_assessor import LLMAssessor

    runtime.register_readiness_check(LLM_CHECK, llm_client.readiness, critical=False)
    if not llm_client.is_available:
        logger.info("llm_assessor_disabled")
        return None
    return LLMAssessor(unified_llm_client=llm_client)


def _register_erasure(
    runtime: ServiceRuntime, escalation_repo: EscalationRepository, safety_service: SafetyService, *, strict: bool
) -> None:
    """Erase the safety data of every user whose account is deleted (IF-16, MVP-089)."""
    from solace_infrastructure.gdpr import consumer

    from .infrastructure.gdpr import SafetyClinicalTablesEraser, build_user_data_erasure

    if runtime.event_plane is None:
        if strict:
            raise StartupDependencyError("event_plane", "the erasure of a deleted user needs a running event plane")
        logger.warning("user_erasure_unavailable", hint="no event plane; allowed in development and test only")
        return
    consumer.register_user_erasure_consumer(
        runtime.event_plane,
        service_name=SPEC.service_name,
        erasure=build_user_data_erasure(
            escalation_repo=escalation_repo,
            clinical_tables=SafetyClinicalTablesEraser(),
            purge_in_memory=safety_service.purge_user_count,
        ),
        purge_caches=safety_service.purge_user,
    )
    consumer.watch_late_consumer(runtime, consumer.erasure_group_id(SPEC.service_name))


async def _retry_records_forever(safety_service: SafetyService) -> None:
    """Retry the open crisis records every second, without waiting for the attempts before: one may hang for 10 s.

    An error is only logged: a task that ends turns ``/live`` red.
    """
    while True:
        await asyncio.sleep(RECORD_RETRY_INTERVAL_SECONDS)
        try:
            safety_service.start_due_records()
        except Exception as exc:
            logger.error("safety_record_retry_failed", error_type=type(exc).__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Compose the safety service inside the IF-01 runtime bracket."""
    async with service_runtime(app, SPEC) as runtime:
        settings = SafetyServiceAppSettings()
        strict = _is_strict(settings)
        logger.info("safety_service_starting", environment=settings.environment,
                    version=settings.version)

        from services.shared.infrastructure import LLMClientSettings, UnifiedLLMClient

        from .config import get_safety_config
        from .domain.escalation import EscalationManager, EscalationSettings
        from .domain.factory import (
            build_crisis_detector,
            build_escalation_repository,
            build_risk_state_repository,
        )
        from .domain.service import SafetyService, SafetyServiceSettings
        from .events import SafetyEventPublisher
        from .infrastructure.event_bridge import initialize_notification_bridge

        # Use centralized SafetyConfig to ensure all sub-components share consistent
        # configuration sourced from the same environment / .env file (M-06).
        safety_config = get_safety_config()
        # Strict refuses to start on an unsafe or incomplete LLM setting (D-04). An LLM that is off (no
        # egress approval, or no credentials outside strict) is fine: the crisis lexicon decides alone.
        llm_client = UnifiedLLMClient(LLMClientSettings(service_environment=settings.environment))
        await llm_client.initialize()
        runtime.register_shutdown("llm_client", llm_client.shutdown)
        crisis_detector = build_crisis_detector(llm_assessor=_wire_llm(runtime, llm_client))
        # MVP-088: durable Postgres escalation store whenever the runtime has a pool; a strict
        # environment without one refuses to start, dev/test fall back to in-memory.
        escalation_repo = build_escalation_repository(runtime.pg_pool, environment=settings.environment)
        escalation_manager = EscalationManager(
            EscalationSettings(
                **{k: v for k, v in safety_config.escalation.model_dump().items()
                   if k in EscalationSettings.model_fields},
            ),
            repository=escalation_repo,
        )
        # It writes to the outbox of the runtime's event plane, in the transaction of the crisis record.
        event_publisher = SafetyEventPublisher(plane=runtime.event_plane)
        safety_service = SafetyService(
            settings=SafetyServiceSettings(),
            crisis_detector=crisis_detector,
            escalation_manager=escalation_manager,
            event_publisher=event_publisher,
            risk_state_repository=build_risk_state_repository(runtime.pg_pool),  # the crisis watch outlives a restart
        )
        # Before the closers below: with them the erasure consumer registers a stop of the event plane, which must run
        # after the service has written its open crisis records (closers run in reverse order).
        _register_erasure(runtime, escalation_repo, safety_service, strict=strict)
        # Closers run in reverse registration order: the bridge (registered below) stops first. It leaves the
        # runtime's event plane running, so the service can still write the open crisis records. Then the retry
        # task is cancelled, and the LLM client stops.
        runtime.register_background_task(
            RECORD_RETRY_TASK, asyncio.create_task(_retry_records_forever(safety_service)))
        runtime.register_shutdown("safety_service", safety_service.shutdown)
        runtime.register_shutdown("event_publisher", event_publisher.stop)
        await safety_service.initialize()

        app.state.settings = settings
        app.state.safety_service = safety_service
        app.state.crisis_detector = crisis_detector
        app.state.escalation_manager = escalation_manager
        app.state.event_publisher = event_publisher

        # The bridge runs on the event plane of the runtime. In strict that plane is running by now, or the start
        # was refused: no pool, no broker or a mock broker is a configuration error there (WS121-CRI-1).
        notification_bridge = None
        try:
            notification_bridge = await initialize_notification_bridge(postgres_pool=runtime.pg_pool)
        except Exception as exc:
            if strict:
                # REV-01: a broken crisis->notification bridge means crisis alerts never publish.
                raise
            # The exception text can carry a broker or database URL: class name only.
            logger.warning("notification_bridge_unavailable", error_type=type(exc).__name__)
            runtime.register_readiness_check(EVENT_BRIDGE_CHECK, _event_bridge_unavailable, critical=True)
        if notification_bridge is not None:
            runtime.register_shutdown("notification_bridge", notification_bridge.stop)
            app.state.notification_bridge = notification_bridge
            logger.info("notification_bridge_started")

        logger.info("safety_service_started", environment=settings.environment)
        yield


def create_application() -> FastAPI:
    """Create the safety service app with the shared IF-01 runtime."""
    return create_service_app(
        SPEC,
        lifespan=lifespan,
        routers=[(router, "/api/v1/safety")],
        title="Solace-AI Safety Service",
    )


app = create_application()


def run_server() -> None:
    """Run the safety service server."""
    import uvicorn
    settings = SafetyServiceAppSettings()
    uvicorn.run(
        "services.safety_service.src.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level=settings.log_level.lower(),
        access_log=settings.debug,
    )


if __name__ == "__main__":
    run_server()
