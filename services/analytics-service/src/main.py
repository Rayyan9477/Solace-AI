"""
Solace-AI Analytics Service - FastAPI Application.

Real-time analytics service for event processing, metrics aggregation,
and report generation. Consumes events from all Solace topics.

Architecture Layer: Infrastructure
Principles: 12-Factor App, Dependency Injection, Configuration Externalization
"""
from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Literal

from fastapi import FastAPI
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict
import structlog

from solace_events.schemas import EVENT_REGISTRY
from solace_infrastructure.gdpr.consumer import watch_late_consumer
from solace_infrastructure.runtime import (
    ServiceRuntime,
    ServiceRuntimeSpec,
    StartupDependencyError,
    create_service_app,
    is_strict_environment,
    service_runtime,
)

try:
    from .api import router, set_dependencies
    from .erasure import register_account_erasure
except ImportError:
    from api import router, set_dependencies
    from erasure import register_account_erasure

if TYPE_CHECKING:
    from solace_events.service_plane import ServiceEventPlane

    try:
        from .aggregations import AnalyticsAggregator
        from .consumer import AnalyticsConsumer
        from .reports import ReportService
    except ImportError:
        from aggregations import AnalyticsAggregator
        from consumer import AnalyticsConsumer
        from reports import ReportService

logger = structlog.get_logger(__name__)

ANALYTICS_CONSUMER_GROUP = "solace-group-analytics"
_TOPIC_PREFIXES: dict[str, tuple[str, ...]] = {
    "solace.sessions": ("session.",),
    "solace.safety": ("safety.",),
    "solace.assessments": ("diagnosis.",),
    "solace.therapy": ("therapy.", "homework.", "treatment."),
    "solace.memory": ("memory.",),
    "solace.personality": ("personality.",),
}
# Built from the registry, so that a new event type of these topics cannot be missed.
ANALYTICS_SUBSCRIPTIONS: dict[str, tuple[str, ...]] = {
    topic: tuple(name for name in EVENT_REGISTRY if name.startswith(prefixes))
    for topic, prefixes in _TOPIC_PREFIXES.items()
}

_analytics_aggregator: "AnalyticsAggregator | None" = None
_report_service: "ReportService | None" = None
_analytics_consumer: "AnalyticsConsumer | None" = None


class ServiceConfig(BaseSettings):
    """Service configuration."""
    name: str = Field(default="analytics-service")
    env: Literal["development", "test", "staging", "production"] = Field(
        default="development",
        validation_alias=AliasChoices("ANALYTICS_SERVICE_ENV", "ENVIRONMENT", "env"),
    )
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8009, ge=1, le=65535)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(default="INFO")

    model_config = SettingsConfigDict(env_prefix="ANALYTICS_SERVICE_", env_file=".env", extra="ignore", populate_by_name=True)


class MetricsConfig(BaseSettings):
    """Metrics store configuration."""
    max_windows_per_metric: int = Field(default=1000, ge=100, le=100000)
    default_retention_hours: int = Field(default=168, ge=1, le=8760)

    model_config = SettingsConfigDict(env_prefix="METRICS_", env_file=".env", extra="ignore")


class ConsumerConfig(BaseSettings):
    """Event consumer configuration.

    ``group_id`` selects nothing: the Kafka group is ``ANALYTICS_CONSUMER_GROUP``.
    """
    group_id: str = Field(default="analytics-service")
    batch_size: int = Field(default=100, ge=1, le=1000)
    batch_timeout_ms: int = Field(default=5000, ge=100, le=60000)

    model_config = SettingsConfigDict(env_prefix="CONSUMER_", env_file=".env", extra="ignore")


class ObservabilityConfig(BaseSettings):
    """Observability configuration for Prometheus and OpenTelemetry."""
    prometheus_enabled: bool = Field(default=True)
    prometheus_endpoint: str = Field(default="/metrics")
    otel_enabled: bool = Field(default=False)
    otel_service_name: str = Field(default="analytics-service")
    otel_exporter_otlp_endpoint: str = Field(default="http://localhost:4317")

    model_config = SettingsConfigDict(env_prefix="OBSERVABILITY_", env_file=".env", extra="ignore")


class AnalyticsServiceSettings(BaseSettings):
    """Aggregate analytics service settings."""
    service: ServiceConfig = Field(default_factory=ServiceConfig)
    metrics: MetricsConfig = Field(default_factory=MetricsConfig)
    consumer: ConsumerConfig = Field(default_factory=ConsumerConfig)
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @staticmethod
    def load() -> "AnalyticsServiceSettings":
        """Load settings from environment."""
        return AnalyticsServiceSettings()


def get_analytics_aggregator() -> "AnalyticsAggregator":
    """Get the global analytics aggregator instance."""
    if _analytics_aggregator is None:
        raise RuntimeError("Analytics aggregator not initialized")
    return _analytics_aggregator


def get_report_service() -> "ReportService":
    """Get the global report service instance."""
    if _report_service is None:
        raise RuntimeError("Report service not initialized")
    return _report_service


def get_analytics_consumer() -> "AnalyticsConsumer":
    """Get the global analytics consumer instance."""
    if _analytics_consumer is None:
        raise RuntimeError("Analytics consumer not initialized")
    return _analytics_consumer


def _set_services(aggregator, report_service, consumer) -> None:
    """Publish the composed services to the module-level getters."""
    global _analytics_aggregator, _report_service, _analytics_consumer
    _analytics_aggregator, _report_service, _analytics_consumer = aggregator, report_service, consumer


async def _clear_services() -> None:
    """Drop the module-level services (main and api) on shutdown."""
    _set_services(None, None, None)
    set_dependencies(None, None, None)


def _create_services(settings: AnalyticsServiceSettings) -> tuple:
    """Create and configure analytics services."""
    try:
        from .aggregations import AnalyticsAggregator, MetricsStore
        from .reports import ReportService
        from .consumer import AnalyticsConsumer, ConsumerConfig as DomainConsumerConfig
    except ImportError:
        from aggregations import AnalyticsAggregator, MetricsStore
        from reports import ReportService
        from consumer import AnalyticsConsumer, ConsumerConfig as DomainConsumerConfig

    metrics_store = MetricsStore(
        max_windows_per_metric=settings.metrics.max_windows_per_metric,
        retention_hours=settings.metrics.default_retention_hours,
    )
    aggregator = AnalyticsAggregator(store=metrics_store)

    report_service = ReportService(aggregator)

    consumer_config = DomainConsumerConfig(
        group_id=ANALYTICS_CONSUMER_GROUP,
        topics=list(ANALYTICS_SUBSCRIPTIONS),
        batch_size=settings.consumer.batch_size,
        batch_timeout_ms=settings.consumer.batch_timeout_ms,
    )
    consumer = AnalyticsConsumer(aggregator=aggregator, config=consumer_config)

    return aggregator, report_service, consumer


SETTINGS = AnalyticsServiceSettings.load()

SPEC = ServiceRuntimeSpec(
    service_name="analytics-service",
    environment=SETTINGS.service.env,
    version="1.0.0",
    log_level=SETTINGS.service.log_level,
    uses_postgres=True,
    uses_redis=True,
    event_plane="publish_consume",
    handles_phi=False,
    audited=False,
    rate_limited=False,
    edge=False,
)


def register_analytics_ingestion(plane: ServiceEventPlane, consumer: AnalyticsConsumer) -> None:
    """Subscribe the analytics handler on the event plane, which owns retry, dead letters and idempotency."""
    for topic, event_types in ANALYTICS_SUBSCRIPTIONS.items():
        plane.subscribe(topic, event_types, consumer.handle_event, group_id=ANALYTICS_CONSUMER_GROUP)
    consumer.bind_ingestion(lambda: plane.readiness()[0])
    logger.info("analytics_ingestion_registered", topics=list(ANALYTICS_SUBSCRIPTIONS),
                consumer_group=ANALYTICS_CONSUMER_GROUP)


def wire_analytics_ingestion(runtime: ServiceRuntime, consumer: AnalyticsConsumer) -> None:
    """Register ingestion on the runtime's event plane, and let ``/live`` say when it has ended.

    Strict environments refuse to start without a plane. Elsewhere the service starts without
    ingestion, and the runtime's critical ``event_plane`` readiness check is already failing.

    Raises:
        StartupDependencyError: there is no event plane in a strict environment.
    """
    if runtime.event_plane is None:
        if is_strict_environment(runtime.spec.environment) or is_strict_environment():
            raise StartupDependencyError(
                "event_plane", "analytics-service requires the event plane in strict environments"
            )
        logger.warning("analytics_ingestion_unavailable", hint="no event plane: no event is counted")
        return
    register_analytics_ingestion(runtime.event_plane, consumer)
    # The runtime registers the plane's tasks before a service subscribes: without this ``/live`` stays green when this
    # consumer has ended, and the container is not restarted.
    watch_late_consumer(runtime, ANALYTICS_CONSUMER_GROUP)


def wire_analytics_erasure(runtime: ServiceRuntime) -> None:
    """Erase what the service holds about a deleted user (WS-18.F2). Without a plane there is nothing to do:
    ``wire_analytics_ingestion``, which runs first, has refused the start in a strict environment."""
    if runtime.event_plane is not None:
        watch_late_consumer(runtime, register_account_erasure(runtime.event_plane))


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Application lifespan: the IF-01 runtime brackets the analytics composition."""
    async with service_runtime(app, SPEC) as runtime:
        settings = SETTINGS
        logger.info(
            "analytics_service_starting",
            service=settings.service.name,
            env=settings.service.env,
        )
        # REV-12: PHI-encryption exemption (documented). This service persists no
        # ClinicalBase entities: analytics events live in ClickHouse (not SQLAlchemy).
        # configure_phi_encryption() only affects ClinicalBase, so it is intentionally
        # NOT configured here (handles_phi=False). Enforced by
        # tests/integration/test_phi_encryption_activation.py.
        aggregator, report_service, consumer = _create_services(settings)
        _set_services(aggregator, report_service, consumer)
        set_dependencies(aggregator, report_service, consumer)
        runtime.register_shutdown("analytics_globals", _clear_services)
        await consumer.start()
        runtime.register_shutdown("analytics_consumer", consumer.stop)
        wire_analytics_ingestion(runtime, consumer)
        wire_analytics_erasure(runtime)
        logger.info("analytics_service_ready")
        yield


app = create_service_app(
    SPEC,
    lifespan=lifespan,
    routers=[(router, "")],
    title="Solace-AI Analytics Service",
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
