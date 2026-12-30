"""
Solace-AI Analytics Service - API Endpoints.

REST API for analytics queries, report generation, and metrics access.
Implements query validation, caching, and rate limiting.

Architecture Layer: Infrastructure (API)
Principles: Clean API Design, Request Validation, Response Caching
"""
from __future__ import annotations

import re
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from typing import Any, Literal, get_args
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Depends, status
from pydantic import BaseModel, Field, field_validator
import structlog

from solace_common.enums import CrisisLevel
from solace_events.schemas import ClinicalHypothesis, EscalationTriggeredEvent, TherapyModality

try:
    from .aggregations import (
        AggregationWindow,
        AggregatedMetric,
        AnalyticsAggregator,
        MetricsStore,
        as_utc,
    )
    from .reports import (
        Report,
        ReportService,
        ReportType,
        ReportTimeRange,
        ReportPeriod,
    )
    from .consumer import AnalyticsConsumer, safe_event_type
except ImportError:
    from aggregations import (
        AggregationWindow,
        AggregatedMetric,
        AnalyticsAggregator,
        MetricsStore,
        as_utc,
    )
    from reports import (
        Report,
        ReportService,
        ReportType,
        ReportTimeRange,
        ReportPeriod,
    )
    from consumer import AnalyticsConsumer, safe_event_type

from solace_security.authorization import Role
from solace_security.middleware import (
    AuthenticatedService,
    AuthenticatedUser,
    require_mfa_for_roles,
    require_roles,
    require_service_permission,
)
from solace_security.service_auth import ServicePermission

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/api/v1/analytics", tags=["analytics"])

# The read routes are for staff only (MVP-234). Clinicians and users, on-behalf-of principals
# included, get 403. Admins read no PHI here: these are counters (D-18, D-21).
ANALYTICS_READ_ROLES = (Role.ADMIN.value, Role.SUPERADMIN.value)
# They need a second factor too (D-08, R-18-06), on every read route.
_STAFF_MFA = Depends(require_mfa_for_roles(*ANALYTICS_READ_ROLES))


_analytics_aggregator: AnalyticsAggregator | None = None
_report_service: ReportService | None = None
_analytics_consumer: AnalyticsConsumer | None = None


def get_aggregator() -> AnalyticsAggregator:
    """Dependency to get analytics aggregator."""
    if _analytics_aggregator is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Analytics service not initialized",
        )
    return _analytics_aggregator


def get_report_service() -> ReportService:
    """Dependency to get report service."""
    if _report_service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Report service not initialized",
        )
    return _report_service


def get_consumer() -> AnalyticsConsumer:
    """Dependency to get analytics consumer."""
    if _analytics_consumer is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Analytics consumer not initialized",
        )
    return _analytics_consumer


def set_dependencies(
    aggregator: AnalyticsAggregator | None,
    report_service: ReportService | None,
    consumer: AnalyticsConsumer | None,
) -> None:
    """Set global dependencies for API routes."""
    global _analytics_aggregator, _report_service, _analytics_consumer
    _analytics_aggregator = aggregator
    _report_service = report_service
    _analytics_consumer = consumer


def _as_utc(dt: datetime | None) -> datetime | None:
    """A caller's time in UTC; naive means UTC."""
    return None if dt is None else as_utc(dt)


class TimeRangeRequest(BaseModel):
    """Request model for time range specification."""
    start_time: datetime | None = Field(
        default=None,
        description="Start of time range (UTC). Defaults to 24 hours ago.",
    )
    end_time: datetime | None = Field(
        default=None,
        description="End of time range (UTC). Defaults to now.",
    )
    period: Literal["hourly", "daily", "weekly", "monthly"] = Field(
        default="daily",
        description="Reporting period.",
    )

    _utc = field_validator("start_time", "end_time")(_as_utc)

    def to_report_time_range(self) -> ReportTimeRange:
        """Convert to ReportTimeRange."""
        now = datetime.now(timezone.utc)
        start = self.start_time or (now - timedelta(days=1))
        end = self.end_time or now
        period_map = {
            "hourly": ReportPeriod.HOURLY,
            "daily": ReportPeriod.DAILY,
            "weekly": ReportPeriod.WEEKLY,
            "monthly": ReportPeriod.MONTHLY,
        }
        return ReportTimeRange(start=start, end=end, period=period_map[self.period])


class MetricQueryRequest(BaseModel):
    """Request model for metric queries."""
    metric_name: str = Field(min_length=1, max_length=200)
    window: Literal["minute", "hour", "day"] = Field(default="hour")
    start_time: datetime | None = None
    end_time: datetime | None = None
    labels: dict[str, str] = Field(default_factory=dict)

    _utc = field_validator("start_time", "end_time")(_as_utc)


class MetricResponse(BaseModel):
    """Response model for metric data."""
    metric_name: str
    window: str
    window_start: datetime
    window_end: datetime
    count: int
    sum_value: float
    min_value: float | None
    max_value: float | None
    avg_value: float | None
    labels: dict[str, str]


class MetricsListResponse(BaseModel):
    """Response model for metrics list."""
    metrics: list[MetricResponse]
    total: int
    query_time_ms: int
    # What the answer can speak for: nothing before coverage_start is complete at this window.
    # counted_from to counted_to is the part of the asked range that was read, with the stored windows
    # at its edges counted whole. The two are equal when nothing of the range could be read.
    coverage_start: datetime
    counted_from: datetime
    counted_to: datetime


class DashboardResponse(BaseModel):
    """Response model for dashboard metrics."""
    sessions_last_hour: int
    safety_checks_last_hour: int
    crisis_events_last_24h: int
    event_totals: dict[str, int] = Field(description=(
        "Session, memory and personality events by type, counted as they arrived since this process started: not of the last "
        "hour or day, and not from coverage_start on"))
    generated_at: str
    coverage_start: str
    crisis_events_counted_from: str


class ReportResponse(BaseModel):
    """Response model for generated report."""
    report_id: UUID
    report_type: str
    title: str
    description: str
    time_range_start: datetime
    time_range_end: datetime
    period: str
    generated_at: datetime
    status: str
    sections: list[dict[str, Any]]
    summary: dict[str, Any]


class ReportTypesResponse(BaseModel):
    """Response model for available report types."""
    available_types: list[str]


class ConsumerStatsResponse(BaseModel):
    """Response model for consumer statistics."""
    config: dict[str, Any]
    metrics: dict[str, Any]
    running: bool
    queue_size: int
    current_batch_size: int


class ServiceStatsResponse(BaseModel):
    """Response model for service statistics."""
    aggregator: dict[str, Any]
    report_service: dict[str, Any]
    consumer: dict[str, Any]


_EVENT_TYPE = re.compile(r"[a-z0-9_]+(\.[a-z0-9_]+)+")


class IngestEventRequest(BaseModel):
    """Request model for event ingestion."""
    event_type: str = Field(min_length=1, max_length=100)
    user_id: UUID
    session_id: UUID | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("event_type")
    @classmethod
    def validate_event_type(cls, v: str) -> str:
        """Validate event type format."""
        valid_prefixes = ("session.", "safety.", "diagnosis.", "therapy.", "memory.", "personality.", "system.")
        if not any(v.startswith(p) for p in valid_prefixes):
            raise ValueError(f"Event type must start with one of: {valid_prefixes}")
        # The type is a metric name, a label and a log field, so it must not carry free text.
        if not _EVENT_TYPE.fullmatch(v):
            raise ValueError("Event type must be a dotted lowercase name")
        return v


# Payload keys that would replace the validated request fields or the server-set metadata.
_RESERVED_EVENT_KEYS = frozenset({"event_type", "user_id", "session_id", "metadata"})


_LABEL_TOKEN = re.compile(r"[A-Za-z0-9._:/-]{1,100}")
_MAX_SCORE_CHARS = 32


def _one_of(allowed: Any) -> Callable[[Any], bool]:
    """Check for a field with a closed vocabulary."""
    values = frozenset(allowed)
    return lambda value: isinstance(value, str) and value in values


def _is_token(value: Any) -> bool:
    """A short identifier, never free text."""
    return isinstance(value, str) and _LABEL_TOKEN.fullmatch(value) is not None


def _whole(low: int, high: int) -> Callable[[Any], bool]:
    """Check for a whole number in range."""
    return lambda value: isinstance(value, int) and not isinstance(value, bool) and low <= value <= high


def _is_duration(value: Any) -> bool:
    """A number in range; the comparison is false for NaN."""
    return isinstance(value, int | float) and not isinstance(value, bool) and 0 <= value <= 10**12


def _is_score(value: Any) -> bool:
    """A finite 0..1 score; a Decimal arrives as a string."""
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        return False
    if isinstance(value, str) and len(value) > _MAX_SCORE_CHARS:
        return False
    try:
        number = Decimal(str(value))
    except InvalidOperation:
        return False
    return number.is_finite() and 0 <= number <= 1


# Every payload field that the handlers count, with the event schema's own limits. The event plane has
# checked them; here they come straight from the caller and become metric values, metric labels and log
# fields. One stored value that is not a finite number or a plain string breaks every later query of its
# metric, and free text would put patient content in the logs.
_COUNTED_FIELDS: dict[str, Callable[[Any], bool]] = {
    "duration_seconds": _is_duration,
    "generation_time_ms": _is_duration,
    "user_engagement_score": _is_score,
    "stepped_care_level": _whole(0, 4),
    "detection_layer": _whole(1, 4),
    "crisis_level": _one_of(level.value for level in CrisisLevel),
    "risk_level": _one_of(level.value for level in CrisisLevel),
    "priority": _one_of(get_args(EscalationTriggeredEvent.model_fields["priority"].annotation)),
    "modality": _one_of(modality.value for modality in TherapyModality),
    "technique": _is_token,
    "model_used": _is_token,
}
_is_severity = _one_of(get_args(ClinicalHypothesis.model_fields["severity"].annotation))


def _event_fields(payload: dict[str, Any]) -> dict[str, Any]:
    """The payload without reserved keys and nulls: a handler's default applies to an absent key only."""
    fields = {k: v for k, v in payload.items() if k not in _RESERVED_EVENT_KEYS and v is not None}
    hypothesis = fields.get("primary_hypothesis")
    if isinstance(hypothesis, dict):
        fields["primary_hypothesis"] = {k: v for k, v in hypothesis.items() if v is not None}
    return fields


def _is_countable(fields: dict[str, Any]) -> bool:
    """Whether every counted field that is present has a usable value."""
    hypothesis = fields.get("primary_hypothesis")
    if isinstance(hypothesis, dict) and "severity" in hypothesis and not _is_severity(hypothesis["severity"]):
        return False
    return all(is_usable(fields[key]) for key, is_usable in _COUNTED_FIELDS.items() if key in fields)


class IngestEventResponse(BaseModel):
    """Response model for event ingestion."""
    accepted: bool
    event_id: str | None = None
    message: str


@router.get("/dashboard", response_model=DashboardResponse, dependencies=[_STAFF_MFA])
async def get_dashboard(
    current_user: AuthenticatedUser = Depends(require_roles(*ANALYTICS_READ_ROLES)),
    aggregator: AnalyticsAggregator = Depends(get_aggregator),
) -> DashboardResponse:
    """Get dashboard metrics summary."""
    logger.info("dashboard_request")
    start_time = datetime.now(timezone.utc)

    metrics = await aggregator.get_dashboard_metrics()

    query_time = int((datetime.now(timezone.utc) - start_time).total_seconds() * 1000)
    logger.info("dashboard_response", query_time_ms=query_time)

    return DashboardResponse(
        sessions_last_hour=metrics["sessions_last_hour"],
        safety_checks_last_hour=metrics["safety_checks_last_hour"],
        crisis_events_last_24h=metrics["crisis_events_last_24h"],
        event_totals=metrics["event_totals"],
        generated_at=metrics["generated_at"],
        coverage_start=metrics["coverage_start"],
        crisis_events_counted_from=metrics["crisis_events_counted_from"],
    )


@router.post("/metrics/query", response_model=MetricsListResponse, dependencies=[_STAFF_MFA])
async def query_metrics(
    request: MetricQueryRequest,
    current_user: AuthenticatedUser = Depends(require_roles(*ANALYTICS_READ_ROLES)),
    aggregator: AnalyticsAggregator = Depends(get_aggregator),
) -> MetricsListResponse:
    """Query aggregated metrics."""
    # An untracked name is the caller's own text.
    tracked = request.metric_name in await aggregator.store.get_metric_names()
    logger.info("metrics_query", metric_name=request.metric_name if tracked else "untracked", window=request.window)
    start_time = datetime.now(timezone.utc)

    window_map = {
        "minute": AggregationWindow.MINUTE,
        "hour": AggregationWindow.HOUR,
        "day": AggregationWindow.DAY,
    }

    now = datetime.now(timezone.utc)
    query_start = request.start_time or (now - timedelta(hours=24))
    query_end = request.end_time or now

    metrics = await aggregator.store.get_aggregated(
        metric_name=request.metric_name,
        window_type=window_map[request.window],
        start_time=query_start,
        end_time=query_end,
        labels=request.labels if request.labels else None,
    )
    counted_from, counted_to = aggregator.store.counted_period(query_start, query_end, window_map[request.window])

    response_metrics = [
        MetricResponse(
            metric_name=m.metric_name,
            window=m.window.value,
            window_start=m.window_start,
            window_end=m.window_end,
            count=m.count,
            sum_value=float(m.sum_value),
            min_value=float(m.min_value) if m.min_value is not None else None,
            max_value=float(m.max_value) if m.max_value is not None else None,
            avg_value=float(m.avg_value) if m.avg_value is not None else None,
            labels=m.labels,
        )
        for m in metrics
    ]

    query_time = int((datetime.now(timezone.utc) - start_time).total_seconds() * 1000)
    logger.info("metrics_query_complete", results=len(response_metrics), query_time_ms=query_time)

    return MetricsListResponse(
        metrics=response_metrics,
        total=len(response_metrics),
        query_time_ms=query_time,
        coverage_start=aggregator.store.coverage_start(window_map[request.window]),
        counted_from=counted_from,
        counted_to=counted_to,
    )


@router.get("/metrics/names", response_model=list[str], dependencies=[_STAFF_MFA])
async def list_metric_names(
    current_user: AuthenticatedUser = Depends(require_roles(*ANALYTICS_READ_ROLES)),
    aggregator: AnalyticsAggregator = Depends(get_aggregator),
) -> list[str]:
    """List all available metric names."""
    logger.info("list_metric_names")
    return await aggregator.store.get_metric_names()


@router.get("/reports/types", response_model=ReportTypesResponse, dependencies=[_STAFF_MFA])
async def list_report_types(
    current_user: AuthenticatedUser = Depends(require_roles(*ANALYTICS_READ_ROLES)),
    report_service: ReportService = Depends(get_report_service),
) -> ReportTypesResponse:
    """List available report types."""
    types = await report_service.get_available_report_types()
    return ReportTypesResponse(available_types=[t.value for t in types])


@router.post("/reports/generate", response_model=ReportResponse, dependencies=[_STAFF_MFA])
async def generate_report(
    report_type: str = Query(description="Type of report to generate"),
    start_time: datetime | None = Query(default=None, description="Start time (UTC)"),
    end_time: datetime | None = Query(default=None, description="End time (UTC)"),
    use_cache: bool = Query(default=True, description="Use cached report if available"),
    current_user: AuthenticatedUser = Depends(require_roles(*ANALYTICS_READ_ROLES)),
    report_service: ReportService = Depends(get_report_service),
) -> ReportResponse:
    """Generate an analytics report."""
    try:
        rt = ReportType(report_type)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid report type: {report_type}. Valid types: {[t.value for t in ReportType]}",
        )

    logger.info("report_generation_request", report_type=report_type)

    now = datetime.now(timezone.utc)
    time_range = ReportTimeRange.custom(
        start=_as_utc(start_time) or (now - timedelta(days=1)),
        end=_as_utc(end_time) or now,
    )

    report = await report_service.generate_report(rt, time_range, use_cache=use_cache)

    logger.info("report_generated", report_id=str(report.report_id), sections=len(report.sections))

    return ReportResponse(
        report_id=report.report_id,
        report_type=report.report_type.value,
        title=report.title,
        description=report.description,
        time_range_start=report.time_range_start,
        time_range_end=report.time_range_end,
        period=report.period.value,
        generated_at=report.generated_at,
        status=report.status.value,
        sections=[s.model_dump() for s in report.sections],
        summary=report.summary,
    )


@router.get("/reports/{report_type}", response_model=ReportResponse, dependencies=[_STAFF_MFA])
async def get_report(
    report_type: str,
    period: Literal["hourly", "daily", "weekly", "monthly"] = Query(default="daily"),
    current_user: AuthenticatedUser = Depends(require_roles(*ANALYTICS_READ_ROLES)),
    report_service: ReportService = Depends(get_report_service),
) -> ReportResponse:
    """Get a standard period report by type."""
    try:
        rt = ReportType(report_type)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid report type: {report_type}",
        )

    period_map = {
        "hourly": ReportTimeRange.for_last_hour,
        "daily": ReportTimeRange.for_last_day,
        "weekly": ReportTimeRange.for_last_week,
        "monthly": ReportTimeRange.for_last_month,
    }

    time_range = period_map[period]()
    report = await report_service.generate_report(rt, time_range)

    return ReportResponse(
        report_id=report.report_id,
        report_type=report.report_type.value,
        title=report.title,
        description=report.description,
        time_range_start=report.time_range_start,
        time_range_end=report.time_range_end,
        period=report.period.value,
        generated_at=report.generated_at,
        status=report.status.value,
        sections=[s.model_dump() for s in report.sections],
        summary=report.summary,
    )


@router.post("/events/ingest", response_model=IngestEventResponse)
async def ingest_event(
    request: IngestEventRequest,
    service: AuthenticatedService = Depends(
        require_service_permission(ServicePermission.WRITE_ANALYTICS.value)
    ),
    consumer: AnalyticsConsumer = Depends(get_consumer),
) -> IngestEventResponse:
    """Ingest an event for analytics processing."""
    from uuid import uuid4

    event_id = uuid4()
    fields = _event_fields(request.payload)
    # The handlers read event fields at top level, as on the event plane.
    event_data = {
        **fields,
        "event_type": request.event_type,
        "user_id": str(request.user_id),
        "session_id": str(request.session_id) if request.session_id else None,
        "metadata": {
            **request.metadata,
            "event_id": str(event_id),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "correlation_id": str(uuid4()),
            "source_service": service.service_name,
        },
    }

    success = _is_countable(fields) and await consumer.process_event(event_data)

    if success:
        logger.info("event_ingested", event_id=str(event_id), event_type=safe_event_type(request.event_type))
        return IngestEventResponse(
            accepted=True,
            event_id=str(event_id),
            message="Event accepted for processing",
        )
    else:
        logger.warning("event_ingest_failed", event_type=safe_event_type(request.event_type))
        return IngestEventResponse(
            accepted=False,
            message="Event processing failed",
        )


@router.get("/consumer/stats", response_model=ConsumerStatsResponse, dependencies=[_STAFF_MFA])
async def get_consumer_stats(
    current_user: AuthenticatedUser = Depends(require_roles(*ANALYTICS_READ_ROLES)),
    consumer: AnalyticsConsumer = Depends(get_consumer),
) -> ConsumerStatsResponse:
    """Get consumer statistics."""
    stats = await consumer.get_statistics()
    return ConsumerStatsResponse(**stats)


@router.get("/stats", response_model=ServiceStatsResponse, dependencies=[_STAFF_MFA])
async def get_service_stats(
    current_user: AuthenticatedUser = Depends(require_roles(*ANALYTICS_READ_ROLES)),
    aggregator: AnalyticsAggregator = Depends(get_aggregator),
    report_service: ReportService = Depends(get_report_service),
    consumer: AnalyticsConsumer = Depends(get_consumer),
) -> ServiceStatsResponse:
    """Get overall service statistics."""
    return ServiceStatsResponse(
        aggregator=await aggregator.store.get_statistics(),
        report_service=await report_service.get_statistics(),
        consumer=await consumer.get_statistics(),
    )
