"""
Solace-AI Analytics Service - Report Generation.

Generates clinical, operational, and compliance reports from aggregated analytics.
Supports multiple output formats and scheduled report generation.

Architecture Layer: Domain
Principles: Strategy Pattern, Template Method, Immutable Reports
"""
from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from enum import Enum
from typing import Any, Generic, TypeVar
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, ConfigDict
import structlog

try:
    from .aggregations import AnalyticsAggregator, AggregatedMetric, AggregationWindow, as_utc
except ImportError:
    from aggregations import AnalyticsAggregator, AggregatedMetric, AggregationWindow, as_utc

logger = structlog.get_logger(__name__)

T = TypeVar("T")


class ReportType(str, Enum):
    """Types of analytics reports."""
    SESSION_SUMMARY = "session_summary"
    SAFETY_OVERVIEW = "safety_overview"
    CLINICAL_OUTCOMES = "clinical_outcomes"
    ENGAGEMENT_METRICS = "engagement_metrics"
    OPERATIONAL_HEALTH = "operational_health"
    COMPLIANCE_AUDIT = "compliance_audit"


class ReportFormat(str, Enum):
    """Output formats for reports."""
    JSON = "json"
    CSV = "csv"
    MARKDOWN = "markdown"


class ReportPeriod(str, Enum):
    """Standard reporting periods."""
    HOURLY = "hourly"
    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"
    CUSTOM = "custom"


class ReportStatus(str, Enum):
    """Status of report generation."""
    PENDING = "pending"
    GENERATING = "generating"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass(frozen=True)
class ReportTimeRange:
    """Immutable time range for report data."""
    start: datetime
    end: datetime
    period: ReportPeriod

    @classmethod
    def for_last_hour(cls) -> ReportTimeRange:
        """Create time range for last hour."""
        now = datetime.now(timezone.utc)
        return cls(start=now - timedelta(hours=1), end=now, period=ReportPeriod.HOURLY)

    @classmethod
    def for_last_day(cls) -> ReportTimeRange:
        """Create time range for last 24 hours."""
        now = datetime.now(timezone.utc)
        return cls(start=now - timedelta(days=1), end=now, period=ReportPeriod.DAILY)

    @classmethod
    def for_last_week(cls) -> ReportTimeRange:
        """Create time range for last 7 days."""
        now = datetime.now(timezone.utc)
        return cls(start=now - timedelta(weeks=1), end=now, period=ReportPeriod.WEEKLY)

    @classmethod
    def for_last_month(cls) -> ReportTimeRange:
        """Create time range for last 30 days."""
        now = datetime.now(timezone.utc)
        return cls(start=now - timedelta(days=30), end=now, period=ReportPeriod.MONTHLY)

    @classmethod
    def custom(cls, start: datetime, end: datetime) -> ReportTimeRange:
        """Create custom time range; naive times mean UTC."""
        return cls(start=as_utc(start), end=as_utc(end), period=ReportPeriod.CUSTOM)

    @property
    def duration_hours(self) -> float:
        """Get duration in hours."""
        return (self.end - self.start).total_seconds() / 3600


class ReportSection(BaseModel):
    """Individual section within a report."""
    title: str
    description: str = ""
    data: dict[str, Any] = Field(default_factory=dict)
    charts: list[dict[str, Any]] = Field(default_factory=list)
    tables: list[dict[str, Any]] = Field(default_factory=list)
    model_config = ConfigDict(frozen=True)


class Report(BaseModel):
    """Complete analytics report."""
    report_id: UUID = Field(default_factory=uuid4)
    report_type: ReportType
    title: str
    description: str = ""
    time_range_start: datetime
    time_range_end: datetime
    period: ReportPeriod
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    status: ReportStatus = ReportStatus.COMPLETED
    sections: list[ReportSection] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    model_config = ConfigDict(frozen=True)


class ReportGenerator(ABC):
    """Abstract base for report generators."""

    @property
    @abstractmethod
    def report_type(self) -> ReportType:
        """Return the type of report this generator creates."""

    @abstractmethod
    async def generate(
        self, aggregator: AnalyticsAggregator, time_range: ReportTimeRange
    ) -> Report:
        """Generate report from aggregated data."""


def _average(metrics: list[AggregatedMetric]) -> float | None:
    """Mean of the recorded values, None when there are none: an average of nothing is unknown, not 0."""
    samples = sum(m.count for m in metrics)
    return float(sum(m.sum_value for m in metrics) / Decimal(samples)) if samples else None


def _average_minutes(durations_ms: list[AggregatedMetric]) -> float | None:
    """Mean duration in minutes of the sessions that have one, None when none has."""
    average_ms = _average(durations_ms)
    return None if average_ms is None else average_ms / 60000


def _percentage(part: int, whole: int, decimals: int = 1) -> str | None:
    """Share of the whole as text, None when the whole is empty: a rate of nothing is unknown, not 0%."""
    return f"{part / whole * 100:.{decimals}f}%" if whole else None


def _note_nulls(data: dict[str, Any], counts: dict[str, str] | None = None) -> dict[str, Any]:
    """Section data in which every null figure is named in the note, with the reason.

    ``counts`` gives the event each count is made from. A count is null while the store has never counted
    its metric: a plain 0 would tell the reader that nothing happened, also when no service publishes the
    event. Every other figure is an average, a maximum or a rate, and is null when the period has nothing
    to calculate it from.
    """
    counts = counts or {}
    notes = [data["_note"]] if "_note" in data else []
    for name in (name for name, value in data.items() if value is None and name in counts):
        notes.append(f"{name}: not reported, which is not zero. Analytics has counted none since it started, "
                     f"and cannot tell a quiet system from one in which no service publishes {counts[name]}.")
    if uncalculated := [name for name, value in data.items() if value is None and name not in counts]:
        notes.append(f"{', '.join(uncalculated)}: no value in this period, which is not zero. "
                     "There was nothing to calculate it from.")
    return {**data, "_note": " ".join(notes)} if notes else data


class SessionSummaryReportGenerator(ReportGenerator):
    """Generate session summary reports."""

    @property
    def report_type(self) -> ReportType:
        return ReportType.SESSION_SUMMARY

    async def generate(
        self, aggregator: AnalyticsAggregator, time_range: ReportTimeRange
    ) -> Report:
        """Generate session summary report."""
        store = aggregator.store

        session_starts = await store.get_aggregated(
            "events.session.started",
            window_type=AggregationWindow.HOUR,
            start_time=time_range.start,
            end_time=time_range.end,
        )
        session_ends = await store.get_aggregated(
            "events.session.ended",
            window_type=AggregationWindow.HOUR,
            start_time=time_range.start,
            end_time=time_range.end,
        )
        durations = await store.get_aggregated(
            "session.duration_ms",
            window_type=AggregationWindow.HOUR,
            start_time=time_range.start,
            end_time=time_range.end,
        )

        total_sessions = sum(m.count for m in session_starts)
        completed_sessions = sum(m.count for m in session_ends)
        avg_duration_minutes = _average_minutes(durations)

        overview_section = ReportSection(
            title="Session Overview",
            description="Summary of session activity during the reporting period",
            data=_note_nulls({
                "total_sessions_started": total_sessions,
                "total_sessions_completed": completed_sessions,
                "completion_rate": _percentage(completed_sessions, total_sessions),
                "average_duration_minutes": avg_duration_minutes,
            }),
        )

        hourly_data = [
            {
                "hour": m.window_start.strftime("%Y-%m-%d %H:00"),
                "sessions": m.count,
            }
            for m in session_starts
        ]

        trends_section = ReportSection(
            title="Session Trends",
            description="Hourly session distribution",
            tables=[{"name": "hourly_sessions", "data": hourly_data}],
        )

        return Report(
            report_type=self.report_type,
            title="Session Summary Report",
            description=f"Session activity from {time_range.start.date()} to {time_range.end.date()}",
            time_range_start=time_range.start,
            time_range_end=time_range.end,
            period=time_range.period,
            sections=[overview_section, trends_section],
            summary={
                "total_sessions": total_sessions,
                "completed_sessions": completed_sessions,
                "avg_duration_minutes": avg_duration_minutes,
            },
        )


class SafetyOverviewReportGenerator(ReportGenerator):
    """Generate safety overview reports."""

    @property
    def report_type(self) -> ReportType:
        return ReportType.SAFETY_OVERVIEW

    async def generate(
        self, aggregator: AnalyticsAggregator, time_range: ReportTimeRange
    ) -> Report:
        """Generate safety overview report."""
        store = aggregator.store

        safety_checks = await store.get_aggregated(
            "safety.assessments",
            window_type=AggregationWindow.HOUR,
            start_time=time_range.start,
            end_time=time_range.end,
        )
        crisis_events = await store.get_aggregated(
            "safety.crisis_events",
            window_type=AggregationWindow.HOUR,
            start_time=time_range.start,
            end_time=time_range.end,
        )

        total_checks = sum(m.count for m in safety_checks)
        total_crises = sum(m.count for m in crisis_events)

        overview_section = ReportSection(
            title="Safety Overview",
            description="Summary of safety assessments and crisis events",
            data=_note_nulls({
                "total_safety_checks": total_checks,
                "total_crisis_events": total_crises,
                "crisis_rate": _percentage(total_crises, total_checks, decimals=2),
            }),
        )

        risk_distribution: dict[str, int] = {}
        for metric in safety_checks:
            level = metric.labels.get("risk_level", "unknown")
            risk_distribution[level] = risk_distribution.get(level, 0) + metric.count

        distribution_section = ReportSection(
            title="Risk Level Distribution",
            description="Distribution of assessed risk levels",
            data=risk_distribution,
        )

        return Report(
            report_type=self.report_type,
            title="Safety Overview Report",
            description=f"Safety metrics from {time_range.start.date()} to {time_range.end.date()}",
            time_range_start=time_range.start,
            time_range_end=time_range.end,
            period=time_range.period,
            sections=[overview_section, distribution_section],
            summary={
                "total_checks": total_checks,
                "total_crises": total_crises,
                "risk_distribution": risk_distribution,
            },
        )


class ClinicalOutcomesReportGenerator(ReportGenerator):
    """Generate clinical outcomes reports."""

    @property
    def report_type(self) -> ReportType:
        return ReportType.CLINICAL_OUTCOMES

    async def generate(
        self, aggregator: AnalyticsAggregator, time_range: ReportTimeRange
    ) -> Report:
        """Generate clinical outcomes report."""
        store = aggregator.store

        diagnosis_metrics = await store.get_aggregated(
            "diagnosis.assessments",
            window_type=AggregationWindow.DAY,
            start_time=time_range.start,
            end_time=time_range.end,
        )
        therapy_metrics = await store.get_aggregated(
            "therapy.interventions",
            window_type=AggregationWindow.DAY,
            start_time=time_range.start,
            end_time=time_range.end,
        )
        sessions_started = await store.get_aggregated(
            "therapy.sessions_started",
            window_type=AggregationWindow.DAY,
            start_time=time_range.start,
            end_time=time_range.end,
        )
        engagement_metrics = await store.get_aggregated(
            "therapy.engagement_score",
            window_type=AggregationWindow.DAY,
            start_time=time_range.start,
            end_time=time_range.end,
        )

        total_diagnoses = sum(m.count for m in diagnosis_metrics)
        total_interventions = (
            sum(m.count for m in therapy_metrics)
            if "therapy.interventions" in await store.get_metric_names() else None
        )
        total_sessions_started = sum(m.count for m in sessions_started)
        avg_engagement = _average(engagement_metrics)

        overview_section = ReportSection(
            title="Clinical Activity Overview",
            description="Summary of diagnostic and therapeutic activities",
            data=_note_nulls({
                "total_diagnostic_assessments": total_diagnoses,
                "total_therapeutic_interventions": total_interventions,
                "total_therapy_sessions_started": total_sessions_started,
                "average_engagement_score": avg_engagement,
            }, {"total_therapeutic_interventions": "therapy.intervention.delivered"}),
        )

        modality_usage: dict[str, int] = {}
        for metric in therapy_metrics:
            modality = metric.labels.get("modality", "unknown")
            modality_usage[modality] = modality_usage.get(modality, 0) + metric.count

        modality_section = ReportSection(
            title="Therapy Modality Usage",
            description="Distribution of therapeutic modalities used",
            data=modality_usage,
        )

        return Report(
            report_type=self.report_type,
            title="Clinical Outcomes Report",
            description=f"Clinical activity from {time_range.start.date()} to {time_range.end.date()}",
            time_range_start=time_range.start,
            time_range_end=time_range.end,
            period=time_range.period,
            sections=[overview_section, modality_section],
            summary={
                "total_diagnoses": total_diagnoses,
                "total_interventions": total_interventions,
                "total_therapy_sessions_started": total_sessions_started,
                "avg_engagement": avg_engagement,
                "modality_distribution": modality_usage,
            },
        )


class OperationalHealthReportGenerator(ReportGenerator):
    """Generate operational health reports."""

    @property
    def report_type(self) -> ReportType:
        return ReportType.OPERATIONAL_HEALTH

    async def generate(
        self, aggregator: AnalyticsAggregator, time_range: ReportTimeRange
    ) -> Report:
        """Generate operational health report."""
        store = aggregator.store

        response_times = await store.get_aggregated(
            "response.generation_time_ms",
            window_type=AggregationWindow.HOUR,
            start_time=time_range.start,
            end_time=time_range.end,
        )

        metric_names = await store.get_metric_names()
        total_responses = (
            sum(m.count for m in response_times) if "response.generation_time_ms" in metric_names else None
        )
        avg_response_time = _average(response_times)
        slowest = max((m.max_value for m in response_times if m.max_value is not None), default=None)
        max_response_time = None if slowest is None else float(slowest)

        performance_section = ReportSection(
            title="System Performance",
            description="Response time and throughput metrics",
            data=_note_nulls({
                "total_responses_generated": total_responses,
                "average_response_time_ms": avg_response_time,
                "max_response_time_ms": max_response_time,
            }, {"total_responses_generated": "session.response.generated"}),
        )

        # From the store and not from get_event_summary(), whose totals have no period.
        throughput: dict[str, int] = {}
        for name in metric_names:
            if not name.startswith("events."):
                continue
            count = sum(m.count for m in await store.get_aggregated(
                name,
                window_type=AggregationWindow.HOUR,
                start_time=time_range.start,
                end_time=time_range.end,
            ))
            if count:
                throughput[name.removeprefix("events.")] = count
        throughput_section = ReportSection(
            title="Session, Memory and Personality Event Throughput",
            description="Events that happened in the reporting period, by type; "
                        "safety, therapy and diagnosis events are not in it",
            data=throughput,
        )

        return Report(
            report_type=self.report_type,
            title="Operational Health Report",
            description=f"System performance from {time_range.start.date()} to {time_range.end.date()}",
            time_range_start=time_range.start,
            time_range_end=time_range.end,
            period=time_range.period,
            sections=[performance_section, throughput_section],
            summary={
                "total_responses": total_responses,
                "avg_response_time_ms": avg_response_time,
                "max_response_time_ms": max_response_time,
            },
        )


class EngagementMetricsReportGenerator(ReportGenerator):
    """Generate user engagement metrics reports."""

    @property
    def report_type(self) -> ReportType:
        return ReportType.ENGAGEMENT_METRICS

    async def generate(
        self, aggregator: AnalyticsAggregator, time_range: ReportTimeRange
    ) -> Report:
        """Generate engagement metrics report."""
        store = aggregator.store

        messages = await store.get_aggregated(
            "events.session.message.received",
            window_type=AggregationWindow.HOUR,
            start_time=time_range.start,
            end_time=time_range.end,
        )
        session_starts = await store.get_aggregated(
            "events.session.started",
            window_type=AggregationWindow.DAY,
            start_time=time_range.start,
            end_time=time_range.end,
        )
        session_durations = await store.get_aggregated(
            "session.duration_ms",
            window_type=AggregationWindow.DAY,
            start_time=time_range.start,
            end_time=time_range.end,
        )

        total_sessions = sum(m.count for m in session_starts)
        total_messages: int | None = None
        avg_messages_per_session: float | None = None
        if "events.session.message.received" in await store.get_metric_names():
            total_messages = sum(m.count for m in messages)
            if total_sessions:
                avg_messages_per_session = round(total_messages / total_sessions, 1)
        avg_session_minutes = _average_minutes(session_durations)
        if avg_session_minutes is not None:
            avg_session_minutes = round(avg_session_minutes, 1)

        engagement_section = ReportSection(
            title="User Engagement Overview",
            description="User interaction volume and depth during the reporting period",
            data=_note_nulls({
                "total_messages": total_messages,
                "total_sessions": total_sessions,
                "avg_messages_per_session": avg_messages_per_session,
                "avg_session_duration_minutes": avg_session_minutes,
            }, {"total_messages": "session.message.received"}),
        )

        daily_data = [
            {
                "date": m.window_start.strftime("%Y-%m-%d"),
                "sessions": m.count,
            }
            for m in session_starts
        ]
        trends_section = ReportSection(
            title="Daily Engagement Trends",
            description="Daily session distribution over the reporting period",
            tables=[{"name": "daily_sessions", "data": daily_data}],
        )

        return Report(
            report_type=self.report_type,
            title="Engagement Metrics Report",
            description=f"User engagement from {time_range.start.date()} to {time_range.end.date()}",
            time_range_start=time_range.start,
            time_range_end=time_range.end,
            period=time_range.period,
            sections=[engagement_section, trends_section],
            summary={
                "total_messages": total_messages,
                "total_sessions": total_sessions,
                "avg_messages_per_session": avg_messages_per_session,
                "avg_session_minutes": avg_session_minutes,
            },
        )


class ComplianceAuditReportGenerator(ReportGenerator):
    """Generate compliance audit reports for HIPAA/regulatory review."""

    @property
    def report_type(self) -> ReportType:
        return ReportType.COMPLIANCE_AUDIT

    async def generate(
        self, aggregator: AnalyticsAggregator, time_range: ReportTimeRange
    ) -> Report:
        """Generate compliance audit report."""
        store = aggregator.store

        # A-1b: query the metric names the aggregator actually records — assessments
        # from safety.assessment.completed, crises + escalations from safety.crisis.detected
        # (track_safety_assessment / track_crisis_event) — not phantom "events.safety.*"
        # names that nothing wrote.
        safety_checks = await store.get_aggregated(
            "safety.assessments",
            window_type=AggregationWindow.DAY,
            start_time=time_range.start,
            end_time=time_range.end,
        )
        crisis_events = await store.get_aggregated(
            "safety.crisis_events",
            window_type=AggregationWindow.DAY,
            start_time=time_range.start,
            end_time=time_range.end,
        )
        escalations = await store.get_aggregated(
            "safety.escalations",
            window_type=AggregationWindow.DAY,
            start_time=time_range.start,
            end_time=time_range.end,
        )

        messages_received = await store.get_aggregated(
            "events.session.message.received",
            window_type=AggregationWindow.DAY,
            start_time=time_range.start,
            end_time=time_range.end,
        )

        total_messages = (
            sum(m.count for m in messages_received)
            if "events.session.message.received" in await store.get_metric_names() else None
        )
        total_checks = sum(m.count for m in safety_checks)
        total_crises = sum(m.count for m in crisis_events)
        total_escalations = sum(m.count for m in escalations)
        escalation_rate = _percentage(total_escalations, total_crises)

        safety_section = ReportSection(
            title="Safety Compliance",
            description="Safety check coverage and crisis response metrics",
            data=_note_nulls({
                "total_safety_assessments": total_checks,
                "total_crisis_detections": total_crises,
                "total_escalations_triggered": total_escalations,
                "escalation_rate": escalation_rate,
            }),
        )

        daily_data = [
            {
                "date": m.window_start.strftime("%Y-%m-%d"),
                "crisis_events": m.count,
            }
            for m in crisis_events
        ]
        incident_section = ReportSection(
            title="Incident Timeline",
            description="Daily crisis event distribution for audit trail",
            tables=[{"name": "daily_crisis_events", "data": daily_data}],
        )

        compliance_section = ReportSection(
            title="Regulatory Compliance Status",
            description="Key compliance indicators",
            data=_note_nulls({
                # Analytics sees the assessments that ran, not the messages that went unscreened, so it
                # cannot state a coverage. The two raw counts stand beside it, unrelated to each other.
                "safety_check_coverage": "not_assessed",
                "safety_assessments": total_checks,
                "messages_received": total_messages,
                # Every escalation over every crisis is no adherence: nobody matches the two, and one manual escalation
                # hides a crisis without one. That ratio stands above as ``escalation_rate``.
                "escalation_protocol_adherence": "not_assessed",
                # A-1 (HIPAA): analytics cannot itself verify retention or audit-chain
                # integrity — hardcoding True falsely asserted compliance on a
                # compliance report. Report honestly as not-self-assessed; these must
                # be verified by the retention job and the audit service's
                # verify_chain respectively (wired at Phase C).
                "data_retention_compliant": "not_assessed",
                "audit_log_integrity": "not_assessed",
                "_note": "retention + audit-chain integrity are verified externally "
                         "(retention job / audit service), not by analytics. escalation_protocol_adherence is not "
                         "assessed: analytics counts crises and escalations, but does not match one with the other.",
            }, {"messages_received": "session.message.received"}),
        )

        return Report(
            report_type=self.report_type,
            title="Compliance Audit Report",
            description=f"Compliance audit from {time_range.start.date()} to {time_range.end.date()}",
            time_range_start=time_range.start,
            time_range_end=time_range.end,
            period=time_range.period,
            sections=[safety_section, incident_section, compliance_section],
            summary={
                "total_safety_assessments": total_checks,
                "total_crisis_detections": total_crises,
                "total_escalations": total_escalations,
                "escalation_rate_pct": round(total_escalations / total_crises * 100, 1) if total_crises else None,
            },
        )


class ReportService:
    """Service for generating and managing analytics reports."""

    def __init__(self, aggregator: AnalyticsAggregator) -> None:
        self._aggregator = aggregator
        self._generators: dict[ReportType, ReportGenerator] = {
            ReportType.SESSION_SUMMARY: SessionSummaryReportGenerator(),
            ReportType.SAFETY_OVERVIEW: SafetyOverviewReportGenerator(),
            ReportType.CLINICAL_OUTCOMES: ClinicalOutcomesReportGenerator(),
            ReportType.OPERATIONAL_HEALTH: OperationalHealthReportGenerator(),
            ReportType.ENGAGEMENT_METRICS: EngagementMetricsReportGenerator(),
            ReportType.COMPLIANCE_AUDIT: ComplianceAuditReportGenerator(),
        }
        self._report_cache: dict[str, tuple[Report, datetime]] = {}
        self._cache_ttl = timedelta(minutes=15)
        self._stats = {"reports_generated": 0, "cache_hits": 0}
        logger.info("report_service_initialized", available_reports=list(self._generators.keys()))

    async def generate_report(
        self,
        report_type: ReportType,
        time_range: ReportTimeRange | None = None,
        use_cache: bool = True,
    ) -> Report:
        """Generate a report of the specified type."""
        time_range = time_range or ReportTimeRange.for_last_day()
        cache_key = f"{report_type.value}:{time_range.start.isoformat()}:{time_range.end.isoformat()}"

        if use_cache and cache_key in self._report_cache:
            cached_report, cached_at = self._report_cache[cache_key]
            if datetime.now(timezone.utc) - cached_at < self._cache_ttl:
                self._stats["cache_hits"] += 1
                logger.debug("report_cache_hit", report_type=report_type.value)
                return cached_report
            del self._report_cache[cache_key]

        generator = self._generators.get(report_type)
        if not generator:
            raise ValueError(f"No generator for report type: {report_type}")

        logger.info("generating_report", report_type=report_type.value, period=time_range.period.value)
        report = await generator.generate(self._aggregator, time_range)
        # The counters are in memory (D-18): a report must say what period it can speak for.
        coverage_start = self._aggregator.store.coverage_start()
        counted_from, counted_to = self._aggregator.store.counted_period(time_range.start, time_range.end)
        report = report.model_copy(update={"summary": {
            **report.summary,
            "coverage_start": coverage_start.isoformat(),
            "coverage_complete": time_range.start >= coverage_start,
            # Old records are kept by the hour and removed after the retention, so this can be wider or
            # shorter than the asked range.
            "counted_from": counted_from.isoformat(),
            "counted_to": counted_to.isoformat(),
        }})
        self._report_cache[cache_key] = (report, datetime.now(timezone.utc))
        if len(self._report_cache) > 128:
            oldest_key = next(iter(self._report_cache))
            del self._report_cache[oldest_key]
        self._stats["reports_generated"] += 1

        logger.info("report_generated", report_id=str(report.report_id), sections=len(report.sections))
        return report

    async def get_available_report_types(self) -> list[ReportType]:
        """Get list of available report types."""
        return list(self._generators.keys())

    async def get_statistics(self) -> dict[str, Any]:
        """Get report service statistics."""
        return {
            **self._stats,
            "cached_reports": len(self._report_cache),
            "available_types": [rt.value for rt in self._generators.keys()],
        }

    def clear_cache(self) -> None:
        """Clear the report cache."""
        self._report_cache.clear()
        logger.info("report_cache_cleared")
