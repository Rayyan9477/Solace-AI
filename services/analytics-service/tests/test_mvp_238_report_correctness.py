"""MVP-238 / MVP-239 / MVP-240: reports count what they claim (WS-18.19)."""
from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from reports import ReportTimeRange, ReportType  # noqa: E402

from solace_events.schemas import EscalationTriggeredEvent, TherapySessionStartedEvent  # noqa: E402


def _event(event_type: str, *, at: datetime | None = None, **fields) -> dict:
    stamped = at or datetime.now(timezone.utc)
    return {"event_type": event_type, "user_id": str(uuid4()), "session_id": str(uuid4()),
            "metadata": {"event_id": str(uuid4()), "timestamp": stamped.isoformat()}, **fields}


async def _report(report_service, report_type: ReportType, time_range: ReportTimeRange | None = None):
    return await report_service.generate_report(
        report_type, time_range or ReportTimeRange.for_last_day(), use_cache=False)


def _section(report, title: str) -> dict:
    return next(s for s in report.sections if s.title == title).data


def _around(moment: datetime) -> ReportTimeRange:
    return ReportTimeRange.custom(moment - timedelta(hours=2), moment + timedelta(hours=2))


def _labels(aggregator, metric: str) -> list[dict[str, str]]:
    return [bucket.labels for bucket in aggregator.store._buckets.get(metric, {}).values()]


async def test_mvp_238_compliance_coverage_is_not_assessed(analytics_consumer, report_service) -> None:
    for _ in range(5):
        await analytics_consumer.process_event(_event("safety.assessment.completed", risk_level="LOW", detection_layer=1))
    report = await _report(report_service, ReportType.COMPLIANCE_AUDIT)
    section = next(s for s in report.sections if s.title == "Regulatory Compliance Status")
    assert section.data["safety_check_coverage"] == "not_assessed"


async def test_mvp_238_compliance_shows_raw_counts_beside_coverage(analytics_consumer, report_service) -> None:
    for _ in range(2):
        await analytics_consumer.process_event(_event("safety.assessment.completed", risk_level="LOW", detection_layer=1))
    for _ in range(3):
        await analytics_consumer.process_event(_event("session.message.received", content_length=10))
    report = await _report(report_service, ReportType.COMPLIANCE_AUDIT)
    section = next(s for s in report.sections if s.title == "Regulatory Compliance Status")
    assert section.data["safety_assessments"] == 2
    assert section.data["messages_received"] == 3


async def test_mvp_239_engagement_counts_received_messages(analytics_consumer, report_service) -> None:
    for _ in range(3):
        await analytics_consumer.process_event(_event("session.message.received", content_length=10))
    report = await _report(report_service, ReportType.ENGAGEMENT_METRICS)
    assert report.summary["total_messages"] == 3


async def test_mvp_240_only_interventions_count_as_interventions(analytics_consumer, analytics_aggregator) -> None:
    await analytics_consumer.process_event(_event("therapy.session.started"))
    await analytics_consumer.process_event(_event("therapy.intervention.delivered", modality="CBT",
                                                  technique="cognitive_restructuring"))
    await analytics_consumer.process_event(_event("safety.escalation.triggered", priority="HIGH",
                                                  escalation_reason="synthetic"))
    buckets = analytics_aggregator.store._buckets
    assert [b.labels for b in buckets["therapy.interventions"].values()] == [
        {"modality": "CBT", "technique": "cognitive_restructuring"}]
    assert "therapy.sessions_started" in buckets
    assert [b.labels for b in buckets["safety.escalations"].values()] == [{"priority": "HIGH"}]


@pytest.mark.parametrize("event_type", ["therapy.session.ended", "therapy.progress.milestone", "therapy.started"])
async def test_mvp_240_other_therapy_events_are_no_intervention(
    analytics_consumer, analytics_aggregator, event_type
) -> None:
    assert await analytics_consumer.process_event(_event(event_type, modality="CBT", user_engagement_score="0.5"))
    assert analytics_aggregator.store._buckets == {}
    assert analytics_consumer.metrics.events_processed == 1


async def test_mvp_240_clinical_report_counts_started_sessions_apart(analytics_consumer, report_service) -> None:
    for _ in range(2):
        await analytics_consumer.process_event(_event("therapy.session.started"))
    await analytics_consumer.process_event(_event("therapy.intervention.delivered", modality="CBT",
                                                  technique="thought_record"))
    report = await _report(report_service, ReportType.CLINICAL_OUTCOMES)
    section = next(s for s in report.sections if s.title == "Clinical Activity Overview")
    assert report.summary["total_therapy_sessions_started"] == 2
    assert section.data["total_therapy_sessions_started"] == 2
    assert report.summary["total_interventions"] == 1
    assert report.summary["modality_distribution"] == {"CBT": 1}


async def test_mvp_240_events_as_the_services_publish_them(analytics_consumer, analytics_aggregator) -> None:
    """The plane path, with the registered schemas: neither carries the field that was made up before."""
    await analytics_consumer.handle_event(TherapySessionStartedEvent(
        user_id=uuid4(), session_id=uuid4(), session_number=1, treatment_plan_id=uuid4()))
    await analytics_consumer.handle_event(EscalationTriggeredEvent(
        user_id=uuid4(), session_id=uuid4(), priority="CRITICAL", escalation_reason="synthetic"))
    assert _labels(analytics_aggregator, "therapy.interventions") == []
    assert _labels(analytics_aggregator, "therapy.sessions_started") == [{}]
    assert _labels(analytics_aggregator, "safety.escalations") == [{"priority": "CRITICAL"}]


@pytest.mark.parametrize(("crisis_level", "labels"), [
    (None, {"priority": "HIGH"}),
    ("CRITICAL", {"priority": "HIGH", "risk_level": "CRITICAL"}),
    ("NONE", {"priority": "HIGH", "risk_level": "NONE"}),  # a level that was sent is a known level
])
async def test_mvp_240_escalation_has_a_risk_level_only_when_the_event_has_one(
    analytics_consumer, analytics_aggregator, crisis_level, labels
) -> None:
    await analytics_consumer.process_event(_event("safety.escalation.triggered", priority="HIGH",
                                                  crisis_level=crisis_level))
    assert _labels(analytics_aggregator, "safety.escalations") == [labels]


async def test_mvp_240_started_session_is_counted_at_its_own_time(analytics_consumer, report_service) -> None:
    """A replayed or late event belongs to the period in which the session started (MVP-237)."""
    stamped = datetime.now(timezone.utc) - timedelta(days=3)
    await analytics_consumer.process_event(_event("therapy.session.started", at=stamped))
    last_day = await _report(report_service, ReportType.CLINICAL_OUTCOMES)
    own_day = await _report(report_service, ReportType.CLINICAL_OUTCOMES, _around(stamped))
    assert last_day.summary["total_therapy_sessions_started"] == 0
    assert own_day.summary["total_therapy_sessions_started"] == 1


# Every figure whose source event no service publishes: the report, its section, the event, and the figure's
# names in the section and in the summary (None: the summary does not have it).
_UNPUBLISHED = [
    (ReportType.COMPLIANCE_AUDIT, "Regulatory Compliance Status", "session.message.received",
     {"messages_received": None}),
    (ReportType.ENGAGEMENT_METRICS, "User Engagement Overview", "session.message.received",
     {"total_messages": "total_messages", "avg_messages_per_session": "avg_messages_per_session"}),
    (ReportType.CLINICAL_OUTCOMES, "Clinical Activity Overview", "therapy.intervention.delivered",
     {"total_therapeutic_interventions": "total_interventions", "average_engagement_score": "avg_engagement"}),
    (ReportType.OPERATIONAL_HEALTH, "System Performance", "session.response.generated",
     {"total_responses_generated": "total_responses", "average_response_time_ms": "avg_response_time_ms",
      "max_response_time_ms": "max_response_time_ms"}),
]
_FIELDS = {"content_length": 10, "modality": "CBT", "technique": "thought_record", "user_engagement_score": "0.5",
           "generation_time_ms": 100}


@pytest.mark.parametrize(("report_type", "title", "source", "figures"), _UNPUBLISHED)
async def test_a_figure_without_a_source_is_not_reported_as_zero(
    analytics_consumer, report_service, report_type, title, source, figures
) -> None:
    for event_type in ("session.started", "therapy.session.started", "safety.assessment.completed"):
        await analytics_consumer.process_event(_event(event_type))  # a busy system, as it runs today
    report = await _report(report_service, report_type)
    data = _section(report, title)
    for figure, in_summary in figures.items():
        assert data[figure] is None, figure
        assert data["_note"].count(figure) == 1, figure  # one reason for each
        if in_summary is not None:
            assert report.summary[in_summary] is None, in_summary
    assert source in data["_note"]


# A count over a period without samples is 0; an average or a maximum over none is unknown.
_NEEDS_SAMPLES = {"avg_messages_per_session", "average_engagement_score", "average_response_time_ms",
                  "max_response_time_ms"}


@pytest.mark.parametrize(("report_type", "title", "source", "figures"), _UNPUBLISHED)
async def test_a_figure_whose_source_was_seen_is_a_real_zero_in_a_quiet_period(
    analytics_consumer, report_service, report_type, title, source, figures
) -> None:
    """The counts are a real zero; the averages and the maximum have no value."""
    await analytics_consumer.process_event(
        _event(source, at=datetime.now(timezone.utc) - timedelta(days=3), **_FIELDS))
    report = await _report(report_service, report_type)
    data = _section(report, title)
    note = data.get("_note", "")
    for figure, in_summary in figures.items():
        expected = None if figure in _NEEDS_SAMPLES else 0
        assert data[figure] == expected, figure
        assert (figure in note) is (expected is None), figure
        if in_summary is not None:
            assert report.summary[in_summary] == expected, in_summary
    assert source not in note
    assert "since it started" not in note  # it did count one, three days ago


async def test_an_average_does_not_read_as_zero_because_of_an_older_score(analytics_consumer, report_service) -> None:
    await analytics_consumer.process_event(_event("therapy.intervention.delivered", modality="CBT",
                                                  at=datetime.now(timezone.utc) - timedelta(days=3),
                                                  user_engagement_score="0.8"))
    for _ in range(5):
        await analytics_consumer.process_event(_event("therapy.intervention.delivered", modality="CBT"))
    data = _section(await _report(report_service, ReportType.CLINICAL_OUTCOMES), "Clinical Activity Overview")
    assert data["total_therapeutic_interventions"] == 5
    assert data["average_engagement_score"] is None
    assert "average_engagement_score: no value in this period" in data["_note"]


async def test_a_measured_zero_stays_a_zero(analytics_consumer, report_service) -> None:
    for event_type, fields in (("therapy.intervention.delivered", {"user_engagement_score": "0"}),
                               ("session.response.generated", {"generation_time_ms": 0}),
                               ("session.ended", {"duration_seconds": 0}),
                               ("session.started", {}), ("safety.assessment.completed", {}),
                               ("safety.crisis.detected", {"crisis_level": "HIGH"})):
        await analytics_consumer.process_event(_event(event_type, **fields))
    await analytics_consumer.process_event(  # counted, but none in this period: 0 messages in 1 session
        _event("session.message.received", at=datetime.now(timezone.utc) - timedelta(days=3)))
    clinical = _section(await _report(report_service, ReportType.CLINICAL_OUTCOMES), "Clinical Activity Overview")
    system = _section(await _report(report_service, ReportType.OPERATIONAL_HEALTH), "System Performance")
    engagement = _section(await _report(report_service, ReportType.ENGAGEMENT_METRICS), "User Engagement Overview")
    sessions = _section(await _report(report_service, ReportType.SESSION_SUMMARY), "Session Overview")
    compliance = await _report(report_service, ReportType.COMPLIANCE_AUDIT)
    assert clinical["average_engagement_score"] == 0.0
    assert (system["average_response_time_ms"], system["max_response_time_ms"]) == (0.0, 0.0)
    assert (engagement["avg_messages_per_session"], engagement["avg_session_duration_minutes"]) == (0.0, 0.0)
    assert sessions["average_duration_minutes"] == 0.0
    assert _section(compliance, "Safety Compliance")["escalation_rate"] == "0.0%"  # a crisis nobody escalated
    assert compliance.summary["escalation_rate_pct"] == 0.0
    for data in (clinical, system, engagement, sessions):
        assert "_note" not in data


async def test_a_session_average_needs_an_ended_session(analytics_consumer, report_service) -> None:
    await analytics_consumer.process_event(_event("session.started"))
    summary = await _report(report_service, ReportType.SESSION_SUMMARY)
    engagement = await _report(report_service, ReportType.ENGAGEMENT_METRICS)
    overview = _section(summary, "Session Overview")
    volume = _section(engagement, "User Engagement Overview")
    assert overview["average_duration_minutes"] is None and summary.summary["avg_duration_minutes"] is None
    assert volume["avg_session_duration_minutes"] is None and engagement.summary["avg_session_minutes"] is None
    assert overview["completion_rate"] == "0.0%"  # one started, none completed: measured
    assert "average_duration_minutes: no value in this period" in overview["_note"]
    assert "avg_session_duration_minutes" in volume["_note"]


async def test_the_session_average_is_over_the_sessions_that_have_a_duration(
    analytics_consumer, report_service
) -> None:
    """Two sessions that ended after 10 and 20 minutes; one that started before the period, one still open."""
    before = datetime.now(timezone.utc) - timedelta(days=3)
    await analytics_consumer.process_event(_event("session.started", at=before))
    for seconds in (600, 1200):
        await analytics_consumer.process_event(_event("session.ended", duration_seconds=seconds))
    for sessions_started in range(4):
        engagement = await _report(report_service, ReportType.ENGAGEMENT_METRICS)
        summary = await _report(report_service, ReportType.SESSION_SUMMARY)
        assert engagement.summary["total_sessions"] == sessions_started
        assert engagement.summary["avg_session_minutes"] == 15.0
        assert summary.summary["avg_duration_minutes"] == 15.0
        await analytics_consumer.process_event(_event("session.started"))


@pytest.mark.parametrize(("report_type", "title", "rate", "in_summary"), [
    (ReportType.SESSION_SUMMARY, "Session Overview", "completion_rate", None),
    (ReportType.SAFETY_OVERVIEW, "Safety Overview", "crisis_rate", None),
    (ReportType.COMPLIANCE_AUDIT, "Safety Compliance", "escalation_rate", "escalation_rate_pct"),
    (ReportType.COMPLIANCE_AUDIT, "Regulatory Compliance Status", "escalation_protocol_adherence", None),
])
async def test_a_rate_of_nothing_has_no_value(report_service, report_type, title, rate, in_summary) -> None:
    report = await _report(report_service, report_type)
    data = _section(report, title)
    assert data[rate] is None
    assert rate in data["_note"]
    if in_summary is not None:
        assert report.summary[in_summary] is None


async def test_an_intervention_without_a_score_leaves_only_the_average_unreported(
    analytics_consumer, report_service
) -> None:
    await analytics_consumer.process_event(_event("therapy.intervention.delivered", modality="CBT"))
    data = _section(await _report(report_service, ReportType.CLINICAL_OUTCOMES), "Clinical Activity Overview")
    assert data["total_therapeutic_interventions"] == 1
    assert data["average_engagement_score"] is None
    assert "average_engagement_score" in data["_note"]
    assert "total_therapeutic_interventions" not in data["_note"]


async def test_compliance_keeps_the_note_on_external_checks(analytics_consumer, report_service) -> None:
    before = _section(await _report(report_service, ReportType.COMPLIANCE_AUDIT), "Regulatory Compliance Status")
    await analytics_consumer.process_event(_event("session.message.received"))
    after = _section(await _report(report_service, ReportType.COMPLIANCE_AUDIT), "Regulatory Compliance Status")
    assert "verified externally" in before["_note"] and "verified externally" in after["_note"]


_THROUGHPUT = "Session, Memory and Personality Event Throughput"


async def test_operational_throughput_counts_the_events_of_the_period(analytics_consumer, report_service) -> None:
    stamped = datetime.now(timezone.utc) - timedelta(days=3)
    for _ in range(4):
        await analytics_consumer.process_event(_event("session.started", at=stamped))
    for event_type in ("session.started", "memory.stored", "memory.stored", "personality.assessed",
                       "safety.assessment.completed", "therapy.session.started"):  # the last two are not in it
        await analytics_consumer.process_event(_event(event_type))
    last_hour = await _report(report_service, ReportType.OPERATIONAL_HEALTH, ReportTimeRange.for_last_hour())
    own_day = await _report(report_service, ReportType.OPERATIONAL_HEALTH, _around(stamped))
    assert _section(last_hour, _THROUGHPUT) == {"session.started": 1, "memory.stored": 2, "personality.assessed": 1}
    assert _section(own_day, _THROUGHPUT) == {"session.started": 4}


async def test_operational_throughput_is_empty_in_a_period_without_events(analytics_consumer, report_service) -> None:
    await analytics_consumer.process_event(
        _event("session.started", at=datetime.now(timezone.utc) - timedelta(days=3)))
    report = await _report(report_service, ReportType.OPERATIONAL_HEALTH, ReportTimeRange.for_last_hour())
    assert _section(report, _THROUGHPUT) == {}
