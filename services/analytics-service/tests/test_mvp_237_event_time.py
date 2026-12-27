"""MVP-237 / MVP-241: event-time bucketing and UTC-normalised queries (WS-18.11)."""
from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from aggregations import AggregationWindow, MetricsStore  # noqa: E402
from api import MetricQueryRequest, TimeRangeRequest, router, set_dependencies  # noqa: E402
from consumer import AnalyticsEvent  # noqa: E402
from reports import ReportTimeRange  # noqa: E402
from solace_security.auth import TokenType  # noqa: E402
from solace_security.middleware import AuthenticatedUser, get_current_user  # noqa: E402

IST = timezone(timedelta(hours=5, minutes=30))


@pytest.fixture
def metrics_store() -> MetricsStore:
    """Minute buckets kept for the whole retention: these tests read the minute of an old event."""
    return MetricsStore(max_windows_per_metric=100, minute_resolution_hours=168)


def _raw(event_type: str, stamp: str, **payload) -> dict:
    return {"event_type": event_type, "user_id": str(uuid4()), "session_id": str(uuid4()),
            "metadata": {"event_id": str(uuid4()), "timestamp": stamp, "correlation_id": str(uuid4()),
                         "source_service": "test-service"},
            **payload}


def _crisis(at: datetime) -> dict:
    return _raw("safety.crisis.detected", at.isoformat(), crisis_level="HIGH", detection_layer=1)


def _client(analytics_aggregator, report_service, analytics_consumer) -> TestClient:
    app = FastAPI()
    app.include_router(router)
    set_dependencies(analytics_aggregator, report_service, analytics_consumer)
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=str(uuid4()), token_type=TokenType.ACCESS, roles=["admin"], mfa=True)
    return TestClient(app, raise_server_exceptions=False)


async def _windows(store, name: str, start: datetime, end: datetime) -> list:
    return await store.get_aggregated(name, window_type=AggregationWindow.MINUTE, start_time=start, end_time=end)


async def test_mvp_237_event_lands_in_the_bucket_of_its_own_time(analytics_consumer, analytics_aggregator) -> None:
    stamped = datetime.now(timezone.utc) - timedelta(days=3)
    assert await analytics_consumer.process_event(_crisis(stamped)) is True
    store, now = analytics_aggregator.store, datetime.now(timezone.utc)
    recent = await store.get_aggregated("safety.crisis_events", window_type=AggregationWindow.HOUR,
                                        start_time=now - timedelta(hours=1), end_time=now)
    then = await store.get_aggregated("safety.crisis_events", window_type=AggregationWindow.HOUR,
                                      start_time=stamped - timedelta(minutes=5), end_time=stamped + timedelta(minutes=5))
    assert recent == [] and sum(m.count for m in then) == 1


@pytest.mark.parametrize(("event_type", "payload", "metrics"), [
    ("session.ended", {"duration_seconds": 60, "generation_time_ms": 5},
     ["events.session.ended", "session.duration_ms", "response.generation_time_ms"]),
    ("safety.assessment.completed", {"risk_level": "LOW"}, ["safety.assessments"]),
    ("safety.escalation.triggered", {"priority": "high"}, ["safety.escalations"]),
    ("safety.crisis.detected", {"crisis_level": "HIGH"}, ["safety.crisis_events"]),
    ("therapy.intervention.delivered", {"modality": "CBT", "user_engagement_score": "0.5"},
     ["therapy.interventions", "therapy.engagement_score"]),
    ("diagnosis.completed", {"stepped_care_level": 2},
     ["diagnosis.assessments", "diagnosis.stepped_care_level"]),
    ("memory.stored", {}, ["events.memory.stored"]),
    ("personality.assessed", {}, ["events.personality.assessed"]),
])
async def test_mvp_237_every_category_records_at_event_time(
    analytics_consumer, analytics_aggregator, event_type, payload, metrics
) -> None:
    stamped = datetime.now(timezone.utc) - timedelta(days=3)
    assert await analytics_consumer.process_event(_raw(event_type, stamped.isoformat(), **payload)) is True
    for name in metrics:
        found = await _windows(analytics_aggregator.store, name, stamped - timedelta(days=1),
                               datetime.now(timezone.utc) + timedelta(minutes=1))
        assert [m.window_start for m in found] == [stamped.replace(second=0, microsecond=0)], name


async def test_mvp_237_back_dated_record_beyond_the_cap_is_dropped_not_crashed() -> None:
    store = MetricsStore(max_windows_per_metric=100)
    now = datetime.now(timezone.utc)
    for minute in range(100):
        await store.record("m", Decimal(1), timestamp=now - timedelta(minutes=minute))
    await store.record("m", Decimal(1), timestamp=now - timedelta(days=1))
    stats = await store.get_statistics()
    assert stats["records_dropped"] == 1
    assert stats["total_records"] == 100 and stats["buckets_by_metric"]["m"] == 100


@pytest.mark.parametrize(("minutes", "evicted", "dropped"), [
    (range(8, 0, -1), 5, 0),  # oldest first, as Kafka replays a partition: older windows leave with their records
    (range(1, 9), 0, 5),  # newest first: the late records themselves are refused
])
async def test_mvp_237_every_record_that_leaves_the_store_is_counted(minutes, evicted, dropped) -> None:
    store = MetricsStore(max_windows_per_metric=3)
    now = datetime.now(timezone.utc)
    for minute in minutes:
        await store.record("m", Decimal(1), timestamp=now - timedelta(minutes=minute))
    stats = await store.get_statistics()
    kept = sum(m.count for m in await _windows(store, "m", now - timedelta(hours=1), now))
    assert kept == 3
    assert (stats["records_evicted"], stats["records_dropped"]) == (evicted, dropped)
    assert stats["total_records"] - stats["records_evicted"] == kept


async def test_mvp_237_eviction_counts_the_records_and_not_the_buckets() -> None:
    store = MetricsStore(max_windows_per_metric=2)
    assert (await store.get_statistics())["records_evicted"] == 0
    now = datetime.now(timezone.utc)
    for _ in range(10):
        await store.record("m", Decimal(1), timestamp=now - timedelta(minutes=5), labels={"level": "HIGH"})
    for minute in (1, 0):  # the cap is per label set (WS-18.18): the same set fills it
        await store.record("m", Decimal(1), timestamp=now - timedelta(minutes=minute), labels={"level": "HIGH"})
    stats = await store.get_statistics()
    assert stats["total_records"] == 12 and stats["records_evicted"] == 10 and stats["records_dropped"] == 0


@pytest.mark.parametrize("ahead", [timedelta(minutes=6), timedelta(days=365)])
async def test_mvp_237_far_future_time_is_read_as_now(ahead) -> None:
    store = MetricsStore(max_windows_per_metric=1)
    before = datetime.now(timezone.utc)
    await store.record("m", Decimal(1), timestamp=before + ahead)
    after = datetime.now(timezone.utc)
    found = await _windows(store, "m", before - timedelta(minutes=1), after + timedelta(minutes=1))
    assert sum(m.count for m in found) == 1
    assert found[0].window_start <= after
    assert (await store.get_statistics())["records_clamped"] == 1


async def test_mvp_237_small_clock_skew_is_visible_at_once_and_not_counted() -> None:
    store = MetricsStore()
    await store.record("m", Decimal(1), timestamp=datetime.now(timezone.utc) + timedelta(minutes=4))
    now = datetime.now(timezone.utc)
    assert sum(m.count for m in await _windows(store, "m", now - timedelta(hours=1), now)) == 1
    assert (await store.get_statistics())["records_clamped"] == 0


async def test_mvp_241_other_zones_are_converted_before_bucketing() -> None:
    store = MetricsStore()
    at = (datetime.now(timezone.utc) - timedelta(days=2)).replace(hour=10, minute=15)
    await store.record("m", Decimal(1), timestamp=at.astimezone(IST), window_type=AggregationWindow.HOUR)
    found = await store.get_aggregated("m", window_type=AggregationWindow.HOUR,
                                       start_time=(at - timedelta(hours=1)).astimezone(IST),
                                       end_time=(at + timedelta(hours=1)).replace(tzinfo=None))
    assert [m.window_start for m in found] == [at.replace(minute=0, second=0, microsecond=0)]
    assert found[0].window_start.utcoffset() == timedelta(0)


async def test_mvp_241_the_store_reads_naive_times_as_utc() -> None:
    store = MetricsStore(minute_resolution_hours=168)
    at = (datetime.now(timezone.utc) - timedelta(days=2)).replace(hour=10, minute=15, second=0, microsecond=0)
    naive = at.replace(tzinfo=None)
    await store.record("m", Decimal(1), timestamp=naive)
    found = await _windows(store, "m", naive - timedelta(minutes=1), naive + timedelta(minutes=1))
    assert [m.window_start for m in found] == [at]
    assert found[0].window_start.utcoffset() == timedelta(0)
    assert await _windows(store, "m", naive + timedelta(minutes=1), naive + timedelta(hours=1)) == []


@pytest.mark.parametrize("stamp", ["2026-01-02T10:15:00", "2026-01-02T15:45:00+05:30", "2026-01-02T10:15:00Z"])
def test_mvp_241_event_timestamps_are_read_as_utc(stamp) -> None:
    event = AnalyticsEvent.from_raw(_raw("session.started", stamp))
    assert event.timestamp == datetime(2026, 1, 2, 10, 15, tzinfo=timezone.utc)
    assert event.timestamp.utcoffset() == timedelta(0)


@pytest.mark.parametrize("stamp", ["0001-01-01T00:00:00+05:30", "9999-12-31T23:59:59.999999-05:00",
                                   "9999-12-31T23:59:59.999999+00:00"])
async def test_mvp_241_extreme_event_times_do_not_overflow(analytics_consumer, stamp) -> None:
    assert await analytics_consumer.process_event(_raw("session.started", stamp)) is True


@pytest.mark.parametrize("given", [datetime(2026, 1, 2, 10, 15), datetime(2026, 1, 2, 15, 45, tzinfo=IST)])
def test_mvp_241_request_and_report_models_hold_utc(given) -> None:
    expected = datetime(2026, 1, 2, 10, 15, tzinfo=timezone.utc)
    query = MetricQueryRequest(metric_name="m", start_time=given, end_time=given)
    ranged = TimeRangeRequest(start_time=given, end_time=given)
    custom = ReportTimeRange.custom(given, given)
    for value in (query.start_time, query.end_time, ranged.start_time, ranged.end_time, custom.start, custom.end):
        assert value == expected and value.utcoffset() == timedelta(0)


def test_mvp_241_naive_query_times_are_utc(analytics_aggregator, report_service, analytics_consumer) -> None:
    client = _client(analytics_aggregator, report_service, analytics_consumer)
    asyncio.run(analytics_consumer.process_event(_crisis(datetime.now(timezone.utc))))
    naive_start = (datetime.now(timezone.utc) - timedelta(hours=2)).replace(tzinfo=None).isoformat()
    query = client.post("/api/v1/analytics/metrics/query",
                        json={"metric_name": "safety.crisis_events", "window": "hour", "start_time": naive_start})
    assert query.status_code == 200 and query.json()["total"] == 1
    report = client.post(f"/api/v1/analytics/reports/generate?report_type=safety_overview&start_time={naive_start}")
    assert report.status_code == 200
    assert report.json()["time_range_start"].startswith(naive_start)
    assert report.json()["time_range_start"].endswith(("Z", "+00:00"))
