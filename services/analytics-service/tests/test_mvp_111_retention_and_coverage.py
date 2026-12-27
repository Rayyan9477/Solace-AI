"""MVP-111 / MVP-232 / MVP-233: full retention window, honest coverage, clean stop (WS-18.18)."""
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
import aggregations  # noqa: E402
import main as analytics_main  # noqa: E402
import reports  # noqa: E402
from aggregations import AggregationWindow, AnalyticsAggregator, MetricsStore  # noqa: E402
from api import router, set_dependencies  # noqa: E402
from reports import ReportPeriod, ReportService, ReportTimeRange, ReportType  # noqa: E402
from solace_security.auth import TokenType  # noqa: E402
from solace_security.middleware import AuthenticatedUser, get_current_user  # noqa: E402

LEVELS = ("LOW", "MODERATE", "HIGH", "CRITICAL")
CRISIS = "safety.crisis_events"


def _later(monkeypatch, delta: timedelta) -> None:
    """Move the store's clock forward."""

    class _Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.now(tz) + delta

    monkeypatch.setattr(aggregations, "datetime", _Clock)


NOON = datetime(2026, 3, 4, 12, 34, 30, tzinfo=timezone.utc)


def _set_clock(monkeypatch, at: datetime) -> None:
    """Stop the clock of the store and the reports at a fixed time."""

    class _Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return at

    monkeypatch.setattr(aggregations, "datetime", _Clock)
    monkeypatch.setattr(reports, "datetime", _Clock)


def _client(aggregator, report_service, consumer) -> TestClient:
    app = FastAPI()
    app.include_router(router)
    set_dependencies(aggregator, report_service, consumer)
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=str(uuid4()), token_type=TokenType.ACCESS, roles=["admin"], mfa=True)
    return TestClient(app, raise_server_exceptions=False)


async def _query(store, name, window, start, end):
    return await store.get_aggregated(name, window_type=window, start_time=start, end_time=end)


async def test_mvp_111_a_day_of_minute_events_is_fully_counted() -> None:
    store, now = MetricsStore(), datetime.now(timezone.utc)
    for minute in range(1440):
        labels = {"risk_level": LEVELS[minute % 4], "detection_layer": str(1 + (minute // 4) % 2)}
        await store.record(CRISIS, Decimal(1), timestamp=now - timedelta(minutes=minute), labels=labels)
    day = await _query(store, CRISIS, AggregationWindow.HOUR,
                       now - timedelta(hours=24, minutes=1), now + timedelta(minutes=1))
    assert sum(m.count for m in day) == 1440
    assert sum(m.count for m in day if m.labels["risk_level"] == "CRITICAL") == 360


async def test_mvp_111_retention_drops_records_older_than_configured() -> None:
    store, now = MetricsStore(retention_hours=168), datetime.now(timezone.utc)
    await store.record("m", Decimal(1), timestamp=now - timedelta(hours=169))
    assert await _query(store, "m", AggregationWindow.DAY, now - timedelta(days=30), now) == []
    assert (await store.get_statistics())["records_dropped"] == 1


async def test_mvp_111_the_whole_documented_window_is_kept() -> None:
    store, now = MetricsStore(), datetime.now(timezone.utc)
    await store.record("m", Decimal(1), timestamp=now - timedelta(hours=167))
    found = await _query(store, "m", AggregationWindow.DAY, now - timedelta(days=8), now)
    assert store.retention_hours == 168 and sum(m.count for m in found) == 1


async def test_mvp_111_stored_records_expire_and_are_counted(monkeypatch) -> None:
    store, start = MetricsStore(retention_hours=24), datetime.now(timezone.utc)
    await store.record("m", Decimal(1))
    _later(monkeypatch, timedelta(hours=26))
    assert await _query(store, "m", AggregationWindow.DAY, start - timedelta(days=2), start + timedelta(days=2)) == []
    stats = await store.get_statistics()
    assert stats["records_evicted"] == 1 and stats["buckets_by_metric"]["m"] == 0


async def test_mvp_111_old_minutes_fold_into_hours_without_double_counting(monkeypatch) -> None:
    store, now = MetricsStore(), datetime.now(timezone.utc)
    for value in (2, 7):
        await store.record("m", Decimal(value), timestamp=now, labels={"a": "x"})
    bounds = (now - timedelta(days=1), now + timedelta(days=1))
    assert sum(m.count for m in await _query(store, "m", AggregationWindow.MINUTE, *bounds)) == 2
    _later(monkeypatch, timedelta(hours=3))
    assert await _query(store, "m", AggregationWindow.MINUTE, *bounds) == []
    (hour,) = await _query(store, "m", AggregationWindow.HOUR, *bounds)
    assert (hour.count, hour.sum_value, hour.min_value, hour.max_value) == (2, 9, 2, 7)
    stats = await store.get_statistics()
    assert stats["total_records"] == 2 and stats["records_evicted"] == 0


async def test_mvp_111_the_window_cap_is_per_label_set() -> None:
    store, now = MetricsStore(max_windows_per_metric=2), datetime.now(timezone.utc)
    for level in LEVELS:
        for minute in (0, 1):
            await store.record("m", Decimal(1), timestamp=now - timedelta(minutes=minute), labels={"level": level})
    assert (await store.get_statistics())["records_evicted"] == 0


def test_mvp_111_main_passes_the_retention_setting() -> None:
    settings = analytics_main.SETTINGS.model_copy(deep=True)
    settings.metrics.default_retention_hours = 24
    aggregator, _, _ = analytics_main._create_services(settings)
    assert aggregator.store.retention_hours == 24


async def test_mvp_232_reports_state_their_in_memory_coverage(report_service, analytics_aggregator) -> None:
    week = await report_service.generate_report(ReportType.SAFETY_OVERVIEW, ReportTimeRange.for_last_week(), use_cache=False)
    assert week.summary["coverage_start"] == analytics_aggregator.store.started_at.isoformat()
    assert week.summary["coverage_complete"] is False
    since_start = ReportTimeRange(start=analytics_aggregator.store.started_at, end=datetime.now(timezone.utc),
                                  period=ReportPeriod.CUSTOM)
    for report_type in ReportType:
        covered = await report_service.generate_report(report_type, since_start, use_cache=False)
        assert covered.summary["coverage_complete"] is True, report_type


async def test_mvp_232_coverage_never_claims_more_than_retention(monkeypatch) -> None:
    store = MetricsStore()
    service = ReportService(AnalyticsAggregator(store))
    _later(monkeypatch, timedelta(days=40))
    end = datetime.now(timezone.utc) + timedelta(days=40)
    for days, complete in ((30, False), (6, True)):
        asked = ReportTimeRange(start=end - timedelta(days=days), end=end, period=ReportPeriod.CUSTOM)
        report = await service.generate_report(ReportType.SAFETY_OVERVIEW, asked, use_cache=False)
        assert report.summary["coverage_complete"] is complete, days
        assert report.summary["coverage_start"] > store.started_at.isoformat()


async def test_mvp_232_records_lost_to_the_window_cap_move_the_coverage_start(monkeypatch) -> None:
    store = MetricsStore(max_windows_per_metric=2)
    service = ReportService(AnalyticsAggregator(store))
    _later(monkeypatch, timedelta(minutes=10))
    now = datetime.now(timezone.utc) + timedelta(minutes=10)
    for minute in (2, 1, 0):
        await store.record("m", Decimal(1), timestamp=now - timedelta(minutes=minute))
    assert (await store.get_statistics())["records_evicted"] == 1
    asked = ReportTimeRange(start=store.started_at, end=now, period=ReportPeriod.CUSTOM)
    report = await service.generate_report(ReportType.SAFETY_OVERVIEW, asked, use_cache=False)
    assert report.summary["coverage_complete"] is False


async def test_mvp_232_a_late_record_refused_by_the_cap_moves_the_coverage_start(monkeypatch) -> None:
    store = MetricsStore(max_windows_per_metric=2)
    _later(monkeypatch, timedelta(minutes=10))
    now = datetime.now(timezone.utc) + timedelta(minutes=10)
    for minute in (1, 0, 2):
        await store.record("m", Decimal(1), timestamp=now - timedelta(minutes=minute))
    assert (await store.get_statistics())["records_dropped"] == 1
    assert store.coverage_start() > store.started_at


def test_mvp_232_dashboard_and_report_responses_carry_coverage(
    analytics_aggregator, report_service, analytics_consumer
) -> None:
    client = _client(analytics_aggregator, report_service, analytics_consumer)
    started = analytics_aggregator.store.started_at.isoformat()
    assert client.get("/api/v1/analytics/dashboard").json()["coverage_start"] == started
    report = client.post("/api/v1/analytics/reports/generate?report_type=safety_overview").json()
    assert report["summary"]["coverage_start"] == started and report["summary"]["coverage_complete"] is False


async def test_mvp_233_stop_cancels_the_loop_and_malformed_events_are_counted(analytics_consumer) -> None:
    await analytics_consumer.start()
    await analytics_consumer.enqueue_event({"event_type": "session.started", "metadata": {"timestamp": "not-a-time"}})
    for _ in range(50):
        if analytics_consumer.metrics.events_failed:
            break
        await asyncio.sleep(0.02)
    await analytics_consumer.stop()
    assert analytics_consumer.metrics.events_failed == 1
    assert analytics_consumer._consume_task.done()


async def test_mvp_233_stop_leaves_no_task_behind(analytics_consumer) -> None:
    before = asyncio.all_tasks()
    await analytics_consumer.start()
    await asyncio.sleep(0)
    await analytics_consumer.stop()
    assert asyncio.all_tasks() - before == set()


async def test_mvp_233_stop_mid_batch_keeps_the_events_not_yet_processed(analytics_consumer) -> None:
    entered = asyncio.Event()

    async def _slow(event) -> None:
        if not entered.is_set():
            entered.set()
            await asyncio.sleep(30)

    analytics_consumer.processor.register_handler("session.started", _slow)
    for _ in range(10):  # the fixture's batch size
        await analytics_consumer.enqueue_event({"event_type": "session.started"})
    await analytics_consumer.start()
    await asyncio.wait_for(entered.wait(), timeout=5)
    await asyncio.wait_for(analytics_consumer.stop(), timeout=5)
    # The event in the handler is lost and counted as failed; the nine behind it are processed.
    assert (analytics_consumer.metrics.events_processed, analytics_consumer.metrics.events_failed) == (9, 1)


# --- Fix round 1 ---


async def test_mvp_111_a_week_of_minutes_replayed_oldest_first_is_kept(monkeypatch) -> None:
    """One label set: only the fold into hours keeps it under the window cap."""
    _set_clock(monkeypatch, NOON)
    store = MetricsStore()
    for minute in range(10079, -1, -1):
        await store.record(CRISIS, Decimal(1), timestamp=NOON - timedelta(minutes=minute))
    stats = await store.get_statistics()
    assert (stats["records_evicted"], stats["records_dropped"]) == (0, 0)
    week = await _query(store, CRISIS, AggregationWindow.HOUR, NOON - timedelta(days=8), NOON)
    assert sum(m.count for m in week) == 10080


async def test_mvp_111_a_day_of_live_minutes_is_kept_without_any_query(monkeypatch) -> None:
    """The write path itself must fold: no dashboard is open to do it."""
    _set_clock(monkeypatch, NOON)
    store = MetricsStore()
    for minute in range(1440):
        _set_clock(monkeypatch, NOON + timedelta(minutes=minute))
        await store.record(CRISIS, Decimal(1))
    stats = await store.get_statistics()
    assert (stats["records_evicted"], stats["records_dropped"]) == (0, 0)
    day = await _query(store, CRISIS, AggregationWindow.HOUR, NOON, NOON + timedelta(days=1))
    assert sum(m.count for m in day) == 1440


@pytest.mark.parametrize("retention", [1, 2, 3, 24])
async def test_mvp_232_everything_since_the_coverage_start_is_held(monkeypatch, retention) -> None:
    start = NOON - timedelta(hours=30)
    _set_clock(monkeypatch, start)
    store = MetricsStore(retention_hours=retention)
    given = [start + timedelta(minutes=minute) for minute in range(30 * 60 + 1)]
    for at in given:
        _set_clock(monkeypatch, at)
        await store.record("m", Decimal(1))
    coverage = store.coverage_start()
    assert coverage <= NOON - timedelta(hours=retention)
    held = await _query(store, "m", AggregationWindow.HOUR, coverage, NOON + timedelta(minutes=1))
    assert sum(m.count for m in held) == sum(at >= coverage for at in given)
    everything = await _query(store, "m", AggregationWindow.HOUR, start, NOON + timedelta(minutes=1))
    assert everything == held  # and nothing older is left over


async def test_mvp_232_expiry_after_a_quiet_time_stops_at_the_coverage_start(monkeypatch) -> None:
    """The first look at a metric in an hour comes at minute 34: the 11:00 hour is still covered."""
    store = MetricsStore(retention_hours=1)
    store.started_at = store._capped_until = NOON - timedelta(days=1)
    for minute in range(60):
        _set_clock(monkeypatch, datetime(2026, 3, 4, 11, minute, tzinfo=timezone.utc))
        await store.record("m", Decimal(1))
    _set_clock(monkeypatch, NOON)
    held = await _query(store, "m", AggregationWindow.HOUR, store.coverage_start(), NOON)
    assert store.coverage_start().hour == 11 and sum(m.count for m in held) == 60


async def test_mvp_232_a_late_record_is_kept_exactly_when_coverage_includes_it(monkeypatch) -> None:
    _set_clock(monkeypatch, NOON - timedelta(days=30))
    store = MetricsStore()
    _set_clock(monkeypatch, NOON)
    coverage = store.coverage_start()
    assert coverage == datetime(2026, 2, 25, 12, tzinfo=timezone.utc)
    await store.record("m", Decimal(1), timestamp=coverage)
    assert (await store.get_statistics())["records_dropped"] == 0
    await store.record("m", Decimal(1), timestamp=coverage - timedelta(microseconds=1))
    assert (await store.get_statistics())["records_dropped"] == 1


async def test_mvp_232_the_weekly_report_is_complete_after_a_week_of_uptime(monkeypatch) -> None:
    _set_clock(monkeypatch, NOON - timedelta(days=30))
    service = ReportService(AnalyticsAggregator(MetricsStore()))
    _set_clock(monkeypatch, NOON)
    week = ReportTimeRange.for_last_week()
    _set_clock(monkeypatch, NOON + timedelta(seconds=5))  # generation starts after the range was built
    report = await service.generate_report(ReportType.SAFETY_OVERVIEW, week, use_cache=False)
    assert report.summary["coverage_complete"] is True


async def test_mvp_111_a_new_window_does_not_walk_the_other_label_sets(monkeypatch) -> None:
    class _NoWalk(dict):
        def _walked(self, *_):
            raise AssertionError("a new window walked every bucket of the metric")

        __iter__ = keys = values = items = _walked

    _set_clock(monkeypatch, NOON)
    store = MetricsStore(max_windows_per_metric=3)
    for minute in (3, 2, 1):
        for technique in ("a", "b"):
            await store.record("m", Decimal(1), timestamp=NOON - timedelta(minutes=minute), labels={"t": technique})
    store._buckets["m"] = _NoWalk(store._buckets["m"])
    await store.record("m", Decimal(1), labels={"t": "a"})  # also over the cap of its own set
    assert len(store._buckets["m"]) == 6 and store._stats["records_evicted"] == 1


async def test_mvp_111_label_sets_over_the_limit_are_counted_together(monkeypatch) -> None:
    _set_clock(monkeypatch, NOON)
    store = MetricsStore(max_label_sets_per_metric=3)
    for number in range(10):
        await store.record("m", Decimal(1), labels={"modality": "CBT", "technique": f"t{number}"})
    await store.record("m", Decimal(1), labels={"modality": "CBT", "technique": "t0"})
    found = await _query(store, "m", AggregationWindow.HOUR, NOON - timedelta(hours=1), NOON)
    assert {m.labels["technique"]: m.count for m in found} == {"t0": 2, "t1": 1, "t2": 1, "other": 7}
    assert {m.labels["modality"] for m in found} == {"CBT", "other"}
    stats = await store.get_statistics()
    assert (stats["records_relabelled"], stats["total_records"], stats["records_evicted"]) == (7, 11, 0)


async def test_mvp_111_an_expired_label_set_gives_its_place_back(monkeypatch) -> None:
    _set_clock(monkeypatch, NOON)
    store = MetricsStore(retention_hours=24, max_label_sets_per_metric=1)
    await store.record("m", Decimal(1), labels={"t": "old"})
    _set_clock(monkeypatch, NOON + timedelta(hours=30))
    await store.record("m", Decimal(1), labels={"t": "new"})
    assert (await store.get_statistics())["records_relabelled"] == 0


async def _day_with_an_event_every_minute(monkeypatch, retention: int = 168) -> tuple[ReportService, list[datetime]]:
    _set_clock(monkeypatch, NOON - timedelta(days=30))
    store = MetricsStore(retention_hours=retention)
    _set_clock(monkeypatch, NOON)
    given = [NOON - timedelta(minutes=minute) for minute in range(24 * 60, -1, -1)]
    for at in given:
        await store.record(CRISIS, Decimal(1), timestamp=at)
    return ReportService(AnalyticsAggregator(store)), given


@pytest.mark.parametrize(("start", "end", "counted_from", "counted_to"), [
    ((3, 20, 0), (3, 20, 30), (3, 20, 0), (3, 21, 0)),  # old edges: whole hours
    ((3, 20, 30), (3, 21, 0), (3, 20, 0), (3, 21, 0)),
    ((3, 20, 30), (4, 11, 10), (3, 20, 0), (4, 11, 10)),
    ((4, 10, 5), (4, 11, 10), (4, 10, 5), (4, 11, 10)),  # recent edges: to the minute
    ((4, 10, 35), (4, 12, 0), (4, 10, 35), (4, 12, 0)),  # inside the hour that ended two hours ago
    ((4, 9, 59), (4, 10, 0), (4, 9, 0), (4, 10, 0)),
])
async def test_mvp_232_a_report_states_the_period_that_it_counted(
    monkeypatch, start, end, counted_from, counted_to
) -> None:
    service, given = await _day_with_an_event_every_minute(monkeypatch)
    asked = ReportTimeRange(start=datetime(2026, 3, *start, tzinfo=timezone.utc),
                            end=datetime(2026, 3, *end, tzinfo=timezone.utc), period=ReportPeriod.CUSTOM)
    summary = (await service.generate_report(ReportType.COMPLIANCE_AUDIT, asked, use_cache=False)).summary
    first, last = (datetime.fromisoformat(summary[key]) for key in ("counted_from", "counted_to"))
    assert first == datetime(2026, 3, *counted_from, tzinfo=timezone.utc)
    assert last == datetime(2026, 3, *counted_to, tzinfo=timezone.utc)
    assert summary["total_crisis_detections"] == sum(first <= at < last for at in given)


async def test_mvp_232_the_counted_period_does_not_reach_into_the_future(monkeypatch) -> None:
    service, _ = await _day_with_an_event_every_minute(monkeypatch)
    for end in (NOON, datetime.max.replace(tzinfo=timezone.utc)):
        asked = ReportTimeRange(start=NOON - timedelta(hours=1), end=end, period=ReportPeriod.CUSTOM)
        summary = (await service.generate_report(ReportType.SAFETY_OVERVIEW, asked, use_cache=False)).summary
        assert summary["counted_to"] == NOON.isoformat()


async def test_mvp_232_a_metric_query_states_its_coverage(monkeypatch, analytics_consumer) -> None:
    service, _ = await _day_with_an_event_every_minute(monkeypatch)
    client = _client(service._aggregator, service, analytics_consumer)
    asked = {"metric_name": CRISIS, "start_time": (NOON - timedelta(hours=24)).isoformat(), "end_time": NOON.isoformat()}
    answers = {window: client.post("/api/v1/analytics/metrics/query", json={**asked, "window": window}).json()
               for window in ("minute", "hour", "day")}
    # The minutes older than about two hours are kept as hours, so a minute query cannot show them.
    covered = {window: datetime.fromisoformat(body["coverage_start"]) for window, body in answers.items()}
    retained = datetime(2026, 2, 25, 12, tzinfo=timezone.utc)
    assert covered == {"minute": datetime(2026, 3, 4, 10, tzinfo=timezone.utc), "hour": retained, "day": retained}
    assert datetime.fromisoformat(answers["minute"]["metrics"][0]["window_start"]) == covered["minute"]
    for window in ("hour", "day"):
        assert datetime.fromisoformat(answers[window]["counted_from"]) == datetime(2026, 3, 3, 12, tzinfo=timezone.utc)
        assert datetime.fromisoformat(answers[window]["counted_to"]) == NOON
    assert datetime.fromisoformat(answers["minute"]["counted_from"]) == covered["minute"]
    assert datetime.fromisoformat(answers["minute"]["counted_to"]) == NOON


@pytest.mark.parametrize(("retention", "window", "start", "end", "counted_from", "counted_to"), [
    (168, "minute", (4, 0, 34), (4, 4, 34), (4, 10, 0), (4, 10, 0)),  # wholly kept as hours: nothing was read
    (168, "minute", (4, 9, 30), (4, 10, 0), (4, 10, 0), (4, 10, 0)),
    (168, "minute", (4, 9, 30), (4, 11, 10), (4, 10, 0), (4, 11, 10)),
    (168, "minute", (4, 10, 5), (4, 11, 10), (4, 10, 5), (4, 11, 10)),
    (168, "hour", (4, 0, 34), (4, 4, 34), (4, 0, 0), (4, 5, 0)),
    (168, "day", (4, 0, 34), (4, 4, 34), (4, 0, 0), (4, 5, 0)),
    (3, "hour", (4, 0, 34), (4, 4, 34), (4, 9, 0), (4, 9, 0)),  # wholly past the retention
    (3, "day", (4, 0, 34), (4, 9, 30), (4, 9, 0), (4, 10, 0)),
    (1, "minute", (4, 10, 5), (4, 11, 10), (4, 11, 0), (4, 11, 10)),  # retention shorter than the minute limit
    (168, "hour", (4, 11, 10), (4, 10, 20), (4, 11, 10), (4, 11, 10)),  # ends before it starts
])
async def test_mvp_232_a_metric_query_states_only_the_windows_that_it_read(
    monkeypatch, analytics_consumer, retention, window, start, end, counted_from, counted_to
) -> None:
    service, given = await _day_with_an_event_every_minute(monkeypatch, retention)
    body = _client(service._aggregator, service, analytics_consumer).post("/api/v1/analytics/metrics/query", json={
        "metric_name": CRISIS, "window": window,
        "start_time": datetime(2026, 3, *start, tzinfo=timezone.utc).isoformat(),
        "end_time": datetime(2026, 3, *end, tzinfo=timezone.utc).isoformat()}).json()
    first, last = (datetime.fromisoformat(body[key]) for key in ("counted_from", "counted_to"))
    assert first == datetime(2026, 3, *counted_from, tzinfo=timezone.utc)
    assert last == datetime(2026, 3, *counted_to, tzinfo=timezone.utc)
    assert sum(m["count"] for m in body["metrics"]) == sum(first <= at < last for at in given)


@pytest.mark.parametrize("window", list(AggregationWindow))
async def test_mvp_232_a_range_in_the_future_counts_no_period(monkeypatch, window) -> None:
    service, _ = await _day_with_an_event_every_minute(monkeypatch)
    store, start, end = service._aggregator.store, NOON + timedelta(hours=1), NOON + timedelta(hours=2)
    assert await _query(store, CRISIS, window, start, end) == []
    assert store.counted_period(start, end, window) == (NOON, NOON)
    # The minute that is now running is read by a range that begins later in it.
    start = NOON + timedelta(seconds=15)
    assert sum(m.count for m in await _query(store, CRISIS, window, start, end)) == 1
    assert store.counted_period(start, end, window) == (NOON.replace(second=0), NOON)


async def test_mvp_232_a_report_does_not_count_time_past_the_retention(monkeypatch) -> None:
    service, _ = await _day_with_an_event_every_minute(monkeypatch, retention=3)
    asked = ReportTimeRange(start=NOON - timedelta(hours=24), end=NOON, period=ReportPeriod.CUSTOM)
    summary = (await service.generate_report(ReportType.COMPLIANCE_AUDIT, asked, use_cache=False)).summary
    assert summary["counted_from"] == datetime(2026, 3, 4, 9, tzinfo=timezone.utc).isoformat()
    assert summary["coverage_complete"] is False


@pytest.mark.parametrize("edge", ["0001-01-01T00:00:00Z", "9999-12-31T23:59:59Z"])
def test_mvp_232_a_metric_query_accepts_the_ends_of_the_calendar(
    analytics_aggregator, report_service, analytics_consumer, edge
) -> None:
    client = _client(analytics_aggregator, report_service, analytics_consumer)
    for name in ("start_time", "end_time"):
        body = client.post("/api/v1/analytics/metrics/query", json={"metric_name": "m", name: edge})
        assert body.status_code == 200 and body.json()["metrics"] == []


async def test_mvp_232_the_dashboard_states_where_its_crisis_count_starts(monkeypatch, analytics_consumer) -> None:
    service, given = await _day_with_an_event_every_minute(monkeypatch)
    body = _client(service._aggregator, service, analytics_consumer).get("/api/v1/analytics/dashboard").json()
    first = datetime.fromisoformat(body["crisis_events_counted_from"])
    assert first == datetime(2026, 3, 3, 12, tzinfo=timezone.utc)
    assert body["crisis_events_last_24h"] == sum(at >= first for at in given)
