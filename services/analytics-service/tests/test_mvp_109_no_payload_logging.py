"""MVP-109: analytics never logs payload values (WS-18.13)."""
from __future__ import annotations

import asyncio
import re
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import aggregations as aggregations_module
import api as api_module
import consumer as consumer_module
import repository as repository_module
from consumer import AnalyticsEvent

from solace_events.errors import NonRetryableEventError
from solace_security.middleware import (
    AuthenticatedService,
    AuthenticatedUser,
    get_current_service,
    get_current_user,
)

PHRASE = "synthetic disclosure phrase alpha"
CONDITION = "synthetic condition beta"
ADDRESS = "jane.doe@example.com"
NIL = str(UUID(int=0))
SRC = Path(__file__).parent.parent / "src"


class _RecordingLogger:
    def __init__(self) -> None:
        self.entries: list[tuple[str, str, dict]] = []

    def _add(self, level, event, **kwargs):
        self.entries.append((level, event, kwargs))

    def debug(self, event, **kwargs): self._add("debug", event, **kwargs)
    def info(self, event, **kwargs): self._add("info", event, **kwargs)
    def warning(self, event, **kwargs): self._add("warning", event, **kwargs)
    def error(self, event, **kwargs): self._add("error", event, **kwargs)

    def lines(self, name: str) -> list[dict]:
        return [kw for _, event, kw in self.entries if event == name]


def _record(monkeypatch, module) -> _RecordingLogger:
    recorder = _RecordingLogger()
    monkeypatch.setattr(module, "logger", recorder)
    return recorder


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _crisis(event_type: str = "safety.crisis.detected", event_id: str | None = None, **extra) -> dict:
    return {"event_type": event_type, "user_id": str(uuid4()),
            "metadata": {"event_id": event_id or str(uuid4()), "timestamp": _now()},
            "crisis_level": "CRITICAL", "trigger_indicators": [PHRASE], "detection_layer": 1,
            "primary_hypothesis": {"condition_name": CONDITION}, **extra}


def _fail_with_phrase(monkeypatch, aggregator, method: str = "track_crisis_event") -> None:
    async def _boom(*args, **kwargs):
        raise RuntimeError(f"failed while handling {PHRASE}")

    monkeypatch.setattr(aggregator, method, _boom)


def _assert_clean(recorder: _RecordingLogger) -> None:
    text = repr(recorder.entries)
    for value in (PHRASE, CONDITION, "jane.doe"):
        assert value not in text


async def test_mvp_109_processing_failure_logs_no_payload(monkeypatch, analytics_consumer,
                                                          analytics_aggregator) -> None:
    recorder = _record(monkeypatch, consumer_module)
    _fail_with_phrase(monkeypatch, analytics_aggregator)
    event = _crisis()
    assert await analytics_consumer.process_event(event) is False
    _assert_clean(recorder)
    assert recorder.lines("event_processing_failed") == [
        {"event_type": "safety.crisis.detected", "event_id": event["metadata"]["event_id"],
         "error_type": "RuntimeError"}]


def test_mvp_109_invalid_identifier_warning_omits_the_value(monkeypatch) -> None:
    recorder = _record(monkeypatch, consumer_module)
    AnalyticsEvent.from_raw({"event_type": "session.started", "user_id": ADDRESS,
                             "metadata": {"timestamp": _now()}})
    assert "jane.doe" not in repr(recorder.entries)
    assert {"field": "user_id"} in recorder.lines("invalid_uuid_in_event")


async def test_mvp_109_raw_event_type_and_event_id_are_not_logged(monkeypatch, analytics_consumer) -> None:
    recorder = _record(monkeypatch, consumer_module)
    bad = _crisis(event_type=f"safety.{ADDRESS}", event_id=ADDRESS)
    bad["metadata"]["timestamp"] = PHRASE  # the parse error quotes it
    assert await analytics_consumer.process_event(bad) is False
    _assert_clean(recorder)
    assert recorder.lines("event_processing_failed") == [
        {"event_type": "unregistered", "event_id": NIL, "error_type": "ValueError"}]


async def test_mvp_109_an_event_that_is_not_a_mapping_is_still_reported(monkeypatch, analytics_consumer) -> None:
    recorder = _record(monkeypatch, consumer_module)
    assert await analytics_consumer.process_event([PHRASE]) is False
    _assert_clean(recorder)
    assert recorder.lines("event_processing_failed") == [
        {"event_type": "unregistered", "event_id": NIL, "error_type": "AttributeError"}]


@pytest.mark.parametrize("event_type", [
    f"safety.{ADDRESS}", f"system.{ADDRESS}", f"other.{ADDRESS}",
])
async def test_mvp_109_debug_lines_carry_no_free_text(monkeypatch, analytics_consumer, event_type) -> None:
    recorder = _record(monkeypatch, consumer_module)
    event = _crisis(event_type=event_type)
    event["metadata"]["source_service"] = ADDRESS
    assert await analytics_consumer.process_event(event) is True
    _assert_clean(recorder)
    assert recorder.lines("event_processed")[0]["event_type"] == "unregistered"


async def test_mvp_109_handle_event_failure_logs_no_payload(monkeypatch, analytics_consumer,
                                                            analytics_aggregator) -> None:
    recorder = _record(monkeypatch, consumer_module)
    _fail_with_phrase(monkeypatch, analytics_aggregator)
    data, event_id = _crisis(), uuid4()
    event = SimpleNamespace(event_type="safety.crisis.detected", metadata=SimpleNamespace(event_id=event_id),
                            to_dict=lambda: data)
    with pytest.raises(RuntimeError):
        await analytics_consumer.handle_event(event)
    _assert_clean(recorder)
    assert recorder.lines("event_processing_failed") == [
        {"event_type": "safety.crisis.detected", "event_id": str(event_id), "error_type": "RuntimeError"}]


async def test_mvp_109_handle_event_unparsable_payload(monkeypatch, analytics_consumer) -> None:
    recorder = _record(monkeypatch, consumer_module)
    data = _crisis()
    data["metadata"]["timestamp"] = PHRASE
    event = SimpleNamespace(event_type=f"safety.{ADDRESS}", metadata=SimpleNamespace(event_id=ADDRESS),
                            to_dict=lambda: data)
    with pytest.raises(NonRetryableEventError) as raised:
        await analytics_consumer.handle_event(event)
    assert str(raised.value) == "event could not be normalised for analytics"
    _assert_clean(recorder)
    assert recorder.lines("event_processing_failed") == [
        {"event_type": "unregistered", "event_id": NIL, "error_type": "ValueError"}]


async def test_mvp_109_batch_failure_logs_the_error_type_only(monkeypatch, analytics_consumer,
                                                              analytics_aggregator) -> None:
    recorder = _record(monkeypatch, consumer_module)
    _fail_with_phrase(monkeypatch, analytics_aggregator)
    analytics_consumer._batch.append(AnalyticsEvent.from_raw(_crisis()))
    await analytics_consumer._process_batch()
    _assert_clean(recorder)
    assert recorder.lines("batch_event_failed") == [{"error_type": "RuntimeError"}]


async def test_mvp_109_consume_loop_failure_logs_the_error_type_only(monkeypatch, analytics_consumer) -> None:
    recorder = _record(monkeypatch, consumer_module)
    bad = _crisis()
    bad["metadata"]["timestamp"] = PHRASE
    await analytics_consumer.enqueue_event(bad)
    await analytics_consumer.start()
    try:
        async with asyncio.timeout(5):
            while not recorder.lines("consume_loop_error"):
                await asyncio.sleep(0.01)
    finally:
        analytics_consumer._consume_task.cancel()
        await analytics_consumer.stop()
    _assert_clean(recorder)
    assert recorder.lines("consume_loop_error") == [{"error_type": "ValueError"}]


def _client(aggregator, report_service, consumer) -> TestClient:
    app = FastAPI()
    app.include_router(api_module.router)
    api_module.set_dependencies(aggregator, report_service, consumer)
    app.dependency_overrides[get_current_service] = lambda: AuthenticatedService(
        service_name="synthetic-service", permissions=["service:write:analytics"])
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=str(uuid4()), token_type="access", roles=["admin"], mfa=True, permissions=[])
    return TestClient(app)


@pytest.mark.parametrize("prefix", ["session", "memory", "personality", "diagnosis", "safety", "therapy", "system"])
@pytest.mark.parametrize("accepted", [True, False])
def test_mvp_109_ingest_lines_carry_no_free_text_event_type(monkeypatch, analytics_aggregator, report_service,
                                                            analytics_consumer, accepted, prefix) -> None:
    """A dotted lowercase name passes validation and can still spell a person's name."""
    recorder = _record(monkeypatch, api_module)
    inner = [_record(monkeypatch, module) for module in (aggregations_module, consumer_module)]
    client = _client(analytics_aggregator, report_service, analytics_consumer)
    payload = {"duration_seconds": 5} if accepted else {"detection_layer": 99}
    response = client.post("/api/v1/analytics/events/ingest", json={
        "event_type": f"{prefix}.jane_doe", "user_id": str(uuid4()), "payload": payload})
    assert response.json()["accepted"] is accepted
    for log in (recorder, *inner):
        assert "jane_doe" not in repr(log.entries)
    name = "event_ingested" if accepted else "event_ingest_failed"
    assert recorder.lines(name)[0]["event_type"] == "unregistered"


@pytest.mark.parametrize(("prefix", "metric"), [
    ("session", "events.unregistered"), ("memory", "events.unregistered"),
    ("personality", "events.unregistered"), ("diagnosis", "diagnosis.assessments"),
])
def test_mvp_109_staff_reads_show_no_free_text_event_type(analytics_aggregator, report_service, analytics_consumer,
                                                          prefix, metric) -> None:
    """The type is also a metric name, a label and a dashboard key: the event is counted, its text is not kept."""
    client = _client(analytics_aggregator, report_service, analytics_consumer)
    base = "/api/v1/analytics"
    assert client.post(f"{base}/events/ingest", json={
        "event_type": f"{prefix}.jane_doe", "user_id": str(uuid4()),
        "payload": {"duration_seconds": 5}}).json()["accepted"] is True
    names = client.get(f"{base}/metrics/names").json()
    assert metric in names
    answers = [client.get(f"{base}/{path}") for path in ("metrics/names", "dashboard", "stats", "consumer/stats")]
    answers += [client.post(f"{base}/metrics/query", json={"metric_name": name}) for name in names]
    for answer in answers:
        assert answer.status_code == 200
        assert "jane_doe" not in answer.text
    assert sum(m["count"] for m in client.post(
        f"{base}/metrics/query", json={"metric_name": metric}).json()["metrics"]) == 1


@pytest.mark.parametrize("prefix", ["session", "memory", "personality", "diagnosis"])
async def test_mvp_109_metric_warnings_carry_no_free_text_event_type(monkeypatch, prefix) -> None:
    recorder = _record(monkeypatch, aggregations_module)
    store = aggregations_module.MetricsStore(max_windows_per_metric=1)
    consumer = consumer_module.AnalyticsConsumer(aggregations_module.AnalyticsAggregator(store))
    for offset in (timedelta(days=1), timedelta(days=-1)):  # one in the future, one older than the only window
        event = _crisis(event_type=f"{prefix}.{ADDRESS}")
        event["metadata"]["timestamp"] = (datetime.now(UTC) + offset).isoformat()
        assert await consumer.process_event(event) is True
    assert recorder.lines("metric_time_in_future") and recorder.lines("metric_record_dropped")
    _assert_clean(recorder)
    assert "jane.doe" not in repr(store._buckets)


async def test_mvp_109_a_registered_type_keeps_its_name_in_the_counters(analytics_consumer,
                                                                        analytics_aggregator) -> None:
    types = ("session.started", "memory.stored", "personality.assessed", "diagnosis.completed")
    for event_type in types:
        assert await analytics_consumer.process_event(_crisis(event_type=event_type)) is True
    assert await analytics_aggregator.get_event_summary() == dict.fromkeys(types[:3], 1)
    counted = await analytics_aggregator.store.get_aggregated("diagnosis.assessments")
    assert [m.labels["assessment_type"] for m in counted] == ["diagnosis.completed"]


@pytest.mark.parametrize(("name", "logged"), [("events.jane_doe", "untracked"),
                                              ("events.session.started", "events.session.started")])
async def test_mvp_109_metric_query_logs_a_tracked_name_only(monkeypatch, analytics_aggregator, report_service,
                                                             analytics_consumer, name, logged) -> None:
    recorder = _record(monkeypatch, api_module)
    await analytics_consumer.process_event(_crisis(event_type="session.started"))
    client = _client(analytics_aggregator, report_service, analytics_consumer)
    assert client.post("/api/v1/analytics/metrics/query", json={"metric_name": name}).status_code == 200
    assert recorder.lines("metrics_query") == [{"metric_name": logged, "window": "hour"}]


class _FailingClickHouse:
    def _fail(self, *args, **kwargs):
        raise RuntimeError(f"rejected row {PHRASE}")

    insert = query = command = _fail


@pytest.mark.parametrize(("line", "call"), [
    ("clickhouse_health_check_failed", lambda repo, now: repo.health_check()),
    ("event_insert_failed", lambda repo, now: repo.insert_events_batch(
        [repository_module.AnalyticsEvent(event_id=uuid4(), event_type="session.started", category="session", user_id=uuid4(),
                                          timestamp=now, correlation_id=uuid4(), source_service="synthetic")])),
    ("metric_insert_failed", lambda repo, now: repo.insert_metrics_batch(
        [repository_module.MetricRecord(metric_id=uuid4(), metric_name="m", value=1, timestamp=now,
                                       window_start=now, window_end=now, window_type="hour")])),
    ("event_query_failed", lambda repo, now: repo.query_events(now, now)),
    ("metric_query_failed", lambda repo, now: repo.query_metrics("m", now, now)),
    ("aggregation_query_failed", lambda repo, now: repo.get_aggregations("m", "hour", now, now)),
    ("aggregation_store_failed", lambda repo, now: repo.store_aggregation(
        repository_module.AggregationRecord(aggregation_id=uuid4(), metric_name="m", window_type="hour", window_start=now,
                                            window_end=now, count=1, sum_value=1))),
    ("clickhouse_user_delete_failed", lambda repo, now: repo.delete_user_data(uuid4())),
])
async def test_mvp_109_repository_failures_log_no_exception_text(monkeypatch, line, call) -> None:
    recorder = _record(monkeypatch, repository_module)
    repo = repository_module.ClickHouseRepository(repository_module.ClickHouseConfig())
    repo._client, repo._connected = _FailingClickHouse(), True
    try:
        await call(repo, datetime.now(UTC))
    except repository_module.QueryError:
        pass
    _assert_clean(recorder)
    assert recorder.lines(line)[0]["error_type"] == "RuntimeError"


async def test_mvp_109_connection_failure_logs_no_exception_text(monkeypatch) -> None:
    recorder = _record(monkeypatch, repository_module)

    def _fail(**kwargs):
        raise RuntimeError(f"refused {PHRASE}")

    monkeypatch.setitem(sys.modules, "clickhouse_connect", SimpleNamespace(get_client=_fail))
    with pytest.raises(repository_module.RepositoryConnectionError):
        await repository_module.ClickHouseRepository(repository_module.ClickHouseConfig()).connect()
    _assert_clean(recorder)
    assert recorder.lines("clickhouse_connection_failed") == [{"error_type": "RuntimeError"}]


def test_mvp_109_invalid_row_identifier_omits_the_value(monkeypatch) -> None:
    recorder = _record(monkeypatch, repository_module)
    repository_module._safe_uuid(ADDRESS, "user_id")
    assert recorder.lines("invalid_uuid_in_row") == [{"field": "user_id"}]


def test_mvp_109_no_source_line_logs_exception_text_or_values() -> None:
    needles = re.compile(r"error=str\(|error=f[\"']|event_data=|value=str\(|exc_info=|logger\.exception\(")
    found = [f"{path.name}:{number}" for path in sorted(SRC.glob("*.py"))
             for number, text in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
             if needles.search(text)]
    assert found == []
