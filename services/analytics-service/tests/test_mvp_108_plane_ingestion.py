"""MVP-108 / MVP-236 / MVP-233: analytics on the event plane (WS-18.9)."""
from __future__ import annotations

import asyncio
import inspect
import sys
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import consumer as consumer_module  # noqa: E402
import main as analytics_main  # noqa: E402
from consumer import EventFilter  # noqa: E402
from solace_events.errors import EventPlaneConfigError, NonRetryableEventError  # noqa: E402
from solace_events.schemas import (  # noqa: E402
    EVENT_REGISTRY,
    CrisisDetectedEvent,
    DiagnosisCompletedEvent,
    InterventionDeliveredEvent,
)
from solace_events.service_plane import ServiceEventPlane  # noqa: E402

TOPICS = {"solace.sessions", "solace.safety", "solace.assessments", "solace.therapy", "solace.memory",
          "solace.personality"}


class _FakePlane:
    def __init__(self) -> None:
        self.subscriptions: list[tuple] = []
        self.ready = (True, "ok")

    def readiness(self) -> tuple[bool, str]:
        return self.ready

    def subscribe(self, topic, event_types, handler, *, group_id, max_attempts=5) -> None:
        self.subscriptions.append((topic, tuple(event_types), handler, group_id))


def _crisis() -> CrisisDetectedEvent:
    return CrisisDetectedEvent(user_id=uuid4(), crisis_level="CRITICAL", trigger_indicators=["category:self_harm"],
                               detection_layer=3, confidence=Decimal("0.9"), escalation_action="page")


def _runtime(environment: str, plane=None) -> SimpleNamespace:
    return SimpleNamespace(event_plane=plane, spec=SimpleNamespace(environment=environment))


def _count(aggregator, metric: str) -> int:
    return sum(b.count for b in aggregator.store._buckets.get(metric, {}).values())


async def test_mvp_108_plane_delivered_event_is_counted(analytics_consumer, analytics_aggregator) -> None:
    plane = _FakePlane()
    analytics_main.register_analytics_ingestion(plane, analytics_consumer)
    assert {s[0] for s in plane.subscriptions} == TOPICS
    assert {s[3] for s in plane.subscriptions} == {"solace-group-analytics"}
    safety = next(s for s in plane.subscriptions if s[0] == "solace.safety")
    assert "safety.crisis.detected" in safety[1]
    await safety[2](_crisis())
    buckets = analytics_aggregator.store._buckets["safety.crisis_events"]
    assert [b.labels for b in buckets.values()] == [{"risk_level": "CRITICAL", "detection_layer": "3"}]
    assert analytics_consumer.metrics.events_processed == 1
    assert analytics_consumer.metrics.events_by_category == {"safety": 1}


@pytest.mark.parametrize(("topic", "prefixes"), [
    ("solace.sessions", ("session.",)),
    ("solace.safety", ("safety.",)),
    ("solace.assessments", ("diagnosis.",)),
    ("solace.therapy", ("therapy.", "homework.", "treatment.")),
    ("solace.memory", ("memory.",)),
    ("solace.personality", ("personality.",)),
])
def test_mvp_108_every_registered_type_of_a_topic_is_subscribed(topic, prefixes) -> None:
    expected = {name for name in EVENT_REGISTRY if name.startswith(prefixes)}
    assert expected
    assert set(analytics_main.ANALYTICS_SUBSCRIPTIONS[topic]) == expected
    assert set(analytics_main.ANALYTICS_SUBSCRIPTIONS) == TOPICS


async def test_mvp_108_typed_events_with_decimals_and_absent_hypothesis_are_counted(
        analytics_consumer, analytics_aggregator) -> None:
    await analytics_consumer.handle_event(InterventionDeliveredEvent(
        user_id=uuid4(), intervention_id=uuid4(), technique="grounding", modality="CBT",
        user_engagement_score=Decimal("0.5")))
    await analytics_consumer.handle_event(DiagnosisCompletedEvent(
        user_id=uuid4(), assessment_id=uuid4(), stepped_care_level=2))
    assert analytics_consumer.metrics.events_processed == 2
    assert analytics_consumer.metrics.events_failed == 0


async def test_mvp_108_parallel_deliveries_lose_no_count(analytics_consumer, analytics_aggregator) -> None:
    await asyncio.gather(*(analytics_consumer.handle_event(_crisis()) for _ in range(50)))
    assert _count(analytics_aggregator, "safety.crisis_events") == 50
    assert analytics_consumer.metrics.events_processed == 50


async def test_mvp_108_handle_event_honours_the_event_filter(analytics_aggregator) -> None:
    consumer = consumer_module.AnalyticsConsumer(
        aggregator=analytics_aggregator, event_filter=EventFilter(exclude_event_types=["safety.crisis.detected"]))
    await consumer.handle_event(_crisis())
    assert consumer.metrics.events_skipped == 1
    assert _count(analytics_aggregator, "safety.crisis_events") == 0


async def test_mvp_233_aggregator_failure_is_raised_to_the_plane(monkeypatch, analytics_consumer,
                                                                 analytics_aggregator) -> None:
    async def _boom(*args, **kwargs):
        raise RuntimeError("aggregator down")

    monkeypatch.setattr(analytics_aggregator, "track_crisis_event", _boom)
    log = MagicMock()
    monkeypatch.setattr(consumer_module, "logger", log)
    event = _crisis()
    with pytest.raises(RuntimeError):
        await analytics_consumer.handle_event(event)
    assert analytics_consumer.metrics.events_failed == 1
    assert log.error.call_args.kwargs == {"event_type": "safety.crisis.detected",
                                          "event_id": str(event.metadata.event_id), "error_type": "RuntimeError"}


async def test_mvp_233_malformed_event_is_non_retryable(analytics_consumer) -> None:
    bad = SimpleNamespace(event_type="safety.crisis.detected",
                          to_dict=lambda: {"event_type": "safety.crisis.detected", "metadata": {"timestamp": "not-a-time"}})
    with pytest.raises(NonRetryableEventError) as raised:
        await analytics_consumer.handle_event(bad)
    # The message goes into the dead-letter row: fixed text, and no cause that quotes the event.
    assert str(raised.value) == "event could not be normalised for analytics"
    assert raised.value.__cause__ is None and raised.value.__suppress_context__
    assert analytics_consumer.metrics.events_failed == 1


def test_mvp_236_no_legacy_consumer_or_in_memory_dlq_path_remains() -> None:
    source = inspect.getsource(analytics_main)
    for needle in ("create_dead_letter_handler", "ensure_table", "create_kafka_consumer", "model_dump()"):
        assert needle not in source, needle


def test_mvp_236_strict_without_an_event_plane_fails_startup(analytics_consumer) -> None:
    from solace_infrastructure.runtime import StartupDependencyError

    with pytest.raises(StartupDependencyError):
        analytics_main.wire_analytics_ingestion(_runtime("staging"), analytics_consumer)


def test_mvp_236_strict_bare_environment_without_a_plane_fails_startup(monkeypatch, analytics_consumer) -> None:
    from solace_infrastructure.runtime import StartupDependencyError

    monkeypatch.setenv("ENVIRONMENT", "production")
    with pytest.raises(StartupDependencyError):
        analytics_main.wire_analytics_ingestion(_runtime("development"), analytics_consumer)


def test_mvp_236_development_without_a_plane_warns_and_returns(monkeypatch, analytics_consumer) -> None:
    log = MagicMock()
    monkeypatch.setattr(analytics_main, "logger", log)
    analytics_main.wire_analytics_ingestion(_runtime("development"), analytics_consumer)
    assert log.warning.call_args.args == ("analytics_ingestion_unavailable",)


def test_mvp_236_strict_plane_refuses_a_missing_pool(monkeypatch) -> None:
    """The dead letters can never fall back to memory in staging or production (WS-18.2 W182-SEC-1, WS-06.8)."""
    monkeypatch.setenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
    with pytest.raises(EventPlaneConfigError, match="Postgres pool"):
        ServiceEventPlane("analytics-service", pool=None, strict=True)


def test_mvp_108_lifespan_subscribes_on_the_runtime_plane(monkeypatch) -> None:
    monkeypatch.setenv("EVENTS_ENABLED", "false")
    with TestClient(analytics_main.app):
        group = analytics_main.app.state.runtime.event_plane._groups["solace-group-analytics"]
        assert set(group.topics) == TOPICS
        assert group.handlers["safety.crisis.detected"] == [analytics_main.get_analytics_consumer().handle_event]


async def test_mvp_108_statistics_and_start_log_name_the_real_subscription(monkeypatch) -> None:
    """An operator looks up the lag of the group that /consumer/stats names (review R0 SPEC-1, CRITICAL-2)."""
    monkeypatch.setenv("CONSUMER_GROUP_ID", "analytics-service")  # it selects nothing any more
    log = MagicMock()
    monkeypatch.setattr(consumer_module, "logger", log)
    _, _, consumer = analytics_main._create_services(analytics_main.AnalyticsServiceSettings())
    plane = _FakePlane()
    analytics_main.register_analytics_ingestion(plane, consumer)
    config = (await consumer.get_statistics())["config"]
    assert {config["group_id"]} == {s[3] for s in plane.subscriptions}
    assert config["topics"] == [s[0] for s in plane.subscriptions]
    await consumer.start()
    await consumer.stop()
    logged = {call.args[0]: call.kwargs for call in log.info.call_args_list}
    assert logged["analytics_consumer_initialized"] == {"group_id": "solace-group-analytics"}
    assert logged["analytics_consumer_started"] == {"topics": config["topics"]}


async def test_mvp_108_running_is_the_state_of_the_event_plane(analytics_consumer) -> None:
    """Not the state of the in-process queue, which runs on while the broker is cut off (review R0 CRITICAL-2)."""
    plane = _FakePlane()
    await analytics_consumer.start()
    try:
        analytics_main.register_analytics_ingestion(plane, analytics_consumer)
        assert (await analytics_consumer.get_statistics())["running"] is True
        plane.ready = (False, "consumer solace-group-analytics cut off from the broker")
        assert (await analytics_consumer.get_statistics())["running"] is False
    finally:
        await analytics_consumer.stop()


async def test_mvp_108_running_is_false_without_an_event_plane(analytics_consumer) -> None:
    await analytics_consumer.start()
    try:
        analytics_main.wire_analytics_ingestion(_runtime("development"), analytics_consumer)
        assert (await analytics_consumer.get_statistics())["running"] is False
    finally:
        await analytics_consumer.stop()
