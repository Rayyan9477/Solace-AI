"""MVP-014, MVP-015, MVP-028: the orchestrator bridge delegates to the service event plane.

The plane owns the outbox poller, so an event the bridge captures also reaches Kafka, and staging and production refuse
an outbox in memory.
"""
from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest
from structlog.testing import capture_logs

from services.orchestrator_service.src.events import EventBus, EventFactory
from services.orchestrator_service.src.infrastructure import event_bridge
from solace_events import service_plane
from solace_events.config import KafkaSettings
from solace_events.errors import EventPlaneConfigError, EventPlaneNotStartedError
from solace_events.publisher import InMemoryOutboxStore, OutboxPoller
from solace_events.reaper import DLQReaper
from solace_events.service_plane import get_service_event_plane, start_service_event_plane

SERVICE = "orchestrator-service"
KAFKA_TYPE = "safety.crisis.detected"
DETAIL = "synthetic detail that must not be logged"

pytestmark = pytest.mark.asyncio


@pytest.fixture(autouse=True)
def _clean_process_state(monkeypatch):
    """No plane, bridge or environment of another test."""
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.delenv("EVENTS_ENABLED", raising=False)
    monkeypatch.setattr(service_plane, "_planes", {})
    monkeypatch.setattr(event_bridge, "_bridge", None)


def _event():
    return EventFactory.crisis_detected(
        session_id=uuid4(), user_id=uuid4(), risk_level="HIGH", crisis_type="suicidal_ideation",
        categories=["suicidal_ideation"], detection_layer=1, confidence=1.0, turn_id=uuid4())


async def _initialize(bus=None):
    return await event_bridge.initialize_event_bridge(
        event_bus=EventBus() if bus is None else bus, use_mock=True, postgres_pool=None)


async def _messages(producer, count=1, timeout=2.0):
    """The event types the producer got, as soon as there are ``count``, or after ``timeout`` seconds."""
    for _ in range(int(timeout / 0.05)):
        if len(producer.get_messages()) >= count:
            break
        await asyncio.sleep(0.05)
    return [message[2]["event_type"] for message in producer.get_messages()]


async def test_mvp_014_orchestrator_event_reaches_kafka():
    bridge = await _initialize()
    try:
        assert await bridge.bridge_event(_event()) is True
        assert await _messages(bridge._publisher._producer) == [KAFKA_TYPE]
        assert bridge._poller is not None
    finally:
        await bridge.stop()
    assert bridge._poller is None


async def test_mvp_014_orchestrator_bridge_runs_on_the_registered_plane():
    bridge = await _initialize()
    plane = get_service_event_plane(SERVICE)
    assert bridge._plane is plane
    assert bridge._publisher is plane.publisher and bridge._poller is plane.poller
    await event_bridge.shutdown_event_bridge()
    with pytest.raises(EventPlaneNotStartedError):
        get_service_event_plane(SERVICE)


async def test_mvp_014_orchestrator_bridge_hands_its_pool_and_kafka_settings_to_the_plane(monkeypatch):
    """Without the pool the outbox is in memory; without the settings the plane talks to another broker."""
    pool, settings = object(), KafkaSettings(bootstrap_servers="synthetic-broker:9092")
    create = event_bridge.get_or_create_service_event_plane
    calls = []

    def spy(service_name, **kwargs):
        calls.append((service_name, kwargs))
        return create(service_name, pool=None, use_mock=True)

    monkeypatch.setattr(event_bridge, "get_or_create_service_event_plane", spy)
    bridge = await event_bridge.initialize_event_bridge(
        event_bus=EventBus(), kafka_settings=settings, use_mock=True, postgres_pool=pool)
    await bridge.stop()
    [(service_name, passed)] = calls
    assert service_name == SERVICE and passed["use_mock"] is True
    assert passed["pool"] is pool and passed["kafka_settings"] is settings


async def test_mvp_014_orchestrator_bridge_reuses_a_running_plane_and_leaves_it_running():
    """The runtime starts the plane before the bridge (WS-04.6), so the runtime stops it."""
    plane = await start_service_event_plane(SERVICE, pool=None, strict=False, use_mock=True)
    try:
        bridge = await _initialize()
        assert bridge._plane is plane
        assert await bridge.bridge_event(_event()) is True
        assert await _messages(plane.publisher._producer) == [KAFKA_TYPE]
        await bridge.stop()
        assert get_service_event_plane(SERVICE) is plane
        assert plane.poller is not None and not plane.poller._task.done()
        with capture_logs() as logs:
            assert await bridge.bridge_event(_event()) is False
        # The event is lost, so the log says so, by type only.
        assert logs == [{"event": "orchestrator_kafka_bridge_not_started", "log_level": "error",
                         "event_type": _event().event_type.value}]
        assert await _messages(plane.publisher._producer, count=2, timeout=0.3) == [KAFKA_TYPE]
    finally:
        await plane.stop()


@pytest.mark.parametrize("part", [OutboxPoller, DLQReaper])
async def test_mvp_014_orchestrator_a_start_that_fails_midway_releases_everything(monkeypatch, part):
    before = asyncio.all_tasks()

    async def fail(self):
        raise RuntimeError("synthetic start failure")

    with monkeypatch.context() as broken:
        broken.setattr(part, "start", fail)
        with pytest.raises(RuntimeError, match="synthetic start failure"):
            await _initialize()
        assert event_bridge._bridge is None

        bridge = event_bridge.KafkaEventBridge(event_bus=EventBus(), use_mock=True)
        with pytest.raises(RuntimeError, match="synthetic start failure"):
            await bridge.start()
        for _ in range(2):  # the second stop() is a no-op
            await bridge.stop()
            assert bridge._started is False and bridge._poller is None
            assert bridge._publisher._producer._started is False
            assert asyncio.all_tasks() == before
        with pytest.raises(EventPlaneNotStartedError):
            get_service_event_plane(SERVICE)

    await bridge.start()  # the cause is gone: the same bridge starts and delivers
    try:
        assert await bridge.bridge_event(_event()) is True
        assert await _messages(bridge._publisher._producer) == [KAFKA_TYPE]
    finally:
        await bridge.stop()
    assert asyncio.all_tasks() == before


async def test_mvp_014_orchestrator_a_late_stop_leaves_the_plane_that_came_after_alone():
    bridge = await _initialize()
    await bridge.stop()
    plane = await start_service_event_plane(SERVICE, pool=None, strict=False, use_mock=True)
    try:
        await bridge.stop()
        assert get_service_event_plane(SERVICE) is plane and plane.poller is not None
    finally:
        await plane.stop()


async def test_mvp_014_orchestrator_events_of_the_bus_are_sent_once_after_a_restart():
    """No event bus can drop a handler for all events, so a second start() must not subscribe again."""
    bus = EventBus()
    bridge = await _initialize(bus)
    await bridge.stop()
    await bridge.start()
    try:
        await bus.publish(_event())
        assert await _messages(bridge._publisher._producer, count=2, timeout=0.5) == [KAFKA_TYPE]
    finally:
        await bridge.stop()


@pytest.mark.parametrize("runtime_plane", [False, True])
async def test_mvp_014_orchestrator_a_failed_subscription_stops_only_the_bridges_own_plane(runtime_plane):
    class BrokenBus(EventBus):
        def subscribe_all(self, handler):
            raise RuntimeError("synthetic bus failure")

    plane = (await start_service_event_plane(SERVICE, pool=None, strict=False, use_mock=True)
             if runtime_plane else None)
    with pytest.raises(RuntimeError, match="synthetic bus failure"):
        await _initialize(BrokenBus())
    assert event_bridge._bridge is None
    if plane is None:
        with pytest.raises(EventPlaneNotStartedError):
            get_service_event_plane(SERVICE)
    else:
        assert plane.poller is not None
        await plane.stop()


async def test_mvp_014_orchestrator_a_failed_capture_is_counted_once_and_logged_by_type(monkeypatch):
    async def fail(self, record, *, conn=None):
        raise RuntimeError(DETAIL)

    monkeypatch.setattr(InMemoryOutboxStore, "save", fail)
    bridge = await _initialize()
    try:
        with capture_logs() as logs:
            assert await bridge.bridge_event(_event()) is False
        assert bridge._plane.publish_failures == 1
        errors = [entry for entry in logs if entry["event"] == "orchestrator_kafka_bridge_error"]
        assert [entry.get("error_type") for entry in errors] == ["EventPublishError"]
        assert errors[0]["event_type"] and DETAIL not in str(logs)
    finally:
        await bridge.stop()


@pytest.mark.parametrize("env", ["staging", "production"])
async def test_mvp_015_orchestrator_bridge_without_pool_fails_loud_in_strict(monkeypatch, env):
    monkeypatch.setenv("ENVIRONMENT", env)
    monkeypatch.setenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
    with pytest.raises(EventPlaneConfigError):
        await event_bridge.initialize_event_bridge(event_bus=EventBus(), postgres_pool=None)
    assert event_bridge._bridge is None
    with pytest.raises(EventPlaneNotStartedError):
        get_service_event_plane(SERVICE)
