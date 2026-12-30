"""MVP-269 (WS-06.14): one topic registry with the D-24 retention, and its topics exist before events flow.

A strict broker creates no topic by itself, and a broker that does gives the crisis topic one partition, so a plane
creates the missing topics before its producer connects and its consumers subscribe.
"""
from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest
from aiokafka.errors import (
    InvalidReplicationFactorError,
    TopicAlreadyExistsError,
    TopicAuthorizationFailedError,
)
from structlog.testing import capture_logs

from solace_events import service_plane
from solace_events.config import TOPIC_CONFIGS, KafkaSettings, SolaceTopic
from solace_events.publisher import MockKafkaProducerAdapter
from solace_events.service_plane import ServiceEventPlane
from solace_events.topics import ensure_topics, plan_topics
from solace_infrastructure.kafka.topics import TopicManager

SEVEN_DAYS_MS = 7 * 24 * 3600 * 1000
ALL_TOPICS = {config.name for config in TOPIC_CONFIGS.values()}
SETTINGS = KafkaSettings(bootstrap_servers="kafka:9092")
NOT_ENSURED = (False, "kafka topics: not ensured")


# --- The registry ---------------------------------------------------------------------------------------------------


def test_mvp_269_safety_and_users_retain_seven_days():
    assert TOPIC_CONFIGS[SolaceTopic.SAFETY].retention_ms == SEVEN_DAYS_MS
    assert TOPIC_CONFIGS[SolaceTopic.USERS].retention_ms == SEVEN_DAYS_MS


@pytest.mark.parametrize("brokers,rf,isr", [(1, 1, 1), (3, 3, 2)])
def test_mvp_269_plan_fits_replication_to_the_cluster(brokers, rf, isr):
    (spec,) = plan_topics([TOPIC_CONFIGS[SolaceTopic.SAFETY]], broker_count=brokers)
    assert (spec.name, spec.partitions, spec.replication_factor) == ("solace.safety", 4, rf)
    assert spec.configs["min.insync.replicas"] == str(isr) and spec.configs["retention.ms"] == str(SEVEN_DAYS_MS)
    assert spec.configs["cleanup.policy"] == "delete"


def test_mvp_269_a_cluster_without_brokers_has_no_plan():
    with pytest.raises(ValueError, match="broker"):
        plan_topics(TOPIC_CONFIGS.values(), broker_count=0)


def test_mvp_269_legacy_manager_is_derived_and_has_no_dlq_topics():
    manager = TopicManager()
    manager.register_solace_topics()
    legacy = manager.get_registered_topics()
    assert not [n for n in legacy if n.endswith(".dlq")]
    assert set(legacy) == ALL_TOPICS
    for cfg in TOPIC_CONFIGS.values():
        topic = legacy[cfg.name]
        assert (topic.partitions, topic.retention_ms) == (cfg.partitions, cfg.retention_ms)
        assert (topic.replication_factor, topic.min_insync_replicas, topic.cleanup_policy.value) == (
            cfg.replication_factor, cfg.min_insync_replicas, cfg.cleanup_policy)


# --- ensure_topics --------------------------------------------------------------------------------------------------


class _FakeAdmin:
    """Mimics aiokafka's admin client: ``create_topics`` answers with one error code per topic and raises nothing."""

    def __init__(self, existing: set[str] | dict[str, int], brokers: int = 1, create_error: Exception | None = None,
                 codes: dict[str, int] | None = None, start_error: Exception | None = None) -> None:
        self.partitions = existing if isinstance(existing, dict) else {
            config.name: config.partitions for config in TOPIC_CONFIGS.values() if config.name in existing}
        self.brokers, self.create_error, self.start_error = brokers, create_error, start_error
        self.codes = codes or {}
        self.asked: list[Any] = []
        self.started = self.closed = False

    async def start(self) -> None:
        if self.start_error is not None:
            raise self.start_error
        self.started = True

    async def close(self) -> None:
        self.closed = True

    async def list_topics(self) -> list[str]:
        return [topic["topic"] for topic in await self.describe_topics()]

    async def describe_topics(self) -> list[dict[str, Any]]:
        assert self.started and not self.closed
        return [{"topic": name, "partitions": [{"partition": n} for n in range(count)]}
                for name, count in self.partitions.items()]

    async def describe_cluster(self) -> dict[str, Any]:
        assert self.started and not self.closed
        return {"brokers": [{"node_id": n} for n in range(self.brokers)], "controller_id": 0}

    async def describe_configs(self, resources: list[Any]) -> list[Any]:
        """Every topic keeps what the registry says (WS-06.F10 has the tests of one that does not)."""
        assert self.started and not self.closed
        entries = [("retention.ms", str(SEVEN_DAYS_MS), False, 1, False, []), ("segment.ms", "21600000", False, 1, False, [])]
        return [SimpleNamespace(API_VERSION=2, resources=[(0, None, 2, r.name, entries) for r in resources])]

    async def create_topics(self, new_topics: list[Any]) -> Any:
        assert self.started and not self.closed
        self.asked += new_topics
        if self.create_error is not None:
            raise self.create_error
        answer = []
        for topic in new_topics:
            code = self.codes.get(topic.name, 0)
            answer.append((topic.name, code, None))
            if code == 0:
                self.partitions[topic.name] = topic.num_partitions
            elif code == TopicAlreadyExistsError.errno:
                self.partitions[topic.name] = 1  # the broker made it, for somebody who used it first
        return SimpleNamespace(topic_errors=answer)


async def _ensure(admin: _FakeAdmin) -> list[str]:
    return await ensure_topics(SETTINGS, admin_factory=lambda **_: admin)


async def test_mvp_269_ensure_topics_creates_only_missing_topics():
    admin = _FakeAdmin(existing={"solace.safety"})
    created = await _ensure(admin)
    assert set(created) == ALL_TOPICS - {"solace.safety"} and admin.closed
    assert {topic.name for topic in admin.asked} == set(created)
    users = next(topic for topic in admin.asked if topic.name == "solace.users")
    assert (users.num_partitions, users.replication_factor) == (2, 1)
    assert users.topic_configs == {
        "retention.ms": str(SEVEN_DAYS_MS), "segment.ms": "21600000", "cleanup.policy": "delete", "min.insync.replicas": "1"}


async def test_mvp_269_nothing_is_asked_for_when_every_topic_exists():
    admin = _FakeAdmin(existing=ALL_TOPICS)
    assert await _ensure(admin) == [] and admin.asked == [] and admin.closed


async def test_mvp_269_the_admin_client_gets_the_connection_settings():
    params: dict[str, Any] = {}

    def factory(**kwargs: Any) -> _FakeAdmin:
        params.update(kwargs)
        return _FakeAdmin(existing=ALL_TOPICS)

    await ensure_topics(SETTINGS, admin_factory=factory)
    assert params == SETTINGS.get_connection_params()


async def test_mvp_269_concurrent_creation_by_another_service_is_success():
    admin = _FakeAdmin(existing=set(), create_error=TopicAlreadyExistsError())
    assert await _ensure(admin) == [] and admin.closed


async def test_mvp_269_a_topic_reported_as_existing_is_success_and_not_ours():
    admin = _FakeAdmin(existing=set(), codes={"solace.safety": TopicAlreadyExistsError.errno})
    with capture_logs() as logs:
        assert set(await _ensure(admin)) == ALL_TOPICS - {"solace.safety"}
    # Whoever was faster made it with one partition: nobody would know.
    assert [(e["topic"], e["partitions"], e["expected_partitions"]) for e in logs
            if e["event"] == "kafka_topic_has_too_few_partitions"] == [("solace.safety", 1, 4)]


async def test_mvp_269_a_topic_the_broker_refuses_is_an_error():
    """aiokafka raises nothing for it; taken for success, crisis events would have no topic."""
    admin = _FakeAdmin(existing=set(), codes={"solace.safety": InvalidReplicationFactorError.errno})
    with capture_logs() as logs, pytest.raises(InvalidReplicationFactorError, match=r"solace\.safety"):
        await _ensure(admin)
    assert admin.closed
    assert [(e["topic"], e["error_type"]) for e in logs if e["event"] == "kafka_topic_not_created"] == [
        ("solace.safety", "InvalidReplicationFactorError")]


async def test_mvp_269_another_admin_error_propagates():
    admin = _FakeAdmin(existing=set(), create_error=TopicAuthorizationFailedError())
    with pytest.raises(TopicAuthorizationFailedError):
        await _ensure(admin)
    assert admin.closed


async def test_mvp_269_a_client_that_could_not_start_is_closed():
    admin = _FakeAdmin(existing=set(), start_error=ConnectionError("refused"))
    with pytest.raises(ConnectionError):
        await _ensure(admin)
    assert admin.closed


async def test_mvp_269_an_existing_topic_with_too_few_partitions_is_reported_and_left_alone():
    existing = {config.name: config.partitions for config in TOPIC_CONFIGS.values()} | {
        "solace.safety": 1, "solace.users": 8}
    admin = _FakeAdmin(existing=existing)
    with capture_logs() as logs:
        assert await _ensure(admin) == []
    assert admin.asked == []
    assert [(e["log_level"], e["topic"], e["partitions"], e["expected_partitions"]) for e in logs] == [
        ("warning", "solace.safety", 1, 4)]


# --- The plane's topics task ----------------------------------------------------------------------------------------


async def _wait_until(condition: Callable[[], Any], timeout: float = 2.0) -> None:
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.005)


async def _noop(event: Any) -> None: ...


class _RecordingProducer(MockKafkaProducerAdapter):
    def __init__(self, calls: list[str]) -> None:
        super().__init__()
        self.calls = calls

    async def start(self) -> None:
        self.calls.append("producer")
        await super().start()


def _plane(calls: list[str] | None = None, **kwargs: Any) -> ServiceEventPlane:
    """A plane of a real broker, but for its producer; without lag to watch there is nothing else to connect to."""
    plane = ServiceEventPlane("svc-269", pool=None, kafka_settings=SETTINGS, strict=False, watch_lag=(), **kwargs)
    plane.publisher._producer = _RecordingProducer([] if calls is None else calls)
    plane._topics_backoff_base = 0.01
    return plane


def _waits(logs: list[Any], event: str) -> list[float]:
    return [entry["retry_in_seconds"] for entry in logs if entry["event"] == event]


async def test_mvp_269_topic_creation_is_retried_until_it_succeeds(monkeypatch):
    calls: list[KafkaSettings] = []
    broker_up = asyncio.Event()

    async def flaky(settings: KafkaSettings) -> list[str]:
        calls.append(settings)
        if len(calls) <= 2:
            raise ConnectionError("kafka:9092 refused")
        await broker_up.wait()
        return []

    monkeypatch.setattr(service_plane, "ensure_topics", flaky)
    plane = _plane()
    with capture_logs() as logs:
        await plane.start()
        try:
            task = plane.background_tasks()["topics"]
            assert "topics" not in plane.long_running_tasks()  # one that ends would make /live answer 503
            broker_up.set()
            await _wait_until(task.done)
            assert calls == [SETTINGS] * 3 and task.exception() is None
            assert "topics" not in plane.background_tasks()
        finally:
            await plane.stop()
    failed = [e for e in logs if e["event"] == "kafka_topics_not_ensured"]
    assert [(e["error_type"], e["retry_in_seconds"]) for e in failed] == [
        ("ConnectionError", 0.01), ("ConnectionError", 0.02)]
    assert "refused" not in repr(failed)


def test_mvp_269_the_backoff_is_the_connectors():
    plane = ServiceEventPlane("svc-269", pool=None, kafka_settings=SETTINGS, strict=False)
    assert (plane._topics_backoff_base, service_plane.CONNECT_BACKOFF_MAX_SECONDS) == (1.0, 60.0)


async def test_mvp_269_the_wait_between_topic_attempts_stops_growing_at_the_cap(monkeypatch):
    """Without the cap a plane stays "topics: not ensured" for hours after a long outage has ended."""
    async def refuse(settings: KafkaSettings) -> list[str]:
        raise ConnectionError("refused")

    monkeypatch.setattr(service_plane, "CONNECT_BACKOFF_MAX_SECONDS", 0.02)
    monkeypatch.setattr(service_plane, "ensure_topics", refuse)
    plane = _plane()
    with capture_logs() as logs:
        await plane.start()
        try:
            await _wait_until(lambda: len(_waits(logs, "kafka_topics_not_ensured")) >= 4)
        finally:
            await plane.stop()
    assert _waits(logs, "kafka_topics_not_ensured")[:4] == [0.01, 0.02, 0.02, 0.02]


async def test_mvp_269_the_wait_between_consumer_attempts_stops_growing_at_the_cap(monkeypatch):
    """The consumers share the cap: a crisis consumer must not stay away for hours either."""
    async def refuse(self: Any, topics: list[str]) -> None:
        raise ConnectionError("refused")

    async def ensured(settings: KafkaSettings) -> list[str]:
        return []

    monkeypatch.setattr(service_plane, "CONNECT_BACKOFF_BASE_SECONDS", 0.01)
    monkeypatch.setattr(service_plane, "CONNECT_BACKOFF_MAX_SECONDS", 0.02)
    monkeypatch.setattr(service_plane, "ensure_topics", ensured)
    monkeypatch.setattr("solace_events.consumer.EventConsumer.start", refuse)
    plane = _plane()
    plane.subscribe(SolaceTopic.SAFETY, ["safety.crisis.detected"], _noop, group_id="g")
    with capture_logs() as logs:
        await plane.start()
        try:
            await _wait_until(lambda: len(_waits(logs, "event_consumer_down")) >= 4)
        finally:
            await plane.stop()
    assert _waits(logs, "event_consumer_down")[:4] == [0.01, 0.02, 0.02, 0.02]


async def test_mvp_269_topics_exist_before_the_producer_connects_and_the_consumers_subscribe(monkeypatch):
    calls: list[str] = []

    async def ensure(settings: KafkaSettings) -> list[str]:
        await asyncio.sleep(0.05)
        calls.append("topics")
        return []

    async def subscribe(self: Any, topics: list[str]) -> None:
        calls.append("consumer")
        await asyncio.Event().wait()

    monkeypatch.setattr(service_plane, "ensure_topics", ensure)
    monkeypatch.setattr("solace_events.consumer.EventConsumer.start", subscribe)
    plane = _plane(calls)
    plane.subscribe(SolaceTopic.SAFETY, ["safety.crisis.detected"], _noop, group_id="g")
    await plane.start()
    try:
        await _wait_until(lambda: "consumer" in calls)
        assert calls == ["topics", "producer", "consumer"]
    finally:
        await plane.stop()


async def test_mvp_269_a_silent_broker_holds_up_neither_the_boot_nor_the_stop(monkeypatch):
    monkeypatch.setattr(service_plane, "TOPICS_INLINE_SECONDS", 0.05)
    cancelled = asyncio.Event()

    async def hang(settings: KafkaSettings) -> list[str]:
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()
        return []

    monkeypatch.setattr(service_plane, "ensure_topics", hang)
    before = asyncio.all_tasks()
    calls: list[str] = []
    plane = _plane(calls)
    started = time.monotonic()
    await plane.start()
    assert calls == ["producer"] and "topics" in plane.background_tasks()
    await plane.stop()
    assert time.monotonic() - started < 2.0 and cancelled.is_set()
    assert asyncio.all_tasks() == before and plane.background_tasks() == {}


async def test_mvp_269_an_attempt_that_never_ends_is_given_up_and_retried(monkeypatch):
    monkeypatch.setattr(service_plane, "CONNECT_ATTEMPT_TIMEOUT_SECONDS", 0.03)
    attempts: list[int] = []

    async def hang_once(settings: KafkaSettings) -> list[str]:
        attempts.append(1)
        if len(attempts) == 1:
            await asyncio.Event().wait()
        return []

    monkeypatch.setattr(service_plane, "ensure_topics", hang_once)
    plane = _plane()
    await plane.start()
    try:
        await _wait_until(lambda: plane._topics_ensured)
        assert len(attempts) == 2
    finally:
        await plane.stop()


async def test_mvp_269_the_plane_is_not_ready_before_its_topics_are_ensured(monkeypatch):
    broker_up = asyncio.Event()

    async def ensure(settings: KafkaSettings) -> list[str]:
        if not broker_up.is_set():
            raise ConnectionError("down")
        return []

    monkeypatch.setattr(service_plane, "ensure_topics", ensure)
    plane = _plane()
    plane._in_memory = False  # its stores are, but this test is about the topics
    await plane.start()
    try:
        assert plane.readiness() == NOT_ENSURED
        broker_up.set()
        await _wait_until(lambda: plane.readiness() == (True, "ok"))
        await plane.stop()
        broker_up.clear()
        await plane.start()  # the broker may be another one by now
        assert plane.readiness() == NOT_ENSURED
    finally:
        await plane.stop()


@pytest.mark.parametrize("enabled,use_mock", [("true", True), ("false", False)])
async def test_mvp_269_mock_and_disabled_planes_create_no_topics(monkeypatch, enabled, use_mock):
    async def refuse(settings: KafkaSettings) -> list[str]:
        raise AssertionError("no broker to create topics on")

    monkeypatch.setenv("EVENTS_ENABLED", enabled)
    monkeypatch.setattr(service_plane, "ensure_topics", refuse)
    plane = _plane(use_mock=use_mock)
    plane._in_memory = False
    with capture_logs() as logs:
        await plane.start()
        try:
            assert "topics" not in plane.background_tasks()
            assert plane.readiness() == ((True, "ok") if use_mock else (False, "events disabled"))
        finally:
            await plane.stop()
    assert not [e for e in logs if e["event"] == "kafka_topics_not_ensured"]
