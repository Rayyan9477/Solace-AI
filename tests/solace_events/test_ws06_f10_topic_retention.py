"""WS-06.F10: no topic with the events of users keeps them for more than 7 days, also one that exists already.

An erasure deletes nothing in Kafka, so the retention of the topics is how long an event outlives its user (D-24).
"""
from __future__ import annotations

import asyncio
import time
from functools import partial
from types import SimpleNamespace
from typing import Any

import pytest
from aiokafka.errors import TopicAuthorizationFailedError
from structlog.testing import capture_logs

from solace_events import service_plane, topics
from solace_events.config import TOPIC_CONFIGS, KafkaSettings, SolaceTopic, TopicConfig
from solace_events.publisher import MockKafkaProducerAdapter, get_topic_for_event
from solace_events.schemas import EVENT_REGISTRY
from solace_events.service_plane import ServiceEventPlane
from solace_events.topics import ensure_topics, plan_topics

SEVEN_DAYS_MS = 7 * 24 * 3600 * 1000
SEGMENT_MS = 6 * 3600 * 1000
NINETY_DAYS = str(90 * 24 * 3600 * 1000)
SETTINGS = KafkaSettings(bootstrap_servers="synthetic:9092")
TOPIC_CONFIG, BROKER_DEFAULT = 1, 5  # where a value comes from: set on the topic, or the default of Kafka


# --- the registry ------------------------------------------------------------------------------------------------------


def test_no_topic_with_the_events_of_users_keeps_them_for_more_than_seven_days():
    kept = {topic: config.retention_ms for topic, config in TOPIC_CONFIGS.items() if topic is not SolaceTopic.AUDIT}
    assert {topic: ms for topic, ms in kept.items() if not 0 < ms <= SEVEN_DAYS_MS} == {}
    assert SolaceTopic.AUDIT.value not in {
        get_topic_for_event(SimpleNamespace(event_type=event_type)) for event_type in EVENT_REGISTRY}


def test_a_topic_that_names_no_retention_keeps_seven_days():
    assert TopicConfig(name="solace.next").retention_ms == SEVEN_DAYS_MS


def test_a_topic_is_asked_for_with_short_segments():
    """Kafka deletes whole segments: with its default of 7 days for one, the first event in it lives up to 14 days."""
    for spec in plan_topics(TOPIC_CONFIGS.values(), broker_count=1):
        assert spec.configs["segment.ms"] == str(SEGMENT_MS), spec.name


# --- topics that exist already -----------------------------------------------------------------------------------------


class _Admin:
    """aiokafka's admin client over ``topics``: per topic what is set on it. ``alter_configs`` replaces all of that."""

    def __init__(self, topics: dict[str, dict[str, str]], *, refuse: int = 0, describe_error: Exception | None = None,
                 defaults: dict[str, str] | None = None) -> None:
        self.topics, self.refuse, self.describe_error = topics, refuse, describe_error
        self.defaults = {"retention.ms": str(SEVEN_DAYS_MS), "segment.ms": str(SEVEN_DAYS_MS),
                         "min.insync.replicas": "1"} | (defaults or {})
        self.altered: list[str] = []
        self.created: list[str] = []

    async def start(self) -> None: ...

    async def close(self) -> None: ...

    async def describe_topics(self) -> list[dict[str, Any]]:
        return [{"topic": name, "partitions": [{}] * 4} for name in self.topics]

    async def describe_cluster(self) -> dict[str, Any]:
        return {"brokers": [{}]}

    async def create_topics(self, new_topics: list[Any]) -> Any:
        self.created += [topic.name for topic in new_topics]
        self.topics |= {topic.name: dict(topic.topic_configs) for topic in new_topics}
        return SimpleNamespace(topic_errors=[(topic.name, 0, None) for topic in new_topics])

    async def describe_configs(self, resources: list[Any]) -> list[Any]:
        if self.describe_error is not None:
            raise self.describe_error
        answers = []
        for resource in resources:
            own = self.topics[resource.name]
            entries = [(key, own.get(key, value), False, TOPIC_CONFIG if key in own else BROKER_DEFAULT, False, [])
                       for key, value in (self.defaults | own).items()]
            answers.append((0, None, 2, resource.name, entries))
        return [SimpleNamespace(API_VERSION=2, resources=answers)]

    async def alter_configs(self, resources: list[Any]) -> list[Any]:
        for resource in resources:
            self.altered.append(resource.name)
            if not self.refuse:
                self.topics[resource.name] = dict(resource.configs)
        return [SimpleNamespace(resources=[(self.refuse, "synthetic", 2, r.name) for r in resources])]


async def _ensure(admin: _Admin, *configs: TopicConfig) -> tuple[list[str], list[dict[str, Any]]]:
    with capture_logs() as logs:
        created = await ensure_topics(SETTINGS, configs or None, admin_factory=lambda **_: admin)
    return created, logs


@pytest.mark.parametrize("retention", [NINETY_DAYS, "-1"], ids=["ninety-days", "without-end"])
async def test_a_longer_retention_is_changed_and_the_other_settings_stay(retention):
    admin = _Admin({"solace.assessments": {"retention.ms": retention, "min.insync.replicas": "2", "cleanup.policy": "delete"}})
    _, logs = await _ensure(admin, TOPIC_CONFIGS[SolaceTopic.ASSESSMENTS])
    assert admin.topics["solace.assessments"] == {
        "retention.ms": str(SEVEN_DAYS_MS), "segment.ms": str(SEGMENT_MS), "min.insync.replicas": "2",
        "cleanup.policy": "delete"}
    [line] = [entry for entry in logs if entry["event"] == "kafka_topic_retention_shortened"]
    assert (line["topic"], line["before_ms"], line["retention_ms"], line["log_level"]) == (
        "solace.assessments", int(retention), SEVEN_DAYS_MS, "warning")


async def test_a_topic_that_a_broker_made_by_itself_does_not_keep_the_retention_of_the_broker():
    admin = _Admin({"solace.therapy": {}}, defaults={"retention.ms": NINETY_DAYS})
    await _ensure(admin, TOPIC_CONFIGS[SolaceTopic.THERAPY])
    assert admin.topics["solace.therapy"]["retention.ms"] == str(SEVEN_DAYS_MS)


async def test_a_shorter_retention_is_never_made_longer():
    a_day = {"retention.ms": "86400000", "segment.ms": "3600000"}
    admin = _Admin({"solace.memory": dict(a_day)})
    _, logs = await _ensure(admin, TOPIC_CONFIGS[SolaceTopic.MEMORY])
    assert admin.altered == [] and admin.topics["solace.memory"] == a_day and logs == []
    # also when only its segments are too long
    admin = _Admin({"solace.memory": {"retention.ms": "86400000"}})
    await _ensure(admin, TOPIC_CONFIGS[SolaceTopic.MEMORY])
    assert admin.topics["solace.memory"] == {"retention.ms": "86400000", "segment.ms": str(SEGMENT_MS)}


async def test_a_second_start_changes_nothing_and_the_audit_topic_is_left_alone():
    admin = _Admin({topic.value: {"retention.ms": NINETY_DAYS} for topic in SolaceTopic})
    await _ensure(admin)
    assert sorted(admin.altered) == sorted(topic.value for topic in SolaceTopic if topic is not SolaceTopic.AUDIT)
    assert admin.topics["solace.audit"] == {"retention.ms": NINETY_DAYS}
    admin.altered.clear()
    _, logs = await _ensure(admin)
    assert admin.altered == [] and logs == []


@pytest.mark.parametrize("failure", [{"refuse": TopicAuthorizationFailedError.errno},
                                     {"describe_error": ConnectionError("synthetic")}], ids=["refused", "unreadable"])
async def test_a_retention_that_cannot_be_changed_is_an_error_line_and_holds_up_no_crisis_event(failure):
    """The service would not become ready, and the crisis topics matter more than an old event that lives longer."""
    admin = _Admin({"solace.assessments": {"retention.ms": NINETY_DAYS}}, **failure)
    created, logs = await _ensure(admin)
    assert "solace.safety" in created
    lines = [entry for entry in logs if entry["event"] == "kafka_topic_retention_not_shortened"]
    assert [(entry["log_level"], entry["topics"]) for entry in lines] == [("error", ["solace.assessments"])]
    assert "synthetic" not in str(lines)


# --- a retention that could not be shortened is tried again (fix round 1) --------------------------------------------------

NOT_SHORTENED = "kafka_topic_retention_not_shortened"


async def _until(condition, timeout: float = 5.0) -> None:
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.005)


def _retries() -> list[asyncio.Task[Any]]:
    return [task for task in asyncio.all_tasks() if "_go_on_shortening" in repr(task.get_coro())]


@pytest.fixture
def fast(monkeypatch):
    monkeypatch.setattr(topics, "RETENTION_RETRY_BASE_SECONDS", 0.01, raising=False)
    monkeypatch.setattr(topics, "RETENTION_RETRY_MAX_SECONDS", 0.02, raising=False)


@pytest.fixture
async def running(monkeypatch, fast):
    """Starts a plane whose broker is the given admin; it stops at the end of the test."""
    planes: list[ServiceEventPlane] = []

    async def start(admin: _Admin) -> ServiceEventPlane:
        monkeypatch.setattr(service_plane, "ensure_topics", partial(ensure_topics, admin_factory=lambda **_: admin))
        plane = ServiceEventPlane("svc-f10", pool=None, kafka_settings=SETTINGS, strict=False, watch_lag=())
        plane.publisher._producer = MockKafkaProducerAdapter()
        planes.append(plane)
        await plane.start()
        return plane

    yield start
    for plane in planes:
        await plane.stop()


class _FailsFirst(_Admin):
    """Its first ``fails`` questions about the settings break off, or hang."""

    def __init__(self, *args: Any, fails: int, hangs: bool = False, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.fails, self.hangs, self.asked = fails, hangs, []

    async def describe_configs(self, resources: list[Any]) -> list[Any]:
        self.asked.append([resource.name for resource in resources])
        if len(self.asked) <= self.fails:
            if self.hangs:
                await asyncio.sleep(3600)
            raise ConnectionError("synthetic")
        return await super().describe_configs(resources)


async def test_a_service_that_runs_shortens_the_retention_once_the_broker_answers(running):
    admin = _FailsFirst({"solace.assessments": {"retention.ms": NINETY_DAYS}}, fails=2)
    with capture_logs() as logs:
        plane = await running(admin)
        assert plane._topics_ensured  # the crisis topics do not wait for it
        await _until(lambda: admin.topics["solace.assessments"]["retention.ms"] == str(SEVEN_DAYS_MS))
        await _until(lambda: not _retries())  # and it ends
    assert admin.asked == [["solace.assessments"]] * 3
    assert [e["log_level"] for e in logs if e["event"] == NOT_SHORTENED] == ["error"] * 2


async def test_only_the_topics_that_are_left_are_tried_again(running):
    class _RefusesOne(_Admin):
        async def alter_configs(self, resources: list[Any]) -> list[Any]:
            asked.append(sorted(resource.name for resource in resources))
            self.refuse = TopicAuthorizationFailedError.errno
            refused = await super().alter_configs([r for r in resources if r.name == "solace.memory" and len(asked) < 3])
            self.refuse = 0
            done = await super().alter_configs([r for r in resources if r.name != "solace.memory" or len(asked) >= 3])
            return refused + done

    asked: list[list[str]] = []
    admin = _RefusesOne({name: {"retention.ms": NINETY_DAYS} for name in ("solace.memory", "solace.therapy")})
    await running(admin)
    await _until(lambda: not _retries())
    assert asked == [["solace.memory", "solace.therapy"], ["solace.memory"], ["solace.memory"]]
    assert {topic["retention.ms"] for topic in admin.topics.values()} - {"-1"} == {str(SEVEN_DAYS_MS)}


async def test_a_refusal_is_told_again_and_again_until_the_plane_stops(running):
    admin = _Admin({"solace.assessments": {"retention.ms": NINETY_DAYS}}, refuse=TopicAuthorizationFailedError.errno)
    with capture_logs() as logs:
        plane = await running(admin)
        await _until(lambda: len(admin.altered) >= 4)
        assert len(_retries()) == 1
        await plane.stop()
        assert _retries() == []
    lines = [e for e in logs if e["event"] == NOT_SHORTENED]
    assert len(lines) >= 4 and {tuple(e["topics"]) for e in lines} == {("solace.assessments",)}


async def test_a_retry_that_does_not_reach_the_broker_is_followed_by_another_one(fast):
    class _GoesAway(_Admin):
        starts = 0

        async def start(self) -> None:
            self.starts += 1
            if self.starts in (2, 3):
                raise ConnectionError("synthetic address")

    admin = _GoesAway({"solace.assessments": {"retention.ms": NINETY_DAYS}}, refuse=TopicAuthorizationFailedError.errno)
    with capture_logs() as logs:
        await ensure_topics(SETTINGS, [TOPIC_CONFIGS[SolaceTopic.ASSESSMENTS]], admin_factory=lambda **_: admin)
        await _until(lambda: admin.starts >= 3)
        admin.refuse = 0
        await _until(lambda: admin.topics["solace.assessments"]["retention.ms"] == str(SEVEN_DAYS_MS))
    lines = [e for e in logs if e["event"] == NOT_SHORTENED]
    assert [e["error_type"] for e in lines][1:3] == ["ConnectionError"] * 2 and "address" not in str(logs)


@pytest.mark.parametrize("error", [None, asyncio.CancelledError()], ids=["hangs", "cancelled-by-the-client"])
async def test_a_question_that_ends_badly_does_not_hold_up_the_readiness(running, monkeypatch, error):
    monkeypatch.setattr(topics, "RETENTION_ATTEMPT_SECONDS", 0.05, raising=False)
    admin = _FailsFirst({"solace.assessments": {"retention.ms": NINETY_DAYS}}, fails=1, hangs=True)
    if error is not None:
        async def breaks_off(resources: list[Any]) -> list[Any]:
            del admin.describe_configs
            raise error
        admin.describe_configs = breaks_off
    began = time.monotonic()
    plane = await running(admin)
    assert time.monotonic() - began < 2 and plane._topics_ensured
    await _until(lambda: admin.topics["solace.assessments"]["retention.ms"] == str(SEVEN_DAYS_MS))


async def test_a_topic_that_was_refused_leaves_the_retry_to_the_caller():
    """The caller tries all of it again, so a second task would only do the same."""
    class _RefusesTopics(_Admin):
        async def create_topics(self, new_topics: list[Any]) -> Any:
            return SimpleNamespace(topic_errors=[(topic.name, TopicAuthorizationFailedError.errno, None) for topic in new_topics])

    admin = _RefusesTopics({"solace.assessments": {"retention.ms": NINETY_DAYS}}, describe_error=ConnectionError("synthetic"))
    with pytest.raises(TopicAuthorizationFailedError):
        await ensure_topics(SETTINGS, admin_factory=lambda **_: admin)
    assert _retries() == []


def test_the_retry_logs_more_often_than_the_short_part_of_a_log_alert_lasts():
    """That part looks back 5 minutes. With a longer pause it would end and mail again for every attempt."""
    assert 0 < topics.RETENTION_RETRY_BASE_SECONDS <= topics.RETENTION_RETRY_MAX_SECONDS <= 270
