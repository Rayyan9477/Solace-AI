"""MVP-353 (WS-06.10): backlog, lag and dead letters of the crisis pipeline are visible on ``/metrics``."""
from __future__ import annotations

import asyncio
import importlib
import re
import time
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import aiokafka
import aiokafka.admin
import pytest
import yaml
from prometheus_client import REGISTRY
from structlog.testing import capture_logs

import solace_events
from solace_events import service_plane
from solace_events.config import ConsumerSettings, KafkaSettings
from solace_events.consumer import AIOKafkaConsumerAdapter, EventConsumer, MockKafkaConsumerAdapter
from solace_events.dead_letter import DeadLetterRecord, DeadLetterStore
from solace_events.errors import (
    EventPlaneNotStartedError,
    EventPublishError,
    NonRetryableEventError,
)
from solace_events.publisher import (
    EventPublisher,
    InMemoryOutboxStore,
    MockKafkaProducerAdapter,
    create_publisher,
)
from solace_events.schemas import CrisisDetectedEvent, CrisisLevel
from solace_events.service_plane import CRISIS_LAG_WATCH, ServiceEventPlane, record_publish_failure

CRISIS = "safety.crisis.detected"
SAFETY = "solace.safety"
RULES = Path(__file__).resolve().parents[2] / "infrastructure/prometheus/rules/solace.yml"
PENDING = "solace_outbox_pending"
OLDEST = "solace_outbox_oldest_pending_seconds"
LAG = "solace_consumer_lag"
DLQ = "solace_dlq_unresolved"
PUBLISH_FAILURES = "solace_event_publish_failures_total"
HANDLER_FAILURES = "solace_consumer_handler_failures_total"


def _value(name: str, labels: dict[str, str]) -> float | None:
    return REGISTRY.get_sample_value(name, labels)


def _crisis() -> CrisisDetectedEvent:
    return CrisisDetectedEvent(user_id=uuid4(), session_id=uuid4(), crisis_level=CrisisLevel.CRITICAL,
                               trigger_indicators=["synthetic_indicator"], detection_layer=1,
                               confidence=Decimal("0.9"), escalation_action="page_on_call")


async def _wait_until(condition: Callable[[], Any], timeout: float = 2.0) -> None:
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.005)


async def _noop(event: Any) -> None: ...


async def _always_fail(event: Any) -> None:
    raise RuntimeError("synthetic failure")


class _NeverStartsProducer(MockKafkaProducerAdapter):
    async def start(self) -> None:
        raise ConnectionError("broker not listening")


@pytest.fixture(autouse=True)
def _events_on(monkeypatch):
    monkeypatch.setenv("EVENTS_ENABLED", "true")


def _plane(service: str, **kwargs: Any) -> ServiceEventPlane:
    return ServiceEventPlane(service, **{"pool": None, "strict": False, "use_mock": True,
                                         "metrics_interval_seconds": 0.02, **kwargs})


# --- Outbox ---------------------------------------------------------------------------------------------------------


async def test_mvp_353_outbox_backlog_gauges_track_undrained_rows():
    plane = _plane("svc-353a", metrics_interval_seconds=0.05)
    plane.publisher._producer = _NeverStartsProducer()  # stays disconnected
    await plane.start()
    try:
        for _ in range(3):
            await plane.publish(_crisis())
        await asyncio.sleep(0.3)
        assert _value(PENDING, {"service": "svc-353a"}) == 3
        assert _value(OLDEST, {"service": "svc-353a"}) > 0.0
    finally:
        await plane.stop()


async def test_mvp_353_an_empty_outbox_and_dead_letter_store_are_exported_as_zero():
    """A gauge that appears only with the first problem looks the same as one that nobody exports."""
    plane = _plane("svc-353z", metrics_interval_seconds=60.0)  # the first sample does not wait for the interval
    plane.subscribe(SAFETY, [CRISIS], _noop, group_id="g-353z")
    await plane.start()
    try:
        await _wait_until(lambda: _value(LAG, {"group": "g-353z", "topic": SAFETY}) == 0)
        assert _value(PENDING, {"service": "svc-353z"}) == 0 == _value(OLDEST, {"service": "svc-353z"})
        assert _value(DLQ, {"group": "g-353z"}) == 0 == _value(DLQ, {"group": "outbox:svc-353z"})
    finally:
        await plane.stop()


async def test_mvp_353_pending_stats_counts_claimed_rows_of_its_own_service_only():
    store = InMemoryOutboxStore(source_service="svc-353p")
    assert await store.pending_stats() == (0, 0.0)
    publisher = EventPublisher(MockKafkaProducerAdapter(), store)
    await publisher.start()
    for _ in range(4):
        await publisher.publish(_crisis())
    first, sent, foreign, _ = store._records.values()
    first.created_at = first.created_at.replace(year=first.created_at.year - 1)
    foreign.source_service = "another-service"
    (claimed,) = await store.get_pending(limit=1)
    assert claimed.id == first.id  # PUBLISHING
    count, oldest = await store.pending_stats()
    assert count == 3 and oldest > 300 * 86400
    await store.mark_published(first.id)
    await store.get_pending()
    await store.mark_published(sent.id)
    count, oldest = await store.pending_stats()
    assert count == 1 and 0.0 <= oldest < 60.0
    await publisher.stop()


# --- Dead letters ---------------------------------------------------------------------------------------------------


def _dead_letter(group: str) -> DeadLetterRecord:
    event = _crisis()
    return DeadLetterRecord.from_consumer_failure(
        consumer_group=group, topic=SAFETY, partition=0, offset=0, value=event.to_dict(),
        error=RuntimeError("synthetic failure"), attempts=5, retriable=False, event=event)


async def test_mvp_353_dlq_unresolved_gauge_per_group():
    plane = _plane("svc-353d")
    plane.subscribe(SAFETY, [CRISIS], _noop, group_id="g-353")
    record = _dead_letter("g-353")
    await plane._dlq_store.save(record)
    await plane.start()
    try:
        await _wait_until(lambda: _value(DLQ, {"group": "g-353"}) == 1)
        await plane._dlq_store.mark_resolved(record.id)
        await _wait_until(lambda: _value(DLQ, {"group": "g-353"}) == 0)
    finally:
        await plane.stop()


async def test_mvp_353_a_dead_lettered_outbox_event_is_visible_for_a_service_that_only_publishes():
    plane = _plane("svc-353o")
    await plane._dlq_store.save(_dead_letter("outbox:svc-353o"))
    await plane.start()
    try:
        await _wait_until(lambda: _value(DLQ, {"group": "outbox:svc-353o"}) == 1)
    finally:
        await plane.stop()


# --- Counters -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("error,attempts", [(RuntimeError, 5), (NonRetryableEventError, 1)])
async def test_mvp_353_handler_failures_are_counted_per_attempt(error, attempts):
    labels = {"group": f"g-353f-{error.__name__}", "event_type": CRISIS}

    async def fail(event: Any) -> None:
        raise error("synthetic failure")

    consumer = EventConsumer(MockKafkaConsumerAdapter(), dlq_store=DeadLetterStore(), consumer_group=labels["group"],
                             retry_base_seconds=0.0)
    consumer.register_handler(CRISIS, fail)
    assert _value(HANDLER_FAILURES, labels) == 0.0  # increase() never sees the first failure of a series born at 1
    await consumer._process_message(SAFETY, 0, 0, _crisis().to_dict())
    assert _value(HANDLER_FAILURES, labels) == attempts


async def test_mvp_353_a_message_that_is_no_event_makes_no_series():
    """The producer chooses that text: one bad producer could fill Prometheus, or put user text in a label."""
    consumer = EventConsumer(MockKafkaConsumerAdapter(), dlq_store=DeadLetterStore(), consumer_group="g-353m",
                             retry_base_seconds=0.0)
    consumer.register_default_handler(_always_fail)
    for value in ({"event_type": "made up by the producer"}, {"event_type": CRISIS, "user_id": "x"}, b"\xff"):
        await consumer._process_message(SAFETY, 0, 0, value)
    series = [s.labels for m in REGISTRY.collect() for s in m.samples if s.name == HANDLER_FAILURES]
    assert series and not [labels for labels in series if labels["group"] == "g-353m"]


async def test_mvp_353_outbox_write_failures_are_counted():
    class Broken(InMemoryOutboxStore):
        async def save(self, record: Any, *, conn: Any = None) -> None:
            raise ConnectionError("synthetic failure")

    labels = {"service": "svc-353w"}
    publisher = EventPublisher(MockKafkaProducerAdapter(), Broken(source_service="svc-353w"))
    assert _value(PUBLISH_FAILURES, labels) == 0.0  # before the first scrape, so the first failure alerts
    await publisher.start()
    with pytest.raises(EventPublishError):
        await publisher.publish(_crisis())
    assert _value(PUBLISH_FAILURES, labels) == 1.0
    await publisher.stop()


async def test_mvp_353_every_failed_publish_of_a_plane_counts_once():
    labels = {"service": "svc-353c"}
    plane = _plane("svc-353c")
    assert _value(PUBLISH_FAILURES, labels) == 0.0
    with pytest.raises(EventPlaneNotStartedError):
        await plane.publish(_crisis())
    assert _value(PUBLISH_FAILURES, labels) == 1.0
    await plane.start()
    try:
        await plane.publish(_crisis())
        assert _value(PUBLISH_FAILURES, labels) == 1.0
        with pytest.raises(EventPublishError):
            await plane.publish(SimpleNamespace(event_type="not an event"), conn=None)  # fails before the store
        assert (_value(PUBLISH_FAILURES, labels), plane.publish_failures) == (2.0, 1)
    finally:
        await plane.stop()


async def test_mvp_353_a_publish_that_its_caller_gave_up_is_left_to_the_caller():
    """WS-10.3 counts its timed-out attempts with ``record_publish_failure``; twice would overstate them."""
    class Hanging(InMemoryOutboxStore):
        async def save(self, record: Any, *, conn: Any = None) -> None:
            await asyncio.Event().wait()

    publisher = EventPublisher(MockKafkaProducerAdapter(), Hanging(source_service="svc-353g"))
    await publisher.start()
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.01):
            await publisher.publish(_crisis())
    assert _value(PUBLISH_FAILURES, {"service": "svc-353g"}) == 0.0
    await publisher.stop()


async def test_mvp_353_a_publisher_without_an_outbox_counts_under_its_service():
    publisher = create_publisher(use_mock=True, use_outbox=False, source_service="svc-353x")
    await publisher.start()
    publisher._producer._started = False
    with pytest.raises(RuntimeError):
        await publisher.publish(_crisis())
    assert _value(PUBLISH_FAILURES, {"service": "svc-353x"}) == 1.0
    await publisher.stop()


def test_crisis_review_f11_record_publish_failure_counts_for_the_service():
    before = _value(PUBLISH_FAILURES, {"service": "svc-f11"}) or 0.0
    record_publish_failure("svc-f11")
    assert _value(PUBLISH_FAILURES, {"service": "svc-f11"}) == before + 1


# --- Lag ------------------------------------------------------------------------------------------------------------


class _FakeBroker:
    """Stands in for the two aiokafka clients that the lag comes from."""

    def __init__(self) -> None:
        self.partitions = {SAFETY: 4, "solace.users": 1}
        self.committed: dict[str, dict[int, int | None]] = {}
        self.earliest: dict[tuple[str, int], int] = {}
        self.end: dict[tuple[str, int], int] = {}
        self.silent_groups: set[str] = set()
        self.hanging_groups: set[str] = set()
        self.arriving: list[tuple[str, int]] = []  # messages that arrive once the commits were read
        self.hang = False
        self.open: list[Any] = []
        self.made = 0
        self.consumer_params: list[dict[str, Any]] = []
        self.request_timeouts_ms: list[int] = []

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        broker = self

        class Client:
            def __init__(self, **params: Any) -> None:
                broker.made += 1
                broker.request_timeouts_ms.append(params["request_timeout_ms"])

            async def start(self) -> None:
                broker.open.append(self)
                if broker.hang:
                    await asyncio.Event().wait()

            async def close(self) -> None:
                if self in broker.open:
                    broker.open.remove(self)

            stop = close

        class Admin(Client):
            async def describe_topics(self, topics: Any = None) -> list[dict[str, Any]]:
                assert topics is None, "a topic asked for by name is created by a broker with auto-creation"
                return [{"error_code": 0, "topic": t, "partitions": [{"partition": p} for p in range(n)]}
                        for t, n in broker.partitions.items()]

            async def list_consumer_group_offsets(self, group_id: str, partitions: Any = None) -> dict[Any, Any]:
                if group_id in broker.hanging_groups:
                    await asyncio.Event().wait()
                if group_id in broker.silent_groups:  # aiokafka drops a group-level error, and the answer is empty
                    return {}
                offsets = broker.committed.get(group_id, {})
                for partition in broker.arriving:
                    broker.end[partition] += 1
                return {tp: SimpleNamespace(offset=-1 if offsets.get(tp.partition) is None else offsets[tp.partition])
                        for tp in partitions}

        class Consumer(Client):
            def __init__(self, **params: Any) -> None:
                super().__init__(**params)
                broker.consumer_params.append(params)

            async def end_offsets(self, partitions: Any) -> dict[Any, int]:
                return {tp: broker.end.get(tuple(tp), 0) for tp in partitions}

            async def beginning_offsets(self, partitions: Any) -> dict[Any, int]:
                return {tp: broker.earliest.get(tuple(tp), 0) for tp in partitions}

        monkeypatch.setattr(aiokafka, "AIOKafkaConsumer", Consumer)
        monkeypatch.setattr(aiokafka.admin, "AIOKafkaAdminClient", Admin)


@pytest.fixture
def broker(monkeypatch) -> _FakeBroker:
    fake = _FakeBroker()
    fake.install(monkeypatch)
    return fake


async def _adapter(group: str, topics: list[str]) -> AIOKafkaConsumerAdapter:
    adapter = AIOKafkaConsumerAdapter(KafkaSettings(), ConsumerSettings(group_id=group))
    await adapter.subscribe(topics)
    return adapter


async def test_crisis_review_f13_lag_counts_partitions_this_member_does_not_hold(broker):
    broker.committed["g"] = {0: 5, 1: 2, 2: None, 3: 0}
    broker.end = {(SAFETY, 0): 5, (SAFETY, 1): 3, (SAFETY, 2): 1, (SAFETY, 3): 0}
    adapter = await _adapter("g", [SAFETY])  # it has no assignment, and no connection of its own
    assert await adapter.lag() == {SAFETY: 2}


async def test_mvp_353_lag_without_a_commit_counts_from_the_earliest_offset(broker):
    broker.end, broker.earliest = {(SAFETY, 1): 40}, {(SAFETY, 1): 37}
    assert await (await _adapter("g", [SAFETY])).lag() == {SAFETY: 3}


async def test_mvp_353_lag_leaves_out_a_topic_that_does_not_exist(broker):
    assert await (await _adapter("g", [SAFETY, "solace.absent"])).lag() == {SAFETY: 0}


async def test_mvp_353_a_commit_newer_than_the_end_offset_is_no_negative_lag(broker):
    broker.committed["g"], broker.end = {0: 9, 1: 0}, {(SAFETY, 0): 7, (SAFETY, 1): 1}
    assert await (await _adapter("g", [SAFETY])).lag() == {SAFETY: 1}


async def test_mvp_353_a_message_that_arrives_during_the_sample_is_no_lag(broker):
    """Ten planes sample all the time: steady traffic would look like a consumer that never catches up."""
    broker.committed["g"], broker.end, broker.arriving = {0: 7, 1: 0, 2: 0, 3: 0}, {(SAFETY, 0): 7}, [(SAFETY, 0)]
    assert await (await _adapter("g", [SAFETY])).lag() == {SAFETY: 0}


async def test_mvp_353_an_answer_without_the_partitions_is_a_failure_and_not_a_missing_commit(broker):
    """While the broker loads the group's offsets it answers so, and the whole topic would count as lag."""
    broker.silent_groups.add("g")
    broker.end = {(SAFETY, 0): 900}
    with pytest.raises(RuntimeError):
        await (await _adapter("g", [SAFETY])).lag()
    assert broker.open == []


async def test_mvp_353_the_lag_clients_join_no_group_and_are_closed_every_time(broker):
    adapter = await _adapter("g", [SAFETY])
    await adapter.lag()
    assert broker.made == 2 and broker.open == []
    # with the group's id the client would become a member and take partitions from the crisis consumer
    assert [params.get("group_id") for params in broker.consumer_params] == [None]
    broker.hang = True
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.05):
            await adapter.lag()
    assert broker.open == []


async def test_mvp_353_mock_lag_counts_what_is_not_committed_and_is_mirrored_in_the_metrics():
    adapter = MockKafkaConsumerAdapter()
    consumer = EventConsumer(adapter, dlq_store=DeadLetterStore(), consumer_group="g-353k")
    await consumer.start([SAFETY, "solace.users"])
    for offset in range(3):
        adapter.add_message(SAFETY, 0, offset, {})
    adapter.add_message("solace.users", 0, 0, {})
    await adapter.commit({(SAFETY, 0): 1})
    assert await consumer.lag() == {SAFETY: 2, "solace.users": 1}
    assert consumer.metrics.current_lag == 3
    await consumer.stop()


async def test_mvp_353_the_plane_exports_the_lag_of_its_groups_and_of_the_watched_pair(broker):
    assert CRISIS_LAG_WATCH == (("solace-group-notifications", SAFETY),)
    broker.committed["solace-group-notifications"] = {0: 4, 1: 0, 2: 0, 3: 0}
    broker.committed["g-353q"] = {0: 1}
    broker.end = {(SAFETY, 0): 6, ("solace.users", 0): 4}
    plane = _plane("svc-353q", use_mock=False)
    plane.subscribe("solace.users", ["user.deleted"], _noop, group_id="g-353q")
    await plane._sample_lag()  # not started: the consumer's own client is not under test
    assert _value(LAG, {"group": "solace-group-notifications", "topic": SAFETY}) == 2
    assert _value(LAG, {"group": "g-353q", "topic": "solace.users"}) == 3
    assert plane._groups["g-353q"].consumer.metrics.current_lag == 3
    assert broker.made == 2 and broker.open == []  # one pair of clients for all groups


async def test_mvp_353_one_group_that_cannot_be_read_does_not_hide_the_crisis_group(broker):
    broker.silent_groups.add("g-353r")
    broker.committed["g-watched-r"], broker.end = {0: 0, 1: 0, 2: 0, 3: 0}, {(SAFETY, 0): 1}
    plane = _plane("svc-353r", use_mock=False, watch_lag=(("g-watched-r", SAFETY), ("g-watched-r", "solace.absent")))
    plane.subscribe(SAFETY, [CRISIS], _noop, group_id="g-353r")
    with capture_logs() as logs:
        await plane._sample_lag()
    assert _value(LAG, {"group": "g-watched-r", "topic": SAFETY}) == 1
    # not 0, which would say that all is well
    assert _value(LAG, {"group": "g-watched-r", "topic": "solace.absent"}) is None
    assert _value(LAG, {"group": "g-353r", "topic": SAFETY}) is None
    failed = [e for e in logs if e["event"] == "event_metrics_sample_failed"]
    assert {e["source"] for e in failed} == {"lag:g-watched-r", "lag:g-353r"}


async def test_mvp_353_a_group_that_hangs_does_not_keep_the_watched_pair_from_being_read(monkeypatch, broker):
    """The sample is given up as a whole, so what it reads first is all that a hanging group leaves."""
    monkeypatch.setattr(service_plane, "SAMPLE_TIMEOUT_SECONDS", 0.05)
    broker.hanging_groups.add("g-353y")
    broker.committed["g-watched-y"], broker.end = {0: 0, 1: 0, 2: 0, 3: 0}, {(SAFETY, 0): 2}
    plane = _plane("svc-353y", use_mock=False, watch_lag=(("g-watched-y", SAFETY),))
    plane.subscribe(SAFETY, [CRISIS], _noop, group_id="g-353y")
    watched = {"group": "g-watched-y", "topic": SAFETY}
    with capture_logs() as logs:
        sampler = asyncio.create_task(plane._sample_forever("lag", plane._sample_lag))
        try:
            await _wait_until(lambda: _value(LAG, watched) == 2)
            broker.end[(SAFETY, 0)] = 7  # and in the samples after the first
            await _wait_until(lambda: _value(LAG, watched) == 7)
        finally:
            sampler.cancel()
            await asyncio.wait({sampler})
    assert _value(LAG, {"group": "g-353y", "topic": SAFETY}) is None
    assert ("lag", "TimeoutError") in {(e.get("source"), e.get("error_type")) for e in logs}


async def test_mvp_353_one_unanswered_request_does_not_use_up_the_whole_sample(broker):
    await (await _adapter("g", [SAFETY])).lag()
    assert KafkaSettings().get_connection_params()["request_timeout_ms"] / 1000 > service_plane.SAMPLE_TIMEOUT_SECONDS
    assert len(broker.request_timeouts_ms) == 2
    assert max(broker.request_timeouts_ms) / 1000 < service_plane.SAMPLE_TIMEOUT_SECONDS


async def test_mvp_353_a_topic_that_is_gone_takes_its_lag_with_it(broker):
    """The broker answered that there is no such topic. The old 0 would keep CrisisMetricMissing silent."""
    broker.partitions["test.gone"] = 1
    for group in ("g-watched-n", "g-353n"):
        broker.committed[group] = dict.fromkeys(range(4), 0)
    plane = _plane("svc-353n", use_mock=False, watch_lag=(("g-watched-n", SAFETY), ("g-watched-n", "test.gone")))
    plane.subscribe("test.gone", [CRISIS], _noop, group_id="g-353n")
    gone = [{"group": group, "topic": "test.gone"} for group in ("g-watched-n", "g-353n")]
    await plane._sample_lag()
    assert [_value(LAG, labels) for labels in gone] == [0, 0]

    broker.silent_groups.update({"g-watched-n", "g-353n"})  # a read that failed says nothing about the topic
    await plane._sample_lag()
    assert [_value(LAG, labels) for labels in gone] == [0, 0]
    broker.silent_groups.clear()

    del broker.partitions["test.gone"]
    for _ in range(2):  # the second time there is no value left to take away
        await plane._sample_lag()
        assert [_value(LAG, labels) for labels in gone] == [None, None]
    assert _value(LAG, {"group": "g-watched-n", "topic": SAFETY}) == 0

    broker.partitions["test.gone"] = 1
    await plane._sample_lag()
    assert [_value(LAG, labels) for labels in gone] == [0, 0]


@pytest.mark.parametrize("enabled,expected", [("true", {"outbox_poller", "dlq_reaper", "metrics_sampler", "retention_purger"}),
                                              ("false", set())])
async def test_mvp_353_mock_and_disabled_planes_do_not_watch_the_crisis_group(monkeypatch, broker, enabled, expected):
    monkeypatch.setenv("EVENTS_ENABLED", enabled)
    plane = _plane(f"svc-353v-{enabled}", watch_lag=(("g-353v", SAFETY),))
    await plane.start()
    assert set(plane.long_running_tasks()) == expected
    await asyncio.sleep(0.1)
    await plane.stop()
    assert broker.made == 0 and _value(LAG, {"group": "g-353v", "topic": SAFETY}) is None


# --- The sampler ----------------------------------------------------------------------------------------------------


async def test_mvp_353_a_broker_that_hangs_does_not_freeze_the_age_of_the_outbox(monkeypatch):
    """The age matters most exactly when the broker does not answer."""
    plane = _plane("svc-353h")
    plane.publisher._producer = _NeverStartsProducer()
    plane.subscribe(SAFETY, [CRISIS], _noop, group_id="g-353h")
    hanging = asyncio.Event()

    async def hang() -> dict[str, int]:
        hanging.set()
        await asyncio.Event().wait()
        raise AssertionError

    plane._groups["g-353h"].consumer._consumer.lag = hang
    await plane.start()
    try:
        await plane.publish(_crisis())
        await asyncio.wait_for(hanging.wait(), 2.0)
        age = lambda: _value(OLDEST, {"service": "svc-353h"})  # noqa: E731
        await _wait_until(lambda: (age() or 0) > 0)
        seen = age()
        await _wait_until(lambda: age() > seen)
        assert _value(DLQ, {"group": "g-353h"}) == 0
    finally:
        started = time.monotonic()
        await plane.stop()
        assert time.monotonic() - started < 1.0


async def test_mvp_353_a_sample_that_hangs_is_given_up_and_tried_again(monkeypatch):
    monkeypatch.setattr(service_plane, "SAMPLE_TIMEOUT_SECONDS", 0.02)
    plane = _plane("svc-353t")
    healthy, calls = plane._outbox_store.pending_stats, []

    async def hang_once() -> tuple[int, float]:
        calls.append(1)
        if len(calls) == 1:
            await asyncio.Event().wait()
        return await healthy()

    plane._outbox_store.pending_stats = hang_once
    await plane.start()
    try:
        await _wait_until(lambda: _value(PENDING, {"service": "svc-353t"}) == 0)
    finally:
        await plane.stop()


@pytest.mark.parametrize("ends_with", [TimeoutError, None])
async def test_mvp_353_stop_ends_the_sampler_whatever_a_sample_makes_of_its_cancellation(ends_with):
    """asyncpg does it: the release of a silent connection times out, and that error replaces the cancellation."""
    service = f"svc-353w-{ends_with and ends_with.__name__}"
    plane = _plane(service)
    waiting, calls = asyncio.Event(), 0

    async def lose_the_cancellation() -> tuple[int, float]:
        nonlocal calls
        calls += 1
        if calls == 1:
            waiting.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                if ends_with is not None:
                    raise ends_with from None
        return 0, 0.0

    plane._outbox_store.pending_stats = lose_the_cancellation
    with capture_logs() as logs:
        await plane.start()
        sampler = plane.long_running_tasks()["metrics_sampler"]
        try:
            await asyncio.wait_for(waiting.wait(), 2.0)
            await asyncio.wait_for(plane._stop_sampler(), 1.0)
            assert sampler.done() and calls == 1
            assert not [e for e in logs if e["event"] == "event_metrics_sample_failed"]  # it was stopped
        finally:
            sampler.cancel()
            await plane.stop()


@pytest.mark.parametrize("ended_by", ["stop", "sample limit"])
async def test_mvp_353_a_group_that_loses_the_cancellation_does_not_carry_the_lag_sample_on(monkeypatch, ended_by):
    """The next group would be read with the one cancellation spent: nothing ends that read if it hangs."""
    if ended_by == "sample limit":
        monkeypatch.setattr(service_plane, "SAMPLE_TIMEOUT_SECONDS", 0.05)
    reads: list[str] = []

    class Reader:
        def __init__(self, settings: Any) -> None: ...

        async def __aenter__(self) -> Reader:
            return self

        async def __aexit__(self, *exc_info: object) -> None: ...

        async def lag(self, group_id: str, topics: Any) -> dict[str, int]:
            reads.append(group_id)
            if group_id == "g-353x-first":
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    raise ConnectionError("synthetic failure") from None
            await asyncio.Event().wait()
            raise AssertionError

    monkeypatch.setattr(service_plane, "ConsumerLagReader", Reader)
    plane = _plane("svc-353x", use_mock=False, watch_lag=(("g-353x-first", SAFETY), ("g-353x-next", SAFETY)))
    sampler = asyncio.create_task(plane._sample_forever("lag", plane._sample_lag))
    try:
        await _wait_until(lambda: reads)
        if ended_by == "stop":
            sampler.cancel()
            await asyncio.wait({sampler}, timeout=1.0)
            assert sampler.done()
        else:
            await _wait_until(lambda: len(reads) >= 3)  # given up as a whole, and tried again from the start
        assert set(reads) == {"g-353x-first"}
    finally:
        while not sampler.done():
            sampler.cancel()
            await asyncio.wait({sampler}, timeout=0.05)


@pytest.mark.parametrize("error", [ConnectionError("db.internal refused"), asyncio.CancelledError()])
async def test_mvp_353_a_failed_sample_keeps_the_last_value_and_warns_once_a_minute(monkeypatch, error):
    service = f"svc-353e-{type(error).__name__}"
    plane = _plane(service)
    plane.publisher._producer = _NeverStartsProducer()
    failures = 0

    async def broken() -> tuple[int, float]:
        nonlocal failures
        failures += 1
        raise error

    with capture_logs() as logs:
        await plane.start()
        try:
            await plane.publish(_crisis())
            await _wait_until(lambda: _value(PENDING, {"service": service}) == 1)
            plane._outbox_store.pending_stats = broken
            await _wait_until(lambda: failures >= 5)
            assert _value(PENDING, {"service": service}) == 1
            assert not plane.long_running_tasks()["metrics_sampler"].done()
            warned = [e for e in logs if e["event"] == "event_metrics_sample_failed"]
            assert [(e["log_level"], e["source"], e["error_type"]) for e in warned] == [
                ("warning", "outbox", type(error).__name__)]
            assert "db.internal" not in str(warned)
            monkeypatch.setattr(service_plane, "SAMPLE_ERROR_LOG_INTERVAL_SECONDS", 0.0)
            await _wait_until(lambda: len([e for e in logs if e["event"] == "event_metrics_sample_failed"]) >= 2)
        finally:
            await plane.stop()


async def test_mvp_353_a_store_without_the_new_method_is_a_failed_sample_only():
    plane = _plane("svc-353s")
    plane._outbox_store = object()
    await plane.start()
    try:
        await _wait_until(lambda: _value(DLQ, {"group": "outbox:svc-353s"}) == 0)
        await asyncio.sleep(0.05)
        assert not plane.long_running_tasks()["metrics_sampler"].done()
        assert _value(PENDING, {"service": "svc-353s"}) is None
    finally:
        await plane.stop()


async def test_mvp_353_stop_ends_the_connector_whatever_the_producer_makes_of_its_cancellation():
    """The connector retries for ever like the sampler, and ``stop`` cancels it once."""
    waiting, calls = asyncio.Event(), 0

    class Producer(MockKafkaProducerAdapter):
        async def start(self) -> None:
            nonlocal calls
            calls += 1
            waiting.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                raise ConnectionError("synthetic failure") from None

    publisher = EventPublisher(Producer(), InMemoryOutboxStore())
    connector = publisher._connector = asyncio.create_task(publisher._connect(asyncio.Event()))
    try:
        await asyncio.wait_for(waiting.wait(), 2.0)
        await asyncio.wait_for(publisher.stop(), 1.0)
        assert connector.done() and calls == 1
    finally:
        connector.cancel()


# --- The contract with the alert rules --------------------------------------------------------------------------------


def test_mvp_353_the_metric_names_and_labels_are_the_ones_the_alert_rules_use():
    from solace_events import metrics

    # name -> labels, as Prometheus stores them (IF-05, frozen)
    exported = {PENDING: {"service"}, OLDEST: {"service"}, LAG: {"group", "topic"}, DLQ: {"group"},
                PUBLISH_FAILURES: {"service"}, HANDLER_FAILURES: {"group", "event_type"},
                "solace_event_payload_redactions_total": {"service", "event_type"}}  # WS-06.12, beyond the IF-05 six
    built = {}
    for metric in vars(metrics).values():
        if hasattr(metric, "_labelnames"):
            (family,) = metric.describe()
            built[family.name + ("_total" if family.type == "counter" else "")] = set(metric._labelnames)
    assert built == exported
    used = set()
    for group in yaml.safe_load(RULES.read_text(encoding="utf-8"))["groups"]:
        for rule in group["rules"]:
            for name, matchers in re.findall(r"(solace_\w+)(?:\{([^}]*)\})?", rule["expr"]):
                if name in exported:
                    used.add(name)
                    assert set(re.findall(r"(\w+)=", matchers)) <= exported[name], rule["alert"]
                    aggregated = re.search(r"by \(([^)]*)\)", rule["expr"])
                    if aggregated:
                        assert set(aggregated.group(1).split(", ")) <= exported[name], rule["alert"]
    assert used == {OLDEST, LAG, DLQ, PUBLISH_FAILURES}


def test_mvp_353_a_second_import_reuses_the_series():
    from solace_events import metrics

    before = metrics.OUTBOX_PENDING
    assert importlib.reload(metrics).OUTBOX_PENDING is before


def test_mvp_353_the_new_names_are_exported():
    for name in ("CRISIS_LAG_WATCH", "record_publish_failure"):
        assert name in solace_events.__all__ and getattr(solace_events, name) is getattr(service_plane, name)
