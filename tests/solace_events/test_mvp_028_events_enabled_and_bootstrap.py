"""MVP-028 (WS-06.8): one composition root for a service's events, with one ``EVENTS_ENABLED`` flag, a checked broker
address, and one owner for everything it starts.
"""
from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Callable
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid4

import pytest
from structlog.testing import capture_logs

import solace_events
from solace_events import service_plane
from solace_events.config import KafkaSettings, SolaceTopic
from solace_events.dead_letter import DeadLetterRecord, DeadLetterStore
from solace_events.errors import (
    EventPlaneConfigError,
    EventPlaneNotStartedError,
    EventPublishError,
    EventStoreSchemaError,
)
from solace_events.publisher import (
    InMemoryIdempotencyStore,
    InMemoryOutboxStore,
    MockKafkaProducerAdapter,
    OutboxStatus,
)
from solace_events.schemas import CrisisDetectedEvent, CrisisLevel
from solace_events.service_plane import (
    ServiceEventPlane,
    get_or_create_service_event_plane,
    get_service_event_plane,
    shutdown_service_event_plane,
    start_service_event_plane,
)

CRISIS = "safety.crisis.detected"
SAFETY = "solace.safety"


def _crisis() -> CrisisDetectedEvent:
    return CrisisDetectedEvent(user_id=uuid4(), session_id=uuid4(), crisis_level=CrisisLevel.CRITICAL,
                               trigger_indicators=["synthetic_indicator"], detection_layer=1,
                               confidence=Decimal("0.9"), escalation_action="page_on_call")


async def _wait_until(condition: Callable[[], Any], timeout: float = 2.0) -> None:
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.005)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("EVENTS_ENABLED", raising=False)
    monkeypatch.setenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
    service_plane._planes.clear()
    yield
    service_plane._planes.clear()


@contextlib.asynccontextmanager
async def _started(**kwargs: Any):
    plane = ServiceEventPlane("safety-service", pool=None, strict=False, use_mock=True, **kwargs)
    await plane.start()
    try:
        yield plane
    finally:
        await plane.stop()


def _deliver(plane: ServiceEventPlane, group: str, event: Any, *, topic: str = SAFETY, offset: int = 0) -> None:
    plane._groups[group].consumer._consumer.add_message(topic, 0, offset, event.to_dict())


# --- Configuration --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("value", ["false", "0", "no", "off", "", "maybe"])
def test_mvp_028_strict_plane_requires_events_enabled(monkeypatch, value):
    monkeypatch.setenv("EVENTS_ENABLED", value)
    with pytest.raises(EventPlaneConfigError, match="EVENTS_ENABLED"):
        ServiceEventPlane("safety-service", pool=object(), strict=True)     # constructor does no I/O


@pytest.mark.parametrize("value", [None, "true", "1", "YES", " on "])
def test_mvp_028_events_are_enabled_by_default_and_by_any_true_value(monkeypatch, value):
    if value is not None:
        monkeypatch.setenv("EVENTS_ENABLED", value)
    ServiceEventPlane("safety-service", pool=object(), strict=True)


@pytest.mark.parametrize("bootstrap", [None, "", "  ", ",", "localhost:9092", "127.0.0.1:29092", "LOCALHOST", "[::1]:9092",
                                       "::1", "127.0.0.2:9092", "0.0.0.0:9092", "localhost.:9092",
                                       "PLAINTEXT://localhost:9092", "kafka:9092,localhost:9092"])
def test_mvp_028_strict_plane_refuses_localhost_or_unset_broker(monkeypatch, bootstrap):
    if bootstrap is None:
        monkeypatch.delenv("KAFKA_BOOTSTRAP_SERVERS", raising=False)
    else:
        monkeypatch.setenv("KAFKA_BOOTSTRAP_SERVERS", bootstrap)
    with pytest.raises(EventPlaneConfigError, match="KAFKA_BOOTSTRAP_SERVERS") as refused:
        ServiceEventPlane("orchestrator-service", pool=object(), strict=True)
    assert "9092" not in str(refused.value)  # the variable is named, its value is not


def test_mvp_028_strict_plane_checks_the_settings_it_is_given(monkeypatch):
    monkeypatch.delenv("KAFKA_BOOTSTRAP_SERVERS")
    with pytest.raises(EventPlaneConfigError, match="KAFKA_BOOTSTRAP_SERVERS"):
        ServiceEventPlane("safety-service", pool=object(), strict=True,
                          kafka_settings=KafkaSettings(bootstrap_servers="localhost:29092"))
    for servers in ("kafka:9092", "kafka-1:9092, kafka-2:9092", "10.0.0.7:9092"):
        ServiceEventPlane("safety-service", pool=object(), strict=True,
                          kafka_settings=KafkaSettings(bootstrap_servers=servers))


def test_mvp_028_strict_plane_refuses_missing_pool_and_mock():
    with pytest.raises(EventPlaneConfigError, match="pool"):
        ServiceEventPlane("safety-service", pool=None, strict=True)
    with pytest.raises(EventPlaneConfigError, match="mock"):
        ServiceEventPlane("safety-service", pool=object(), strict=True, use_mock=True)


@pytest.mark.parametrize("env", ["staging", "production"])
def test_mvp_028_a_strict_environment_overrides_strict_false(monkeypatch, env):
    monkeypatch.setenv("ENVIRONMENT", env)
    with pytest.raises(EventPlaneConfigError):
        ServiceEventPlane("safety-service", pool=None, strict=False)
    with pytest.raises(EventPlaneConfigError):
        get_or_create_service_event_plane("safety-service", pool=None)
    monkeypatch.setenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
    with pytest.raises(EventPlaneConfigError, match="KAFKA_BOOTSTRAP_SERVERS"):
        ServiceEventPlane("safety-service", pool=object(), strict=False)
    assert service_plane._planes == {}


async def test_mvp_028_a_strict_start_that_is_refused_registers_nothing():
    with pytest.raises(EventPlaneConfigError):
        await start_service_event_plane("safety-service", pool=None, strict=True)
    with pytest.raises(EventPlaneNotStartedError):
        get_service_event_plane()


def test_mvp_028_a_blank_service_name_is_refused():
    with pytest.raises(ValueError, match="service_name"):
        ServiceEventPlane("  ", pool=None, strict=False)


# --- Disabled and in-memory planes ----------------------------------------------------------------------------------


async def test_mvp_028_events_disabled_in_test_is_visible_in_readiness(monkeypatch):
    monkeypatch.setenv("EVENTS_ENABLED", "false")
    plane = await start_service_event_plane("safety-service", pool=None, strict=False, use_mock=True)
    try:
        assert plane.readiness() == (False, "events disabled")
        await plane.publish(_crisis())                       # captured in memory, never raises
        plane.subscribe(SAFETY, [CRISIS], _noop, group_id="g")
        assert plane.poller is None and plane.background_tasks() == {} and plane.consumer_groups() == ()
        assert [r.status for r in plane.publisher._outbox_store._records.values()] == [OutboxStatus.PENDING]
    finally:
        await shutdown_service_event_plane("safety-service")


async def _noop(event: Any) -> None: ...


async def test_mvp_028_a_disabled_plane_keeps_events_in_memory_although_it_has_a_pool(monkeypatch):
    """Rows in ``event_outbox`` would wait there unseen, and all be sent once events are enabled again."""
    monkeypatch.setenv("EVENTS_ENABLED", "false")
    plane = await start_service_event_plane("safety-service", pool=object(), strict=False)
    try:
        assert type(plane.publisher._outbox_store) is InMemoryOutboxStore
        assert type(plane._dlq_store) is DeadLetterStore
        assert type(plane._idempotency_store) is InMemoryIdempotencyStore
        await plane.publish(_crisis(), conn=object())
        assert [r.status for r in plane.publisher._outbox_store._records.values()] == [OutboxStatus.PENDING]
        assert plane.readiness() == (False, "events disabled")
    finally:
        await shutdown_service_event_plane("safety-service")


async def test_mvp_028_mock_plane_drains_and_consumes(monkeypatch):
    monkeypatch.setenv("EVENTS_ENABLED", "true")
    plane = await start_service_event_plane("safety-service", pool=None, strict=False, use_mock=True)
    try:
        ev = _crisis()
        await plane.publish(ev)
        await _wait_until(lambda: plane.publisher._producer.get_messages(), timeout=2.0)
        assert plane.poller is not None and get_service_event_plane() is plane
        assert plane.readiness() == (False, "in-memory outbox (development/test only)")
    finally:
        await shutdown_service_event_plane("safety-service")


@pytest.mark.parametrize("enabled", ["true", "false"])
async def test_mvp_028_a_plane_without_a_pool_takes_conn_and_warns_once(monkeypatch, enabled):
    """The in-memory repositories of development pass a sentinel as ``conn``; every crisis write would fail on it."""
    monkeypatch.setenv("EVENTS_ENABLED", enabled)
    with capture_logs() as logs:
        async with _started() as plane:
            for _ in range(2):
                await plane.publish(_crisis(), conn=object())
            assert plane.publish_failures == 0 and len(plane.publisher._outbox_store._records) == 2
    assert [e["log_level"] for e in logs if e["event"] == "event_plane_conn_ignored_in_memory"] == ["warning"]


# --- Lifecycle ------------------------------------------------------------------------------------------------------


async def test_mvp_028_stop_unregisters_and_leaves_no_task_behind():
    before = asyncio.all_tasks()
    plane = await start_service_event_plane("safety-service", pool=None, strict=False, use_mock=True)
    plane.subscribe(SAFETY, [CRISIS], _noop, group_id="g")
    tasks = plane.long_running_tasks()
    assert set(tasks) == {"outbox_poller", "dlq_reaper", "metrics_sampler", "retention_purger", "consumer:g"}
    assert not any(t.done() for t in tasks.values())
    assert set(plane.background_tasks()) >= set(tasks) and plane.consumer_groups() == ("g",)
    await plane.stop()
    await plane.stop()  # idempotent
    assert asyncio.all_tasks() == before and all(t.done() for t in tasks.values())
    assert plane.poller is None and plane.background_tasks() == {}
    assert plane.readiness() == (False, "event plane not started")
    assert plane.publisher._producer._started is False
    with pytest.raises(EventPlaneNotStartedError):
        get_service_event_plane("safety-service")
    with pytest.raises(EventPlaneNotStartedError):
        await plane.publish(_crisis())


async def test_mvp_028_a_connector_is_a_background_task_but_never_a_long_running_one(monkeypatch):
    """A registered task that ends makes ``/live`` answer 503, and the connector ends once it is connected."""
    down = asyncio.Event()

    async def refuse(self):
        if not down.is_set():
            raise ConnectionError("refused")
        self._started = True

    monkeypatch.setattr(MockKafkaProducerAdapter, "start", refuse)
    plane = ServiceEventPlane("safety-service", pool=object(), strict=False, use_mock=True)
    _memory_stores(plane)
    plane.publisher._connect_backoff_base = 0.01
    await plane.start()
    try:
        assert "producer_connector" in plane.background_tasks()
        assert "producer_connector" not in plane.long_running_tasks()
        assert plane.readiness() == (False, "kafka producer not connected")
        down.set()
        await _wait_until(lambda: plane.readiness() == (True, "ok"))
        assert "producer_connector" not in plane.background_tasks()
    finally:
        await plane.stop()


async def test_mvp_028_start_is_idempotent_and_the_plane_can_start_again():
    plane = await start_service_event_plane("safety-service", pool=None, strict=False, use_mock=True)
    poller, tasks = plane.poller, plane.background_tasks()
    await asyncio.gather(plane.start(), plane.start())
    assert plane.poller is poller and plane.background_tasks() == tasks
    await plane.stop()
    await asyncio.gather(plane.start(), plane.start())
    names = [task.get_coro().__qualname__ for task in asyncio.all_tasks()]
    assert names.count("OutboxPoller._poll_loop") == names.count("DLQReaper._loop") == 1
    assert get_service_event_plane() is plane
    await plane.publish(_crisis())
    await _wait_until(lambda: plane.publisher._producer.get_messages())
    await plane.stop()


class _Breaks:
    async def ensure_table(self) -> None:
        raise EventStoreSchemaError({"processed_events": ["event_id"]})


@pytest.mark.parametrize("part", ["_idempotency_store", "poller", "reaper", "cancel"])
async def test_mvp_028_a_failed_start_stops_everything_it_started(monkeypatch, part):
    """W0 review (WS-12.1, WS-15.1): a bridge leaked its producer when a later start step failed."""
    before = asyncio.all_tasks()
    plane = get_or_create_service_event_plane("safety-service", pool=None, use_mock=True)
    plane.subscribe(SAFETY, [CRISIS], _noop, group_id="g")
    expected: type[BaseException] = RuntimeError
    if part == "_idempotency_store":
        plane._idempotency_store, expected = _Breaks(), EventStoreSchemaError
    else:
        async def broken(self) -> None:
            raise asyncio.CancelledError if part == "cancel" else RuntimeError("boom")

        owner = service_plane.OutboxPoller if part == "poller" else service_plane.DLQReaper
        monkeypatch.setattr(owner, "start", broken)
        expected = asyncio.CancelledError if part == "cancel" else RuntimeError
    with pytest.raises(expected):
        await plane.start()
    assert plane.publisher._producer._started is False and plane.publisher.is_connected is False
    assert asyncio.all_tasks() == before and plane.poller is None
    with pytest.raises(EventPlaneNotStartedError):
        get_service_event_plane()
    await plane.stop()


async def test_mvp_028_stop_ends_within_the_runtimes_step_when_every_part_hangs(monkeypatch):
    """The runtime gives a closer 5 s. A silent broker and a hanging handler must not cut the claim release off."""
    async def hang_and_clean_up_slowly() -> None:
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(1.5)

    class _SilentProducer(MockKafkaProducerAdapter):
        async def send(self, topic, key, value):
            await asyncio.Event().wait()

        async def stop(self):
            await hang_and_clean_up_slowly()

    monkeypatch.setattr("solace_events.publisher.MockKafkaProducerAdapter", _SilentProducer)
    handling = asyncio.Event()

    async def hangs(event):
        handling.set()
        await hang_and_clean_up_slowly()

    plane = ServiceEventPlane("safety-service", pool=None, strict=False, use_mock=True)
    plane.subscribe(SAFETY, [CRISIS], hangs, group_id="g")
    await plane.start()
    _deliver(plane, "g", _crisis())
    await plane.publish(_crisis())
    records = plane.publisher._outbox_store._records.values()
    await _wait_until(lambda: handling.is_set() and [r.status for r in records] == [OutboxStatus.PUBLISHING])
    started = time.monotonic()
    await plane.stop()
    assert time.monotonic() - started < 5.0
    assert [(r.status, r.retry_count) for r in records] == [(OutboxStatus.PENDING, 0)]


async def test_mvp_028_stop_leaves_time_to_release_the_claims_on_a_slow_database():
    async with _started() as plane:
        async def never(topic, key, value):
            await asyncio.Event().wait()

        store, plane.publisher._producer.send = plane.publisher._outbox_store, never
        release = store.reset_to_pending

        async def slow(*args, **kwargs):
            await asyncio.sleep(0.6)
            return await release(*args, **kwargs)

        store.reset_to_pending = slow
        await plane.publish(_crisis())
        await _wait_until(lambda: [r.status for r in store._records.values()] == [OutboxStatus.PUBLISHING])
        await plane.stop()
        assert [(r.status, r.retry_count) for r in store._records.values()] == [(OutboxStatus.PENDING, 0)]


async def test_mvp_028_an_event_a_handler_publishes_while_stopping_is_captured():
    plane = ServiceEventPlane("safety-service", pool=None, strict=False, use_mock=True)
    entered = asyncio.Event()

    async def publishes(event):
        entered.set()
        await asyncio.sleep(0.1)
        await plane.publish(_crisis())

    plane.subscribe(SAFETY, [CRISIS], publishes, group_id="g")
    await plane.start()
    _deliver(plane, "g", _crisis())
    await entered.wait()
    await plane.stop()
    assert plane.publish_failures == 0 and len(plane.publisher._outbox_store._records) == 1


# --- Registry -------------------------------------------------------------------------------------------------------


async def test_mvp_028_registry_hands_out_one_plane_per_service():
    plane = get_or_create_service_event_plane("safety-service", pool=None, use_mock=True)
    assert get_or_create_service_event_plane(service_name="safety-service", pool=None) is plane
    assert get_service_event_plane("safety-service") is get_service_event_plane() is plane
    other = get_or_create_service_event_plane("user-service", pool=None, use_mock=True)
    with pytest.raises(EventPlaneNotStartedError, match="2"):
        get_service_event_plane()
    assert get_service_event_plane("user-service") is other
    with pytest.raises(EventPlaneNotStartedError):
        get_service_event_plane("memory-service")
    await shutdown_service_event_plane()
    assert service_plane._planes == {}
    await shutdown_service_event_plane("safety-service")  # nothing left: no error


async def test_mvp_028_a_second_start_for_a_running_plane_is_refused():
    plane = await start_service_event_plane("safety-service", pool=None, strict=False, use_mock=True)
    with pytest.raises(EventPlaneConfigError, match="already"):
        await start_service_event_plane("safety-service", pool=None, strict=False, use_mock=True)
    assert get_service_event_plane() is plane and plane.poller is not None
    await shutdown_service_event_plane()


async def test_ws06_8_start_runs_the_plane_that_a_bridge_created_and_subscribed_first():
    """A second plane would run without the subscriptions: no crisis consumer, and nothing to say so."""
    seen = []

    async def handler(event):
        seen.append(event.metadata.event_id)

    held = get_or_create_service_event_plane("notification-service", pool=None, use_mock=True)
    held.subscribe(SAFETY, [CRISIS], handler, group_id="g")
    plane = await start_service_event_plane("notification-service", pool=None, strict=False, use_mock=True)
    try:
        assert plane is held and get_service_event_plane() is held and plane.consumer_groups() == ("g",)
        event = _crisis()
        _deliver(plane, "g", event)
        await _wait_until(lambda: seen == [event.metadata.event_id])
        with pytest.raises(EventPlaneConfigError, match="already"):
            await start_service_event_plane("notification-service", pool=None, strict=False, use_mock=True)
    finally:
        await shutdown_service_event_plane()


@pytest.mark.parametrize("created,started,named", [
    ({"pool": None, "use_mock": True}, {"pool": object(), "use_mock": True}, "pool"),
    ({"pool": None, "use_mock": True}, {"pool": None}, "use_mock"),
    ({"pool": None, "kafka_settings": KafkaSettings(bootstrap_servers="kafka-1:9092")}, {"pool": None}, "kafka_settings"),
])
async def test_ws06_8_start_refuses_a_waiting_plane_that_was_built_differently(created, started, named):
    held = get_or_create_service_event_plane("safety-service", **created)
    held.subscribe(SAFETY, [CRISIS], _noop, group_id="g")
    with pytest.raises(EventPlaneConfigError, match=named) as refused:
        await start_service_event_plane("safety-service", strict=False, **started)
    assert "9092" not in str(refused.value)
    assert get_service_event_plane() is held and held.readiness() == (False, "event plane not started")


async def test_ws06_8_a_waiting_plane_is_checked_when_it_is_started_as_strict():
    held = get_or_create_service_event_plane("safety-service", pool=None, use_mock=True)
    with pytest.raises(EventPlaneConfigError, match="pool"):
        await start_service_event_plane("safety-service", pool=None, strict=True, use_mock=True)
    assert held.readiness() == (False, "event plane not started")


async def test_ws06_8_equal_settings_are_not_a_conflict():
    pool = object()
    held = get_or_create_service_event_plane("safety-service", pool=pool, kafka_settings=KafkaSettings(), use_mock=True)
    _memory_stores(held)
    assert await start_service_event_plane("safety-service", pool=pool, strict=False, use_mock=True) is held
    await shutdown_service_event_plane()


async def test_ws06_8_a_stopped_plane_does_not_start_beside_its_successor():
    first = await start_service_event_plane("safety-service", pool=None, strict=False, use_mock=True)
    await first.stop()
    second = await start_service_event_plane("safety-service", pool=None, strict=False, use_mock=True)
    before = asyncio.all_tasks()
    with pytest.raises(EventPlaneConfigError, match="has another"):
        await first.start()
    assert asyncio.all_tasks() == before and get_service_event_plane() is second
    await second.stop()
    await first.start()
    assert get_service_event_plane() is first
    await first.stop()


def test_mvp_028_a_plane_of_a_closed_event_loop_is_not_handed_out():
    async def boot() -> ServiceEventPlane:
        return await start_service_event_plane("safety-service", pool=None, strict=False, use_mock=True)

    dead = asyncio.run(boot())
    with pytest.raises(EventPlaneNotStartedError):
        get_service_event_plane()
    assert get_or_create_service_event_plane("safety-service", pool=None, use_mock=True) is not dead


# --- Publishing -----------------------------------------------------------------------------------------------------


async def test_mvp_028_publish_failures_are_counted_and_raised_without_the_payload():
    class _Fails(InMemoryOutboxStore):
        async def save(self, record, *, conn=None):
            raise RuntimeError(f"cannot encode {record.event_payload}")

    async with _started() as plane:
        plane.publisher._outbox_store = _Fails()
        with pytest.raises(EventPublishError) as failed:
            await plane.publish(_crisis())
        with pytest.raises(EventPublishError) as unreadable:
            await plane.publish(object())
        assert plane.publish_failures == 2
        assert "synthetic_indicator" not in str(failed.value) + str(unreadable.value)


async def test_mvp_028_publish_takes_an_event_of_another_import_root():
    """The orchestrator builds its crisis event from ``src.solace_events``: another class, the same event (WS-10.3)."""
    real = _crisis()

    class _OtherRoot:
        event_type, user_id, metadata = real.event_type, real.user_id, real.metadata

        def to_dict(self) -> dict[str, Any]:
            return real.to_dict()

    async with _started() as plane:
        assert await plane.publish(_OtherRoot()) == real.metadata.event_id
        await _wait_until(lambda: plane.publisher._producer.get_messages())
        assert plane.publisher._producer.get_messages()[0][0] == SAFETY


# --- Subscriptions --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("late", [False, True])
async def test_mvp_028_a_subscription_made_before_or_after_start_is_consumed(late):
    seen: list[UUID] = []

    async def handler(event):
        seen.append(event.metadata.event_id)

    plane = ServiceEventPlane("notification-service", pool=None, strict=False, use_mock=True)
    if not late:
        plane.subscribe(SolaceTopic.SAFETY, [CRISIS], handler, group_id="g")
    await plane.start()
    try:
        if late:
            plane.subscribe(SolaceTopic.SAFETY, [CRISIS], handler, group_id="g")
        event = _crisis()
        _deliver(plane, "g", event)
        await _wait_until(lambda: seen)
        assert seen == [event.metadata.event_id]
        assert plane._groups["g"].consumer._consumer._subscribed_topics == [SAFETY]
    finally:
        await plane.stop()


async def test_mvp_028_a_new_topic_joins_the_running_consumer_of_its_group():
    async with _started() as plane:
        plane.subscribe(SAFETY, [CRISIS], _noop, group_id="g")
        adapter = plane._groups["g"].consumer._consumer
        await _wait_until(lambda: adapter._subscribed_topics == [SAFETY])
        task = plane.long_running_tasks()["consumer:g"]
        plane.subscribe("solace.sessions", ["session.started"], _noop, group_id="g")
        await _wait_until(lambda: adapter._subscribed_topics == [SAFETY, "solace.sessions"])
        assert plane.long_running_tasks()["consumer:g"] is task and not task.done()


async def test_mvp_028_a_group_keeps_retrying_a_topic_it_could_not_add(monkeypatch):
    monkeypatch.setattr(service_plane, "RESUBSCRIBE_RETRY_SECONDS", 0.01)
    async with _started() as plane:
        plane.subscribe(SAFETY, [CRISIS], _noop, group_id="g")
        adapter = plane._groups["g"].consumer._consumer
        await _wait_until(lambda: adapter._subscribed_topics)
        subscribe, calls = adapter.subscribe, []

        async def flaky(topics):
            calls.append(topics)
            if len(calls) < 3:
                raise ConnectionError("rebalance in progress")
            await subscribe(topics)

        adapter.subscribe = flaky
        plane.subscribe("solace.sessions", ["session.started"], _noop, group_id="g")
        await _wait_until(lambda: "solace.sessions" in adapter._subscribed_topics)
        assert len(calls) == 3


async def test_mvp_028_a_handler_subscribed_to_two_topics_runs_once_per_event():
    seen = []

    async def handler(event):
        seen.append(event)

    async with _started() as plane:
        for topic in (SAFETY, "solace.sessions"):
            plane.subscribe(topic, [CRISIS], handler, group_id="g")
        _deliver(plane, "g", _crisis())
        await _wait_until(lambda: seen)
        await asyncio.sleep(0.05)
        assert len(seen) == 1


def test_mvp_028_a_subscription_that_could_never_work_is_refused():
    plane = ServiceEventPlane("notification-service", pool=None, strict=False, use_mock=True)
    plane.subscribe(SAFETY, [CRISIS], _noop, group_id="g", max_attempts=3)
    with pytest.raises(EventPlaneConfigError, match="max_attempts"):
        plane.subscribe(SAFETY, ["safety.escalation.triggered"], _noop, group_id="g", max_attempts=5)
    with pytest.raises(ValueError, match="safety.crisis.detectd"):  # a typo would drop crisis events in silence
        plane.subscribe(SAFETY, ["safety.crisis.detectd"], _noop, group_id="g", max_attempts=3)
    for bad in ([], CRISIS):
        with pytest.raises(ValueError, match="event_types"):
            plane.subscribe(SAFETY, bad, _noop, group_id="g", max_attempts=3)
    assert plane._groups["g"].topics == [SAFETY] and set(plane._redrive_handlers["g"]) == {CRISIS}


async def test_mvp_028_a_consumer_that_cannot_connect_backs_off_and_then_consumes(monkeypatch):
    monkeypatch.setattr(service_plane, "CONNECT_BACKOFF_BASE_SECONDS", 0.01)
    seen = []

    async def handler(event):
        seen.append(event)

    plane = ServiceEventPlane("notification-service", pool=object(), strict=False, use_mock=True)
    _memory_stores(plane)
    plane.subscribe(SAFETY, [CRISIS], handler, group_id="g")
    adapter = plane._groups["g"].consumer._consumer
    connect, attempts = adapter.start, []

    async def flaky():
        attempts.append(1)
        if len(attempts) < 4:
            raise ConnectionError("refused")
        await connect()

    adapter.start = flaky
    await plane.start()
    try:
        assert plane.readiness() == (False, "consumer g not connected")
        _deliver(plane, "g", _crisis())
        await _wait_until(lambda: seen)
        assert len(attempts) == 4 and plane.readiness() == (True, "ok")
    finally:
        await plane.stop()


async def test_mvp_028_a_consume_loop_that_dies_is_started_again(monkeypatch):
    monkeypatch.setattr(service_plane, "CONNECT_BACKOFF_BASE_SECONDS", 0.01)
    seen = []

    async def handler(event):
        seen.append(event)

    async with _started() as plane:
        plane.subscribe(SAFETY, [CRISIS], handler, group_id="g")
        consumer = plane._groups["g"].consumer
        pause, close, failures, closed = consumer._consumer.pause, consumer._consumer.stop, [], []

        async def counted_close():
            closed.append(1)
            await close()

        consumer._consumer.stop = counted_close

        async def breaks_once(topic, partition):
            if not failures:
                failures.append(1)
                raise NotImplementedError
            await pause(topic, partition)

        consumer._consumer.pause = breaks_once
        event = _crisis()
        _deliver(plane, "g", event)
        await _wait_until(lambda: failures)
        _deliver(plane, "g", event, offset=1)
        await _wait_until(lambda: seen)
        assert closed == [1]  # the client of the dead loop, before a new one was made
        assert not plane.long_running_tasks()["consumer:g"].done()


async def test_mvp_028_a_consumer_that_lost_its_loop_is_not_ready_while_it_waits_to_reconnect():
    async with _durable() as plane:
        plane.subscribe(SAFETY, [CRISIS], _noop, group_id="g")
        await _wait_until(lambda: plane.readiness() == (True, "ok"))

        async def broken(topic, partition):
            raise NotImplementedError

        plane._groups["g"].consumer._consumer.pause = broken
        _deliver(plane, "g", _crisis())
        await _wait_until(lambda: plane.readiness() == (False, "consumer g not connected"))


# --- Dead letters ---------------------------------------------------------------------------------------------------


def _dead_letter(event: Any, group: str, **fields: Any) -> DeadLetterRecord:
    return DeadLetterRecord(original_topic=SAFETY, dlq_topic=f"{SAFETY}.dlq", original_event=event.to_dict(),
                            event_type=event.event_type, event_id=event.metadata.event_id, user_id=event.user_id,
                            consumer_group=group, error_message="x", error_type="RuntimeError", **fields)


async def test_mvp_028_the_reaper_serves_every_group_and_the_planes_own_outbox():
    redriven = []

    async def handler(event):
        redriven.append(event.metadata.event_id)

    async with _started(reaper_interval_seconds=0.02) as plane:
        plane.subscribe(SAFETY, [CRISIS], handler, group_id="g")
        ours, sent, foreign = _crisis(), _crisis(), _crisis()
        await plane._dlq_store.save(_dead_letter(ours, "g"))
        await plane._dlq_store.save(_dead_letter(sent, "outbox:safety-service"))
        await plane._dlq_store.save(_dead_letter(foreign, "outbox:user-service"))
        await _wait_until(lambda: redriven and plane.publisher._producer.get_messages())
        assert redriven == [ours.metadata.event_id]
        (message,) = plane.publisher._producer.get_messages()
        assert message[2]["metadata"]["event_id"] == str(sent.metadata.event_id)
        await _wait_until(lambda: sum(not r.resolved for r in plane._dlq_store._records.values()) == 1)


async def test_mvp_028_an_event_the_consumer_handled_is_not_handled_again_by_the_reaper():
    """The consumer and the reaper share one ledger: a dead letter whose redelivery succeeded must not page again."""
    seen = []

    async def handler(event):
        seen.append(event.metadata.event_id)

    async with _started(reaper_interval_seconds=0.02) as plane:
        plane.subscribe(SAFETY, [CRISIS], handler, group_id="g")
        event = _crisis()
        _deliver(plane, "g", event)
        await _wait_until(lambda: seen)
        record = _dead_letter(event, "g")
        await plane._dlq_store.save(record)
        await _wait_until(lambda: record.resolved)
        assert record.resolution_notes == "already processed" and len(seen) == 1


async def test_mvp_028_a_dead_letter_waits_for_a_handler_that_is_not_subscribed_yet():
    """The reaper parks a type without a handler for good; a service that subscribes late must not lose its rows."""
    async with _started(reaper_interval_seconds=0.02) as plane:
        plane.subscribe(SAFETY, ["safety.escalation.triggered"], _noop, group_id="g")
        record = _dead_letter(_crisis(), "g")
        await plane._dlq_store.save(record)
        await _wait_until(lambda: record.redrive_count == 1)
        assert record.is_retriable and not record.resolved and record.next_retry_at is not None
        seen = []

        async def handler(event):
            seen.append(event)

        plane.subscribe(SAFETY, [CRISIS], handler, group_id="g")
        record.next_retry_at = None
        await _wait_until(lambda: seen and record.resolved)


# --- Readiness ------------------------------------------------------------------------------------------------------


def _memory_stores(plane: ServiceEventPlane) -> None:
    """Give a plane that was built with a (fake) pool in-memory stores, so it reports like one with Postgres."""
    twin = ServiceEventPlane("twin", pool=None, strict=False, use_mock=True)
    plane.publisher._outbox_store, plane.publisher._dlq_store = twin.publisher._outbox_store, twin._dlq_store
    plane.publisher._outbox_store._source_service = plane.service_name
    plane._outbox_store, plane._dlq_store = plane.publisher._outbox_store, twin._dlq_store
    plane._idempotency_store = twin._idempotency_store
    plane._reaper._store, plane._reaper._idempotency_store = plane._dlq_store, plane._idempotency_store
    plane._reaper._outbox_requeue = solace_events.outbox_requeuer(plane._outbox_store)
    for group in plane._groups.values():
        group.consumer._dlq_store, group.consumer._idempotency_store = plane._dlq_store, plane._idempotency_store


@contextlib.asynccontextmanager
async def _durable(**kwargs: Any):
    plane = ServiceEventPlane("safety-service", pool=object(), strict=False, use_mock=True, **kwargs)
    _memory_stores(plane)
    await plane.start()
    try:
        yield plane
    finally:
        await plane.stop()


async def test_mvp_028_readiness_is_ok_only_while_every_part_works(monkeypatch):
    async with _durable() as plane:
        assert plane.readiness() == (True, "ok")
        plane.subscribe(SAFETY, [CRISIS], _noop, group_id="g")
        assert plane.readiness() == (False, "consumer g not connected")
        consumer = plane._groups["g"].consumer
        await _wait_until(lambda: consumer.metrics.last_poll_at is not None)
        assert plane.readiness() == (True, "ok")
        with monkeypatch.context() as patch:
            patch.setattr(consumer._consumer, "unknown_topics", lambda topics: [t for t in topics if t == SAFETY])
            assert plane.readiness() == (False, "consumer g waiting for topic solace.safety")
        assert plane.readiness() == (True, "ok")
        monkeypatch.setattr(service_plane, "CONSUMER_POLL_MAX_AGE_SECONDS", -1.0)
        assert plane.readiness() == (False, "consumer g not polling")


async def test_ws06_8_readiness_shows_an_outage_that_no_event_runs_into():
    """aiokafka answers a poll with nothing while the broker is gone, so ``last_poll_at`` keeps moving (CR-2)."""
    async with _durable() as plane:
        plane.subscribe(SAFETY, [CRISIS], _noop, group_id="g")
        await _wait_until(lambda: plane.readiness() == (True, "ok"))
        consumer, producer = plane._groups["g"].consumer._consumer, plane.publisher._producer
        consumer.broker_silent_seconds = lambda: 31.0
        assert plane.readiness() == (False, "consumer g cut off from the broker")
        producer.broker_silent_seconds = lambda: 31.0
        assert plane.readiness() == (False, "kafka producer cut off from the broker")
        consumer.broker_silent_seconds = producer.broker_silent_seconds = lambda: 29.0
        assert plane.readiness() == (True, "ok")


async def test_mvp_028_readiness_shows_sends_that_fail_after_the_connection():
    async with _durable() as plane:
        async def refuse(topic, key, value):
            raise ConnectionError("broker gone at kafka:9092")

        send, plane.publisher._producer.send = plane.publisher._producer.send, refuse
        plane.publisher._retry_base_seconds = 0.01
        await plane.publish(_crisis())
        await _wait_until(lambda: not plane.readiness()[0])
        assert plane.readiness() == (False, "kafka sends failing: solace.safety")
        plane.publisher._producer.send = send
        await _wait_until(lambda: plane.readiness() == (True, "ok"))


async def test_mvp_028_readiness_shows_an_outbox_that_cannot_be_read():
    async with _durable() as plane:
        async def broken(*args, **kwargs):
            raise RuntimeError("relation missing")

        claim, plane.publisher._outbox_store.get_pending = plane.publisher._outbox_store.get_pending, broken
        plane.poller._error_backoff_max_seconds = 0.01
        await _wait_until(lambda: plane.readiness() == (False, "outbox cannot be read"))
        plane.publisher._outbox_store.get_pending = claim
        await _wait_until(lambda: plane.readiness() == (True, "ok"))


@pytest.mark.parametrize("task,detail", [("outbox_poller", "outbox poller not running"),
                                         ("dlq_reaper", "dlq reaper not running"),
                                         ("consumer:g", "consumer g not running")])
async def test_mvp_028_readiness_and_live_show_a_dead_task(task, detail):
    async with _durable() as plane:
        plane.subscribe(SAFETY, [CRISIS], _noop, group_id="g")
        await _wait_until(lambda: plane.readiness() == (True, "ok"))
        plane.long_running_tasks()[task].cancel()
        await asyncio.sleep(0.01)
        assert plane.readiness() == (False, detail)
        assert plane.long_running_tasks()[task].done()  # still listed, so /live reports it


def test_mvp_028_the_plane_is_exported():
    for name in ("ServiceEventPlane", "start_service_event_plane", "get_service_event_plane",
                 "get_or_create_service_event_plane", "shutdown_service_event_plane"):
        assert name in solace_events.__all__ and getattr(solace_events, name) is getattr(service_plane, name)
