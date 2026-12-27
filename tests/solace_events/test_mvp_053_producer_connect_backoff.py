"""MVP-053 (WS-06.8): a service boots while the broker is down. The outbox captures events from the first moment, and a
background connector keeps trying to reach the broker. One send to a silent broker is bounded (controller ruling of
2026-12-23).
"""
from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Callable
from decimal import Decimal
from types import SimpleNamespace
from typing import Any, ClassVar
from uuid import uuid4

import aiokafka
import pytest
from structlog.testing import capture_logs

from solace_events import consumer as consumer_module
from solace_events import publisher as publisher_module
from solace_events.config import ConsumerSettings, KafkaSettings, ProducerSettings
from solace_events.consumer import AIOKafkaConsumerAdapter
from solace_events.errors import EventPublishError, EventStoreSchemaError
from solace_events.publisher import (
    AIOKafkaProducerAdapter,
    EventPublisher,
    InMemoryOutboxStore,
    MockKafkaProducerAdapter,
    OutboxStatus,
)
from solace_events.schemas import CrisisDetectedEvent, CrisisLevel


def _crisis() -> CrisisDetectedEvent:
    return CrisisDetectedEvent(user_id=uuid4(), session_id=uuid4(), crisis_level=CrisisLevel.CRITICAL,
                               trigger_indicators=["synthetic_indicator"], detection_layer=1,
                               confidence=Decimal("0.9"), escalation_action="page_on_call")


async def _wait_until(condition: Callable[[], Any], timeout: float = 2.0) -> None:
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.005)


class _FlakyStartProducer(MockKafkaProducerAdapter):
    def __init__(self, failures: int) -> None:
        super().__init__()
        self.failures = failures
        self.starts = 0
        self.stops = 0

    async def start(self) -> None:
        self.starts += 1
        if self.starts <= self.failures:
            raise ConnectionError("broker not listening")
        await super().start()

    async def stop(self) -> None:
        self.stops += 1
        await super().stop()


class _HangingStartProducer(_FlakyStartProducer):
    """A paused broker: the connection is accepted and nothing answers until ``answer`` is set."""

    def __init__(self) -> None:
        super().__init__(failures=0)
        self.answer = asyncio.Event()

    async def start(self) -> None:
        self.starts += 1
        await self.answer.wait()
        await MockKafkaProducerAdapter.start(self)


async def test_mvp_053_start_survives_broker_down_and_publish_is_captured():
    producer = _FlakyStartProducer(failures=2)
    pub = EventPublisher(producer, InMemoryOutboxStore(), use_outbox=True)
    pub._connect_backoff_base = 0.01                     # test seam on the connector
    await pub.start()
    assert pub.is_connected is False
    event_id = await pub.publish(_crisis())
    assert await pub.flush_outbox() == 0
    assert [r.status for r in pub._outbox_store._records.values()] == [OutboxStatus.PENDING]
    await _wait_until(lambda: pub.is_connected, timeout=2.0)
    assert await pub.flush_outbox() == 1 and producer.get_messages()[0][2]["metadata"]["event_id"] == str(event_id)
    assert producer.starts == 3
    await pub.stop()


async def test_mvp_053_a_broker_that_is_up_is_connected_when_start_returns():
    pub = EventPublisher(MockKafkaProducerAdapter(), InMemoryOutboxStore())
    assert pub.is_connected is False
    await pub.start()
    assert pub.is_connected is True
    await pub.stop()
    assert pub.is_connected is False
    assert await pub.flush_outbox() == 0


async def test_mvp_053_connector_backs_off_to_a_cap_and_never_gives_up(monkeypatch):
    monkeypatch.setattr(publisher_module, "CONNECT_BACKOFF_MAX_SECONDS", 0.04)
    pub = EventPublisher(_FlakyStartProducer(failures=6), InMemoryOutboxStore())
    assert pub._connect_backoff_base == 1.0
    pub._connect_backoff_base = 0.01
    with capture_logs() as logs:
        await pub.start()
        await _wait_until(lambda: pub.is_connected)
    failed = [entry for entry in logs if entry["event"] == "kafka_producer_connect_failed"]
    assert [entry["retry_in_seconds"] for entry in failed] == [0.01, 0.02, 0.04, 0.04, 0.04, 0.04]
    assert "not listening" not in repr(failed)
    await pub.stop()


def test_mvp_053_connect_backoff_cap_is_a_minute():
    assert publisher_module.CONNECT_BACKOFF_MAX_SECONDS == 60.0


async def test_mvp_053_a_silent_broker_does_not_hold_up_the_boot(monkeypatch):
    monkeypatch.setattr(publisher_module, "CONNECT_INLINE_SECONDS", 0.05)
    producer = _HangingStartProducer()
    pub = EventPublisher(producer, InMemoryOutboxStore())
    async with asyncio.timeout(1.0):
        await pub.start()
    assert pub.is_connected is False
    await pub.publish(_crisis())
    producer.answer.set()
    await _wait_until(lambda: pub.is_connected)
    assert producer.starts == 1  # the first attempt went on in the background
    await pub.stop()


async def test_mvp_053_an_attempt_that_never_ends_is_given_up_and_retried(monkeypatch):
    monkeypatch.setattr(publisher_module, "CONNECT_INLINE_SECONDS", 0.01)
    monkeypatch.setattr(publisher_module, "CONNECT_ATTEMPT_TIMEOUT_SECONDS", 0.03)
    producer = _HangingStartProducer()
    pub = EventPublisher(producer, InMemoryOutboxStore())
    pub._connect_backoff_base = 0.01
    await pub.start()
    await _wait_until(lambda: producer.starts >= 3)
    producer.answer.set()
    await _wait_until(lambda: pub.is_connected)
    await pub.stop()


async def test_mvp_053_stop_ends_the_connector_and_releases_the_producer():
    producer = _FlakyStartProducer(failures=10**6)
    pub = EventPublisher(producer, InMemoryOutboxStore())
    pub._connect_backoff_base = 0.005
    await pub.start()
    await _wait_until(lambda: producer.starts >= 3)
    await pub.stop()
    starts = producer.starts
    await asyncio.sleep(0.05)
    assert producer.starts == starts and producer.stops == 1
    with pytest.raises(RuntimeError, match="not started"):
        await pub.publish(_crisis())


async def test_mvp_053_a_cancelled_start_leaves_no_connector():
    producer = _HangingStartProducer()
    pub = EventPublisher(producer, InMemoryOutboxStore())
    boot = asyncio.create_task(pub.start())
    await _wait_until(lambda: producer.starts == 1)
    boot.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await boot
    producer.answer.set()
    await asyncio.sleep(0.02)
    assert boot.cancelled() and pub.is_connected is False and producer.stops == 1


async def test_mvp_053_a_missing_schema_is_fatal_before_any_connection():
    class _NoTables(InMemoryOutboxStore):
        async def ensure_table(self) -> None:
            raise EventStoreSchemaError({"event_outbox": ["id"]})

    producer = _FlakyStartProducer(failures=0)
    pub = EventPublisher(producer, _NoTables())
    with pytest.raises(EventStoreSchemaError):
        await pub.start()
    assert producer.starts == 0 and pub.is_connected is False


async def test_mvp_053_direct_mode_refuses_to_publish_before_it_is_connected():
    pub = EventPublisher(_FlakyStartProducer(failures=1), use_outbox=False)
    pub._connect_backoff_base = 0.02
    await pub.start()
    with pytest.raises(EventPublishError, match="not connected"):
        await pub.publish(_crisis())
    await _wait_until(lambda: pub.is_connected)
    await pub.publish(_crisis())
    await pub.stop()


# --- One outbox send is bounded -------------------------------------------------------------------------------------


class _SilentBroker(MockKafkaProducerAdapter):
    """Accepts a send and never acknowledges it."""

    async def send(self, topic: str, key: str, value: dict[str, Any]) -> None:
        await asyncio.Event().wait()


def test_ws06_8_one_send_is_bounded_to_ten_seconds():
    assert publisher_module.SEND_TIMEOUT_SECONDS == 10.0


async def test_ws06_8_a_send_without_an_answer_is_a_failed_send(monkeypatch):
    monkeypatch.setattr(publisher_module, "SEND_TIMEOUT_SECONDS", 0.05)
    pub = EventPublisher(_SilentBroker(), InMemoryOutboxStore())
    await pub.start()
    await pub.publish(_crisis())
    async with asyncio.timeout(1.0):
        assert await pub.flush_outbox() == 0
    (record,) = pub._outbox_store._records.values()
    assert pub.last_flush_send_failed and record.status == OutboxStatus.PENDING and record.retry_count == 1
    await pub.stop()


async def test_ws06_8_a_direct_send_is_bounded_too(monkeypatch):
    monkeypatch.setattr(publisher_module, "SEND_TIMEOUT_SECONDS", 0.05)
    pub = EventPublisher(_SilentBroker(), use_outbox=False)
    await pub.start()
    async with asyncio.timeout(1.0):
        with pytest.raises(TimeoutError):
            await pub.publish(_crisis())
    await pub.stop()


# --- What readiness reads -------------------------------------------------------------------------------------------


class _TopicDown(MockKafkaProducerAdapter):
    def __init__(self, error: Exception) -> None:
        super().__init__()
        self.error: Exception | None = error

    async def send(self, topic: str, key: str, value: dict[str, Any]) -> None:
        if topic == "solace.safety" and self.error is not None:
            raise self.error
        await super().send(topic, key, value)


async def test_ws06_8_a_topic_that_refuses_sends_is_reported_until_it_takes_one():
    producer = _TopicDown(ConnectionError("down"))
    pub = EventPublisher(producer, InMemoryOutboxStore(), retry_base_seconds=0.0)
    await pub.start()
    assert pub.topics_not_accepting_sends() == ()
    await pub.publish(_crisis())
    await pub.publish(_crisis(), topic="solace.analytics")
    await pub.flush_outbox()
    assert pub.topics_not_accepting_sends() == ("solace.safety",)
    producer.error = None
    await pub.flush_outbox()
    assert pub.topics_not_accepting_sends() == ()
    await pub.stop()


async def test_ws06_8_an_old_send_failure_no_longer_counts(monkeypatch):
    """Another replica may have sent the row since; this one would never hear of it while it is idle."""
    pub = EventPublisher(_TopicDown(ConnectionError("down")), InMemoryOutboxStore())
    await pub.start()
    await pub.publish(_crisis())
    await pub.flush_outbox()
    monkeypatch.setattr(publisher_module, "SEND_FAILURE_CURRENT_SECONDS", 0.0)
    assert pub.topics_not_accepting_sends() == ()
    await pub.stop()


@pytest.mark.parametrize("error", [aiokafka.errors.MessageSizeTooLargeError("too large"), TypeError("not JSON")])
async def test_ws06_8_an_event_that_cannot_be_sent_does_not_make_the_broker_look_down(error):
    pub = EventPublisher(_TopicDown(error), InMemoryOutboxStore())
    await pub.start()
    await pub.publish(_crisis())
    await pub.flush_outbox()
    assert pub.last_flush_send_failed and pub.topics_not_accepting_sends() == ()
    await pub.stop()


# --- The aiokafka adapters ------------------------------------------------------------------------------------------


class _FakeClient:
    def __init__(self) -> None:
        self.closed = False
        self._conns: dict[Any, Any] = {}
        self.cluster = SimpleNamespace(brokers=lambda: {1})

    async def close(self) -> None:
        self.closed = True


class _FakeAIOKafka:
    """Stands in for ``AIOKafkaProducer`` and ``AIOKafkaConsumer``."""

    built: ClassVar[list[_FakeAIOKafka]] = []
    fail_start = False
    hang_stop = False

    def __init__(self, **params: Any) -> None:
        self.params = params
        self.client = self._client = _FakeClient()
        self.stops = 0
        type(self).built.append(self)

    async def start(self) -> None:
        if self.fail_start:
            raise ConnectionError("refused")

    async def stop(self) -> None:
        self.stops += 1
        if self.hang_stop:
            await asyncio.Event().wait()


@pytest.fixture
def fake_aiokafka(monkeypatch):
    monkeypatch.setattr(_FakeAIOKafka, "built", [])
    monkeypatch.setattr(_FakeAIOKafka, "fail_start", False)
    monkeypatch.setattr(_FakeAIOKafka, "hang_stop", False)
    monkeypatch.setattr(aiokafka, "AIOKafkaProducer", _FakeAIOKafka)
    monkeypatch.setattr(aiokafka, "AIOKafkaConsumer", _FakeAIOKafka)
    return _FakeAIOKafka


async def test_mvp_053_each_failed_attempt_closes_its_client(fake_aiokafka):
    fake_aiokafka.fail_start = True
    adapter = AIOKafkaProducerAdapter(KafkaSettings(bootstrap_servers="kafka:9092"), ProducerSettings())
    for _ in range(3):
        with pytest.raises(ConnectionError):
            await adapter.start()
    assert [client.stops for client in fake_aiokafka.built] == [1, 1, 1]
    await adapter.stop()
    assert [client.stops for client in fake_aiokafka.built] == [1, 1, 1]


@pytest.mark.parametrize("configured,used", [(30000, 10000), (4000, 4000)])
async def test_ws06_8_the_producer_drops_a_silent_connection_within_the_send_bound(fake_aiokafka, configured, used):
    settings = KafkaSettings(bootstrap_servers="kafka:9092", request_timeout_ms=configured)
    adapter = AIOKafkaProducerAdapter(settings, ProducerSettings())
    await adapter.start()
    assert fake_aiokafka.built[0].params["request_timeout_ms"] == used
    await adapter.stop()


@pytest.mark.parametrize("configured,used", [(300000, 10000), (5000, 5000)])
async def test_ws06_8_a_consumer_looks_for_new_topics_every_ten_seconds(fake_aiokafka, configured, used):
    settings = KafkaSettings(bootstrap_servers="kafka:9092", metadata_max_age_ms=configured)
    adapter = AIOKafkaConsumerAdapter(settings, ConsumerSettings(group_id="g"))
    assert adapter.unknown_topics(["solace.safety"]) == ["solace.safety"]  # not connected
    await adapter.start()
    client = fake_aiokafka.built[0]
    assert client.params["metadata_max_age_ms"] == used
    client.partitions_for_topic = {"solace.safety": {0, 1}, "solace.users": set()}.get
    assert adapter.unknown_topics(["solace.safety", "solace.users", "solace.other"]) == ["solace.users", "solace.other"]
    await adapter.stop()


async def test_ws06_8_stopping_an_adapter_is_bounded_when_the_broker_is_silent(fake_aiokafka, monkeypatch):
    monkeypatch.setattr(publisher_module, "PRODUCER_STOP_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(consumer_module, "_ADAPTER_STOP_TIMEOUT_SECONDS", 0.05)
    fake_aiokafka.hang_stop = True
    settings = KafkaSettings(bootstrap_servers="kafka:9092")
    for adapter in (AIOKafkaProducerAdapter(settings, ProducerSettings()),
                    AIOKafkaConsumerAdapter(settings, ConsumerSettings(group_id="g"))):
        await adapter.start()
        async with asyncio.timeout(1.0):
            await adapter.stop()
    assert [client.client.closed for client in fake_aiokafka.built] == [True, True]


class _BusyAIOKafka(_FakeAIOKafka):
    """Like the real clients: it keeps tasks nobody can reach from outside, one of them ends only at the second
    cancellation, and its own ``stop()`` starts one more."""

    async def start(self) -> None:
        self.sender = asyncio.create_task(self._sender())
        await asyncio.sleep(0)
        await super().start()

    async def _sender(self) -> None:
        request = asyncio.create_task(asyncio.sleep(3))
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await asyncio.wait({request})
            await asyncio.sleep(3)  # not for ever, so that a failing test ends

    async def stop(self) -> None:
        flush = asyncio.create_task(asyncio.Event().wait())
        await super().stop()
        flush.cancel()
        raise ConnectionError("broker gone")


def _adapters() -> list[Any]:
    settings = KafkaSettings(bootstrap_servers="kafka:9092")
    return [AIOKafkaProducerAdapter(settings, ProducerSettings()),
            AIOKafkaConsumerAdapter(settings, ConsumerSettings(group_id="g"))]


@pytest.fixture
def busy_aiokafka(fake_aiokafka, monkeypatch):
    monkeypatch.setattr(aiokafka, "AIOKafkaProducer", _BusyAIOKafka)
    monkeypatch.setattr(aiokafka, "AIOKafkaConsumer", _BusyAIOKafka)
    monkeypatch.setattr(_BusyAIOKafka, "built", [])
    return _BusyAIOKafka


@pytest.mark.parametrize("which", [0, 1], ids=["producer", "consumer"])
@pytest.mark.parametrize("ends", ["timeout", "cancelled", "cancelled twice", "error"])
async def test_ws06_8_a_stopped_adapter_leaves_no_task_and_no_connection(busy_aiokafka, monkeypatch, which, ends):
    """Whatever cuts aiokafka's own stop short. The plane cancels a step that overran, and soon after once more."""
    limit = 0.05 if ends == "timeout" else 30.0
    monkeypatch.setattr(publisher_module, "PRODUCER_STOP_TIMEOUT_SECONDS", limit)
    monkeypatch.setattr(consumer_module, "_ADAPTER_STOP_TIMEOUT_SECONDS", limit)
    monkeypatch.setattr(_BusyAIOKafka, "hang_stop", ends != "error")
    unrelated = asyncio.create_task(asyncio.Event().wait())
    before = asyncio.all_tasks()
    adapter = _adapters()[which]
    await adapter.start()
    assert len(asyncio.all_tasks() - before) == 2
    stopping = asyncio.create_task(adapter.stop())
    await asyncio.sleep(0.01)
    if ends.startswith("cancelled"):
        stopping.cancel()
        if ends == "cancelled twice":
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            stopping.cancel()
    async with asyncio.timeout(2.0):
        if ends == "timeout":
            await stopping
        else:
            with pytest.raises(ConnectionError if ends == "error" else asyncio.CancelledError):
                await stopping
    await _wait_until(lambda: asyncio.all_tasks() == before)
    assert [client.client.closed for client in busy_aiokafka.built] == [True]
    assert not unrelated.done()
    unrelated.cancel()


@pytest.mark.parametrize("which", [0, 1], ids=["producer", "consumer"])
async def test_ws06_8_the_clean_up_of_one_client_leaves_the_next_one_alone(busy_aiokafka, monkeypatch, which):
    """After a cut-off stop the clean-up goes on in the background, while a restarted plane already connects."""
    monkeypatch.setattr(_BusyAIOKafka, "hang_stop", True)
    adapter = _adapters()[which]
    await adapter.start()
    stopping = asyncio.create_task(adapter.stop())
    await asyncio.sleep(0.01)
    for _ in range(2):
        stopping.cancel()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
    assert stopping.done()
    await adapter.start()
    old, new = busy_aiokafka.built
    assert not old.sender.done()
    await _wait_until(lambda: old.client.closed)
    assert old.sender.done() and not new.sender.done() and not new.sender.cancelling() and not new.client.closed
    monkeypatch.setattr(publisher_module, "PRODUCER_STOP_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr(consumer_module, "_ADAPTER_STOP_TIMEOUT_SECONDS", 0.01)
    await adapter.stop()


@pytest.mark.parametrize("which", [0, 1], ids=["producer", "consumer"])
async def test_ws06_8_an_abandoned_connection_attempt_leaves_no_task(busy_aiokafka, monkeypatch, which):
    async def silent(self) -> None:
        self.sender = asyncio.create_task(self._sender())
        await asyncio.Event().wait()

    monkeypatch.setattr(_BusyAIOKafka, "start", silent)
    before = asyncio.all_tasks()
    adapter = _adapters()[which]
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.05):
            await adapter.start()
    await _wait_until(lambda: asyncio.all_tasks() == before)
    assert [client.client.closed for client in busy_aiokafka.built] == [True]


async def test_ws06_8_a_publisher_stop_that_is_cut_off_still_stops_the_producer():
    class _SlowToGiveUp(MockKafkaProducerAdapter):
        stops = 0

        async def start(self) -> None:
            try:
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0.05)

        async def stop(self) -> None:
            self.stops += 1

    producer = _SlowToGiveUp()
    pub = EventPublisher(producer, InMemoryOutboxStore())
    starting = asyncio.create_task(pub.start())
    await asyncio.sleep(0.01)
    connector = pub._connector
    stopping = asyncio.create_task(pub.stop())
    await asyncio.sleep(0.01)
    stopping.cancel()
    with pytest.raises(asyncio.CancelledError):
        await stopping
    assert producer.stops == 1
    starting.cancel()
    await asyncio.wait({starting, connector})


@pytest.mark.parametrize("which", [0, 1], ids=["producer", "consumer"])
async def test_ws06_8_an_adapter_knows_how_long_the_broker_has_been_silent(fake_aiokafka, which):
    """Both ask the broker for metadata every 10 s, so an idle client notices an outage too."""
    adapter = _adapters()[which]
    assert adapter.broker_silent_seconds() == float("inf")  # no client
    await adapter.start()
    client = fake_aiokafka.built[0]
    assert client.params["metadata_max_age_ms"] == 10_000
    client.client.cluster = SimpleNamespace(_last_successful_refresh_ms=(time.time() - 45) * 1000)
    assert 44 < adapter.broker_silent_seconds() < 47
    # The clock was set back since the last answer: that must not hide an outage.
    client.client.cluster._last_successful_refresh_ms = (time.time() + 3600) * 1000
    assert adapter.broker_silent_seconds() > 3500
    await adapter.stop()


@pytest.mark.parametrize("which", [0, 1], ids=["producer", "consumer"])
async def test_ws06_8_an_answer_of_any_broker_counts_not_only_one_to_the_metadata_request(fake_aiokafka, which):
    """One dead broker of several can hold a client's metadata request up for a minute while the others still answer."""
    adapter = _adapters()[which]
    await adapter.start()
    client, now = fake_aiokafka.built[0].client, time.monotonic()
    client.cluster = SimpleNamespace(_last_successful_refresh_ms=(time.time() - 60) * 1000)
    dead, alive = SimpleNamespace(_last_action=now - 58), SimpleNamespace(_last_action=now - 2)
    client._conns = {(1, 0): dead, (2, 0): alive}
    assert 1 < adapter.broker_silent_seconds() < 4
    alive._last_action = now - 50  # now that one is silent too
    assert 49 < adapter.broker_silent_seconds() < 52
    client._conns = {(1, 0): dead}
    client.cluster._last_successful_refresh_ms = (time.time() - 5) * 1000  # an idle client: only metadata is answered
    assert 4 < adapter.broker_silent_seconds() < 7
    await adapter.stop()


async def test_mvp_053_real_client_against_a_closed_port_boots_and_stops_quickly():
    pub = EventPublisher(AIOKafkaProducerAdapter(KafkaSettings(bootstrap_servers="127.0.0.1:1"), ProducerSettings()),
                         InMemoryOutboxStore())
    pub._connect_backoff_base = 0.01
    started = time.monotonic()
    await pub.start()
    await pub.publish(_crisis())
    assert pub.is_connected is False and pub._producer._producer is None
    await pub.stop()
    assert time.monotonic() - started < 3.0
