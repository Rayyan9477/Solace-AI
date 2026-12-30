"""WS-06.F10: a stop sends what was stored since the last poll.

The shutdown closers of a service write their last pages right before its event plane stops. Without a last flush such a
page waits in the outbox until the service runs again, and nobody is paged meanwhile.
"""
from __future__ import annotations

import asyncio
import time
from decimal import Decimal
from uuid import uuid4

import pytest
from structlog.testing import capture_logs

from solace_events.publisher import (
    EventPublisher,
    InMemoryOutboxStore,
    MockKafkaProducerAdapter,
    OutboxPoller,
    OutboxStatus,
)
from solace_events.schemas import CrisisDetectedEvent, CrisisLevel, SystemHealthEvent
from solace_events.service_plane import ServiceEventPlane

NEVER_MS = 60_000  # no second poll: only the stop can send


def _crisis() -> CrisisDetectedEvent:
    return CrisisDetectedEvent(user_id=uuid4(), session_id=uuid4(), crisis_level=CrisisLevel.CRITICAL,
                               trigger_indicators=["synthetic_indicator"], detection_layer=1,
                               confidence=Decimal("0.9"), escalation_action="page_on_call")


async def _polled_once(producer: MockKafkaProducerAdapter, store: InMemoryOutboxStore,
                       **kwargs) -> tuple[EventPublisher, OutboxPoller]:
    publisher = EventPublisher(producer, store, use_outbox=True, retry_base_seconds=0.0)
    await publisher.start()
    poller = OutboxPoller(publisher, **{"poll_interval_ms": NEVER_MS} | kwargs)
    await poller.start()
    await asyncio.sleep(0.02)
    return publisher, poller


def _statuses(store: InMemoryOutboxStore) -> list[OutboxStatus]:
    return [record.status for record in store._records.values()]


async def test_a_stop_sends_an_event_that_was_stored_since_the_last_poll():
    producer, store = MockKafkaProducerAdapter(), InMemoryOutboxStore()
    publisher, poller = await _polled_once(producer, store)
    await publisher.publish(_crisis())
    await poller.stop()
    assert len(producer.get_messages()) == 1 and _statuses(store) == [OutboxStatus.PUBLISHED]


async def test_a_stop_goes_on_while_a_flush_delivers_something():
    producer, store = MockKafkaProducerAdapter(), InMemoryOutboxStore()
    publisher, poller = await _polled_once(producer, store, batch_size=2)
    for _ in range(7):
        await publisher.publish(_crisis())
    await poller.stop()
    assert len(producer.get_messages()) == 7


async def test_the_plane_sends_the_page_of_a_closer_that_ran_just_before_its_stop():
    for _ in range(5):
        plane = ServiceEventPlane("synthetic-service", pool=None, strict=False, use_mock=True)
        await plane.start()
        await asyncio.sleep(0.02)
        await plane.publish(_crisis())
        await plane.stop()
        assert len(plane.publisher._producer.get_messages()) == 1


async def test_a_flush_that_was_in_hand_at_the_stop_is_followed_by_the_last_one():
    gate = asyncio.Event()

    class _Gated(MockKafkaProducerAdapter):
        async def send(self, topic, key, value):
            await gate.wait()
            await super().send(topic, key, value)

    producer, store = _Gated(), InMemoryOutboxStore()
    publisher = EventPublisher(producer, store, use_outbox=True)
    await publisher.start()
    await publisher.publish(_crisis())
    poller = OutboxPoller(publisher, poll_interval_ms=NEVER_MS)
    await poller.start()
    await asyncio.sleep(0.02)
    await publisher.publish(_crisis())  # not in the claim of the flush in hand
    stop = asyncio.create_task(poller.stop())
    await asyncio.sleep(0.02)
    gate.set()
    await stop
    assert len(producer.get_messages()) == 2


class _OneTopicHangs(MockKafkaProducerAdapter):
    async def send(self, topic, key, value):
        if topic == "solace.system":
            await asyncio.sleep(60)
        await super().send(topic, key, value)


async def test_a_page_goes_past_another_event_whose_send_hangs_during_the_last_flush():
    """The broker takes no more events of one topic. Without the way past it, the page would wait for the next start."""
    producer, store = _OneTopicHangs(), InMemoryOutboxStore()
    publisher, poller = await _polled_once(producer, store, poll_interval_ms=100, stop_timeout_seconds=2.0)
    await publisher.publish(SystemHealthEvent(user_id=uuid4(), service_name="synthetic", status="healthy", latency_ms=1,
                                               error_rate=Decimal(0), active_connections=0))
    await asyncio.sleep(0.01)
    await publisher.publish(_crisis())
    began = time.monotonic()
    await poller.stop()
    assert time.monotonic() - began < 2.6
    assert [topic for topic, _, _ in producer.get_messages()] == ["solace.safety"]
    assert sorted(_statuses(store)) == [OutboxStatus.PENDING, OutboxStatus.PUBLISHED]  # released, and sent


async def test_a_page_goes_past_a_send_that_hung_already_when_the_stop_came():
    producer, store = _OneTopicHangs(), InMemoryOutboxStore()
    publisher, poller = await _polled_once(producer, store, poll_interval_ms=100, stop_timeout_seconds=1.0)
    await publisher.publish(SystemHealthEvent(user_id=uuid4(), service_name="synthetic", status="healthy", latency_ms=1,
                                              error_rate=Decimal(0), active_connections=0))
    await asyncio.sleep(0.6)
    await publisher.publish(_crisis())
    await poller.stop()
    assert [topic for topic, _, _ in producer.get_messages()] == ["solace.safety"]


class _Refusing(MockKafkaProducerAdapter):
    sends = 0

    async def send(self, topic, key, value):
        self.sends += 1
        raise RuntimeError("synthetic")


async def test_a_broker_that_refuses_gets_one_last_flush_and_costs_no_more():
    producer, store = _Refusing(), InMemoryOutboxStore()
    publisher, poller = await _polled_once(producer, store)
    await publisher.publish(_crisis())
    began = time.monotonic()
    await poller.stop()
    assert time.monotonic() - began < 1 and 1 <= producer.sends <= 2
    assert _statuses(store) == [OutboxStatus.PENDING]


async def test_a_database_that_is_gone_ends_the_stop_with_one_line_that_quotes_nothing():
    class _Gone(InMemoryOutboxStore):
        gone = False

        async def get_pending(self, *args, **kwargs):
            if self.gone:
                raise ConnectionError("synthetic address")
            return await super().get_pending(*args, **kwargs)

    store = _Gone()
    _, poller = await _polled_once(MockKafkaProducerAdapter(), store)
    store.gone = True
    with capture_logs() as logs:
        await poller.stop()
    [line] = [entry for entry in logs if entry["event"] == "outbox_last_flush_failed"]
    assert (line["log_level"], line["error_type"]) == ("error", "ConnectionError") and "address" not in str(logs)


async def test_an_endless_backlog_does_not_outlast_the_stop_limit():
    class _Slow(MockKafkaProducerAdapter):
        async def send(self, topic, key, value):
            await asyncio.sleep(0.02)
            await super().send(topic, key, value)

    producer, store = _Slow(), InMemoryOutboxStore()
    publisher, poller = await _polled_once(producer, store, batch_size=5, stop_timeout_seconds=1.0)
    for _ in range(200):
        await publisher.publish(_crisis())
    began = time.monotonic()
    with capture_logs() as logs:
        await poller.stop()
    assert time.monotonic() - began < 1.0
    assert "outbox_poller_flush_cancelled_on_stop" not in {entry["event"] for entry in logs}  # nothing was cut off
    sent = len(producer.get_messages())
    assert 5 <= sent < 200 and _statuses(store).count(OutboxStatus.PUBLISHED) == sent


@pytest.mark.parametrize("connected", [True, False])
async def test_a_producer_that_is_not_connected_is_not_waited_for(connected):
    producer, store = MockKafkaProducerAdapter(), InMemoryOutboxStore()
    publisher, poller = await _polled_once(producer, store)
    await publisher.publish(_crisis())
    publisher._connected = connected
    began = time.monotonic()
    await poller.stop()
    assert time.monotonic() - began < 0.5 and len(producer.get_messages()) == int(connected)


# --- a refused event in front of a page (fix round 1) ----------------------------------------------------------------------


def _other_event() -> SystemHealthEvent:
    return SystemHealthEvent(user_id=uuid4(), service_name="synthetic", status="healthy", latency_ms=1,
                             error_rate=Decimal(0), active_connections=0)


class _RefusesFirst(MockKafkaProducerAdapter):
    """Refuses the first ``count`` sends to each of ``topics`` with ``error``."""

    def __init__(self, error: Exception, count: int, *topics: str) -> None:
        super().__init__()
        self.error, self.left, self.sends = error, dict.fromkeys(topics, count), 0

    async def send(self, topic, key, value):
        self.sends += 1
        if self.left.get(topic, 0):
            self.left[topic] -= 1
            raise self.error
        await super().send(topic, key, value)


async def test_a_page_is_sent_behind_an_event_of_another_topic_that_was_refused():
    """A flush ends at its first failed send, and only the next one sets that topic apart."""
    producer, store = _RefusesFirst(RuntimeError("synthetic"), 1, "solace.system"), InMemoryOutboxStore()
    publisher, poller = await _polled_once(producer, store)
    publisher._retry_base_seconds = 60.0
    await publisher.publish(_other_event())
    await publisher.publish(_crisis())
    await poller.stop()
    assert [topic for topic, _, _ in producer.get_messages()] == ["solace.safety"]
    assert sorted(_statuses(store)) == [OutboxStatus.PENDING, OutboxStatus.PUBLISHED]


async def test_a_page_is_sent_behind_refused_events_of_several_topics():
    producer = _RefusesFirst(RuntimeError("synthetic"), 99, "solace.system", "solace.sessions", "solace.memory")
    store = InMemoryOutboxStore()
    publisher, poller = await _polled_once(producer, store)
    publisher._retry_base_seconds = 60.0
    for topic in producer.left:
        await publisher.publish(_other_event(), topic=topic)
    await publisher.publish(_crisis())
    await poller.stop()
    assert [topic for topic, _, _ in producer.get_messages()] == ["solace.safety"]


async def test_a_page_is_sent_behind_events_of_its_own_topic_that_can_never_be_sent():
    """What is wrong with such an event says nothing about the one behind it, also when its topic is apart already."""
    producer, store = _RefusesFirst(ValueError("synthetic"), 3, "solace.safety"), InMemoryOutboxStore()
    publisher, poller = await _polled_once(producer, store)
    publisher._retry_base_seconds = 60.0
    events = [_crisis() for _ in range(4)]
    for event in events:
        await publisher.publish(event)
    await poller.stop()
    assert [value["metadata"]["event_id"] for _, _, value in producer.get_messages()] == [str(events[3].metadata.event_id)]


async def test_a_broker_that_refuses_everything_costs_a_send_or_two_for_each_topic_at_the_stop():
    topics = ("solace.system", "solace.sessions", "solace.safety")
    producer, store = _RefusesFirst(RuntimeError("synthetic"), 9999, *topics), InMemoryOutboxStore()
    publisher, poller = await _polled_once(producer, store)
    for topic in topics * 10:
        await publisher.publish(_other_event(), topic=topic)
    began = time.monotonic()
    await poller.stop()
    assert time.monotonic() - began < 1 and len(topics) <= producer.sends <= 2 * len(topics)
