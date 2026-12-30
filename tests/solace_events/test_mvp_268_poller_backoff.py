"""MVP-268 (WS-06.6): a failing outbox poll, or a broker that refuses every send, makes the poller back off."""
from __future__ import annotations

import asyncio
import time
from typing import Any
from uuid import uuid4

import pytest
import structlog

from solace_events import publisher as publisher_module
from solace_events.publisher import (
    EventPublisher,
    InMemoryOutboxStore,
    MockKafkaProducerAdapter,
    OutboxPoller,
    OutboxRecord,
    OutboxStatus,
)


class _FlushRaises(EventPublisher):
    """flush_outbox raises ``error`` for its first ``failures`` calls (default: always)."""

    def __init__(self, error: Exception, failures: int | None = None) -> None:
        super().__init__(MockKafkaProducerAdapter())
        self._error, self._failures = error, failures
        self.calls_at: list[float] = []

    @property
    def flush_calls(self) -> int:
        return len(self.calls_at)

    async def flush_outbox(self, batch_size: int = 100) -> int:
        self.calls_at.append(time.monotonic())
        if self._failures is None or self.flush_calls <= self._failures:
            raise self._error
        return 0


def _errors(logs: list) -> list:
    return [e for e in logs if e["event"] == "Outbox poll error" and e["log_level"] == "error"]


async def test_mvp_268_poll_errors_back_off_and_log_once():
    pub = _FlushRaises(ConnectionRefusedError("db down"))
    poller = OutboxPoller(pub, poll_interval_ms=100)
    with structlog.testing.capture_logs() as logs:
        await poller.start()
        await asyncio.sleep(1.0)
        await poller.stop()
    assert 2 <= pub.flush_calls <= 4  # 0.1 + 0.2 + 0.4 s waits fit in 1 s
    assert len(_errors(logs)) == 1


async def test_mvp_268_the_delay_is_capped_and_resets_after_a_clean_flush():
    pub = _FlushRaises(ConnectionRefusedError("db down"), failures=5)
    poller = OutboxPoller(pub, poll_interval_ms=20, error_backoff_max_seconds=0.08)
    await poller.start()
    await asyncio.sleep(0.6)
    await poller.stop()
    gaps = [b - a for a, b in zip(pub.calls_at, pub.calls_at[1:], strict=False)]
    assert gaps[1] >= 0.035 and gaps[2] >= 0.075          # 20 ms, 40 ms, 80 ms
    assert 0.075 <= gaps[4] < 0.155                       # capped at 80 ms, not 320 ms
    assert min(gaps[5:]) < 0.06                           # back to the poll interval


async def test_mvp_268_suppressed_errors_are_counted_in_the_next_error_line(monkeypatch):
    monkeypatch.setattr(publisher_module, "POLL_ERROR_LOG_INTERVAL_SECONDS", 0.2)
    pub = _FlushRaises(ConnectionRefusedError("db down"))
    poller = OutboxPoller(pub, poll_interval_ms=20, error_backoff_max_seconds=0.02)
    with structlog.testing.capture_logs() as logs:
        await poller.start()
        await asyncio.sleep(0.5)
        await poller.stop()
    errors = _errors(logs)
    assert 2 <= len(errors) <= 3
    assert errors[0]["suppressed"] == 0 and errors[1]["suppressed"] >= 2


async def test_mvp_268_the_error_line_names_the_type_only():
    """A driver message can quote an event payload (PHI)."""
    pub = _FlushRaises(ValueError("synthetic payload fragment"))
    poller = OutboxPoller(pub, poll_interval_ms=10)
    with structlog.testing.capture_logs() as logs:
        await poller.start()
        await asyncio.sleep(0.03)
        await poller.stop()
    assert _errors(logs)[0]["error_type"] == "ValueError"
    assert "synthetic payload fragment" not in repr(logs)


async def test_mvp_268_stop_does_not_wait_out_the_backoff():
    pub = _FlushRaises(ConnectionRefusedError("db down"))
    poller = OutboxPoller(pub, poll_interval_ms=5000)
    await poller.start()
    await asyncio.sleep(0.05)
    started = time.monotonic()
    await poller.stop()
    assert pub.flush_calls == 1 and time.monotonic() - started < 1.0


class _CountingStore(InMemoryOutboxStore):
    """``claims_at`` and ``limits`` hold the main claim of each poll, ``retry_limits`` the claims for failing topics."""

    def __init__(self) -> None:
        super().__init__()
        self.claims_at: list[float] = []
        self.limits: list[int] = []
        self.retry_limits: list[int] = []
        self.releases = 0

    async def get_pending(self, limit: int = 100, *args: Any, **kwargs: Any) -> list[OutboxRecord]:
        if kwargs.get("only_topics") is None:
            self.claims_at.append(time.monotonic())
            self.limits.append(limit)
        else:
            self.retry_limits.append(limit)
        return await super().get_pending(limit, *args, **kwargs)

    async def reset_to_pending(self, *args: Any, **kwargs: Any) -> bool:
        self.releases += 1
        return await super().reset_to_pending(*args, **kwargs)


class _BrokerDown(MockKafkaProducerAdapter):
    """Every send to a topic in ``bad`` (default: all) fails at once while ``down``."""

    def __init__(self, bad: str | None = None) -> None:
        super().__init__()
        self.down, self._bad = True, bad

    async def send(self, topic: str, key: str, value: dict[str, Any]) -> None:
        if self.down and self._bad in (None, topic):
            raise RuntimeError("kafka unavailable")
        await super().send(topic, key, value)


async def _queued(producer: _BrokerDown, topics: list[str]) -> tuple[EventPublisher, _CountingStore]:
    store = _CountingStore()
    pub = EventPublisher(producer, store)
    await pub.start()
    for topic in topics:
        await store.save(OutboxRecord(event_id=uuid4(), event_type="test.event", event_payload={},
                                      aggregate_id=uuid4(), topic=topic, partition_key="k"))
    return pub, store


@pytest.mark.parametrize("topics", [["t"], ["t", "u"]], ids=["one-topic", "two-topics"])
async def test_mvp_268_a_refusing_broker_backs_the_poller_off_without_churning_the_queue(topics):
    pub, store = await _queued(_BrokerDown(), topics * (100 // len(topics)))
    poller = OutboxPoller(pub)
    await poller.start()
    await asyncio.sleep(1.0)
    polled, released = len(store.claims_at), store.releases
    await poller.stop()                                           # it flushes once more (WS-06.F10)
    assert 2 <= polled <= 4                                       # 0.1 + 0.2 + 0.4 s waits fit in 1 s
    assert released <= 99 * len(topics) + 4                       # one batch for each topic, then one row per attempt
    assert set(store.retry_limits) == {1}
    assert sum(r.retry_count for r in store._records.values()) == len(store.claims_at)


async def test_mvp_268_the_send_failure_wait_is_capped_and_ends_with_the_outage(monkeypatch):
    monkeypatch.setattr(publisher_module, "SEND_FAILURE_BACKOFF_MAX_SECONDS", 0.08)
    producer = _BrokerDown()
    pub, store = await _queued(producer, ["t"] * 30)
    poller = OutboxPoller(pub, poll_interval_ms=20)
    await poller.start()
    await asyncio.sleep(0.5)
    failing = len(store.claims_at)
    producer.down = False
    await asyncio.sleep(0.4)
    await poller.stop()
    gaps = [b - a for a, b in zip(store.claims_at, store.claims_at[1:], strict=False)]
    assert gaps[1] >= 0.035 and 0.075 <= gaps[3] < 0.155          # 20, 40, 80, 80 ms
    assert min(gaps[failing + 1:]) < 0.06                         # back to the poll interval
    published = [r for r in store._records.values() if r.status == OutboxStatus.PUBLISHED]
    assert len(published) == 30 - failing                         # the full batch again; the others wait for their retry


async def test_mvp_268_one_failing_row_does_not_slow_the_healthy_ones():
    """A flush that delivered something proves the broker is up: the poller keeps its interval and its batch size."""
    pub, store = await _queued(_BrokerDown(bad="bad"), ["ok", "bad"] * 10)
    poller = OutboxPoller(pub, poll_interval_ms=20)
    await poller.start()
    await asyncio.sleep(0.8)
    await poller.stop()
    statuses = [r.status for r in store._records.values() if r.topic == "ok"]
    assert statuses == [OutboxStatus.PUBLISHED] * 10
    assert set(store.limits) == {100}


async def test_mvp_268_a_flush_reports_whether_it_stopped_on_a_send_failure():
    producer = _BrokerDown()
    pub, _ = await _queued(producer, ["t"] * 2)
    assert pub.last_flush_send_failed is False
    await pub.flush_outbox()
    assert pub.last_flush_send_failed is True
    producer.down = False
    await pub.flush_outbox()
    assert pub.last_flush_send_failed is False


async def test_mvp_268_a_new_crisis_row_does_not_wait_out_the_backlog_of_a_failing_topic():
    """At one row per probe, 0.5 s apart, 40 failing rows would hold it for 20 s."""
    pub, store = await _queued(_BrokerDown(bad="bad"), ["bad"] * 40)
    poller = OutboxPoller(pub)
    await poller.start()
    await asyncio.sleep(0.8)
    crisis = OutboxRecord(event_id=uuid4(), event_type="test.event", event_payload={}, aggregate_id=uuid4(),
                          topic="solace.safety", partition_key="k")
    await store.save(crisis)
    await asyncio.sleep(1.0)
    await poller.stop()
    assert store._records[crisis.id].status == OutboxStatus.PUBLISHED
