"""WS-06.7 (controller ruling 2026-12-23): rows of the crisis topic that keep failing do not hold up a new crisis event of
the same topic. Per flush a failing topic gets one row that was never sent and one due retry. The Postgres half is in
``tests/realinfra/event-plane/test_mvp_051_reaper_pg.py``.
"""
from __future__ import annotations

import datetime as real_datetime
from datetime import UTC, timedelta
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest

from solace_events import publisher as publisher_module
from solace_events.dead_letter import DeadLetterStore
from solace_events.publisher import (
    SEND_FAILURE_BACKOFF_MAX_SECONDS,
    EventPublisher,
    InMemoryOutboxStore,
    MockKafkaProducerAdapter,
    OutboxRecord,
    OutboxStatus,
)

TOPIC = "solace.safety"


class _Clock(real_datetime.datetime):
    """``datetime`` for the publisher module, with a ``now`` the test moves."""

    current = real_datetime.datetime(2026, 1, 1, tzinfo=UTC)

    @classmethod
    def now(cls, tz: Any = None) -> real_datetime.datetime:
        return cls.current


@pytest.fixture
def clock(monkeypatch):
    monkeypatch.setattr(_Clock, "current", _Clock.current)
    monkeypatch.setattr(publisher_module, "datetime", _Clock)
    return _Clock


@pytest.fixture
def simulated_time(clock, monkeypatch):
    """The publisher's ``time.monotonic`` follows ``clock``, so a send can take simulated seconds."""
    monkeypatch.setattr(publisher_module, "time", SimpleNamespace(monotonic=lambda: clock.current.timestamp()))
    return clock


class _KeyDown(MockKafkaProducerAdapter):
    """Sends with the key ``bad`` fail, like the rows of a dead partition; ``attempts`` lists every key.

    A key of ``seconds`` moves the clock on by that much with each send (use it with ``simulated_time``).
    """

    def __init__(self, **seconds: float) -> None:
        super().__init__()
        self.attempts: list[str] = []
        self.seconds = seconds

    async def send(self, topic: str, key: str, value: dict[str, Any]) -> None:
        self.attempts.append(key)
        _Clock.current += timedelta(seconds=self.seconds.get(key.split("-")[0], 0.0))
        if key.startswith("bad"):
            raise RuntimeError("partition unavailable")
        await super().send(topic, key, value)


@pytest.fixture(autouse=True)
def _rows_keep_the_age_the_setup_gave_them(monkeypatch: pytest.MonkeyPatch) -> None:
    """The store dates a row by its own clock (WS-04.F5); the rows these tests seed have an age of their own."""
    save = InMemoryOutboxStore.save

    async def seed(self: InMemoryOutboxStore, record: OutboxRecord, **kwargs: Any) -> None:
        since = record.created_at
        await save(self, record, **kwargs)
        record.created_at = since

    monkeypatch.setattr(InMemoryOutboxStore, "save", seed)


def _row(clock: type[_Clock], key: str, *, age: float = 0, retries: int = 0) -> OutboxRecord:
    since = clock.now() - timedelta(seconds=age)
    return OutboxRecord(event_id=uuid4(), event_type="test.event", event_payload={"k": "v"}, aggregate_id=uuid4(),
                        topic=TOPIC, partition_key=key, created_at=since, retry_count=retries,
                        next_retry_at=since if retries else None)


async def _publisher(producer: MockKafkaProducerAdapter, outbox: InMemoryOutboxStore, **kwargs: Any) -> EventPublisher:
    pub = EventPublisher(producer, outbox, dlq_store=DeadLetterStore(), **kwargs)
    await pub.start()
    return pub


async def test_ws06_7_a_new_crisis_row_is_sent_within_seconds_after_ten_minutes_of_failures(clock):
    """One failing row per second for 600 s, at the poller's pace and with the real backoff."""
    outbox, producer = InMemoryOutboxStore(), _KeyDown()
    pub = await _publisher(producer, outbox)
    start = clock.current
    crisis: OutboxRecord | None = None
    fed = 0
    while (now := (clock.current - start).total_seconds()) < 1200:
        while fed <= now:
            await outbox.save(_row(clock, "bad"))
            fed += 1
        if crisis is None and now >= 600:
            crisis = _row(clock, "ok")
            await outbox.save(crisis)
        published = await pub.flush_outbox()
        if crisis is not None and outbox._records[crisis.id].status == OutboxStatus.PUBLISHED:
            break
        idle = published == 0 and pub.last_flush_send_failed
        clock.current += timedelta(seconds=SEND_FAILURE_BACKOFF_MAX_SECONDS if idle else 0.1)
    assert crisis is not None
    assert (clock.current - crisis.created_at).total_seconds() <= 3


async def test_ws06_7_a_flush_gives_a_failing_topic_one_new_row_and_one_due_retry(clock):
    outbox, producer = InMemoryOutboxStore(), _KeyDown()
    pub = await _publisher(producer, outbox)
    for age in (30, 20, 10):
        await outbox.save(_row(clock, f"bad-new-{age}", age=age))
        await outbox.save(_row(clock, f"bad-retry-{age + 100}", age=age + 100, retries=1))
    await pub.flush_outbox()
    assert producer.attempts == ["bad-retry-130"]  # the first failure stops the flush
    for expected in (["bad-new-30", "bad-retry-120"], ["bad-new-20", "bad-retry-110"], ["bad-new-10"], []):
        producer.attempts.clear()
        await pub.flush_outbox()
        assert producer.attempts == expected


async def test_ws06_7_new_failing_rows_do_not_starve_a_retried_crisis_row(clock):
    outbox, producer = InMemoryOutboxStore(), _KeyDown()
    pub = await _publisher(producer, outbox)
    await outbox.save(_row(clock, "bad", age=300, retries=1))
    crisis = _row(clock, "ok", age=60, retries=1)
    await outbox.save(crisis)
    for _ in range(2):
        for _ in range(5):
            await outbox.save(_row(clock, "bad", age=200))
        await pub.flush_outbox()
    assert outbox._records[crisis.id].status == OutboxStatus.PUBLISHED


async def test_ws06_7_the_new_rows_of_two_failing_topics_take_turns(clock):
    """The crisis topic recovers while another topic with a longer and older backlog stays down."""
    outbox, producer = InMemoryOutboxStore(), _KeyDown()
    pub = await _publisher(producer, outbox)
    first = _row(clock, "bad-safety", age=100)
    await outbox.save(first)
    for age in range(20, 60):
        row = _row(clock, "bad-other", age=age)
        row.topic = "solace.assessments"
        await outbox.save(row)
    for _ in range(3):  # both topics are known to fail, and the other one had the last turn
        await pub.flush_outbox()
    crisis = _row(clock, "ok")
    await outbox.save(crisis)
    for _ in range(2):
        await pub.flush_outbox()
    assert outbox._records[crisis.id].status == OutboxStatus.PUBLISHED


async def test_ws06_7_slow_failures_cost_one_send_per_flush_and_take_turns(clock, monkeypatch):
    """A send that waits out the request timeout twice per flush would double the wait of every healthy topic."""
    monkeypatch.setattr(publisher_module, "SLOW_SEND_SECONDS", 0.0)
    outbox, producer = InMemoryOutboxStore(), _KeyDown()
    pub = await _publisher(producer, outbox)
    for age in (30, 20, 10):
        await outbox.save(_row(clock, f"bad-new-{age}", age=age))
        await outbox.save(_row(clock, f"bad-retry-{age + 100}", age=age + 100, retries=1))
    for expected in ("bad-retry-130", "bad-new-30", "bad-retry-120", "bad-new-20", "bad-retry-110"):
        producer.attempts.clear()
        await pub.flush_outbox()
        assert producer.attempts == [expected]


@pytest.mark.parametrize(("seconds", "sends"), [(0.9, 2), (1.1, 1)])
async def test_ws06_7_a_failed_send_counts_as_slow_from_one_second(simulated_time, seconds, sends):
    """Pins the default of SLOW_SEND_SECONDS: a refusal costs both sends of the flush, a timeout only one."""
    outbox, producer = InMemoryOutboxStore(), _KeyDown(bad=seconds)
    pub = await _publisher(producer, outbox)
    for age in (30, 20):
        await outbox.save(_row(simulated_time, "bad-new", age=age))
        await outbox.save(_row(simulated_time, "bad-retry", age=age + 100, retries=1))
    await pub.flush_outbox()
    producer.attempts.clear()
    await pub.flush_outbox()
    assert len(producer.attempts) == sends


@pytest.mark.parametrize(("send_seconds", "bad_every", "ok_every", "dead_rows", "longest_wait"), [
    (2.0, 10, 5, None, 60),
    (30.0, 120, 60, None, 150),
    (30.0, 1, 60, 5, None),
])
async def test_ws06_7_a_new_crisis_row_pays_for_one_slow_failure_not_for_two(
    simulated_time, send_seconds, bad_every, ok_every, dead_rows, longest_wait
):
    """One partition is down and its sends time out, while crisis rows of the same topic can still be delivered."""
    outbox, producer = InMemoryOutboxStore(), _KeyDown(bad=send_seconds, ok=0.005)
    pub = await _publisher(producer, outbox)
    start, crisis, bad = simulated_time.current, [], 0
    while (now := (simulated_time.current - start).total_seconds()) < 1800:
        while bad * bad_every <= now and (dead_rows is None or bad < dead_rows):
            await outbox.save(_row(simulated_time, "bad", age=now - bad * bad_every))
            bad += 1
        while len(crisis) * ok_every + 5 <= now:
            crisis.append(_row(simulated_time, "ok", age=now - (len(crisis) * ok_every + 5)))
            await outbox.save(crisis[-1])
        published = await pub.flush_outbox()
        idle = published == 0 and pub.last_flush_send_failed
        simulated_time.current += timedelta(seconds=SEND_FAILURE_BACKOFF_MAX_SECONDS if idle else 0.1)
    waits = [((outbox._records[r.id].published_at or simulated_time.current) - r.created_at).total_seconds()
             for r in crisis]
    if longest_wait is None:  # a few dead rows: the longest wait is the same, the usual one is not
        assert sum(waits) / len(waits) <= 45
    else:
        assert max(waits) <= longest_wait


async def test_ws06_7_slow_deliveries_of_one_topic_do_not_starve_the_retries_of_another(simulated_time):
    """The crisis topic keeps failing on its retries, and each of its new rows is delivered in over a second."""
    outbox, producer = InMemoryOutboxStore(), _KeyDown(ok=1.2)
    pub = await _publisher(producer, outbox)
    other = _row(simulated_time, "ok", age=400, retries=1)
    other.topic = "solace.assessments"
    pub._failing_topics.add(other.topic)
    await outbox.save(other)
    for age in range(100, 120):
        await outbox.save(_row(simulated_time, "bad", age=age, retries=1))
    for _ in range(12):
        await outbox.save(_row(simulated_time, "ok"))
        await pub.flush_outbox()
    assert outbox._records[other.id].status == OutboxStatus.PUBLISHED


async def test_ws06_7_a_claim_can_be_limited_to_rows_never_sent_or_to_retries(clock):
    outbox = InMemoryOutboxStore()
    new, retried = _row(clock, "new", age=1), _row(clock, "retried", age=5, retries=2)
    for r in (new, retried):
        await outbox.save(r)
    assert [r.id for r in await outbox.get_pending(never_sent=True)] == [new.id]
    assert await outbox.get_pending(never_sent=True) == []
    assert [r.id for r in await outbox.get_pending(never_sent=False)] == [retried.id]
