"""MVP-136 (WS-06.6): a flush that is cancelled, or that fails part way, hands every claimed row back at once, the
poller's stop() lets the in-flight flush finish, and a send failure neither loses an event nor holds up another one.
"""
from __future__ import annotations

import asyncio
import contextlib
import time
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid4

import pytest
import structlog

from solace_events import publisher as publisher_module
from solace_events.dead_letter import DeadLetterStore
from solace_events.publisher import (
    DEFAULT_CLAIM_STALE_SECONDS,
    DEFAULT_RETRY_MAX_SECONDS,
    EventPublisher,
    InMemoryOutboxStore,
    MockKafkaProducerAdapter,
    OutboxPoller,
    OutboxRecord,
    OutboxStatus,
    compute_backoff_seconds,
)
from solace_events.schemas import CrisisDetectedEvent, CrisisLevel


def _crisis() -> CrisisDetectedEvent:
    return CrisisDetectedEvent(user_id=uuid4(), session_id=uuid4(), crisis_level=CrisisLevel.CRITICAL,
                               trigger_indicators=["synthetic_indicator"], detection_layer=1,
                               confidence=Decimal("0.9"), escalation_action="page_on_call")


class _BlockingProducer(MockKafkaProducerAdapter):
    def __init__(self, gate: asyncio.Event) -> None:
        super().__init__()
        self._gate = gate

    async def send(self, topic: str, key: str, value: dict[str, Any]) -> None:
        await self._gate.wait()


class _SlowProducer(MockKafkaProducerAdapter):
    async def send(self, topic: str, key: str, value: dict[str, Any]) -> None:
        await asyncio.sleep(0.2)
        await super().send(topic, key, value)


class _CountingFailingProducer(MockKafkaProducerAdapter):
    def __init__(self) -> None:
        super().__init__()
        self.sends = 0

    async def send(self, topic: str, key: str, value: dict[str, Any]) -> None:
        self.sends += 1
        raise RuntimeError("kafka unavailable")


class _IncrementRaisesOnceStore(InMemoryOutboxStore):
    raised = False

    async def increment_retry(self, record_id: UUID, **kwargs: Any) -> int | None:
        if not self.raised:
            self.raised = True
            raise ConnectionError("db blip")
        return await super().increment_retry(record_id, **kwargs)


class _MarkPublishedRaisesStore(InMemoryOutboxStore):
    async def mark_published(self, record_id: UUID, **kwargs: Any) -> bool:
        raise ConnectionError("db blip")


class _SlowClaimStore(InMemoryOutboxStore):
    """The claim commits at once, but its answer takes a while, like a slow database round trip."""

    async def get_pending(self, *args: Any, **kwargs: Any) -> list[OutboxRecord]:
        claimed = await super().get_pending(*args, **kwargs)
        await asyncio.sleep(0.1)
        return claimed


class _ReleaseFailsOnceStore(InMemoryOutboxStore):
    failed = False

    async def reset_to_pending(self, record_id: UUID, *args: Any, **kwargs: Any) -> bool:
        if not self.failed:
            self.failed = True
            raise ConnectionError("db blip")
        return await super().reset_to_pending(record_id, *args, **kwargs)


def _statuses(outbox: InMemoryOutboxStore) -> list[OutboxStatus]:
    return [r.status for r in outbox._records.values()]


async def _publisher(producer: MockKafkaProducerAdapter, outbox: InMemoryOutboxStore, events: int,
                     **kwargs: Any) -> EventPublisher:
    pub = EventPublisher(producer, outbox, use_outbox=True, retry_base_seconds=0.0, **kwargs)
    await pub.start()
    for _ in range(events):
        await pub.publish(_crisis())
    return pub


async def test_mvp_136_cancel_mid_flush_releases_every_claimed_row():
    outbox = InMemoryOutboxStore()
    pub = await _publisher(_BlockingProducer(asyncio.Event()), outbox, 5)
    flush = asyncio.create_task(pub.flush_outbox())
    await asyncio.sleep(0.05)
    assert set(_statuses(outbox)) == {OutboxStatus.PUBLISHING}
    flush.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await flush
    assert flush.cancelled()
    assert set(_statuses(outbox)) == {OutboxStatus.PENDING}
    assert all(r.claimed_at is None and r.retry_count == 0 for r in outbox._records.values())


async def test_mvp_136_cancel_during_the_claim_releases_what_it_claimed():
    outbox = _SlowClaimStore()
    pub = await _publisher(MockKafkaProducerAdapter(), outbox, 3)
    flush = asyncio.create_task(pub.flush_outbox())
    await asyncio.sleep(0.05)
    assert set(_statuses(outbox)) == {OutboxStatus.PUBLISHING}
    flush.cancel()
    with pytest.raises(asyncio.CancelledError):
        await flush
    assert set(_statuses(outbox)) == {OutboxStatus.PENDING}


async def test_mvp_136_first_send_failure_releases_the_rest_of_the_batch_without_retry_cost():
    outbox, producer = InMemoryOutboxStore(), _CountingFailingProducer()
    pub = await _publisher(producer, outbox, 5)
    await pub.flush_outbox()
    assert producer.sends == 1
    assert sorted(r.retry_count for r in outbox._records.values()) == [0, 0, 0, 0, 1]
    assert set(_statuses(outbox)) == {OutboxStatus.PENDING}


async def test_mvp_136_bookkeeping_failure_releases_the_rest():
    outbox = _IncrementRaisesOnceStore()
    pub = await _publisher(_CountingFailingProducer(), outbox, 3)
    with contextlib.suppress(ConnectionError):
        await pub.flush_outbox()
    assert outbox.raised
    assert OutboxStatus.PUBLISHING not in _statuses(outbox)


async def test_mvp_136_a_failed_mark_published_is_no_send_failure():
    """The event was delivered: a database fault must not burn its retry budget or dead-letter it."""
    outbox, dlq = _MarkPublishedRaisesStore(), DeadLetterStore()
    pub = await _publisher(MockKafkaProducerAdapter(), outbox, 3, max_retries=1, dlq_store=dlq)
    with pytest.raises(ConnectionError):
        await pub.flush_outbox()
    assert _statuses(outbox) == [OutboxStatus.PENDING] * 3
    assert [r.retry_count for r in outbox._records.values()] == [0, 0, 0]
    assert await dlq.count_unresolved() == 0


async def test_mvp_136_one_failed_release_does_not_strand_the_others():
    outbox = _ReleaseFailsOnceStore()
    pub = await _publisher(_BlockingProducer(asyncio.Event()), outbox, 3)
    flush = asyncio.create_task(pub.flush_outbox())
    await asyncio.sleep(0.05)
    flush.cancel()
    with pytest.raises(asyncio.CancelledError):
        await flush
    assert sorted(s.value for s in _statuses(outbox)) == ["PENDING", "PENDING", "PUBLISHING"]


async def test_mvp_136_poller_stop_finishes_the_in_flight_flush(monkeypatch):
    # A send of 0.2 s on a busy machine can pass the 0.25 s of a hanging one, which gives the second row back on purpose.
    monkeypatch.setattr("solace_events.publisher.HELD_UP_AFTER_SECONDS", 5.0)
    outbox, producer = InMemoryOutboxStore(), _SlowProducer()
    pub = await _publisher(producer, outbox, 0)
    poller = OutboxPoller(pub, poll_interval_ms=10)
    await pub.publish(_crisis())
    await pub.publish(_crisis())
    await poller.start()
    await asyncio.sleep(0.05)
    await poller.stop()
    assert _statuses(outbox) == [OutboxStatus.PUBLISHED] * 2
    assert len(producer.get_messages()) == 2


async def test_mvp_136_poller_stop_gives_up_after_its_timeout_and_releases():
    outbox = InMemoryOutboxStore()
    pub = await _publisher(_BlockingProducer(asyncio.Event()), outbox, 2)
    poller = OutboxPoller(pub, poll_interval_ms=10, stop_timeout_seconds=0.1)
    await poller.start()
    await asyncio.sleep(0.05)
    started = time.monotonic()
    await poller.stop()
    assert 0.08 <= time.monotonic() - started < 1.0
    assert _statuses(outbox) == [OutboxStatus.PENDING] * 2


async def test_mvp_136_a_cancelled_stop_still_releases_the_claims():
    """The runtime cancels a closer that outlives its step, then allows it a short grace (IF-01)."""
    outbox = InMemoryOutboxStore()
    pub = await _publisher(_BlockingProducer(asyncio.Event()), outbox, 2)
    poller = OutboxPoller(pub, poll_interval_ms=10, stop_timeout_seconds=30.0)
    await poller.start()
    await asyncio.sleep(0.05)
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(poller.stop(), timeout=0.1)
    assert _statuses(outbox) == [OutboxStatus.PENDING] * 2
    assert poller._task is not None and poller._task.done()


def test_mvp_136_claim_and_backoff_windows():
    assert (DEFAULT_CLAIM_STALE_SECONDS, DEFAULT_RETRY_MAX_SECONDS) == (120.0, 30.0)


class _SlowReleaseStore(InMemoryOutboxStore):
    """Each release takes ``delay`` seconds before it commits."""

    delay = 0.05

    async def reset_to_pending(self, record_id: UUID, *args: Any, **kwargs: Any) -> bool:
        await asyncio.sleep(self.delay)
        return await super().reset_to_pending(record_id, *args, **kwargs)


async def test_mvp_136_a_second_cancel_does_not_interrupt_the_release():
    outbox = _SlowReleaseStore()
    pub = await _publisher(_BlockingProducer(asyncio.Event()), outbox, 3)
    flush = asyncio.create_task(pub.flush_outbox())
    await asyncio.sleep(0.02)
    flush.cancel()
    await asyncio.sleep(0.02)
    assert set(_statuses(outbox)) == {OutboxStatus.PUBLISHING}  # the release is under way
    flush.cancel()
    with pytest.raises(asyncio.CancelledError):
        await flush
    await asyncio.sleep(0.3)
    assert set(_statuses(outbox)) == {OutboxStatus.PENDING}


async def test_mvp_136_a_hung_release_is_given_up_after_its_timeout(monkeypatch):
    monkeypatch.setattr(publisher_module, "CLAIM_RELEASE_TIMEOUT_SECONDS", 0.05)
    outbox = _SlowReleaseStore()
    outbox.delay = 30.0
    pub = await _publisher(_BlockingProducer(asyncio.Event()), outbox, 2)
    flush = asyncio.create_task(pub.flush_outbox())
    await asyncio.sleep(0.02)
    flush.cancel()
    with structlog.testing.capture_logs() as logs:
        done, _ = await asyncio.wait({flush}, timeout=2.0)
    assert flush in done
    (warning,) = (e for e in logs if e["event"] == "outbox_claim_release_failed")
    assert (warning["unreleased"], warning["error_type"]) == (2, "TimeoutError")


async def test_mvp_136_a_slow_batch_stops_at_half_the_stale_window(monkeypatch):
    """Past the window another poller reclaims the unsent rows, and both would send them."""
    monkeypatch.setattr(publisher_module, "DEFAULT_CLAIM_STALE_SECONDS", 0.6)
    outbox, producer = InMemoryOutboxStore(), _SlowProducer()
    pub = await _publisher(producer, outbox, 6)
    published = await pub.flush_outbox()
    assert 1 <= published <= 2 and len(producer.get_messages()) == published
    assert _statuses(outbox).count(OutboxStatus.PENDING) == 6 - published
    assert all(r.retry_count == 0 for r in outbox._records.values())


async def test_mvp_136_a_flush_makes_progress_even_when_one_send_outlasts_its_bound(monkeypatch):
    monkeypatch.setattr(publisher_module, "DEFAULT_CLAIM_STALE_SECONDS", 0.0)
    outbox = InMemoryOutboxStore()
    pub = await _publisher(MockKafkaProducerAdapter(), outbox, 3)
    assert await pub.flush_outbox() == 1


class _FailingDLQ(DeadLetterStore):
    """The dead-letter table cannot be written while ``down``."""

    down = True

    async def save(self, record: Any) -> None:
        if self.down:
            raise ConnectionError("synthetic-dlq-text")
        await super().save(record)


async def test_mvp_136_a_failed_dead_letter_write_keeps_the_event_in_the_outbox():
    """FAILED without a DLQ row is a crisis event that nothing ever resends."""
    outbox, dlq = InMemoryOutboxStore(), _FailingDLQ()
    pub = EventPublisher(_CountingFailingProducer(), outbox, max_retries=1, dlq_store=dlq,
                         retry_base_seconds=60.0, retry_max_seconds=5.0)
    await pub.start()
    await pub.publish(_crisis())
    before = datetime.now(UTC)
    with structlog.testing.capture_logs() as logs:
        await pub.flush_outbox()
    (row,) = outbox._records.values()
    assert (row.status, row.claimed_at, row.claim_token) == (OutboxStatus.PENDING, None, None)
    assert row.next_retry_at is not None
    assert timedelta(seconds=4) < row.next_retry_at - before < timedelta(seconds=6)  # the capped backoff
    assert not [e for e in logs if e["event"] == "outbox_publish_failed_permanently"]
    assert not [e for e in logs if e.get("routed_to_dlq")]
    assert [e["error_type"] for e in logs if e["event"] == "outbox_dlq_route_failed"] == ["ConnectionError"]
    assert "synthetic-dlq-text" not in repr(logs)

    dlq.down, row.next_retry_at = False, None
    with structlog.testing.capture_logs() as logs:
        await pub.flush_outbox()
    assert row.status == OutboxStatus.FAILED and await dlq.count_unresolved() == 1
    (line,) = (e for e in logs if e["event"] == "outbox_publish_failed_permanently")
    assert line["routed_to_dlq"] is True


async def test_mvp_136_an_event_without_a_dead_letter_store_still_ends_failed():
    outbox = InMemoryOutboxStore()
    pub = await _publisher(_CountingFailingProducer(), outbox, 1, max_retries=1)
    with structlog.testing.capture_logs() as logs:
        await pub.flush_outbox()
    assert _statuses(outbox) == [OutboxStatus.FAILED]
    (line,) = (e for e in logs if e["event"] == "outbox_publish_failed_permanently")
    assert line["routed_to_dlq"] is False


def test_mvp_136_the_backoff_survives_any_retry_count():
    """A row whose dead letter cannot be written keeps counting: 2.0 * 2**1024 overflows a float."""
    assert compute_backoff_seconds(5000, 2.0, 30.0) == 30.0


class _QuotingProducer(MockKafkaProducerAdapter):
    async def send(self, topic: str, key: str, value: dict[str, Any]) -> None:
        raise ValueError("cannot serialise 'synthetic-payload-fragment'")


@pytest.mark.parametrize("max_retries", [1, 3])
async def test_mvp_136_the_text_of_a_send_error_is_neither_logged_nor_stored(max_retries):
    """A producer or serialisation error can quote the event payload (PHI)."""
    outbox, dlq = InMemoryOutboxStore(), DeadLetterStore()
    pub = await _publisher(_QuotingProducer(), outbox, 1, max_retries=max_retries, dlq_store=dlq)
    with structlog.testing.capture_logs() as logs:
        await pub.flush_outbox()
    (row,) = outbox._records.values()
    letters = list(dlq._records.values())
    assert "synthetic-payload-fragment" not in repr((logs, row.last_error, letters))
    if max_retries == 1:
        assert (row.last_error, letters[0].error_message, letters[0].error_type) == ("ValueError",) * 3


class _TopicDownProducer(MockKafkaProducerAdapter):
    """Sends to ``solace.bad`` fail; the others are delivered."""

    def __init__(self) -> None:
        super().__init__()
        self.failed = 0

    async def send(self, topic: str, key: str, value: dict[str, Any]) -> None:
        if topic == "solace.bad":
            self.failed += 1
            raise RuntimeError("topic unavailable")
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


def _row(topic: str, age_seconds: float, retry_count: int = 0) -> OutboxRecord:
    return OutboxRecord(event_id=uuid4(), event_type="test.event", event_payload={"k": "v"}, aggregate_id=uuid4(),
                        topic=topic, partition_key="k", retry_count=retry_count,
                        created_at=datetime.now(UTC) - timedelta(seconds=age_seconds))


@pytest.mark.parametrize("poison", [1, 3])
async def test_mvp_136_failing_rows_ahead_of_a_crisis_row_do_not_block_it(poison):
    """No backoff (base 0), so the failing rows are always due: only the claim order can let the crisis row through."""
    outbox, producer = InMemoryOutboxStore(), _TopicDownProducer()
    pub = await _publisher(producer, outbox, 0, dlq_store=DeadLetterStore())
    for i in range(poison):
        await outbox.save(_retried("solace.bad", age_seconds=100 - i, due_seconds_ago=100 - i))
    crisis = _row("solace.safety", age_seconds=1)
    await outbox.save(crisis)
    for _ in range(poison + 1):
        await pub.flush_outbox()
    assert outbox._records[crisis.id].status == OutboxStatus.PUBLISHED
    assert producer.failed == poison + 1  # each failing row once, then one of them again behind the crisis row


def _retried(topic: str, age_seconds: float, due_seconds_ago: float, retry_count: int = 1) -> OutboxRecord:
    """A row that already failed and whose backoff ended ``due_seconds_ago``."""
    row = _row(topic, age_seconds, retry_count)
    row.next_retry_at = datetime.now(UTC) - timedelta(seconds=due_seconds_ago)
    return row


async def test_mvp_136_rows_are_claimed_in_the_order_they_became_due():
    """The retry count does not matter: a row that failed, even one past its budget, precedes the rows that came later."""
    outbox = InMemoryOutboxStore()
    past_budget, failed_once = _retried("t", 900, 40, retry_count=12), _retried("t", 800, 20)
    oldest, middle, newest = _row("t", 50), _row("t", 30), _row("t", 10)
    for r in (newest, failed_once, middle, past_budget, oldest):
        await outbox.save(r)
    expected = [oldest.id, past_budget.id, middle.id, failed_once.id]
    assert [r.id for r in await outbox.get_pending(limit=4)] == expected


class _KeyDownProducer(MockKafkaProducerAdapter):
    """Sends with the key ``bad`` fail, like the rows of one user or partition; the others are delivered."""

    async def send(self, topic: str, key: str, value: dict[str, Any]) -> None:
        if key == "bad":
            raise RuntimeError("partition unavailable")
        await super().send(topic, key, value)


def _bad_key(age_seconds: float) -> OutboxRecord:
    row = _row("solace.safety", age_seconds)
    row.partition_key = "bad"
    return row


@pytest.mark.parametrize("batch_size", [1, 100])
@pytest.mark.parametrize("retry_count", [1, 12])
async def test_mvp_136_a_retried_crisis_row_is_sent_while_new_failing_rows_keep_arriving(batch_size, retry_count):
    """In one topic only the retries due before it go first; an endless feed of undeliverable rows must not hold it back."""
    outbox = InMemoryOutboxStore()
    pub = await _publisher(_KeyDownProducer(), outbox, 0, dlq_store=DeadLetterStore())
    for age in (5, 4, 3):
        failing = _retried("solace.safety", age_seconds=age, due_seconds_ago=age)
        failing.partition_key = "bad"
        await outbox.save(failing)
    crisis = _retried("solace.safety", age_seconds=60, due_seconds_ago=1, retry_count=retry_count)
    await outbox.save(crisis)
    flushes = 0
    while outbox._records[crisis.id].status != OutboxStatus.PUBLISHED and flushes < 20:
        await outbox.save(_bad_key(0))
        await pub.flush_outbox(batch_size)
        flushes += 1
    assert flushes == 4  # one for each of the three failing rows that were due before it


async def test_mvp_136_an_unsent_row_keeps_its_place_when_the_flush_releases_it():
    """Released without its due time, a row that failed before would jump ahead of every row that waited longer."""
    outbox = InMemoryOutboxStore()
    pub = await _publisher(_TopicDownProducer(), outbox, 0)
    first, waiting = _row("solace.bad", 30), _row("solace.bad", 20)
    unsent = _retried("solace.bad", age_seconds=900, due_seconds_ago=10, retry_count=3)
    due = unsent.next_retry_at
    for r in (first, waiting, unsent):
        await outbox.save(r)
    await pub.flush_outbox()
    row = outbox._records[unsent.id]
    assert (row.status, row.retry_count, row.next_retry_at) == (OutboxStatus.PENDING, 3, due)
    assert [r.id for r in await outbox.get_pending()] == [waiting.id, unsent.id, first.id]


class _TopicsDownProducer(MockKafkaProducerAdapter):
    """Sends to a topic in ``down`` fail; ``attempts`` lists every topic it was asked to send to."""

    def __init__(self, *down: str) -> None:
        super().__init__()
        self.down = set(down)
        self.attempts: list[str] = []

    async def send(self, topic: str, key: str, value: dict[str, Any]) -> None:
        self.attempts.append(topic)
        if topic in self.down:
            raise RuntimeError("topic unavailable")
        await super().send(topic, key, value)


async def _flushes_until_sent(pub: EventPublisher, outbox: InMemoryOutboxStore, row: OutboxRecord,
                              batch_size: int = 100, feed: tuple[str, ...] = ()) -> int:
    """How many flushes ``row`` takes, while a new row arrives for each topic in ``feed`` before each of them."""
    for flushes in range(1, 31):
        for topic in feed:
            await outbox.save(_row(topic, 0))
        await pub.flush_outbox(batch_size)
        if outbox._records[row.id].status == OutboxStatus.PUBLISHED:
            return flushes
    return 99


@pytest.mark.parametrize("batch_size", [1, 100])
@pytest.mark.parametrize("known", [False, True], ids=["fault-just-started", "fault-known"])
async def test_mvp_136_a_failing_topic_does_not_hold_back_a_crisis_row_of_a_healthy_one(batch_size, known):
    """The backlog holds due retries and grows with every flush; the crisis row is newer than all of it."""
    outbox, producer = InMemoryOutboxStore(), _TopicsDownProducer("solace.assessments")
    pub = await _publisher(producer, outbox, 0, dlq_store=DeadLetterStore())
    for i in range(20):
        await outbox.save(_retried("solace.assessments", age_seconds=300, due_seconds_ago=60 - i))
        await outbox.save(_row("solace.assessments", 30 - i))
    if known:
        await pub.flush_outbox(batch_size)
    crisis = _row("solace.safety", 0)
    await outbox.save(crisis)
    flushes = await _flushes_until_sent(pub, outbox, crisis, batch_size, feed=("solace.assessments",))
    assert flushes == (1 if known else 2)


async def test_mvp_136_a_healthy_row_waits_for_no_send_of_the_topics_known_to_fail():
    """A refused send can take the whole request timeout, so the healthy rows go before the retry of a failing topic."""
    outbox, bad = InMemoryOutboxStore(), ("solace.a", "solace.b", "solace.c")
    producer = _TopicsDownProducer(*bad)
    pub = await _publisher(producer, outbox, 0, dlq_store=DeadLetterStore())
    for topic in bad * 5:  # retries only: a failing topic with new rows too gets a second send (WS-06.7)
        await outbox.save(_retried(topic, 60, 60))
    for _ in range(12):
        producer.attempts.clear()
        await pub.flush_outbox()
        assert len(producer.attempts) == 1  # a flush still stops at its first failed send
    crisis = _row("solace.safety", 0)
    await outbox.save(crisis)
    producer.attempts.clear()
    await pub.flush_outbox()
    assert producer.attempts[0] == "solace.safety"
    assert len(producer.attempts) == 2 and producer.attempts[1] in bad


async def test_mvp_136_a_crisis_topic_that_recovers_does_not_wait_for_the_backlog_of_a_dead_one():
    """Both topics failed; the retries take turns by topic, not by the age of the longer backlog."""
    outbox, producer = InMemoryOutboxStore(), _TopicsDownProducer("solace.assessments", "solace.safety")
    pub = await _publisher(producer, outbox, 0, dlq_store=DeadLetterStore())
    for i in range(25):
        await outbox.save(_row("solace.assessments", 60 - i))
    crisis = _row("solace.safety", 90)
    await outbox.save(crisis)
    for _ in range(2):
        await pub.flush_outbox()
    assert set(producer.attempts) == {"solace.safety", "solace.assessments"}
    producer.down.remove("solace.safety")
    assert await _flushes_until_sent(pub, outbox, crisis, feed=("solace.assessments",)) <= 2


async def test_mvp_136_a_recovered_topic_gets_the_full_batch_again():
    outbox, producer = InMemoryOutboxStore(), _TopicsDownProducer("solace.safety")
    pub = await _publisher(producer, outbox, 0)
    for i in range(10):
        await outbox.save(_row("solace.safety", 60 - i))
    for _ in range(3):
        assert await pub.flush_outbox() == 0
    producer.down.clear()
    assert await pub.flush_outbox() == 1  # one row proves the topic is back
    assert await pub.flush_outbox() == 9
    assert set(_statuses(outbox)) == {OutboxStatus.PUBLISHED}


async def test_mvp_136_a_claim_can_leave_topics_out_or_be_limited_to_some():
    outbox = InMemoryOutboxStore()
    a, b, c = _row("t.a", 30), _row("t.b", 20), _row("t.c", 10)
    for r in (a, b, c):
        await outbox.save(r)
    assert await outbox.get_pending(only_topics=[]) == []
    assert [r.id for r in await outbox.get_pending(limit=1, exclude_topics=["t.a"])] == [b.id]
    assert [r.id for r in await outbox.get_pending(only_topics=["t.b", "t.c"])] == [c.id]
    assert [r.id for r in await outbox.get_pending(exclude_topics=[], only_topics=None)] == [a.id]
