"""WS-06.F2: sends that time out do not hold up a new crisis event, of the same topic or of another one.

The poller sends one row after the other. While one of its sends hangs, never-sent rows go past it, a few at a time.
All cases run in virtual time, with the limits of production: the event loop jumps to its next timer, and the publisher
module reads its clocks from the loop. Real PostgreSQL and Kafka are in
``tests/realinfra/event-plane/test_ws06_f2_parallel_lanes.py``.
"""
from __future__ import annotations

import asyncio
import datetime as real_datetime
import random
from collections.abc import AsyncIterator, Callable
from datetime import UTC, timedelta
from itertools import pairwise
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import pytest
import structlog

from solace_events import publisher as publisher_module
from solace_events.config import KafkaSettings, ProducerSettings
from solace_events.dead_letter import DeadLetterStore
from solace_events.publisher import (
    SEND_TIMEOUT_SECONDS,
    AIOKafkaProducerAdapter,
    EventPublisher,
    InMemoryOutboxStore,
    MockKafkaProducerAdapter,
    OutboxPoller,
    OutboxRecord,
    OutboxStatus,
)

SAFETY = "solace.safety"
EPOCH = real_datetime.datetime(2026, 1, 1, tzinfo=UTC)
TRIED_WITHIN = 15.0  # the requirement
MOST_SENDS = 1 + 20 + 16  # in flight at once: the poller's own one, and the new events and retries that go past it


class _VirtualTime(asyncio.SelectorEventLoop):
    """Nothing is waited for: the clock jumps to the next timer. A busy machine makes nothing late."""

    def __init__(self) -> None:
        self._now = 0.0
        super().__init__()
        select = self._selector.select  # type: ignore[attr-defined]

        def jump(timeout: float | None = None) -> Any:
            assert timeout is not None, "nothing will ever happen again"
            self._now += max(timeout, 0)
            return select(0)

        self._selector.select = jump  # type: ignore[attr-defined]

    def time(self) -> float:
        return self._now


@pytest.fixture(scope="module")
def event_loop_policy() -> asyncio.AbstractEventLoopPolicy:
    class _Policy(asyncio.DefaultEventLoopPolicy):
        _loop_factory = _VirtualTime

    return _Policy()


def _now() -> float:
    return asyncio.get_running_loop().time()


class _Clock(real_datetime.datetime):
    @classmethod
    def now(cls, tz: Any = None) -> real_datetime.datetime:
        return EPOCH + timedelta(seconds=_now())


@pytest.fixture(autouse=True)
def _clocks_of_the_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(publisher_module, "datetime", _Clock)
    monkeypatch.setattr(publisher_module, "time", SimpleNamespace(monotonic=_now))


@pytest.fixture(autouse=True)
async def _no_task_left_behind() -> AsyncIterator[None]:
    before = asyncio.all_tasks()
    yield
    left = asyncio.all_tasks() - before - {asyncio.current_task()}
    for task in left:
        task.cancel()
    if left:
        await asyncio.wait(left)
    assert not left


class _Partitions(MockKafkaProducerAdapter):
    """A key belongs to a partition by its first letters. ``hang`` never answers; the other partitions answer after
    their ``seconds``, and those in ``refuse`` with an error."""

    def __init__(self, *, refuse: tuple[str, ...] = (), **seconds: float) -> None:
        super().__init__()
        self.seconds = {"hang": float("inf"), "ok": 0.005, **seconds}
        self.refuse = refuse
        self.tries: list[tuple[float, str, str]] = []  # when, key, event
        self.delivered: list[tuple[str, str]] = []  # key, event
        self.in_flight: list[str] = []  # events
        self.most_in_flight = 0

    async def send(self, topic: str, key: str, value: dict[str, Any]) -> None:
        partition, event = key.split("-")[0], value["event"]
        self.tries.append((_now(), key, event))
        self.in_flight.append(event)
        self.most_in_flight = max(self.most_in_flight, len(self.in_flight))
        try:
            seconds = self.seconds[partition]
            await (asyncio.Event().wait() if seconds == float("inf") else asyncio.sleep(seconds))
            if partition in self.refuse:
                raise RuntimeError("broker says no")
            self.delivered.append((key, event))
        finally:
            self.in_flight.remove(event)

    def tries_of(self, row: OutboxRecord) -> list[float]:
        return [at for at, _, event in self.tries if event == str(row.id)]


def _row(key: str, topic: str = SAFETY, *, retries: int = 0) -> OutboxRecord:
    row_id = uuid4()
    return OutboxRecord(id=row_id, event_id=uuid4(), event_type="test.event", event_payload={"event": str(row_id)},
                        aggregate_id=uuid4(), topic=topic, partition_key=key, created_at=_Clock.now(),
                        retry_count=retries, next_retry_at=_Clock.now() if retries else None)


class _SlowStore(InMemoryOutboxStore):
    """A database: every call takes ``seconds``, and no more than ``connections`` of them run at once."""

    def __init__(self, seconds: float | Callable[[], float], connections: int = 20) -> None:
        super().__init__()
        self.seconds = seconds if callable(seconds) else lambda: seconds
        self.connections = asyncio.Semaphore(connections)

    async def _call(self, call: Any) -> Any:
        try:
            async with self.connections:
                await asyncio.sleep(self.seconds() / 2)
                answer = await call
                await asyncio.sleep(self.seconds() / 2)
                return answer
        finally:
            call.close()  # cancelled before it reached the database

    async def get_pending(self, *args: Any, **kwargs: Any) -> Any:
        return await self._call(super().get_pending(*args, **kwargs))

    async def mark_published(self, *args: Any, **kwargs: Any) -> Any:
        return await self._call(super().mark_published(*args, **kwargs))

    async def increment_retry(self, *args: Any, **kwargs: Any) -> Any:
        return await self._call(super().increment_retry(*args, **kwargs))

    async def reset_to_pending(self, *args: Any, **kwargs: Any) -> Any:
        return await self._call(super().reset_to_pending(*args, **kwargs))


class _Service:
    """A publisher and its poller, as the event plane wires them."""

    def __init__(self, producer: MockKafkaProducerAdapter, outbox: InMemoryOutboxStore | None = None,
                 **poller: Any) -> None:
        self.producer = producer
        self.outbox = outbox or InMemoryOutboxStore()
        self.dead_letters = DeadLetterStore()
        self.publisher = EventPublisher(producer, self.outbox, dlq_store=self.dead_letters)
        self.poller = OutboxPoller(self.publisher, **{"stop_timeout_seconds": 3.0, **poller})

    async def __aenter__(self) -> _Service:
        await self.publisher.start()
        await self.poller.start()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.poller.stop()
        await self.publisher.stop()

    async def store(self, *keys: str, topic: str = SAFETY, retries: int = 0) -> list[OutboxRecord]:
        rows = [_row(key, topic, retries=retries) for key in keys]
        for row in rows:
            await self.outbox.save(row)
        return rows

    def stored(self, row: OutboxRecord) -> OutboxRecord:
        return self.outbox._records[row.id]


def _age(row: OutboxRecord, at: float) -> float:
    return at - (row.created_at - EPOCH).total_seconds()


async def _until(condition: Callable[[], Any], timeout: float = 60.0) -> None:
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.01)


# ------------------------------------------------------------------------------------------- the requirement


@pytest.mark.parametrize(("failing_every", "failing_topics", "failure"), [
    pytest.param(1.0, 1, None, id="one-topic-every-second"),
    pytest.param(5.0, 1, None, id="one-topic-every-5-s"),
    pytest.param(20.0, 1, None, id="one-topic-every-20-s"),
    pytest.param(1.0, 8, None, id="eight-topics-every-second"),
    pytest.param(1.0, 1, 5.0, id="fails-after-5-s"),
    pytest.param(1.0, 1, 0.9, id="fails-after-0.9-s"),
    pytest.param(1.0, 1, 0.3, id="fails-after-0.3-s"),
    pytest.param(1.0, 8, 0.24, id="fails-after-0.24-s"),
])
async def test_ws06_f2_every_new_event_is_tried_within_15_s(failing_every, failing_topics, failure):
    """600 s of failing rows, with their retries. Crisis rows of the failing topic, which is also the first one to fail, and rows of a
    topic that works arrive all the time, and both can be delivered."""
    producer = _Partitions() if failure is None else _Partitions(refuse=("hang",), hang=failure)
    topics = [SAFETY, *(f"solace.other-{n}" for n in range(1, failing_topics))]
    rows: list[OutboxRecord] = []
    async with _Service(producer) as service:
        for tick in range(6000):  # tenths of a second
            if tick % round(failing_every * 10) == 0:
                rows += await service.store("hang", topic=topics[len(rows) % len(topics)])
            if tick % 70 == 33:
                rows += await service.store("ok")
            if tick % 70 == 66:
                rows += await service.store("ok", topic="solace.sessions")
            await asyncio.sleep(0.1)
        await asyncio.sleep(TRIED_WITHIN)
        first_tries = {event: at for at, _, event in reversed(producer.tries)}
        waits = [_age(row, first_tries.get(str(row.id), float("inf"))) for row in rows]
        assert max(waits) <= TRIED_WITHIN
        assert all(service.stored(r).status == OutboxStatus.PUBLISHED for r in rows if r.partition_key == "ok")
        assert producer.most_in_flight <= MOST_SENDS


@pytest.mark.parametrize(("failure", "database"), [
    (0.0, 0.05), (0.1, 0.05), (0.2, 0.02), (0.2, 0.05), (0.24, 0.05), (0.27, 0.0), (0.3, 0.05), (None, 0.05)])
async def test_ws06_f2_a_slow_database_does_not_hold_up_the_first_try(failure, database):
    """One failing event per second, whose send ends sooner than others may go past it, while the store takes its time."""
    producer = _Partitions() if failure is None else _Partitions(refuse=("hang",), hang=failure)
    rows: list[OutboxRecord] = []
    async with _Service(producer, _SlowStore(database)) as service:
        for second in range(300):
            rows += await service.store("hang", *(["ok"] if second % 7 == 3 else []))
            await asyncio.sleep(1)
        await asyncio.sleep(TRIED_WITHIN)
        first_tries = {event: at for at, _, event in reversed(producer.tries)}
        assert max(_age(row, first_tries.get(str(row.id), float("inf"))) for row in rows) <= TRIED_WITHIN


async def test_ws06_f2_a_backlog_of_a_dead_topic_does_not_hold_up_the_others():
    producer = _Partitions()
    async with _Service(producer) as service:
        await service.store(*["hang"] * 300)
        await asyncio.sleep(3)
        for _ in range(20):
            (row,) = await service.store("ok", topic="solace.sessions")
            await asyncio.sleep(1.7)
            assert service.stored(row).status == OutboxStatus.PUBLISHED


async def test_ws06_f2_a_send_that_hangs_gives_the_rest_of_its_claim_back():
    """The poller claims a batch. The rows behind the one that hangs wait for a moment, not for its 10 s."""
    producer = _Partitions()
    async with _Service(producer) as service:
        await service.store("hang")
        rows = await service.store(*[f"ok-{n}" for n in range(60)])
        await asyncio.sleep(3)
        assert {service.stored(r).status for r in rows} == {OutboxStatus.PUBLISHED}
        assert all(r.retry_count == 0 for r in service.outbox._records.values())


async def test_ws06_f2_a_slow_delivery_sends_nothing_twice():
    """The rows behind it were given back, so the poller may not go on with them."""
    producer = _Partitions(ok=0.5)
    async with _Service(producer) as service:
        rows = await service.store(*["ok"] * 60)
        await asyncio.sleep(5)
        assert {service.stored(r).status for r in rows} == {OutboxStatus.PUBLISHED}
        assert len(producer.tries) == 60


# ------------------------------------------------------------------------------------------- order, budget, bounds


async def test_ws06_f2_the_events_of_one_user_keep_their_order():
    """As long as none of them fails: other rows of the topic time out, and the user's go past them."""
    producer = _Partitions(ok=0.03)
    async with _Service(producer) as service:
        rows = []
        for n in range(300):
            if n % 20 == 0:
                await service.store("hang")
            rows += await service.store("ok-user")
            await asyncio.sleep(0.05)
        await _until(lambda: len(producer.delivered) >= len(rows))
    # The Kafka client sends the rows of one partition in the order of the calls.
    assert [event for _, key, event in producer.tries if key == "ok-user"] == [str(r.id) for r in rows]


@pytest.mark.parametrize("database", [0.003, 0.005, 0.01, 0.05])
async def test_ws06_f2_rows_that_are_being_given_back_are_not_overtaken_by_newer_ones(database):
    """99 rows of one user are behind the one that hangs, and new events of the user are stored while they go back."""
    producer = _Partitions()
    async with _Service(producer, _SlowStore(database, connections=5)) as service:
        await service.store("hang")
        rows = await service.store(*["ok-user"] * 99)
        for _ in range(60):
            rows += await service.store("ok-user")
            await asyncio.sleep(0.05)
        await _until(lambda: len(producer.delivered) >= len(rows))
    assert [event for _, key, event in producer.tries if key == "ok-user"] == [str(r.id) for r in rows]


@pytest.mark.parametrize("others_fail", [False, True])
@pytest.mark.parametrize("seed", range(5))
async def test_ws06_f2_the_order_holds_whatever_the_database_answers_first(seed, others_fail):
    """Sends of other users hang for a moment, so that the poller's own line and the sends that go past it claim at the
    same time, over and over. The events of this user do not fail."""
    rnd = random.Random(seed)
    producer = _Partitions(refuse=("other",) if others_fail else (), other=0.35, ok=0.01)
    async with _Service(producer, _SlowStore(lambda: rnd.uniform(0.001, 0.06))) as service:
        rows = []
        for n in range(400):
            if n % 11 == 0:
                await service.store("other")
            rows += await service.store("ok-user")
            await asyncio.sleep(rnd.uniform(0.0, 0.05))
        await _until(lambda: {service.stored(r).status for r in rows} == {OutboxStatus.PUBLISHED})
    assert [event for _, key, event in producer.tries if key == "ok-user"] == [str(r.id) for r in rows]


async def test_ws06_f2_nothing_goes_past_a_batch_that_is_being_sent():
    """The lanes of a failing topic were slow in the flush before it. That is over."""
    producer = _Partitions(refuse=("bad",), bad=0.4, ok=0.02)
    async with _Service(producer) as service:
        await service.store("bad", topic="solace.sessions")
        await _until(lambda: len(producer.tries) == 2 and not producer.in_flight)
        rows = await service.store(*["ok-user"] * 60)
        for _ in range(20):
            rows += await service.store("ok-user")
            await asyncio.sleep(0.05)
        await _until(lambda: len(producer.delivered) == len(rows))
    assert [event for _, key, event in producer.tries if key == "ok-user"] == [str(r.id) for r in rows]


async def test_ws06_f2_a_claim_whose_answer_is_late_keeps_its_place():
    """The sends that go past have claimed the older rows, and the answer to the claim of the poller's own line, with a
    newer one, comes first."""
    class _Store(InMemoryOutboxStore):
        async def get_pending(self, *args: Any, **kwargs: Any) -> Any:
            claimed = await super().get_pending(*args, **kwargs)
            await asyncio.sleep(0.05 if len(claimed) > 1 else 0.0)
            return claimed

    producer = _Partitions(refuse=("bad",), bad=0.0)
    async with _Service(producer, _Store()) as service:
        await service.store("bad")
        await _until(lambda: service.publisher.topics_not_accepting_sends())
        await service.poller.stop()  # this test does the poller's work
        rows = await service.store(*["ok-user"] * 17)  # one more than go past at once
        await asyncio.gather(service.publisher.overtake(), service.publisher.flush_outbox())
        await service.publisher.finish_overtaking()
    assert [event for _, key, event in producer.tries if key == "ok-user"] == [str(r.id) for r in rows]


async def test_ws06_f2_every_retry_waits_for_its_backoff():
    class _Store(InMemoryOutboxStore):
        def __init__(self) -> None:
            super().__init__()
            self.scheduled: dict[str, list[tuple[float, float, int]]] = {}  # event: from when, until when, its retries

        async def reset_to_pending(self, record_id: UUID, next_retry_at: Any = None, **kwargs: Any) -> bool:
            until = _now() + (kwargs.get("delay_seconds") or 0.0)
            if until > _now():  # not a claim that is given back
                self.scheduled.setdefault(str(record_id), []).append(
                    (_now(), until, self._records[record_id].retry_count))
            return await super().reset_to_pending(record_id, next_retry_at, **kwargs)

    producer, store = _Partitions(), _Store()
    async with _Service(producer, store) as service:
        rows = await service.store(*["hang"] * 30)
        await asyncio.sleep(600)
        for row in rows:
            tries, scheduled = producer.tries_of(row), store.scheduled[str(row.id)]
            assert len(tries) - len(scheduled) in (0, 1)  # one may be in flight
            for (failed_at, until, retries), next_try in zip(scheduled, tries[1:], strict=False):
                assert until - failed_at == pytest.approx(min(2.0 * 2 ** (retries - 1), 30.0))
                assert next_try >= until - 0.001
            assert 1 <= service.stored(row).retry_count <= len(tries)


@pytest.mark.parametrize("new_every", [1, 5, 20])
async def test_ws06_f2_a_retried_event_does_not_wait_longer_than_before(new_every):
    """Its first send failed, it can be delivered now, and the topic goes on failing. It waited for about 300 s, behind
    the retries that were due before it. New events that fail sooner must not put more of them there."""
    async with _Service(_Partitions()) as service:
        for second in range(700):
            if second % new_every == 0:
                await service.store("hang")
            if second == 300:
                (row,) = await service.store("ok", retries=1)
            await asyncio.sleep(1)
        assert service.stored(row).status == OutboxStatus.PUBLISHED


@pytest.mark.parametrize(("hangs_for", "failure", "stored_at", "limit"), [
    (15, 0.0, 300, 150), (15, 0.0, 600, 300), (0, 0.2, 300, 300), (15, 0.9, 300, 350)])
async def test_ws06_f2_a_retried_event_does_not_wait_longer_when_sends_fail_fast(hangs_for, failure, stored_at, limit):
    """The two lanes share one flush then, so a new event that went past owes one wait of the poller, not two. Two made
    the retried event wait for 290, 608, 441 and 370 s. Before WS-06.F2 it was 136, 285, 251 and 290 s."""
    producer = _Partitions(refuse=("hang",), hang=float("inf") if hangs_for else failure)
    async with _Service(producer) as service:
        for second in range(stored_at + limit):
            if second == hangs_for:
                producer.seconds["hang"] = failure
            await service.store("hang")
            if second == stored_at:
                (row,) = await service.store("ok", retries=1)
            await asyncio.sleep(1)
        assert service.stored(row).status == OutboxStatus.PUBLISHED


@pytest.mark.parametrize(("earlier", "quiet"), [("delivered", 40), ("delivered", 3600), ("by another replica", 300)])
async def test_ws06_f2_an_earlier_outage_does_not_slow_the_retries_of_a_later_one(earlier, quiet):
    """The pauses that the retries owe to the new events of an outage end with it. They were kept until a restart, and
    the retries of the next outage got half of their turns."""
    async def later_outage(service: _Service) -> tuple[int, float]:
        """How many sends 600 s of it get, and how long an event waits that can be delivered now."""
        producer = service.producer
        producer.seconds["hang"] = float("inf")
        await service.store(*["hang"] * 20)
        await asyncio.sleep(900)
        began, sends = _now(), len(producer.tries)
        (row,) = await service.store("ok", retries=1)
        await asyncio.sleep(600)
        return len(producer.tries) - sends, producer.tries_of(row)[0] - began

    async with _Service(_Partitions()) as service:
        fresh_sends, fresh_wait = await later_outage(service)
    async with _Service(_Partitions()) as service:
        rows = []
        for _ in range(300):
            rows += await service.store("hang")
            await asyncio.sleep(1)
        assert service.publisher._turns_owed > 200
        if earlier == "delivered":
            service.producer.seconds["hang"] = 0.005
        else:
            for row in map(service.stored, rows):
                row.status, row.claim_token = OutboxStatus.PUBLISHED, None
        await asyncio.sleep(quiet)
        assert {service.stored(r).status for r in rows} == {OutboxStatus.PUBLISHED}
        sends, wait = await later_outage(service)
    assert abs(sends - fresh_sends) <= 2
    assert abs(wait - fresh_wait) <= 25  # the turn of a retry, and that of a new event


class _StoreThatIsDown(InMemoryOutboxStore):
    """Between ``since`` and ``until`` a call raises ``error``, after ``answers_after`` seconds."""

    def __init__(self, error: type[BaseException], answers_after: float, since: float, until: float) -> None:
        super().__init__()
        self.error, self.answers_after, self.since, self.until = error, answers_after, since, until

    async def _up(self) -> None:
        if self.since <= _now() < self.until:
            await asyncio.sleep(self.answers_after)
            raise self.error

    async def get_pending(self, *args: Any, **kwargs: Any) -> Any:
        await self._up()
        return await super().get_pending(*args, **kwargs)

    async def increment_retry(self, *args: Any, **kwargs: Any) -> Any:
        await self._up()
        return await super().increment_retry(*args, **kwargs)

    async def reset_to_pending(self, *args: Any, **kwargs: Any) -> Any:
        await self._up()
        return await super().reset_to_pending(*args, **kwargs)


@pytest.mark.parametrize(("error", "answers_after", "until"), [
    (ConnectionError, 0.0, 320), (ConnectionError, 0.0, 1300), (TimeoutError, 10.0, 320),
    (asyncio.CancelledError, 0.0, 320)])
async def test_ws06_f2_a_database_outage_does_not_end_the_pauses_of_a_broker_outage(error, answers_after, until):
    """No send can fail while no row can be claimed, so that time says nothing about the broker. The pauses were dropped
    after 180 s of it, and the retries went out twice as fast: 43 instead of 22 in 450 s."""
    store = _StoreThatIsDown(error, answers_after, since=100, until=until)
    async with _Service(_Partitions(), store) as service:
        rows = await service.store(*["hang"] * 60)
        await asyncio.sleep(until + 30)

        def counted() -> int:
            return sum(max(service.stored(r).retry_count - 1, 0) for r in rows)

        before = counted()
        await asyncio.sleep(450)
        # A retry and the turn of a new event after it, 10 s each and with their pauses.
        assert 15 <= counted() - before <= 450 / 21 + 1


async def test_ws06_f2_the_pauses_end_once_the_database_is_back_and_no_send_fails():
    """Another replica delivered the events meanwhile."""
    store = _StoreThatIsDown(ConnectionError, 0.0, since=100, until=320)
    async with _Service(_Partitions(), store) as service:
        rows = await service.store(*["hang"] * 60)
        await asyncio.sleep(310)
        for row in map(service.stored, rows):
            row.status, row.claim_token = OutboxStatus.PUBLISHED, None
        await asyncio.sleep(140)
        assert service.publisher._turns_owed > 0
        await asyncio.sleep(60)  # 510 s: more than 180 s after the last claim that failed
        assert service.publisher._turns_owed == 0


@pytest.mark.parametrize(("new_every", "failure", "seconds", "most_retries", "dead_letters"), [
    (1, None, 1500, 6, 0), (5, None, 900, 6, 0), (20, None, 1800, 7, 0), (60, None, 2400, 10, 10),
    (5, 0.6, 600, 10, 18), (5, 0.9, 600, 10, 7), (10, 1.5, 600, 10, 9), (20, 3.0, 600, 10, 6)])
async def test_ws06_f2_an_outage_uses_the_retry_budget_up_no_faster_than_before(
        new_every, failure, seconds, most_retries, dead_letters):
    """New events and retries took turns. The new ones have places of their own now, and the retries must not get the
    time that this saves: a spent budget puts an event into the dead letters. The numbers are those of the publisher
    before WS-06.F2, in the same simulation."""
    producer = _Partitions() if failure is None else _Partitions(refuse=("hang",), hang=failure)
    async with _Service(producer) as service:
        for second in range(seconds):
            if second % new_every == 0:
                await service.store("hang")
            await asyncio.sleep(1)
        rows = service.outbox._records.values()
        assert max(r.retry_count for r in rows) <= most_retries
        assert sum(r.status == OutboxStatus.FAILED for r in rows) <= dead_letters
        # They do not starve either: there were 42 before in 900 s of 10 s each.
        assert len(producer.tries) - len({event for _, _, event in producer.tries}) >= 30


@pytest.mark.parametrize(("new_every", "failure", "seconds", "seed", "retries_before"), [
    (20, None, 1800, 0, 94), (20, None, 1800, 1, 86), (5, 0.9, 600, 0, 359), (5, 0.9, 600, 1, 346)])
async def test_ws06_f2_events_at_any_time_get_no_more_counted_retries_than_before(
        new_every, failure, seconds, seed, retries_before):
    """Also when they come in bursts: how often the budgets of all events were touched, again as before WS-06.F2."""
    rnd = random.Random(seed)
    producer = _Partitions() if failure is None else _Partitions(refuse=("hang",), hang=failure)
    async with _Service(producer) as service:
        while _now() < seconds:
            await service.store("hang")
            await asyncio.sleep(rnd.expovariate(1 / new_every))
        assert sum(max(r.retry_count - 1, 0) for r in service.outbox._records.values()) <= retries_before


async def test_ws06_f2_a_retry_that_goes_past_costs_its_event_nothing():
    """It is one more try than the event had before. Only the poller's own retries count, one at a time."""
    producer = _Partitions()
    async with _Service(producer) as service:
        for _ in range(300):
            await service.store("hang")
            await asyncio.sleep(1)
        rows = service.outbox._records.values()
        tries = {row.id: len(producer.tries_of(row)) for row in rows}
        uncounted = sum(tries.values()) - sum(r.retry_count for r in rows) - len(producer.in_flight)
        assert uncounted > 100
        # A retry and the turn of a new event after it, 10 s each and with their pauses.
        assert sum(max(r.retry_count - 1, 0) for r in rows) <= 300 / 21 + 1


async def test_ws06_f2_new_events_that_are_delivered_do_not_pay_for_those_that_failed():
    """They never failed, so the retries get no turn more for them."""
    async with _Service(_Partitions()) as service:
        for second in range(300):
            await service.store(*(["hang"] if second % 5 == 0 else []), "ok", "ok", "ok")
            await asyncio.sleep(1)
        rows = service.outbox._records.values()
        assert sum(max(r.retry_count - 1, 0) for r in rows) <= 300 / 21 + 1


async def test_ws06_f2_sends_in_flight_after_a_quiet_time_keep_the_pauses_they_cost():
    """They went past a slow delivery, and none of them has failed yet when the next flush begins."""
    async with _Service(_Partitions(slow=1.0)) as service:
        await asyncio.sleep(200)  # longer than a failed send counts
        await service.store("slow", *["hang"] * 16)
        await asyncio.sleep(300)
        rows = service.outbox._records.values()
        assert sum(max(r.retry_count - 1, 0) for r in rows) <= 300 / 21 + 2


async def test_ws06_f2_a_broker_that_refuses_at_once_gets_no_more_sends_than_before():
    producer = _Partitions(refuse=("hang",), hang=0.0)
    async with _Service(producer) as service:
        await service.store(*["hang"] * 200)
        await asyncio.sleep(30)
        assert producer.most_in_flight == 1
        assert len(producer.tries) <= 2 * 30 / 0.5 + 10  # two sends per flush, one flush every 0.5 s


@pytest.mark.parametrize("others", [False, True])
async def test_ws06_f2_one_row_in_an_outage_is_dead_lettered_when_it_was_before(others):
    """Ten sends of 10 s and the backoff between them (180 s). The events of a topic that works change nothing."""
    async with _Service(_Partitions()) as service:
        (row,) = await service.store("hang")
        async with asyncio.timeout(400):
            while service.stored(row).status != OutboxStatus.FAILED:
                if others:
                    await service.store("ok", topic="solace.sessions")
                await asyncio.sleep(1)
        assert 279 <= _now() <= 283
        assert service.stored(row).retry_count == 10 and len(service.producer.tries_of(row)) == 10


async def test_ws06_f2_the_sends_and_the_store_calls_in_flight_are_bounded():
    class _Store(InMemoryOutboxStore):
        calls = most_calls = 0

        async def _counted(self, call: Any) -> Any:
            self.calls += 1
            self.most_calls = max(self.most_calls, self.calls)
            await asyncio.sleep(0.01)
            self.calls -= 1
            return await call

        async def get_pending(self, *args: Any, **kwargs: Any) -> Any:
            return await self._counted(super().get_pending(*args, **kwargs))

        async def increment_retry(self, *args: Any, **kwargs: Any) -> Any:
            return await self._counted(super().increment_retry(*args, **kwargs))

        async def reset_to_pending(self, *args: Any, **kwargs: Any) -> Any:
            return await self._counted(super().reset_to_pending(*args, **kwargs))

    store = _Store()
    async with _Service(_Partitions(), store) as service:
        for n in range(12):
            await service.store(*["hang"] * 40, topic=f"solace.topic-{n}")
        for _ in range(600):
            await asyncio.sleep(0.1)
            claimed = sum(r.status == OutboxStatus.PUBLISHING for r in store._records.values())
            assert claimed <= 100 + MOST_SENDS  # the poller's batch, for the moment until it is given back
        assert 10 < service.producer.most_in_flight <= MOST_SENDS
        assert store.most_calls <= 7  # of a pool of 20: nobody else waits for a connection


# ------------------------------------------------------------------------------------------- stop, claims, failures


async def test_ws06_f2_stop_hands_every_claim_back_in_time():
    producer = _Partitions()
    async with _Service(producer) as service:
        rows = await service.store(*["hang"] * 40)
        await asyncio.sleep(5)
        assert len(producer.in_flight) > 10
        began = _now()
        await service.poller.stop()
        assert _now() - began <= 3.1  # its limit
        assert producer.in_flight == []
        for row in map(service.stored, rows):
            assert (row.status, row.retry_count, row.claim_token) == (OutboxStatus.PENDING, 0, None)


@pytest.mark.parametrize(("connections", "database"), [(1, 0.02), (2, 0.02), (5, 0.05), (20, 0.05)])
@pytest.mark.parametrize("stopped", ["once", "twice", "cancelled"])
async def test_ws06_f2_every_claim_is_released_when_stop_returns(connections, database, stopped):
    """Not some milliseconds later: the producer and the database connections are closed next."""
    store = _SlowStore(database, connections)
    async with _Service(_Partitions(), store) as service:
        rows = await service.store(*["hang"] * 40)
        await asyncio.sleep(6)
        assert len(service.producer.in_flight) > 10
        if stopped == "cancelled":
            stop = asyncio.create_task(service.poller.stop())
            await asyncio.sleep(0.5)
            stop.cancel()
            await asyncio.wait({stop})
        elif stopped == "twice":  # a second caller, whose time is up a little later
            first = asyncio.create_task(service.poller.stop())
            await asyncio.sleep(0.03)
            await service.poller.stop()
            await first
        else:
            await service.poller.stop()
        assert {(r.status, r.claim_token) for r in map(service.stored, rows)} == {(OutboxStatus.PENDING, None)}
        assert not service.publisher._releases


async def test_ws06_f2_stop_at_any_moment_leaves_no_claim():
    """Also while the rows are being claimed, and before their sends have begun."""
    class _LateAnswers(InMemoryOutboxStore):
        async def get_pending(self, *args: Any, **kwargs: Any) -> Any:
            claimed = await super().get_pending(*args, **kwargs)
            await asyncio.sleep(0.02)
            return claimed

    for hundredths in range(20, 60):
        async with _Service(_Partitions(), _LateAnswers(), stop_timeout_seconds=0.0) as service:
            rows = await service.store(*["hang"] * 20)
            await asyncio.sleep(hundredths / 100)
            await service.poller.stop()
            assert {(r.status, r.retry_count) for r in map(service.stored, rows)} == {(OutboxStatus.PENDING, 0)}


async def test_ws06_f2_a_send_that_is_cancelled_before_it_ran_hands_its_claim_back():
    producer = _Partitions()
    async with _Service(producer) as service:
        await service.poller.stop()  # this test does the poller's work
        rows = await service.store("hang", "hang")
        await service.publisher.overtake()
        service.publisher.cancel_overtaking()
        await service.publisher.finish_overtaking()
        assert {service.stored(r).status for r in rows} == {OutboxStatus.PENDING}


async def test_ws06_f2_a_slow_database_does_not_make_the_stop_wait_twice():
    class _Store(InMemoryOutboxStore):
        async def reset_to_pending(self, *args: Any, **kwargs: Any) -> bool:
            await asyncio.sleep(0.5)
            return await super().reset_to_pending(*args, **kwargs)

    async with _Service(_Partitions(), _Store()) as service:
        await service.store("hang", "hang", "hang")
        await _until(lambda: len(service.producer.in_flight) == 3)
        began = _now()
        await service.poller.stop()
        assert _now() - began <= 3.0 + 0.6


async def test_ws06_f2_stop_waits_for_the_rows_that_a_hanging_send_gives_back():
    class _Store(InMemoryOutboxStore):
        async def reset_to_pending(self, *args: Any, **kwargs: Any) -> bool:
            await asyncio.sleep(0.05)
            return await super().reset_to_pending(*args, **kwargs)

    async with _Service(_Partitions(), _Store(), stop_timeout_seconds=0.0) as service:
        rows = await service.store(*["hang"] * 30)
        await asyncio.sleep(0.5)  # giving 29 rows back takes until 1.7 s
        await service.poller.stop()
        assert {service.stored(r).status for r in rows} == {OutboxStatus.PENDING}


async def test_ws06_f2_nothing_new_is_sent_once_the_poller_stops():
    producer = _Partitions()
    async with _Service(producer) as service:
        await service.store("hang")
        await asyncio.sleep(1)
        stop = asyncio.create_task(service.poller.stop())
        await asyncio.sleep(0.5)
        (late,) = await service.store("ok")
        await stop
        assert producer.tries_of(late) == [] and service.stored(late).status == OutboxStatus.PENDING


@pytest.mark.parametrize("first", ["hang", "soon"])
async def test_ws06_f2_stop_lets_the_sends_that_answer_in_time_finish(first):
    """Also after the one that they went past."""
    producer = _Partitions(soon=1.0, ok=2.0)
    async with _Service(producer) as service:
        rows = await service.store(first, "ok", "ok")
        await _until(lambda: len(producer.in_flight) == 3)
        await service.poller.stop()
        assert [service.stored(r).status for r in rows] == [
            OutboxStatus.PENDING if first == "hang" else OutboxStatus.PUBLISHED,
            OutboxStatus.PUBLISHED, OutboxStatus.PUBLISHED]


async def test_ws06_f2_a_claim_that_was_lost_costs_the_new_owner_nothing():
    """Another replica took the row over while its send was in flight here."""
    producer, other = _Partitions(), uuid4()
    async with _Service(producer) as service:
        _, row = await service.store("hang", "hang")
        await _until(lambda: len(producer.in_flight) == 2)
        service.stored(row).claim_token = other
        await asyncio.sleep(SEND_TIMEOUT_SECONDS + 1)
        taken = service.stored(row)
        assert (taken.status, taken.claim_token, taken.retry_count) == (OutboxStatus.PUBLISHING, other, 0)


async def test_ws06_f2_a_store_that_fails_after_the_send_costs_no_retry():
    """The event was delivered. It alone is handed back and sent again, and the poller goes on."""
    class _Store(InMemoryOutboxStore):
        failures = 0

        async def mark_published(self, record_id: UUID, **kwargs: Any) -> bool:
            if self._records[record_id].partition_key == "ok" and self.failures < 2:
                self.failures += 1
                raise ConnectionError("db blip") if self.failures == 1 else asyncio.CancelledError
            return await super().mark_published(record_id, **kwargs)

    store = _Store()
    async with _Service(_Partitions(), store) as service:
        _, row, other = await service.store("hang", "ok", "hang")
        await asyncio.sleep(5)
        assert store.failures == 2 and len(service.producer.tries_of(other)) == 1
        assert (service.stored(row).status, service.stored(row).retry_count) == (OutboxStatus.PUBLISHED, 0)


@pytest.mark.parametrize("error", [ConnectionError("db blip"), asyncio.CancelledError()], ids=["error", "cancelled"])
async def test_ws06_f2_a_claim_that_fails_leaves_the_send_in_flight_alone(error):
    class _Store(InMemoryOutboxStore):
        claims_that_fail = 3

        def __init__(self) -> None:
            super().__init__()
            self.failed_at: list[float] = []

        async def get_pending(self, *args: Any, **kwargs: Any) -> Any:
            if kwargs.get("never_sent") and self.claims_that_fail:
                self.claims_that_fail -= 1
                self.failed_at.append(_now())
                raise error
            return await super().get_pending(*args, **kwargs)

    store = _Store()
    with structlog.testing.capture_logs() as logs:
        async with _Service(_Partitions(), store) as service:
            hanging, row = await service.store("hang", "ok")
            await asyncio.sleep(5)
            assert service.stored(row).status == OutboxStatus.PUBLISHED
            assert service.producer.in_flight == [str(hanging.id)] and service.stored(hanging).retry_count == 0
            assert service.poller.consecutive_failures == 0
    assert all(later - earlier >= 0.9 for earlier, later in pairwise(store.failed_at))
    warnings = [entry for entry in logs if entry["event"] == "outbox_overtaking_claim_failed"]
    assert [entry["error_type"] for entry in warnings] == [type(error).__name__] * 3


async def test_ws06_f2_a_client_that_cancels_a_send_by_itself_counts_as_a_failed_send():
    class _Producer(_Partitions):
        async def send(self, topic: str, key: str, value: dict[str, Any]) -> None:
            if key.startswith("odd"):
                raise asyncio.CancelledError
            await super().send(topic, key, value)

    async with _Service(_Producer()) as service:
        _, row = await service.store("hang", "odd", topic="solace.sessions")
        await _until(lambda: service.stored(row).retry_count == 1, timeout=2)
        assert service.stored(row).status == OutboxStatus.PENDING


async def test_ws06_f2_a_failure_past_the_hanging_send_shows_in_readiness():
    producer = _Partitions(refuse=("bad",), bad=0.1)
    async with _Service(producer) as service:
        await service.store("hang")
        await service.store("bad", topic="solace.sessions")
        await asyncio.sleep(2)
        assert service.publisher.topics_not_accepting_sends() == ("solace.sessions",)
        await asyncio.sleep(SEND_TIMEOUT_SECONDS)
        assert service.publisher.topics_not_accepting_sends() == (SAFETY, "solace.sessions")


async def test_ws06_f2_after_the_outage_everything_goes_out_at_once():
    producer = _Partitions()
    async with _Service(producer) as service:
        rows = []
        for _ in range(60):
            rows += await service.store("hang")
            await asyncio.sleep(1)
        producer.seconds["hang"] = 0.005
        await asyncio.sleep(SEND_TIMEOUT_SECONDS + 31)  # the sends in flight, and the longest backoff
        assert {service.stored(r).status for r in rows} == {OutboxStatus.PUBLISHED}
        assert service.publisher.topics_not_accepting_sends() == ()
        more = await service.store(*["ok"] * 100)  # in one batch again, not one by one like a failing topic's
        await asyncio.sleep(1)
        assert {service.stored(r).status for r in more} == {OutboxStatus.PUBLISHED}


async def test_ws06_f2_the_client_does_not_number_its_batches(monkeypatch):
    """aiokafka counts a batch that it gives up, and the broker then refuses every later one of the partition. Why, and
    on a real broker: see the real-infrastructure file."""
    made: dict[str, Any] = {}

    class _Client:
        client = SimpleNamespace(cluster=SimpleNamespace(brokers=lambda: {1}))

        def __init__(self, **params: Any) -> None:
            made.update(params)

        async def start(self) -> None: ...

    monkeypatch.setattr("aiokafka.AIOKafkaProducer", _Client)
    await AIOKafkaProducerAdapter(KafkaSettings(), ProducerSettings()).start()
    assert (made["enable_idempotence"], made["acks"]) == (False, "all")
