"""WS-06.F3: the time of a retry is a delay, which each store adds to its own clock; the service never sends a time.

``tests/realinfra/event-plane/test_ws06_f3_one_clock_pg.py`` does the same on PostgreSQL, with a service clock that is wrong.
"""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any
from uuid import uuid4

import pytest

from solace_events.dead_letter import DeadLetterRecord, DeadLetterStore
from solace_events.postgres_stores import PostgresDLQStore, PostgresOutboxStore
from solace_events.publisher import (
    EventPublisher,
    InMemoryOutboxStore,
    MockKafkaProducerAdapter,
    OutboxRecord,
)
from solace_events.reaper import DLQReaper
from solace_events.schemas import CrisisDetectedEvent, CrisisLevel

pytestmark = pytest.mark.asyncio


class _Connection:
    """Records the statements; every one changes a row."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []

    async def execute(self, sql: str, *args: Any) -> str:
        self.calls.append((" ".join(sql.split()), args))
        return "UPDATE 1"

    async def acquire(self, *, timeout: float | None = None) -> _Connection:
        return self

    async def release(self, conn: Any, *, timeout: float | None = None) -> None:
        return None


class _Refusing(MockKafkaProducerAdapter):
    async def send(self, *args: Any, **kwargs: Any) -> None:
        raise ConnectionError("synthetic")


def _crisis() -> CrisisDetectedEvent:
    return CrisisDetectedEvent(user_id=uuid4(), session_id=uuid4(), crisis_level=CrisisLevel.CRITICAL,
                               trigger_indicators=["self_harm"], detection_layer=1, confidence=Decimal("0.9"),
                               escalation_action="page_on_call")


def _dead_letter(**fields: Any) -> DeadLetterRecord:
    event = _crisis()
    return DeadLetterRecord(original_topic="solace.safety", dlq_topic="solace.safety.dlq", original_event=event.to_dict(),
                            event_type=event.event_type, event_id=event.metadata.event_id, user_id=event.user_id,
                            consumer_group="outbox:svc-f3", error_message="first", error_type="RuntimeError", **fields)


def _times(args: tuple[Any, ...]) -> list[datetime]:
    return [arg for arg in args if isinstance(arg, datetime)]


def _is_about(value: datetime | None, seconds: float) -> None:
    assert value is not None
    assert abs((value - datetime.now(UTC)).total_seconds() - seconds) < 1.0


# --- PostgreSQL: the statements ---------------------------------------------------------------------------------------


async def test_ws06_f3_mark_published_sends_no_time() -> None:
    conn = _Connection()
    assert await PostgresOutboxStore(conn, source_service="svc-f3").mark_published(uuid4(), claim_token=uuid4())
    [(sql, args)] = conn.calls
    assert "published_at = now()" in sql and _times(args) == []


async def test_ws06_f3_a_backoff_reaches_the_database_as_seconds() -> None:
    conn = _Connection()
    assert await PostgresOutboxStore(conn, source_service="svc-f3").reset_to_pending(uuid4(), delay_seconds=30.0)
    [(sql, args)] = conn.calls
    assert "now() + make_interval(secs =>" in sql and 30.0 in args and _times(args) == []


async def test_ws06_f3_a_failed_redrive_reaches_the_database_as_seconds() -> None:
    conn = _Connection()
    await PostgresDLQStore(conn).record_redrive_failure(uuid4(), "x", 60.0, False)
    [(sql, args)] = conn.calls
    assert "now() + make_interval(secs =>" in sql and 60.0 in args and _times(args) == []


# --- the stores in memory: the same meaning -------------------------------------------------------------------------------


async def test_ws06_f3_the_outbox_in_memory_adds_the_delay_to_its_clock() -> None:
    store = InMemoryOutboxStore("svc-f3")
    await store.save(OutboxRecord.from_event(_crisis()))
    [claimed] = await store.get_pending()
    assert await store.reset_to_pending(claimed.id, delay_seconds=30.0)
    _is_about(store._records[claimed.id].next_retry_at, 30.0)
    assert await store.get_pending() == []


@pytest.mark.parametrize("make_store", [lambda: InMemoryOutboxStore("svc-f3"),
                                        lambda: PostgresOutboxStore(_Connection(), source_service="svc-f3")],
                         ids=["memory", "postgres"])
async def test_ws06_f3_a_release_takes_a_time_or_a_delay_and_not_both(make_store: Any) -> None:
    with pytest.raises(ValueError):
        await make_store().reset_to_pending(uuid4(), datetime.now(UTC), delay_seconds=1.0)


async def test_ws06_f3_the_dead_letters_in_memory_add_the_delay_to_their_clock() -> None:
    store, record = DeadLetterStore(), _dead_letter(retry_in_seconds=30.0)
    await store.save(record)
    _is_about(store._records[record.id].next_retry_at, 30.0)
    await store.record_redrive_failure(record.id, "x", 60.0, False)
    _is_about(store._records[record.id].next_retry_at, 60.0)
    await store.save(store._records[record.id])  # a second save does not start the first delay again
    _is_about(store._records[record.id].next_retry_at, 60.0)
    await store.record_redrive_failure(record.id, "x", None, True)
    assert store._records[record.id].next_retry_at is None


# --- who calls them -------------------------------------------------------------------------------------------------------


async def test_ws06_f3_the_publisher_and_the_reaper_give_delays() -> None:
    given: list[Any] = []

    class _Letters(DeadLetterStore):
        async def save(self, record: DeadLetterRecord) -> None:
            given.append((record.next_retry_at, record.retry_in_seconds))
            await super().save(record)

    outbox, letters = InMemoryOutboxStore("svc-f3"), _Letters()
    publisher = EventPublisher(_Refusing(), outbox, True, dlq_store=letters, source_service="svc-f3",
                               max_retries=2, retry_base_seconds=8.0)
    await publisher.start()
    await outbox.save(OutboxRecord.from_event(_crisis()))
    await publisher.flush_outbox()
    [row] = outbox._records.values()
    _is_about(row.next_retry_at, 8.0)
    row.next_retry_at = datetime.now(UTC) - timedelta(seconds=1)
    await publisher.flush_outbox()
    assert given == [(None, 16.0)]
    [letter] = letters._records.values()
    _is_about(letter.next_retry_at, 16.0)

    async def refused(record: DeadLetterRecord) -> None:
        raise ConnectionError("synthetic")

    letter.next_retry_at = None
    reaper = DLQReaper(letters, handlers={}, outbox_requeue=refused, outbox_group="outbox:svc-f3")
    assert (await reaper.run_once()).failed == 1
    _is_about(letter.next_retry_at, 60.0)
