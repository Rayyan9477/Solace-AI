"""WS-04.F5 on real PostgreSQL: ``event_outbox.created_at`` comes from the database, so a service with a wrong clock keeps
the order of the due rows and the age of the backlog right.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any
from uuid import uuid4

import pytest

from solace_events import publisher
from solace_events.dead_letter import DeadLetterRecord
from solace_events.postgres_stores import PostgresDLQStore, PostgresOutboxStore
from solace_events.publisher import OutboxRecord
from solace_events.schemas import CrisisDetectedEvent, CrisisLevel

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

TEN_MINUTES = timedelta(minutes=10)


@pytest.fixture(params=[TEN_MINUTES, -TEN_MINUTES, timedelta(0)], ids=["ahead", "behind", "right"])
def service_clock(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> timedelta:
    """The clock of the service is wrong by ten minutes; that of the database is not touched."""

    class _Wrong(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> datetime:  # type: ignore[override]
            return datetime.now(tz) + request.param

    monkeypatch.setattr(publisher, "datetime", _Wrong)
    return request.param


def _crisis() -> CrisisDetectedEvent:
    return CrisisDetectedEvent(user_id=uuid4(), session_id=uuid4(), crisis_level=CrisisLevel.CRITICAL,
                               trigger_indicators=["self_harm"], detection_layer=1, confidence=Decimal("0.9"),
                               escalation_action="page_on_call")


def _store(pg: Any) -> PostgresOutboxStore:
    return PostgresOutboxStore(pg.app_pool, source_service=f"svc-04f5-{uuid4().hex[:8]}")


async def _ages(pg: Any, *records: OutboxRecord) -> list[float]:
    """How long ago, by the database's clock, each row says it was stored. One statement, so one "now" for all."""
    rows = await pg.superuser_fetch(
        "SELECT id, EXTRACT(EPOCH FROM clock_timestamp() - created_at)::float8 AS age FROM event_outbox "
        "WHERE id = ANY($1::uuid[])", [record.id for record in records])
    ages = {row["id"]: row["age"] for row in rows}
    return [ages[record.id] for record in records]


async def test_ws04_f5_rows_are_sent_in_the_order_they_became_due_whatever_the_service_clock_says(
        pg_migrated: Any, service_clock: timedelta) -> None:
    store = _store(pg_migrated)
    first = OutboxRecord.from_event(_crisis(), "test.04f5")
    retried = OutboxRecord.from_event(_crisis(), "test.04f5.retry")
    await store.save(first)
    await store.save(retried)
    (claimed,) = await store.get_pending(only_topics=[retried.topic])
    assert await store.reset_to_pending(claimed.id, delay_seconds=0.0)  # due from now, by the database
    await asyncio.sleep(0.05)
    fresh = OutboxRecord.from_event(_crisis(), "test.04f5")
    await store.save(fresh)
    assert [r.id for r in await store.get_pending()] == [first.id, retried.id, fresh.id]


async def test_ws04_f5_the_backlog_age_is_right_whatever_the_service_clock_says(
        pg_migrated: Any, service_clock: timedelta) -> None:
    store, record = _store(pg_migrated), OutboxRecord.from_event(_crisis(), "test.04f5")
    event_time = record.event_payload["metadata"]["timestamp"]
    await store.save(record)
    await asyncio.sleep(1.2)
    count, oldest = await store.pending_stats()
    assert count == 1 and 1.0 <= oldest < 30
    (row,) = await pg_migrated.superuser_fetch(
        "SELECT event_payload->'metadata'->>'timestamp' AS at FROM event_outbox WHERE id = $1", record.id)
    assert row["at"] == event_time  # the time of the event is the service's own, and does not change


async def test_ws04_f5_events_of_one_transaction_keep_their_order(pg_migrated: Any, service_clock: timedelta) -> None:
    """``now()`` is the start of the transaction, the same for all of them; their order would be left to chance."""
    store = _store(pg_migrated)
    records = [OutboxRecord.from_event(_crisis(), "test.04f5") for _ in range(20)]
    async with pg_migrated.app_pool.acquire() as conn, conn.transaction():
        for record in records:
            await store.save(record, conn=conn)
    rows = await pg_migrated.superuser_fetch(
        "SELECT id, created_at FROM event_outbox WHERE source_service = $1", store.source_service)
    stored = {row["id"]: row["created_at"] for row in rows}
    times = [stored[record.id] for record in records]
    assert times == sorted(set(times))  # each later than the one before
    ages = await _ages(pg_migrated, *records)
    assert all(0.0 <= age < 30 for age in ages)
    assert [r.id for r in await store.get_pending()] == [r.id for r in records]


async def test_ws04_f5_an_event_put_back_from_its_dead_letter_is_dated_by_the_database(
        pg_migrated: Any, service_clock: timedelta) -> None:
    store, letters, event = _store(pg_migrated), PostgresDLQStore(pg_migrated.app_pool), _crisis()
    letter = DeadLetterRecord.from_consumer_failure(
        consumer_group=f"outbox:{store.source_service}", topic="test.04f5", partition=0, offset=0,
        value=event.to_dict(), error=RuntimeError("synthetic failure"), attempts=1, retriable=False, event=event)
    await letters.save(letter)
    record = OutboxRecord.from_event(event, "test.04f5")
    await store.save(record, dead_letter_id=letter.id)
    (age,) = await _ages(pg_migrated, record)
    assert 0.0 <= age < 30
