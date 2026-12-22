"""MVP-132 / MVP-267 (WS-06.5) on real PostgreSQL: publish(conn=) commits or rolls back with the caller's domain row,
and event payloads are stored as JSONB objects, not as double-encoded JSONB strings.
"""
from __future__ import annotations

import json
from collections.abc import AsyncIterator
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid4

import asyncpg
import pytest
import pytest_asyncio

from solace_events.dead_letter import DeadLetterRecord
from solace_events.errors import EventPublishError
from solace_events.postgres_stores import PostgresDLQStore, PostgresOutboxStore
from solace_events.publisher import EventPublisher, MockKafkaProducerAdapter
from solace_events.schemas import CrisisDetectedEvent, CrisisLevel

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]


def _crisis() -> CrisisDetectedEvent:
    return CrisisDetectedEvent(user_id=uuid4(), session_id=uuid4(), crisis_level=CrisisLevel.CRITICAL,
                               trigger_indicators=["synthetic_indicator"], detection_layer=1,
                               confidence=Decimal("0.9"), escalation_action="page_on_call")


def _dlq_record_for(event: CrisisDetectedEvent, **overrides: Any) -> DeadLetterRecord:
    fields: dict[str, Any] = {
        "original_topic": "solace.safety", "dlq_topic": "solace.safety.dlq", "original_event": event.to_dict(),
        "event_type": event.event_type, "event_id": event.metadata.event_id, "user_id": event.user_id,
        "consumer_group": "g-267", "error_message": "synthetic", "error_type": "RuntimeError"}
    return DeadLetterRecord(**{**fields, **overrides})


async def _started_publisher(pg: Any, service: str) -> EventPublisher:
    pub = EventPublisher(MockKafkaProducerAdapter(), PostgresOutboxStore(pg.app_pool, source_service=service),
                         use_outbox=True)
    await pub.start()
    return pub


async def _count(pg: Any, table: str, column: str, value: UUID) -> int:
    (row,) = await pg.superuser_fetch(f"SELECT count(*) AS n FROM {table} WHERE {column} = $1", value)  # noqa: S608
    return row["n"]


@pytest_asyncio.fixture(loop_scope="session")
async def scratch_table(pg_migrated: Any) -> AsyncIterator[None]:
    await pg_migrated.superuser_fetch("CREATE TABLE test_domain_132 (id uuid PRIMARY KEY)")
    try:
        await pg_migrated.superuser_fetch("GRANT SELECT, INSERT, UPDATE, DELETE ON test_domain_132 TO solace_app")
        yield
    finally:
        await pg_migrated.superuser_fetch("DROP TABLE test_domain_132")


async def test_mvp_132_outbox_row_rolls_back_with_the_domain_row(pg_migrated, scratch_table):
    pub = await _started_publisher(pg_migrated, "svc-132")
    rid, ev = uuid4(), _crisis()
    async with pg_migrated.app_pool.acquire() as conn:
        with pytest.raises(RuntimeError):
            async with conn.transaction():
                await conn.execute("INSERT INTO test_domain_132 (id) VALUES ($1)", rid)
                await pub.publish(ev, conn=conn)
                raise RuntimeError("abort after both writes")
    assert await _count(pg_migrated, "test_domain_132", "id", rid) == 0
    assert await _count(pg_migrated, "event_outbox", "event_id", ev.metadata.event_id) == 0


async def test_mvp_132_outbox_row_commits_with_the_domain_row(pg_migrated, scratch_table):
    service = f"svc-132-{uuid4().hex[:6]}"
    pub = await _started_publisher(pg_migrated, service)
    poller = PostgresOutboxStore(pg_migrated.app_pool, source_service=service)
    rid, ev = uuid4(), _crisis()
    async with pg_migrated.app_pool.acquire() as conn, conn.transaction():
        await conn.execute("INSERT INTO test_domain_132 (id) VALUES ($1)", rid)
        await pub.publish(ev, conn=conn)
        assert await poller.get_pending() == []  # no poller can send the event before the domain row commits
    assert await _count(pg_migrated, "test_domain_132", "id", rid) == 1
    assert await _count(pg_migrated, "event_outbox", "event_id", ev.metadata.event_id) == 1
    (record,) = await poller.get_pending()
    assert (record.event_id, record.event_payload) == (ev.metadata.event_id, ev.to_dict())


async def test_mvp_132_failed_outbox_write_aborts_the_domain_write(pg_migrated, scratch_table):
    """The other direction: a domain row never commits without its event."""
    pub = await _started_publisher(pg_migrated, "svc-132")
    rid, ev = uuid4(), _crisis()
    ev = ev.model_copy(update={"trigger_indicators": ["nul\x00byte"]})  # valid JSON that JSONB refuses
    async with pg_migrated.app_pool.acquire() as conn:
        with pytest.raises(EventPublishError) as exc:
            async with conn.transaction():
                await conn.execute("INSERT INTO test_domain_132 (id) VALUES ($1)", rid)
                await pub.publish(ev, conn=conn)
    assert isinstance(exc.value.__cause__, asyncpg.PostgresError)
    assert await _count(pg_migrated, "test_domain_132", "id", rid) == 0
    assert await _count(pg_migrated, "event_outbox", "event_id", ev.metadata.event_id) == 0


async def test_mvp_132_a_conn_without_an_open_transaction_is_refused(pg_migrated):
    """A pooled connection autocommits, and so does one whose transaction block has already ended."""
    pub = await _started_publisher(pg_migrated, "svc-132")
    never_opened, already_ended = _crisis(), _crisis()
    async with pg_migrated.app_pool.acquire() as conn:
        with pytest.raises(EventPublishError, match="requires an open transaction on conn"):
            await pub.publish(never_opened, conn=conn)
        async with conn.transaction():
            await conn.execute("SELECT 1")
        with pytest.raises(EventPublishError, match="requires an open transaction on conn"):
            await pub.publish(already_ended, conn=conn)
    for ev in (never_opened, already_ended):
        assert await _count(pg_migrated, "event_outbox", "event_id", ev.metadata.event_id) == 0


async def test_mvp_267_event_payloads_are_stored_as_jsonb_objects(pg_migrated):
    pub = await _started_publisher(pg_migrated, "svc-267")
    ev = _crisis()
    await pub.publish(ev)
    (row,) = await pg_migrated.superuser_fetch(
        "SELECT jsonb_typeof(event_payload) AS t FROM event_outbox WHERE event_id = $1", ev.metadata.event_id)
    assert row["t"] == "object"
    await PostgresDLQStore(pg_migrated.app_pool).save(_dlq_record_for(ev))
    (row,) = await pg_migrated.superuser_fetch(
        "SELECT jsonb_typeof(original_event) AS t FROM event_dead_letter WHERE event_id = $1", ev.metadata.event_id)
    assert row["t"] == "object"


async def test_mvp_267_a_malformed_dead_letter_keeps_sql_null(pg_migrated):
    """The codec must not turn ``None`` into the JSONB value ``null``."""
    ev = _crisis()
    await PostgresDLQStore(pg_migrated.app_pool).save(_dlq_record_for(ev, original_event=None, raw_payload=b"\xff"))
    (row,) = await pg_migrated.superuser_fetch(
        "SELECT original_event IS NULL AS is_null FROM event_dead_letter WHERE event_id = $1", ev.metadata.event_id)
    assert row["is_null"] is True


async def test_mvp_267_legacy_double_encoded_rows_still_read(pg_migrated):
    service = f"svc-267-{uuid4().hex[:6]}"
    pub = await _started_publisher(pg_migrated, service)
    ev, record = _crisis(), _dlq_record_for(_crisis())
    await pub.publish(ev)
    dlq = PostgresDLQStore(pg_migrated.app_pool)
    await dlq.save(record)
    # A str parameter goes through the codec once more, which is how the old stores wrote a JSONB string.
    legacy = await pg_migrated.superuser_fetch(
        "UPDATE event_outbox SET event_payload = $2::jsonb WHERE event_id = $1 "
        "RETURNING jsonb_typeof(event_payload) AS t",
        ev.metadata.event_id, json.dumps(ev.to_dict()))
    legacy += await pg_migrated.superuser_fetch(
        "UPDATE event_dead_letter SET original_event = $2::jsonb WHERE id = $1 "
        "RETURNING jsonb_typeof(original_event) AS t",
        record.id, json.dumps(record.original_event))
    assert [row["t"] for row in legacy] == ["string", "string"]
    (claimed,) = await PostgresOutboxStore(pg_migrated.app_pool, source_service=service).get_pending()
    assert claimed.event_payload == ev.to_dict()
    dead = await dlq.get(record.id)
    assert dead is not None and dead.original_event == record.original_event
