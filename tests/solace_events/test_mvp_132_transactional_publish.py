"""MVP-132 / MVP-267 (WS-06.5): publish(conn=) writes the outbox row on the caller's connection, and JSONB
parameters are bound as objects.

IF-05: with ``conn`` the outbox row joins the caller's transaction, so a domain row and its event commit or roll back
together. A path that cannot honour that (the in-memory outbox, direct mode without an outbox, or a connection with no
open transaction) refuses with ``EventPublishError`` instead of publishing outside the transaction. IF-03: the pool codec serializes JSONB, so the
stores bind Python dicts; a pre-dumped ``str`` was encoded a second time and stored as a JSONB string.
"""
from __future__ import annotations

import json
from decimal import Decimal
from typing import Any
from uuid import uuid4

import pytest
import structlog

from solace_events.dead_letter import DeadLetterRecord
from solace_events.errors import EventPublishError
from solace_events.postgres_stores import REQUIRED_COLUMNS, PostgresDLQStore, PostgresOutboxStore
from solace_events.publisher import (
    EventPublisher,
    InMemoryOutboxStore,
    MockKafkaProducerAdapter,
    OutboxRecord,
)
from solace_events.schemas import CrisisDetectedEvent, CrisisLevel

_SECRET = "synthetic-payload-marker"  # stands for payload content that no message or log may carry


class _SchemaRecordingConn:
    """Answers the WS-06.1 schema check with full columns and records every (sql, args)."""

    def __init__(self, *, fail: Exception | None = None, row: dict[str, Any] | None = None,
                 in_transaction: bool = False) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self.fail = fail
        self.row = row
        self.in_transaction = in_transaction

    def is_in_transaction(self) -> bool:
        return self.in_transaction

    async def __aenter__(self) -> _SchemaRecordingConn:
        return self

    async def __aexit__(self, *exc: Any) -> None:
        return None

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        self.calls.append((sql, args))
        if "information_schema.columns" in sql:
            return [{"table_name": t, "column_name": c} for t in args[0] for c in sorted(REQUIRED_COLUMNS[t])]
        return [] if self.row is None else [self.row]

    async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any] | None:
        self.calls.append((sql, args))
        return self.row

    async def execute(self, sql: str, *args: Any) -> str:
        self.calls.append((sql, args))
        if self.fail is not None:
            raise self.fail
        return "INSERT 0 1"

    def inserts(self, table: str) -> list[tuple[Any, ...]]:
        return [args for sql, args in self.calls if sql.lstrip().startswith(f"INSERT INTO {table}")]


class _SchemaRecordingPool:
    def __init__(self, conn: _SchemaRecordingConn) -> None:
        self.conn = conn
        self.acquired = 0

    async def acquire(self, *, timeout: float | None = None) -> _SchemaRecordingConn:
        self.acquired += 1
        return self.conn

    async def release(self, conn: _SchemaRecordingConn, *, timeout: float | None = None) -> None:
        return None


def _crisis() -> CrisisDetectedEvent:
    return CrisisDetectedEvent(user_id=uuid4(), session_id=uuid4(), crisis_level=CrisisLevel.CRITICAL,
                               trigger_indicators=[_SECRET], detection_layer=1, confidence=Decimal("0.9"),
                               escalation_action="page_on_call")


def _dlq_record(event: CrisisDetectedEvent, **overrides: Any) -> DeadLetterRecord:
    fields: dict[str, Any] = {
        "original_topic": "solace.safety", "dlq_topic": "solace.safety.dlq", "original_event": event.to_dict(),
        "event_type": event.event_type, "event_id": event.metadata.event_id, "user_id": event.user_id,
        "consumer_group": "g-267", "error_message": "synthetic", "error_type": "RuntimeError"}
    return DeadLetterRecord(**{**fields, **overrides})


async def test_mvp_132_publish_writes_on_the_callers_connection():
    pool_conn, caller_conn = _SchemaRecordingConn(), _SchemaRecordingConn(in_transaction=True)
    pool = _SchemaRecordingPool(pool_conn)
    store = PostgresOutboxStore(pool, source_service="svc-132")
    pub = EventPublisher(MockKafkaProducerAdapter(), store, use_outbox=True)
    await pub.start()
    acquired_at_start = pool.acquired
    ev = _crisis()
    assert await pub.publish(ev, conn=caller_conn) == ev.metadata.event_id
    assert any(s.lstrip().startswith("INSERT INTO event_outbox") for s, _ in caller_conn.calls)
    assert not any(s.lstrip().startswith("INSERT INTO event_outbox") for s, _ in pool_conn.calls)
    # A second connection taken while the caller holds one would exhaust a small pool.
    assert pool.acquired == acquired_at_start


async def test_mvp_132_publish_without_conn_still_uses_the_pool():
    conn = _SchemaRecordingConn()
    pub = EventPublisher(MockKafkaProducerAdapter(),
                         PostgresOutboxStore(_SchemaRecordingPool(conn), source_service="svc-132"), use_outbox=True)
    await pub.start()
    await pub.publish(_crisis(), "solace.custom")
    (args,) = conn.inserts("event_outbox")
    assert args[1] == "svc-132" and "solace.custom" in args


async def test_mvp_267_outbox_payload_is_bound_as_a_dict():
    conn = _SchemaRecordingConn()
    store = PostgresOutboxStore(_SchemaRecordingPool(conn), source_service="svc-267")
    await store.save(OutboxRecord.from_event(_crisis()))
    _, args = next((s, a) for s, a in conn.calls if s.lstrip().startswith("INSERT INTO event_outbox"))
    assert any(isinstance(a, dict) and a.get("event_type") == "safety.crisis.detected" for a in args)


async def test_mvp_267_dlq_original_event_is_bound_as_a_dict_or_sql_null():
    conn = _SchemaRecordingConn()
    store = PostgresDLQStore(_SchemaRecordingPool(conn))
    ev = _crisis()
    await store.save(_dlq_record(ev))
    await store.save(_dlq_record(ev, original_event=None, raw_payload=b"\xff"))
    with_event, malformed = conn.inserts("event_dead_letter")
    assert with_event[3] == ev.to_dict()  # $4::jsonb
    assert malformed[3] is None


@pytest.mark.parametrize("stored", ["object", "legacy string"])
async def test_mvp_267_readers_accept_objects_and_legacy_strings(stored):
    """The codec decodes an object to a dict and a double-encoded legacy value to a str; both must still read."""
    ev = _crisis()
    payload: Any = ev.to_dict() if stored == "object" else json.dumps(ev.to_dict())
    outbox_row = OutboxRecord.from_event(ev).model_dump() | {"status": "PUBLISHING", "event_payload": payload}
    store = PostgresOutboxStore(_SchemaRecordingPool(_SchemaRecordingConn(row=outbox_row)), source_service="svc-267")
    (record,) = await store.get_pending()
    assert record.event_payload == ev.to_dict()
    dlq_row = _dlq_record(ev).model_dump() | {"original_event": payload}
    dead = await PostgresDLQStore(_SchemaRecordingPool(_SchemaRecordingConn(row=dlq_row))).get(uuid4())
    assert dead is not None and dead.original_event == ev.to_dict()


async def test_mvp_132_in_memory_outbox_refuses_transactional_publish():
    store = InMemoryOutboxStore()
    pub = EventPublisher(MockKafkaProducerAdapter(), store, use_outbox=True)
    await pub.start()
    with pytest.raises(EventPublishError, match="transactional publish requires the Postgres outbox"):
        await pub.publish(_crisis(), conn=object())
    assert await store.get_pending() == []


async def test_mvp_132_direct_mode_refuses_transactional_publish():
    """Without an outbox nothing can join the transaction: sending now would announce a write that may roll back."""
    producer = MockKafkaProducerAdapter()
    pub = EventPublisher(producer, use_outbox=False)
    await pub.start()
    with pytest.raises(EventPublishError, match="transactional publish requires"):
        await pub.publish(_crisis(), conn=object())
    assert producer.get_messages() == []


async def test_mvp_132_a_conn_without_an_open_transaction_is_refused():
    """Such a connection autocommits: the event would outlive a failed domain write, and nothing would say so."""
    pool_conn, autocommit = _SchemaRecordingConn(), _SchemaRecordingConn(in_transaction=False)
    pub = EventPublisher(MockKafkaProducerAdapter(),
                         PostgresOutboxStore(_SchemaRecordingPool(pool_conn), source_service="svc-132"))
    await pub.start()
    with pytest.raises(EventPublishError, match="transactional publish requires an open transaction on conn"):
        await pub.publish(_crisis(), conn=autocommit)
    assert autocommit.calls == []
    assert pool_conn.inserts("event_outbox") == []  # nor does it fall back to the pool


@pytest.mark.parametrize("transactional", [True, False])
async def test_mvp_132_store_failure_is_an_event_publish_error_without_the_payload(transactional):
    cause = ConnectionError(f"driver text that echoes an argument: {_SECRET}")
    failing = _SchemaRecordingConn(fail=cause, in_transaction=transactional)
    pub = EventPublisher(MockKafkaProducerAdapter(),
                         PostgresOutboxStore(_SchemaRecordingPool(failing), source_service="svc-132"))
    await pub.start()
    ev = _crisis()
    with structlog.testing.capture_logs() as logs, pytest.raises(EventPublishError) as exc:
        await pub.publish(ev, conn=failing if transactional else None)
    assert exc.value.__cause__ is cause
    message = str(exc.value)
    assert "ConnectionError" in message and str(ev.metadata.event_id) in message
    assert _SECRET not in message and str(ev.user_id) not in message
    assert _SECRET not in repr(logs)
    assert not [entry for entry in logs if entry["event"] == "Event queued in outbox"]


async def test_mvp_267_dlq_route_failure_log_does_not_echo_the_driver_text():
    """asyncpg quotes the start of an argument it cannot encode, and that argument is now the event dict."""

    class _DownProducer(MockKafkaProducerAdapter):
        async def send(self, topic: str, key: str, value: dict[str, Any]) -> None:
            raise ConnectionError("broker down")

    class _FailingDLQ:
        async def save(self, record: DeadLetterRecord) -> None:
            raise ValueError(f"invalid input for query argument $4: {_SECRET}")

    pub = EventPublisher(_DownProducer(), InMemoryOutboxStore(), max_retries=1, dlq_store=_FailingDLQ())
    await pub.start()
    await pub.publish(_crisis())
    with structlog.testing.capture_logs() as logs:
        await pub.flush_outbox()
    (failure,) = (entry for entry in logs if entry["event"] == "outbox_dlq_route_failed")
    assert failure["error_type"] == "ValueError"
    assert _SECRET not in repr(logs)
