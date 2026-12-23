"""MVP-264 (WS-06.6): only the poller that holds the current claim token can move an outbox row."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

import pytest

from solace_events.dead_letter import DeadLetterStore
from solace_events.postgres_stores import PostgresOutboxStore
from solace_events.publisher import (
    EventPublisher,
    InMemoryOutboxStore,
    MockKafkaProducerAdapter,
    OutboxRecord,
    OutboxStatus,
)


def _record() -> OutboxRecord:
    return OutboxRecord(event_id=uuid4(), event_type="test.event", event_payload={"k": "v"}, aggregate_id=uuid4(),
                        topic="solace.test", partition_key="k")


class _RecordingConn:
    def __init__(self, *, execute_result: str = "UPDATE 1", row: Any = None) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self._execute_result, self._row = execute_result, row

    async def __aenter__(self) -> _RecordingConn:
        return self

    async def __aexit__(self, *args: Any) -> None:
        return None

    async def execute(self, sql: str, *args: Any) -> str:
        self.calls.append((sql, args))
        return self._execute_result

    async def fetchrow(self, sql: str, *args: Any) -> Any:
        self.calls.append((sql, args))
        return self._row

    async def fetch(self, sql: str, *args: Any) -> list[Any]:
        self.calls.append((sql, args))
        return []


class _RecordingPool:
    def __init__(self, conn: _RecordingConn) -> None:
        self._conn = conn

    async def acquire(self, *, timeout: float | None = None) -> _RecordingConn:
        return self._conn

    async def release(self, conn: _RecordingConn, *, timeout: float | None = None) -> None:
        return None


async def _stolen_claim(store: InMemoryOutboxStore) -> tuple[OutboxRecord, OutboxRecord]:
    """One row claimed by poller a, then reclaimed as stale by poller b."""
    r = _record()
    await store.save(r)
    (a,) = await store.get_pending(claim_token=uuid4())
    store._records[r.id].claimed_at = datetime.now(UTC) - timedelta(seconds=999)
    (b,) = await store.get_pending(claim_token=uuid4(), stale_after_seconds=120)
    return a, b


async def test_mvp_264_stolen_claim_cannot_reset_a_published_row():
    store = InMemoryOutboxStore()
    a, b = await _stolen_claim(store)
    assert await store.mark_published(b.id, claim_token=b.claim_token) is True
    assert await store.reset_to_pending(b.id, claim_token=a.claim_token) is False
    assert await store.mark_failed(b.id, "late failure", claim_token=a.claim_token) is False
    assert store._records[b.id].status == OutboxStatus.PUBLISHED


async def test_mvp_264_stolen_claim_cannot_touch_the_row_while_the_new_owner_sends():
    store = InMemoryOutboxStore()
    a, b = await _stolen_claim(store)
    assert isinstance(a.claim_token, UUID) and a.claim_token != b.claim_token
    assert await store.mark_published(b.id, claim_token=a.claim_token) is False
    assert await store.reset_to_pending(b.id, claim_token=a.claim_token) is False
    assert await store.mark_failed(b.id, "late failure", claim_token=a.claim_token) is False
    assert await store.increment_retry(b.id, claim_token=a.claim_token) is None
    row = store._records[b.id]
    assert (row.status, row.retry_count, row.last_error) == (OutboxStatus.PUBLISHING, 0, None)
    assert await store.increment_retry(b.id, claim_token=b.claim_token) == 1
    assert await store.reset_to_pending(b.id, claim_token=b.claim_token) is True
    assert (store._records[b.id].claim_token, store._records[b.id].claimed_at) == (None, None)


@pytest.mark.parametrize("terminal", [OutboxStatus.PUBLISHED, OutboxStatus.FAILED])
async def test_mvp_264_no_call_reopens_a_terminal_row(terminal):
    store = InMemoryOutboxStore()
    r = _record()
    await store.save(r)
    store._records[r.id].status = terminal
    assert await store.reset_to_pending(r.id) is False
    assert await store.mark_failed(r.id, "late failure") is False
    assert not await store.increment_retry(r.id)
    assert (store._records[r.id].status, store._records[r.id].retry_count) == (terminal, 0)


async def test_mvp_264_a_late_send_failure_does_not_dead_letter_another_pollers_row():
    """The claim is stolen during a send that then fails: the row and its retry budget belong to the new owner."""
    store, dlq, claims = InMemoryOutboxStore(), DeadLetterStore(), []

    class _StolenThenFails(MockKafkaProducerAdapter):
        async def send(self, topic: str, key: str, value: dict[str, Any]) -> None:
            for row in store._records.values():
                row.claimed_at = datetime.now(UTC) - timedelta(seconds=999)
            claims.extend(await store.get_pending(claim_token=uuid4()))
            raise RuntimeError("kafka unavailable")

    pub = EventPublisher(_StolenThenFails(), store, max_retries=1, dlq_store=dlq, retry_base_seconds=0.0)
    await pub.start()
    await store.save(_record())
    await store.save(_record())
    assert await pub.flush_outbox() == 0
    assert await dlq.count_unresolved() == 0
    assert len(claims) == 2
    for claim in claims:
        row = store._records[claim.id]
        assert (row.status, row.claim_token, row.retry_count) == (OutboxStatus.PUBLISHING, claim.claim_token, 0)


async def _steal(store: InMemoryOutboxStore) -> list[OutboxRecord]:
    """Another poller reclaims every claimed row as stale."""
    for row in store._records.values():
        row.claimed_at = datetime.now(UTC) - timedelta(seconds=999)
    return await store.get_pending(claim_token=uuid4())


async def test_mvp_264_a_claim_stolen_during_a_successful_send_stays_with_the_new_owner():
    store, claims = InMemoryOutboxStore(), []

    class _StolenThenDelivered(MockKafkaProducerAdapter):
        async def send(self, topic: str, key: str, value: dict[str, Any]) -> None:
            claims.extend(await _steal(store))

    pub = EventPublisher(_StolenThenDelivered(), store)
    await pub.start()
    await store.save(_record())
    assert await pub.flush_outbox() == 0
    (claim,), (row,) = claims, store._records.values()
    assert (row.status, row.claim_token) == (OutboxStatus.PUBLISHING, claim.claim_token)


@pytest.mark.parametrize("max_retries", [1, 5])
async def test_mvp_264_a_claim_stolen_while_a_failure_is_recorded_stays_with_the_new_owner(max_retries):
    """Stolen after the retry was counted: neither the dead-letter nor the retry branch may move the row."""
    claims: list[OutboxRecord] = []

    class _StolenAfterIncrement(InMemoryOutboxStore):
        async def increment_retry(self, record_id: UUID, **kwargs: Any) -> int | None:
            count = await super().increment_retry(record_id, **kwargs)
            claims.extend(await _steal(self))
            return count

    class _Fails(MockKafkaProducerAdapter):
        async def send(self, topic: str, key: str, value: dict[str, Any]) -> None:
            raise RuntimeError("kafka unavailable")

    store = _StolenAfterIncrement()
    pub = EventPublisher(_Fails(), store, max_retries=max_retries, dlq_store=DeadLetterStore(), retry_base_seconds=0.0)
    await pub.start()
    await store.save(_record())
    assert await pub.flush_outbox() == 0
    (claim,), (row,) = claims, store._records.values()
    assert (row.status, row.claim_token) == (OutboxStatus.PUBLISHING, claim.claim_token)


async def test_mvp_264_postgres_transitions_are_claim_guarded():
    conn = _RecordingConn(execute_result="UPDATE 0")
    store = PostgresOutboxStore(_RecordingPool(conn), source_service="svc-264")
    token = uuid4()
    assert await store.reset_to_pending(uuid4(), claim_token=token) is False
    assert await store.mark_failed(uuid4(), "x", claim_token=token) is False
    assert await store.mark_published(uuid4(), claim_token=token) is False
    assert await store.increment_retry(uuid4(), claim_token=token) is None
    assert len(conn.calls) == 4
    for sql, args in conn.calls:
        normalized = " ".join(sql.split())
        assert "WHERE id = $1 AND status = 'PUBLISHING'" in normalized and token in args
        n = args.index(token) + 1
        assert f"(${n}::uuid IS NULL OR claim_token = ${n})" in normalized


async def test_mvp_264_postgres_claim_stamps_the_token():
    conn = _RecordingConn()
    store = PostgresOutboxStore(_RecordingPool(conn), source_service="svc-264")
    token = uuid4()
    await store.get_pending(limit=5, claim_token=token)
    sql, args = conn.calls[-1]
    assert "claim_token = $4" in " ".join(sql.split()) and args[3] == token
