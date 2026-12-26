"""WS-04.F5: ``created_at`` of an outbox record is the time the store stored it, by the store's clock."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from solace_events.publisher import InMemoryOutboxStore, OutboxRecord

pytestmark = pytest.mark.asyncio


def _record(created_at: datetime) -> OutboxRecord:
    user = uuid4()
    return OutboxRecord(event_id=uuid4(), event_type="x", event_payload={}, aggregate_id=user, topic="t",
                        partition_key=str(user), created_at=created_at)


@pytest.mark.parametrize("wrong", [timedelta(minutes=10), timedelta(minutes=-10)], ids=["ahead", "behind"])
async def test_ws04_f5_the_in_memory_store_takes_created_at_from_itself(wrong: timedelta) -> None:
    store = InMemoryOutboxStore()
    first, second = _record(datetime.now(UTC) + wrong), _record(datetime.now(UTC) + wrong - timedelta(hours=1))
    before = datetime.now(UTC)
    await store.save(first)
    await store.save(second)
    claimed = await store.get_pending()
    assert [r.id for r in claimed] == [first.id, second.id]  # stored order, not what the records said
    assert before <= claimed[0].created_at <= claimed[1].created_at <= datetime.now(UTC)
    count, oldest = await store.pending_stats()
    assert count == 2 and 0.0 <= oldest < 30


async def test_ws04_f5_a_record_saved_again_keeps_the_time_it_was_first_stored() -> None:
    """As the insert of the Postgres store, which does nothing for an id that is there."""
    store, record = InMemoryOutboxStore(), _record(datetime.now(UTC))
    await store.save(record)
    stored = record.created_at
    await store.save(record.model_copy(update={"created_at": stored - timedelta(days=1)}))
    (claimed,) = await store.get_pending()
    assert claimed.created_at == stored
