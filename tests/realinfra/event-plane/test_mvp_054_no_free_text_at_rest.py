"""MVP-054 (WS-06.12) on real PostgreSQL: ``event_outbox`` holds category codes, never the user's words."""
from __future__ import annotations

from decimal import Decimal
from typing import Any
from uuid import uuid4

import pytest

from solace_events.postgres_stores import PostgresOutboxStore
from solace_events.publisher import EventPublisher, MockKafkaProducerAdapter
from solace_events.schemas import CrisisDetectedEvent, CrisisLevel, UserCreatedKafkaEvent

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

TEXT = "Synthetic words of a patient"


def _crisis(*indicators: str) -> CrisisDetectedEvent:
    return CrisisDetectedEvent(user_id=uuid4(), session_id=uuid4(), crisis_level=CrisisLevel.CRITICAL,
                               trigger_indicators=list(indicators), detection_layer=1, confidence=Decimal("0.9"),
                               escalation_action="page_on_call")


async def _started_publisher(pg: Any, service: str) -> EventPublisher:
    pub = EventPublisher(MockKafkaProducerAdapter(), PostgresOutboxStore(pg.app_pool, source_service=service),
                         use_outbox=True)
    await pub.start()
    return pub


async def _stored(pg: Any, event_id: Any) -> str:
    (row,) = await pg.superuser_fetch("SELECT event_payload::text AS p FROM event_outbox WHERE event_id = $1", event_id)
    return row["p"]


async def test_mvp_054_outbox_rows_hold_codes_not_text(pg_migrated):
    pub = await _started_publisher(pg_migrated, f"svc-054r-{uuid4().hex[:6]}")
    ev = _crisis(TEXT, "self_harm")
    await pub.publish(ev)
    stored = await _stored(pg_migrated, ev.metadata.event_id)
    assert TEXT not in stored and '["uncategorized", "self_harm"]' in stored


async def test_mvp_054_the_callers_transaction_writes_no_text_either(pg_migrated):
    pub = await _started_publisher(pg_migrated, f"svc-054r-{uuid4().hex[:6]}")
    created = UserCreatedKafkaEvent(user_id=uuid4(), email="person@example.invalid", display_name=TEXT, role="user")
    async with pg_migrated.app_pool.acquire() as conn, conn.transaction():
        await pub.publish(created, conn=conn)
    stored = await _stored(pg_migrated, created.metadata.event_id)
    assert TEXT not in stored and "example.invalid" not in stored


async def test_mvp_054_text_that_jsonb_refuses_does_not_lose_the_crisis_event(pg_migrated):
    """PostgreSQL refuses a NUL in JSONB, so this event used to be lost with its page."""
    pub = await _started_publisher(pg_migrated, f"svc-054r-{uuid4().hex[:6]}")
    ev = _crisis(f"{TEXT}\x00")
    await pub.publish(ev)
    assert '["uncategorized"]' in await _stored(pg_migrated, ev.metadata.event_id)
