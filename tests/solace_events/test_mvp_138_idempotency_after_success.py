"""MVP-138 (WS-06.3, bug round B-4): the idempotency ledger is written only after the handler succeeded.

IF-05: ``processed_events(event_id, consumer_group)`` is written only after handler success. ``was_processed`` is
checked before the handler; ``mark_processed`` runs after success with quick retries. A ledger error never stops
the handler from running, and never makes a message committable without a successful run. Before this task the
consumer claimed the row first, so a crisis event whose handler failed was recorded as processed and every
redelivery was skipped.
"""
from __future__ import annotations

from decimal import Decimal
from typing import Any
from uuid import uuid4

from solace_events.consumer import EventConsumer, MockKafkaConsumerAdapter, ProcessingStatus
from solace_events.dead_letter import DeadLetterStore
from solace_events.publisher import InMemoryIdempotencyStore
from solace_events.schemas import CrisisDetectedEvent, CrisisLevel


def _crisis() -> CrisisDetectedEvent:
    return CrisisDetectedEvent(
        user_id=uuid4(),
        session_id=uuid4(),
        crisis_level=CrisisLevel.CRITICAL,
        trigger_indicators=["suicidal_ideation"],
        detection_layer=1,
        confidence=Decimal("0.9"),
        escalation_action="page_on_call",
    )


async def _no_sleep(_s: float) -> None:
    return None


async def _append(target: list[Any], item: Any) -> None:
    target.append(item)


class _FlakyLedger(InMemoryIdempotencyStore):
    def __init__(self):
        super().__init__(); self.fail_next = {"was_processed": 1, "mark_processed": 1}
    async def was_processed(self, event_id, group):
        if self.fail_next["was_processed"]: self.fail_next["was_processed"] -= 1; raise ConnectionError("pool exhausted")
        return await super().was_processed(event_id, group)
    async def mark_processed(self, event_id, group):
        if self.fail_next["mark_processed"]: self.fail_next["mark_processed"] -= 1; raise ConnectionError("pool exhausted")
        return await super().mark_processed(event_id, group)


async def test_mvp_138_ledger_errors_never_drop_the_event():
    handled = []
    consumer = EventConsumer(MockKafkaConsumerAdapter(), idempotency_store=_FlakyLedger(), consumer_group="g-138")
    consumer._sleep = _no_sleep
    consumer.register_handler("safety.crisis.detected", lambda e: _append(handled, e))
    result = await consumer._process_message("solace.safety", 0, 1, _crisis().to_dict())
    assert result.status == ProcessingStatus.SUCCESS and len(handled) == 1


async def test_mvp_138_ledger_is_written_only_after_success():
    store, handled, state = InMemoryIdempotencyStore(), [], {"fail": True}
    async def handler(event):
        if state["fail"]: raise RuntimeError("smtp relay unreachable")
        handled.append(event.metadata.event_id)
    ev = _crisis()
    consumer = EventConsumer(MockKafkaConsumerAdapter(), idempotency_store=store, consumer_group="g-138")
    consumer._sleep = _no_sleep
    consumer.register_handler("safety.crisis.detected", handler)
    await consumer._process_message("solace.safety", 0, 1, ev.to_dict())
    assert await store.was_processed(ev.metadata.event_id, "g-138") is False
    state["fail"] = False
    second = await consumer._process_message("solace.safety", 0, 2, ev.to_dict())
    assert second.status == ProcessingStatus.SUCCESS and handled == [ev.metadata.event_id]
    assert await store.was_processed(ev.metadata.event_id, "g-138") is True


async def test_mvp_138_duplicate_after_success_is_skipped():
    store, handled = InMemoryIdempotencyStore(), []
    consumer = EventConsumer(MockKafkaConsumerAdapter(), idempotency_store=store, consumer_group="g-138")
    consumer.register_handler("safety.crisis.detected", lambda e: _append(handled, e))
    payload = _crisis().to_dict()
    assert (await consumer._process_message("solace.safety", 0, 1, payload)).status == ProcessingStatus.SUCCESS
    assert (await consumer._process_message("solace.safety", 0, 2, payload)).status == ProcessingStatus.SKIP
    assert len(handled) == 1


# --- beyond the brief's three: a ledger that stays down -----------------------------------------------------------


class _DownLedger(InMemoryIdempotencyStore):
    def __init__(self) -> None:
        super().__init__()
        self.calls = {"was_processed": 0, "mark_processed": 0}

    async def was_processed(self, event_id, group):
        self.calls["was_processed"] += 1
        raise ConnectionError("pool exhausted")

    async def mark_processed(self, event_id, group):
        self.calls["mark_processed"] += 1
        raise ConnectionError("pool exhausted")


async def test_mvp_138_a_ledger_that_stays_down_still_runs_the_handler_and_succeeds():
    handled, ledger = [], _DownLedger()
    consumer = EventConsumer(MockKafkaConsumerAdapter(), idempotency_store=ledger, consumer_group="g-138")
    consumer._sleep = _no_sleep
    consumer.register_handler("safety.crisis.detected", lambda e: _append(handled, e))
    result = await consumer._process_message("solace.safety", 0, 1, _crisis().to_dict())
    assert result.status == ProcessingStatus.SUCCESS and len(handled) == 1
    assert ledger.calls == {"was_processed": 4, "mark_processed": 4}      # each: 1 try + 3 quick retries


async def test_mvp_138_a_failed_handler_with_a_down_ledger_is_dead_lettered_never_marked():
    ledger, dlq = _DownLedger(), DeadLetterStore()
    async def failing(event): raise RuntimeError("smtp relay unreachable")
    consumer = EventConsumer(MockKafkaConsumerAdapter(), idempotency_store=ledger, dlq_store=dlq,
                             consumer_group="g-138", retry_base_seconds=0.0)
    consumer._sleep = _no_sleep
    consumer.register_handler("safety.crisis.detected", failing)
    result = await consumer._process_message("solace.safety", 0, 1, _crisis().to_dict())
    assert result.status == ProcessingStatus.FAILED and await dlq.count_unresolved() == 1
    assert ledger.calls["mark_processed"] == 0


async def test_mvp_138_dead_lettered_event_is_not_recorded_as_processed():
    store, dlq, ev = InMemoryIdempotencyStore(), DeadLetterStore(), _crisis()
    async def failing(event): raise RuntimeError("smtp relay unreachable")
    consumer = EventConsumer(MockKafkaConsumerAdapter(), idempotency_store=store, dlq_store=dlq,
                             consumer_group="g-138", retry_base_seconds=0.0)
    consumer.register_handler("safety.crisis.detected", failing)
    assert (await consumer._process_message("solace.safety", 0, 1, ev.to_dict())).status == ProcessingStatus.FAILED
    assert await store.was_processed(ev.metadata.event_id, "g-138") is False
