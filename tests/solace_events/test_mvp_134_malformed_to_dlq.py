"""MVP-134 (WS-06.3): a malformed or schema-invalid message goes to the DLQ immediately, with what was received.

IF-05: a schema-invalid or malformed message is dead-lettered at once (``is_retriable=False``) with its raw payload,
and its error message never carries the rejected input values (a pydantic ``ValidationError`` names only the error
count and locations). Undecodable bytes are kept in ``raw_payload``; a decodable dict is kept in ``original_event``.
The legacy dead-letter handler still sees the failure, with ``event=None`` when nothing could be validated.
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
import types
from collections import namedtuple
from collections.abc import Callable
from decimal import Decimal
from typing import Any
from uuid import uuid4

import pytest
import structlog

from solace_events.config import ConsumerSettings, KafkaSettings
from solace_events.consumer import (
    AIOKafkaConsumerAdapter,
    EventConsumer,
    MockKafkaConsumerAdapter,
    ProcessingStatus,
)
from solace_events.dead_letter import DeadLetterRecord, DeadLetterStore
from solace_events.schemas import CrisisDetectedEvent, CrisisLevel, SessionStartedEvent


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


async def _ok_handler(event: Any) -> None:
    return None


async def test_mvp_134_schema_invalid_event_reaches_the_dead_letter_handler():
    captured = []
    async def capture(event, error): captured.append(error)
    bad = _crisis().to_dict(); bad["detection_layer"] = 5          # register repro: le=4
    consumer = EventConsumer(MockKafkaConsumerAdapter())
    consumer.register_handler("safety.crisis.detected", _ok_handler)
    consumer.set_dead_letter_handler(capture)
    await consumer._process_message("solace.safety", 1, 42, bad)
    assert len(captured) == 1


async def test_mvp_134_schema_invalid_event_is_stored_with_payload_and_no_input_values():
    dlq = DeadLetterStore()
    bad = _crisis().to_dict(); bad["detection_layer"] = 5
    consumer = EventConsumer(MockKafkaConsumerAdapter(), dlq_store=dlq, consumer_group="g-134", retry_base_seconds=0.0)
    consumer.register_handler("safety.crisis.detected", _ok_handler)
    result = await consumer._process_message("solace.safety", 1, 42, bad)
    (rec,) = await dlq.get_by_topic("solace.safety.dlq")
    assert result.status == ProcessingStatus.FAILED
    assert (rec.original_event, rec.event_type, rec.error_type, rec.kafka_partition, rec.kafka_offset, rec.is_retriable) == \
           (bad, "safety.crisis.detected", "ValidationError", 1, 42, False)
    assert "detection_layer" in rec.error_message and "input_value" not in rec.error_message


@pytest.mark.parametrize("value,expected_raw,expected_error", [
    (b"\xff\x00not-json", b"\xff\x00not-json", "MalformedEventError"),
    (b"[1, 2]", b"[1, 2]", "MalformedEventError"),
])
async def test_mvp_134_undecodable_bytes_are_stored_raw(value, expected_raw, expected_error):
    dlq = DeadLetterStore()
    consumer = EventConsumer(MockKafkaConsumerAdapter(), dlq_store=dlq, consumer_group="g-134", retry_base_seconds=0.0)
    result = await consumer._process_message("solace.safety", 0, 3, value)
    (rec,) = await dlq.get_by_topic("solace.safety.dlq")
    assert result.status == ProcessingStatus.FAILED
    assert (rec.raw_payload, rec.original_event, rec.error_type, rec.event_id) == (expected_raw, None, expected_error, None)


async def test_mvp_134_missing_event_type_is_dead_lettered():
    dlq = DeadLetterStore()
    consumer = EventConsumer(MockKafkaConsumerAdapter(), dlq_store=dlq, consumer_group="g-134", retry_base_seconds=0.0)
    await consumer._process_message("solace.safety", 0, 4, {"user_id": str(uuid4())})
    (rec,) = await dlq.get_by_topic("solace.safety.dlq")
    assert rec.event_type is None and rec.error_type == "MalformedEventError"


# --- beyond the brief's five: the other malformed shapes and the message hygiene -----------------------------------


async def test_mvp_134_valid_event_as_utf8_bytes_is_decoded_and_handled():
    handled, ev = [], _crisis()
    async def handler(event): handled.append(event.metadata.event_id)
    consumer = EventConsumer(MockKafkaConsumerAdapter(), retry_base_seconds=0.0)
    consumer.register_handler("safety.crisis.detected", handler)
    result = await consumer._process_message("solace.safety", 0, 1, json.dumps(ev.to_dict()).encode("utf-8"))
    assert result.status == ProcessingStatus.SUCCESS and handled == [ev.metadata.event_id]


async def test_mvp_134_schema_invalid_bytes_keep_the_decoded_event_and_its_user():
    dlq, bad = DeadLetterStore(), _crisis().to_dict()
    bad["detection_layer"] = 5
    consumer = EventConsumer(MockKafkaConsumerAdapter(), dlq_store=dlq, consumer_group="g-134", retry_base_seconds=0.0)
    consumer.register_handler("safety.crisis.detected", _ok_handler)
    await consumer._process_message("solace.safety", 0, 5, json.dumps(bad).encode("utf-8"))
    (rec,) = await dlq.get_by_topic("solace.safety.dlq")
    assert (rec.original_event, rec.raw_payload, rec.error_type) == (bad, None, "ValidationError")
    assert str(rec.user_id) == bad["user_id"] and str(rec.event_id) == bad["metadata"]["event_id"]


@pytest.mark.parametrize("value", [[1, 2], "not-a-dict", 7, None])
async def test_mvp_134_non_dict_values_from_any_adapter_are_dead_lettered(value):
    dlq = DeadLetterStore()
    consumer = EventConsumer(MockKafkaConsumerAdapter(), dlq_store=dlq, consumer_group="g-134", retry_base_seconds=0.0)
    result = await consumer._process_message("solace.safety", 0, 6, value)
    (rec,) = await dlq.get_by_topic("solace.safety.dlq")
    assert result.status == ProcessingStatus.FAILED and result.event_id is not None
    assert (rec.error_type, rec.original_event, rec.is_retriable, rec.retry_count) == ("MalformedEventError", None, False, 0)
    assert rec.raw_payload is not None


@pytest.mark.parametrize("event_type", [5, "", ["safety.crisis.detected"]])
async def test_mvp_134_non_string_or_blank_event_type_is_malformed(event_type):
    dlq = DeadLetterStore()
    consumer = EventConsumer(MockKafkaConsumerAdapter(), dlq_store=dlq, consumer_group="g-134", retry_base_seconds=0.0)
    payload = {**_crisis().to_dict(), "event_type": event_type}
    assert (await consumer._process_message("solace.safety", 0, 7, payload)).status == ProcessingStatus.FAILED
    (rec,) = await dlq.get_by_topic("solace.safety.dlq")
    assert (rec.error_type, rec.event_type, rec.original_event) == ("MalformedEventError", None, payload)


async def test_mvp_134_unknown_event_type_is_skipped_not_dead_lettered():
    dlq = DeadLetterStore()
    consumer = EventConsumer(MockKafkaConsumerAdapter(), dlq_store=dlq, consumer_group="g-134", retry_base_seconds=0.0)
    consumer.register_default_handler(_ok_handler)
    result = await consumer._process_message("solace.safety", 0, 8, {"event_type": "future.event.type", "user_id": str(uuid4())})
    assert result.status == ProcessingStatus.SKIP and await dlq.count_unresolved() == 0


async def test_mvp_134_event_without_a_handler_is_skipped():
    dlq = DeadLetterStore()
    consumer = EventConsumer(MockKafkaConsumerAdapter(), dlq_store=dlq, consumer_group="g-134", retry_base_seconds=0.0)
    result = await consumer._process_message("solace.safety", 0, 9, _crisis().to_dict())
    assert result.status == ProcessingStatus.SKIP and await dlq.count_unresolved() == 0


async def test_mvp_134_validation_message_names_locations_without_input_values():
    from pydantic import ValidationError

    from solace_events.errors import safe_error_message

    bad = _crisis().to_dict()
    bad["detection_layer"] = 5
    bad["trigger_indicators"] = "I want to end it tonight"           # synthetic free text that must not leak
    with pytest.raises(ValidationError) as caught:
        CrisisDetectedEvent.model_validate(bad)
    message = safe_error_message(caught.value)
    assert message == "ValidationError: 2 error(s) at trigger_indicators, detection_layer"
    assert "tonight" not in message and "input" not in message


def test_mvp_134_payload_postgres_jsonb_cannot_hold_is_kept_as_raw_bytes():
    from solace_events.errors import MalformedEventError

    payload = {"event_type": "safety.crisis.detected", "note": "a\x00b", "score": float("nan")}
    rec = DeadLetterRecord.from_consumer_failure(
        consumer_group="g-134", topic="solace.safety", partition=0, offset=1, value=payload,
        error=MalformedEventError("x"), attempts=0, retriable=False,
    )
    assert rec.original_event is None and rec.raw_payload is not None
    assert b"safety.crisis.detected" in rec.raw_payload


def test_mvp_134_in_process_object_is_kept_as_its_json_form():
    from solace_events.errors import MalformedEventError

    marker = uuid4()
    payload = {1: "non-string key", "user_id": marker, "metadata": {"event_id": str(marker)}}
    rec = DeadLetterRecord.from_consumer_failure(
        consumer_group="g-134", topic="solace.safety", partition=0, offset=2, value=payload,
        error=MalformedEventError("x"), attempts=0, retriable=False,
    )
    assert rec.original_event == {"1": "non-string key", "user_id": str(marker), "metadata": {"event_id": str(marker)}}
    assert (rec.raw_payload, rec.user_id, rec.event_id) == (None, marker, marker)


# --- fix round 1 (review W063-SPE-1, W063-CRI-2, W063-CRI-3) ----------------------------------------------------


async def _append(target: list[Any], item: Any) -> None:
    target.append(item)


async def _wait_until(predicate: Callable[[], bool], timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition not met before the timeout")
        await asyncio.sleep(0.01)


def _fake_aiokafka(messages: list[tuple[str, int, int, bytes]]) -> types.ModuleType:
    """A stand-in ``aiokafka`` module. Like the real client, a ``value_deserializer`` runs inside ``getmany``, so a
    deserializer that raises escapes every poll and the fetched records are never handed out."""
    topic_partition = namedtuple("TopicPartition", "topic partition")

    class FakeAIOKafkaConsumer:
        instances: list[FakeAIOKafkaConsumer] = []
        _client = types.SimpleNamespace(cluster=types.SimpleNamespace(brokers=lambda: {1}))

        def __init__(self, *topics: str, **params: Any) -> None:
            self.params, self.pending, self.committed = params, list(messages), {}
            FakeAIOKafkaConsumer.instances.append(self)

        async def start(self) -> None:
            return None

        async def stop(self) -> None:
            return None

        def subscribe(self, topics: list[str]) -> None:
            self.topics = topics

        async def getmany(self, timeout_ms: int = 0, **_: Any) -> dict[Any, list[Any]]:
            if not self.pending:
                await asyncio.sleep(timeout_ms / 1000)
                return {}
            deserialize = self.params.get("value_deserializer")
            batch: dict[Any, list[Any]] = {}
            for topic, partition, offset, raw in self.pending:
                value = deserialize(raw) if deserialize is not None else raw
                batch.setdefault(topic_partition(topic, partition), []).append(
                    types.SimpleNamespace(offset=offset, value=value))
            self.pending = []
            return batch

        async def commit(self, offsets: dict[Any, int]) -> None:
            self.committed.update(offsets)

        def pause(self, *partitions: Any) -> None:
            return None

        def resume(self, *partitions: Any) -> None:
            return None

        def seek(self, partition: Any, offset: int) -> None:
            raise AssertionError("this test has no uncommittable message to seek back to")

    module = types.ModuleType("aiokafka")
    module.AIOKafkaConsumer = FakeAIOKafkaConsumer  # type: ignore[attr-defined]
    module.TopicPartition = topic_partition  # type: ignore[attr-defined]
    return module


async def test_mvp_134_kafka_adapter_hands_raw_bytes_so_a_poison_message_is_dead_lettered(monkeypatch):
    """W063-SPE-1: the production adapter must not deserialize, or a poison message never reaches the DLQ."""
    poison, ev = b"\xff\x00not-json", _crisis()
    fake = _fake_aiokafka([("solace.safety", 0, 0, poison),
                           ("solace.safety", 0, 1, json.dumps(ev.to_dict()).encode("utf-8"))])
    monkeypatch.setitem(sys.modules, "aiokafka", fake)
    adapter = AIOKafkaConsumerAdapter(KafkaSettings(_env_file=None), ConsumerSettings(group_id="g-134"))
    dlq, handled = DeadLetterStore(), []
    consumer = EventConsumer(adapter, dlq_store=dlq, consumer_group="g-134", retry_base_seconds=0.0)
    consumer.register_handler("safety.crisis.detected", lambda e: _append(handled, e.metadata.event_id))
    await consumer.start(["solace.safety"])
    task = asyncio.create_task(consumer.consume_loop())
    try:
        await _wait_until(lambda: len(handled) == 1, timeout=3.0)
    finally:
        await consumer.stop()
        task.cancel()
    assert handled == [ev.metadata.event_id]
    (rec,) = await dlq.get_by_topic("solace.safety.dlq")
    assert (rec.raw_payload, rec.kafka_offset, rec.error_type, rec.is_retriable) == (poison, 0, "MalformedEventError", False)
    assert fake.AIOKafkaConsumer.instances[0].params.get("value_deserializer") is None


async def test_mvp_134_dead_letter_log_names_the_type_of_a_schema_invalid_message():
    """W063-CRI-2: a schema-invalid crisis message is logged with its event type, not ``event_type=None``."""
    bad = _crisis().to_dict()
    bad["detection_layer"] = 5
    consumer = EventConsumer(MockKafkaConsumerAdapter(), consumer_group="g-134", retry_base_seconds=0.0)
    consumer.register_handler("safety.crisis.detected", _ok_handler)
    with structlog.testing.capture_logs() as logs:
        result = await consumer._process_message("solace.safety", 1, 42, bad)
    assert result.status == ProcessingStatus.FAILED
    (entry,) = [e for e in logs if e["event"] == "event_dead_lettered"]
    assert (entry["event_type"], entry["error_type"], entry["topic"]) == ("safety.crisis.detected", "ValidationError", "solace.safety")


async def test_mvp_134_dead_letter_log_has_no_event_type_when_the_message_had_none():
    consumer = EventConsumer(MockKafkaConsumerAdapter(), consumer_group="g-134", retry_base_seconds=0.0)
    with structlog.testing.capture_logs() as logs:
        await consumer._process_message("solace.safety", 0, 3, b"\xff\x00not-json")
        await consumer._process_message("solace.safety", 0, 4, {"user_id": str(uuid4())})
    entries = [e for e in logs if e["event"] == "event_dead_lettered"]
    assert [e["event_type"] for e in entries] == [None, None]


@pytest.mark.parametrize("key", ["k\x00ey", "k\ud800ey"])
async def test_mvp_134_validation_error_at_a_nul_or_surrogate_key_is_stored_text_safe(key):
    """W063-CRI-3: a pydantic loc can carry a payload key; Postgres TEXT holds neither NUL nor a lone surrogate."""
    payload = SessionStartedEvent(user_id=uuid4(), session_number=1).to_dict()
    payload["client_info"] = {key: 5}
    dlq = DeadLetterStore()
    consumer = EventConsumer(MockKafkaConsumerAdapter(), dlq_store=dlq, consumer_group="g-134", retry_base_seconds=0.0)
    consumer.register_handler("session.started", _ok_handler)
    result = await consumer._process_message("solace.sessions", 0, 8, payload)
    (rec,) = await dlq.get_by_topic("solace.sessions.dlq")
    assert (result.status, rec.error_type, rec.is_retriable) == (ProcessingStatus.FAILED, "ValidationError", False)
    assert "\x00" not in rec.error_message and "\x00" not in (result.error or "")
    rec.error_message.encode("utf-8")                       # strict: raises on a lone surrogate
    assert rec.error_message.startswith("ValidationError: 1 error(s) at client_info.k")
