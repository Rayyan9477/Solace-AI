"""MVP-007 (WS-06.3, bug round B-4): a failed crisis handler is retried in place, then durably dead-lettered.

IF-05: a handler exception (or ``RetryableEventError``) means no offset commit and an in-place retry with
exponential backoff (1 s, doubling, capped at 16 s) until ``max_attempts`` (default 5) attempts have failed; then a
durable ``event_dead_letter`` row and a commit. ``NonRetryableEventError`` goes to the DLQ at once. A DLQ write that
fails is ``RETRY``: not committable, so the message is redelivered instead of lost. Each attempt is bounded by
``handler_timeout_seconds``. DLQ rows never carry traceback text.
"""
from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any
from uuid import uuid4

import pytest

from solace_events import errors as event_errors
from solace_events.consumer import (
    EventConsumer,
    MockKafkaConsumerAdapter,
    ProcessingStatus,
    create_consumer,
)
from solace_events.dead_letter import DeadLetterRecord, DeadLetterStore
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


async def _always_fail(event: Any) -> None:
    raise RuntimeError("smtp relay unreachable")


async def _wait_until(predicate: Callable[[], bool], timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition not met before the timeout")
        await asyncio.sleep(0.01)


async def test_mvp_007_failed_handler_is_retried_in_place_until_success():
    calls = []
    async def handler(event):
        calls.append(event.metadata.event_id)
        if len(calls) < 3:
            raise RuntimeError("smtp relay unreachable")
    consumer = EventConsumer(MockKafkaConsumerAdapter())
    consumer._sleep = _no_sleep
    consumer.register_handler("safety.crisis.detected", handler)
    result = await consumer._process_message("solace.safety", 0, 7, _crisis().to_dict())
    assert result.status == ProcessingStatus.SUCCESS
    assert len(calls) == 3


async def test_mvp_007_backoff_doubles_from_one_second_capped_at_sixteen():
    slept = []
    async def record(s): slept.append(s)
    consumer = EventConsumer(MockKafkaConsumerAdapter(), max_attempts=6, dlq_store=DeadLetterStore())
    consumer._sleep = record
    consumer.register_handler("safety.crisis.detected", _always_fail)
    await consumer._process_message("solace.safety", 0, 7, _crisis().to_dict())
    assert slept == [1.0, 2.0, 4.0, 8.0, 16.0]


async def test_mvp_007_exhausted_attempts_dead_letter_durably():
    dlq = DeadLetterStore()
    attempts = []
    async def failing(event):
        attempts.append(1); raise RuntimeError("smtp relay unreachable")
    ev = _crisis()
    consumer = EventConsumer(MockKafkaConsumerAdapter(), dlq_store=dlq, consumer_group="g-007", retry_base_seconds=0.0)
    consumer.register_handler("safety.crisis.detected", failing)
    result = await consumer._process_message("solace.safety", 0, 7, ev.to_dict())
    assert len(attempts) == 5 and result.status == ProcessingStatus.FAILED
    (rec,) = await dlq.get_by_topic("solace.safety.dlq")
    assert (rec.event_id, rec.consumer_group, rec.retry_count, rec.kafka_offset, rec.is_retriable) == (ev.metadata.event_id, "g-007", 5, 7, True)
    assert rec.error_type == "RuntimeError" and rec.stack_trace is None


async def test_mvp_007_dlq_write_failure_is_not_committable():
    class _DownDLQ:
        async def save(self, record): raise ConnectionError("db down")
    consumer = EventConsumer(MockKafkaConsumerAdapter(), dlq_store=_DownDLQ(), consumer_group="g-007", retry_base_seconds=0.0)
    consumer.register_handler("safety.crisis.detected", _always_fail)
    assert (await consumer._process_message("solace.safety", 0, 7, _crisis().to_dict())).status == ProcessingStatus.RETRY


async def test_mvp_007_non_retryable_error_dead_letters_without_retry():
    attempts = []
    async def reject(event):
        attempts.append(1); raise event_errors.NonRetryableEventError("invalid business key")
    dlq = DeadLetterStore()
    consumer = EventConsumer(MockKafkaConsumerAdapter(), dlq_store=dlq, consumer_group="g-007", retry_base_seconds=0.0)
    consumer.register_handler("safety.crisis.detected", reject)
    assert (await consumer._process_message("solace.safety", 0, 7, _crisis().to_dict())).status == ProcessingStatus.FAILED
    assert len(attempts) == 1
    assert (await dlq.get_by_topic("solace.safety.dlq"))[0].is_retriable is False


async def test_mvp_007_consume_loop_commits_only_after_success():
    adapter = MockKafkaConsumerAdapter()
    adapter.add_message("solace.safety", 0, 0, _crisis().to_dict())
    calls = []
    async def flaky(event):
        calls.append(1)
        if len(calls) < 3: raise RuntimeError("smtp relay unreachable")
    consumer = EventConsumer(adapter)
    consumer._sleep = _no_sleep
    consumer.register_handler("safety.crisis.detected", flaky)
    await consumer.start(["solace.safety"])
    task = asyncio.create_task(consumer.consume_loop())
    await _wait_until(lambda: adapter.get_committed_offsets() == {("solace.safety", 0): 1}, timeout=2.0)
    await consumer.stop(); task.cancel()
    assert len(calls) == 3


# --- beyond the brief's six: the bounds and records the six rely on ---------------------------------------------


async def test_mvp_007_hung_handler_attempt_is_bounded_by_the_timeout_then_dead_lettered():
    dlq, attempts = DeadLetterStore(), []
    async def hangs(event):
        attempts.append(1)
        await asyncio.Event().wait()
    consumer = EventConsumer(MockKafkaConsumerAdapter(), dlq_store=dlq, consumer_group="g-007",
                             retry_base_seconds=0.0, max_attempts=2, handler_timeout_seconds=0.01)
    consumer.register_handler("safety.crisis.detected", hangs)
    result = await asyncio.wait_for(consumer._process_message("solace.safety", 0, 9, _crisis().to_dict()), 5.0)
    assert result.status == ProcessingStatus.FAILED and len(attempts) == 2
    (rec,) = await dlq.get_by_topic("solace.safety.dlq")
    assert (rec.error_type, rec.retry_count, rec.is_retriable) == ("TimeoutError", 2, True)


async def test_mvp_007_retryable_event_error_is_retried_like_any_exception():
    calls = []
    async def handler(event):
        calls.append(1)
        if len(calls) < 2:
            raise event_errors.RetryableEventError("downstream 503")
    consumer = EventConsumer(MockKafkaConsumerAdapter(), retry_base_seconds=0.0)
    consumer.register_handler("safety.crisis.detected", handler)
    assert (await consumer._process_message("solace.safety", 0, 1, _crisis().to_dict())).status == ProcessingStatus.SUCCESS
    assert len(calls) == 2


async def test_mvp_007_dead_letter_handler_runs_once_after_the_durable_write_with_a_safe_message():
    seen = []
    async def legacy(event, error): seen.append((event.metadata.event_id, error))
    ev = _crisis()
    consumer = EventConsumer(MockKafkaConsumerAdapter(), dlq_store=DeadLetterStore(), retry_base_seconds=0.0)
    consumer.register_handler("safety.crisis.detected", _always_fail)
    consumer.set_dead_letter_handler(legacy)
    result = await consumer._process_message("solace.safety", 0, 1, ev.to_dict())
    assert seen == [(ev.metadata.event_id, "RuntimeError: smtp relay unreachable")]
    assert result.error == "RuntimeError: smtp relay unreachable"


async def test_mvp_007_dead_letter_handler_is_not_called_when_the_durable_write_fails():
    seen = []
    async def legacy(event, error): seen.append(error)
    class _DownDLQ:
        async def save(self, record): raise ConnectionError("db down")
    consumer = EventConsumer(MockKafkaConsumerAdapter(), dlq_store=_DownDLQ(), retry_base_seconds=0.0)
    consumer.register_handler("safety.crisis.detected", _always_fail)
    consumer.set_dead_letter_handler(legacy)
    assert (await consumer._process_message("solace.safety", 0, 1, _crisis().to_dict())).status == ProcessingStatus.RETRY
    assert seen == []


async def test_mvp_007_failing_dead_letter_handler_does_not_undo_the_durable_record():
    async def broken(event, error): raise RuntimeError("legacy hook broke")
    dlq = DeadLetterStore()
    consumer = EventConsumer(MockKafkaConsumerAdapter(), dlq_store=dlq, retry_base_seconds=0.0)
    consumer.register_handler("safety.crisis.detected", _always_fail)
    consumer.set_dead_letter_handler(broken)
    assert (await consumer._process_message("solace.safety", 0, 1, _crisis().to_dict())).status == ProcessingStatus.FAILED
    assert await dlq.count_unresolved() == 1


async def test_mvp_007_cancellation_is_not_dead_lettered():
    dlq, started = DeadLetterStore(), asyncio.Event()
    async def slow(event):
        started.set(); await asyncio.Event().wait()
    consumer = EventConsumer(MockKafkaConsumerAdapter(), dlq_store=dlq, retry_base_seconds=0.0)
    consumer.register_handler("safety.crisis.detected", slow)
    task = asyncio.create_task(consumer._process_message("solace.safety", 0, 1, _crisis().to_dict()))
    await asyncio.wait_for(started.wait(), 2.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert await dlq.count_unresolved() == 0


def test_mvp_007_create_consumer_retry_defaults_and_pass_through():
    dlq = DeadLetterStore()
    mock = create_consumer("g-007", use_mock=True, dlq_store=dlq, max_attempts=3)
    assert (mock._retry_base_seconds, mock._max_attempts, mock._dlq_store) == (0.0, 3, dlq)
    real = create_consumer("g-007")
    assert (real._retry_base_seconds, real._max_attempts, real._consumer_group) == (1.0, 5, "g-007")
    assert real._retry_max_seconds == 16.0 and real._handler_timeout_seconds == 30.0
    assert create_consumer("g-007", use_mock=True, retry_base_seconds=0.5)._retry_base_seconds == 0.5


def test_mvp_007_error_hierarchy():
    e = event_errors
    for cls in (e.RetryableEventError, e.NonRetryableEventError, e.EventPublishError,
                e.EventPlaneConfigError, e.EventPlaneNotStartedError):
        assert issubclass(cls, e.EventPlaneError)
    assert issubclass(e.EventPlaneConfigError, RuntimeError) and issubclass(e.EventPlaneNotStartedError, RuntimeError)
    assert issubclass(e.MalformedEventError, e.NonRetryableEventError)
    assert issubclass(e.EventPlaneError, Exception)


def test_mvp_007_safe_error_message_truncates_to_200_characters():
    message = event_errors.safe_error_message(RuntimeError("x" * 500))
    assert message == "RuntimeError: " + "x" * 200


def test_mvp_007_safe_error_message_is_postgres_text_safe():
    """W063-CRI-3: the message lands in a TEXT column, which holds neither NUL nor a lone surrogate."""
    message = event_errors.safe_error_message(RuntimeError("bad\x00byte, lone \ud800 surrogate"))
    assert "\x00" not in message and message.startswith("RuntimeError: bad")
    message.encode("utf-8")                                 # strict: raises on a lone surrogate
    assert message == "RuntimeError: bad\\x00byte, lone \\ud800 surrogate"


def test_mvp_007_safe_error_message_never_raises():
    class _NoText(Exception):
        def __str__(self) -> str:
            raise ValueError("no text")
    assert event_errors.safe_error_message(_NoText()) == "_NoText: <unprintable>"


def test_mvp_007_create_consumer_passes_the_handler_timeout_through():
    """W063-CRI-1: a legacy caller whose handler fans out for longer than 30 s can raise the per-attempt bound."""
    assert create_consumer("g-007", use_mock=True, handler_timeout_seconds=150.0)._handler_timeout_seconds == 150.0
    assert create_consumer("g-007", use_mock=True)._handler_timeout_seconds == 30.0


async def test_mvp_007_fan_out_within_the_handler_timeout_pages_each_channel_once():
    """W063-CRI-1: a fan-out that finishes inside the per-attempt bound runs once, so each channel pages once."""
    sends: list[str] = []
    async def channel(name: str, delay: float) -> None:
        await asyncio.sleep(delay)
        sends.append(name)
    async def crisis_fan_out(event: Any) -> None:
        await asyncio.gather(channel("sms", 0.0), channel("email", 0.05))
    consumer = create_consumer("g-007", use_mock=True, handler_timeout_seconds=1.0)
    consumer.register_handler("safety.crisis.detected", crisis_fan_out)
    result = await consumer._process_message("solace.safety", 0, 1, _crisis().to_dict())
    assert result.status == ProcessingStatus.SUCCESS and sorted(sends) == ["email", "sms"]


def test_mvp_007_from_consumer_failure_never_stores_a_traceback():
    ev = _crisis()
    try:
        raise RuntimeError("smtp relay unreachable")
    except RuntimeError as exc:                    # inside an except block, where format_exc() would have text
        rec = DeadLetterRecord.from_consumer_failure(
            consumer_group="g-007", topic="solace.safety", partition=2, offset=11, value=ev.to_dict(),
            error=exc, attempts=5, retriable=True, event=ev,
        )
    assert rec.stack_trace is None
    assert (rec.original_topic, rec.dlq_topic, rec.kafka_partition, rec.kafka_offset) == ("solace.safety", "solace.safety.dlq", 2, 11)
    assert (rec.event_type, rec.event_id, rec.user_id) == ("safety.crisis.detected", ev.metadata.event_id, ev.user_id)
    assert (rec.original_event, rec.raw_payload, rec.retry_count, rec.redrive_count) == (ev.to_dict(), None, 5, 0)
    assert rec.error_message == "RuntimeError: smtp relay unreachable" and rec.resolved_at is None


class _RecordingConn:
    def __init__(self, row: dict[str, Any] | None = None) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self.row = row

    async def __aenter__(self) -> _RecordingConn:
        return self

    async def __aexit__(self, *exc: Any) -> None:
        return None

    async def execute(self, sql: str, *args: Any) -> str:
        self.calls.append((sql, args))
        return "INSERT 0 1"

    async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any] | None:
        self.calls.append((sql, args))
        return self.row


class _Pool:
    def __init__(self, conn: _RecordingConn) -> None:
        self.conn = conn

    async def acquire(self, *, timeout: float | None = None) -> _RecordingConn:
        return self.conn

    async def release(self, conn: _RecordingConn, *, timeout: float | None = None) -> None:
        return None


async def test_mvp_007_postgres_dlq_store_writes_and_reads_the_new_columns():
    from solace_events.postgres_stores import PostgresDLQStore

    rec = DeadLetterRecord.from_consumer_failure(
        consumer_group="g-007", topic="solace.safety", partition=1, offset=42, value=b"\xff\x00not-json",
        error=event_errors.MalformedEventError("message value is not UTF-8 JSON"), attempts=0, retriable=False,
    )
    conn = _RecordingConn()
    await PostgresDLQStore(_Pool(conn)).save(rec)
    sql, args = conn.calls[0]
    columns = [c.strip() for c in sql.split("(", 1)[1].split(")", 1)[0].split(",")]
    written = dict(zip(columns, args, strict=True))
    assert {"raw_payload", "kafka_partition", "kafka_offset", "redrive_count", "resolved_at"} <= set(written)
    assert (written["raw_payload"], written["kafka_partition"], written["kafka_offset"]) == (b"\xff\x00not-json", 1, 42)
    assert written["original_event"] is None and written["event_type"] is None and written["event_id"] is None
    assert written["redrive_count"] == 0 and written["resolved_at"] is None and written["stack_trace"] is None

    now = datetime.now(UTC)
    row = {**rec.model_dump(), "raw_payload": b"\xff\x00not-json", "redrive_count": 2, "resolved_at": now}
    loaded = await PostgresDLQStore(_Pool(_RecordingConn(row))).get(rec.id)
    assert (loaded.raw_payload, loaded.kafka_partition, loaded.kafka_offset) == (b"\xff\x00not-json", 1, 42)
    assert (loaded.original_event, loaded.event_type, loaded.event_id, loaded.user_id) == (None, None, None, None)
    assert (loaded.redrive_count, loaded.resolved_at) == (2, now)


def test_mvp_007_package_exports_the_errors_and_idempotency_stores():
    import solace_events

    for name in ("EventPlaneError", "RetryableEventError", "NonRetryableEventError", "EventPublishError",
                 "EventPlaneConfigError", "EventPlaneNotStartedError", "MalformedEventError", "safe_error_message",
                 "InMemoryIdempotencyStore", "PostgresIdempotencyStore", "IdempotencyStore"):
        assert name in solace_events.__all__ and getattr(solace_events, name) is not None
