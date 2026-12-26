"""WS-13.F8: a page never waits for a notice in the retrier, and readiness does not depend on the wall clock.

A page is an event of HIGH or CRITICAL, or one whose level is not known. A notice is anything below: it pages nobody.
"""
from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import pytest
from structlog.testing import capture_logs

from solace_common.enums import CrisisLevel
from solace_events import consumer as consumer_module
from solace_events import publish_retry, service_plane
from solace_events.consumer import EventConsumer, MockKafkaConsumerAdapter
from solace_events.publish_retry import EventPublishRetrier
from solace_events.schemas import CrisisDetectedEvent, EscalationTriggeredEvent, EventMetadata
from solace_events.service_plane import CONSUMER_POLL_MAX_AGE_SECONDS, _ConsumerGroup

pytestmark = pytest.mark.asyncio

L = CrisisLevel
SECOND, HOUR, DAY = 1, 3600, 86_400


def _event(level: Any = L.HIGH, *, turn: UUID | None = None, user: UUID | None = None) -> CrisisDetectedEvent:
    event = CrisisDetectedEvent(
        user_id=user or uuid4(), session_id=uuid4(), crisis_level=L.ELEVATED, trigger_indicators=["self_harm"],
        detection_layer=1, confidence=Decimal("0.9"), escalation_action="page_on_call",
        metadata=EventMetadata(correlation_id=turn or uuid4(), source_service="svc-f8"))
    return event.model_copy(update={"crisis_level": level})  # not validated: a level can also be unknown


def _escalation() -> EscalationTriggeredEvent:
    return EscalationTriggeredEvent(user_id=uuid4(), session_id=uuid4(), escalation_reason="crisis", priority="LOW",
                                    metadata=EventMetadata(source_service="svc-f8"))


class _Gate:
    """An outbox that holds every publish until ``open`` is called for its event."""

    def __init__(self) -> None:
        self.started: list[Any] = []
        self.running = self.most = 0
        self._gates: dict[UUID, asyncio.Event] = {}

    async def publish(self, event: Any) -> None:
        self.started.append(event)
        self.running += 1
        self.most = max(self.most, self.running)
        try:
            await self._gates.setdefault(event.metadata.event_id, asyncio.Event()).wait()
        finally:
            self.running -= 1

    def open(self, *events: Any) -> None:
        for event in events:
            self._gates.setdefault(event.metadata.event_id, asyncio.Event()).set()


def _retrier(publish: Any, **kwargs: Any) -> EventPublishRetrier:
    return EventPublishRetrier(publish, service_name="svc-f8", log_prefix="svc_crisis",
                               **{"base_backoff_seconds": 60.0, **kwargs})


async def _settle() -> None:
    for _ in range(20):
        await asyncio.sleep(0)


async def _finish(gate: _Gate, *passes: asyncio.Task[int]) -> None:
    while not all(task.done() for task in passes):
        gate.open(*gate.started)
        await _settle()


@pytest.fixture
def counted(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []
    monkeypatch.setattr(publish_retry, "record_publish_failure", calls.append)
    return calls


# --- who gets a slot --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("page", [_event(L.HIGH), _event(L.CRITICAL), _event(None), _event("WORRYING"), _escalation()],
                         ids=["HIGH", "CRITICAL", "no-level", "unknown-level", "no-level-field"])
async def test_a_due_page_is_tried_before_every_notice_that_came_first(page: Any) -> None:
    gate, notices = _Gate(), [_event(level) for level in (L.NONE, L.LOW, L.ELEVATED) * 3]
    retrier = _retrier(gate.publish)
    for event in (*notices, page):
        assert retrier.submit(event) is True
    run = asyncio.create_task(retrier.run_once())
    await _settle()
    assert gate.started[0] is page
    await _finish(gate, run)
    assert run.result() == 10 and gate.started[1:] == notices and gate.most <= 4


async def test_notices_leave_a_slot_for_a_page_that_comes_later() -> None:
    gate, notices, page = _Gate(), [_event(L.ELEVATED) for _ in range(6)], _event(L.HIGH)
    retrier = _retrier(gate.publish)
    for notice in notices:
        retrier.submit(notice)
    first = asyncio.create_task(retrier.run_once())
    await _settle()
    assert gate.started == notices[:3]
    retrier.submit(page)
    second = asyncio.create_task(retrier.run_once())
    await _settle()
    assert gate.started[3:] == [page] and gate.running == 4
    await _finish(gate, first, second)
    assert retrier.pending() == 0


async def test_a_slot_that_becomes_free_goes_to_the_waiting_page() -> None:
    gate, notices = _Gate(), [_event(L.ELEVATED) for _ in range(5)]
    pages = [_event(L.HIGH) for _ in range(3)]
    retrier = _retrier(gate.publish)
    for notice in notices:
        retrier.submit(notice)
    first = asyncio.create_task(retrier.run_once())
    await _settle()
    for page in pages:
        retrier.submit(page)
    second = asyncio.create_task(retrier.run_once())
    await _settle()
    for ended, begins in ((notices[0], pages[1]), (notices[1], pages[2])):
        gate.open(ended)
        await _settle()
        assert gate.started[-1] is begins
    gate.open(notices[2])
    await _settle()
    assert gate.started[-1] is pages[2]  # three pages run: the last free slot is not for a notice
    await _finish(gate, first, second)
    assert retrier.pending() == 0


@pytest.mark.parametrize("moment", range(8))
async def test_a_cancelled_pass_gives_its_slots_back(moment: int) -> None:
    gate = _Gate()
    retrier = _retrier(gate.publish)
    old = [_event(L.HIGH) for _ in range(6)]
    for event in old:
        retrier.submit(event)
    run = asyncio.create_task(retrier.run_once())
    await _settle()
    assert gate.started == old[:4]
    gate.open(old[0])  # its slot is handed on: at one of these moments the next attempt has it and does not run yet
    for _ in range(moment):
        await asyncio.sleep(0)
    run.cancel()
    await asyncio.gather(run, return_exceptions=True)
    await _settle()
    again = asyncio.create_task(retrier.run_once())
    await _settle()
    assert gate.running == 4
    await _finish(gate, again)
    assert retrier.pending() == 0


# --- who gets a place ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("level", [L.HIGH, L.CRITICAL, None, "WORRYING"])
async def test_a_full_queue_drops_its_oldest_notice_for_a_page(level: Any, counted: list[str]) -> None:
    published: list[Any] = []

    async def publish(event: Any) -> None:
        published.append(event)

    retrier = _retrier(publish, max_pending=3)
    kept, oldest, younger, page = _event(L.HIGH), _event(L.ELEVATED), _event(L.LOW), _event(level)
    assert [retrier.submit(event) for event in (kept, oldest, younger)] == [True] * 3
    with capture_logs() as logs:
        assert retrier.submit(page) is True
    [entry] = logs
    assert (entry["event"], entry["log_level"]) == ("svc_crisis_publish_retry_notice_dropped", "error")
    assert (entry["event_id"], entry["user_id"]) == (str(oldest.metadata.event_id), str(oldest.user_id))
    assert counted == ["svc-f8"] and retrier.pending() == 3
    assert await retrier.run_once() == 3 and published == [kept, page, younger]


async def test_a_full_queue_never_drops_a_page(counted: list[str]) -> None:
    retrier = _retrier(_Gate().publish, max_pending=2)
    assert retrier.submit(_event(None)) and retrier.submit(_event(L.HIGH))
    with capture_logs() as logs:
        assert retrier.submit(_event(L.CRITICAL)) is False and retrier.submit(_event(L.ELEVATED)) is False
    assert [entry["event"] for entry in logs] == ["svc_crisis_publish_retry_full"] * 2 and retrier.pending() == 2


async def test_a_notice_takes_no_place_of_another_notice() -> None:
    retrier = _retrier(_Gate().publish, max_pending=1)
    assert retrier.submit(_event(L.LOW)) is True and retrier.submit(_event(L.ELEVATED)) is False


@pytest.mark.parametrize("first, second, stays", [
    (L.ELEVATED, None, None), (None, L.ELEVATED, None), (L.ELEVATED, "WORRYING", "WORRYING"),
    (None, L.HIGH, L.HIGH), (L.CRITICAL, None, L.CRITICAL)])
async def test_a_turn_never_goes_down_from_a_page_to_a_notice(first: Any, second: Any, stays: Any) -> None:
    published: list[Any] = []

    async def publish(event: Any) -> None:
        published.append(event.crisis_level)

    retrier, turn, user = _retrier(publish), uuid4(), uuid4()
    for level in (first, second):
        assert retrier.submit(_event(level, turn=turn, user=user)) is True
    assert await retrier.run_once() == 1 and published == [stays]


async def test_a_flush_begins_with_the_pages() -> None:
    gate, notices, pages = _Gate(), [_event(L.ELEVATED) for _ in range(3)], [_event(L.HIGH), _event(None)]
    retrier = _retrier(gate.publish)
    for event in (*notices[:2], *pages, notices[2]):
        retrier.submit(event)
    gate.open(*notices, *pages)
    assert await retrier.flush() == 0 and gate.started == [*pages, *notices]


# --- readiness --------------------------------------------------------------------------------------------------------------


class _Clocks:
    """The wall clock and the monotonic clock of both modules. ``step`` moves the first one alone."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.wall, self.elapsed = datetime(2026, 12, 26, 12, 0, tzinfo=UTC), 5000.0
        for module in (consumer_module, service_plane):
            monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: self.elapsed))
            monkeypatch.setattr(module, "datetime", SimpleNamespace(now=lambda tz=None: self.wall), raising=False)

    def step(self, seconds: float) -> None:
        self.wall += timedelta(seconds=seconds)

    def advance(self, seconds: float) -> None:
        self.step(seconds)
        self.elapsed += seconds


@pytest.fixture
async def polled(monkeypatch: pytest.MonkeyPatch) -> Any:
    clocks, consumer = _Clocks(monkeypatch), EventConsumer(MockKafkaConsumerAdapter(), consumer_group="g-f8")
    group = _ConsumerGroup("g-f8", 3, consumer)
    group.task, group._consuming = asyncio.create_task(asyncio.Event().wait()), True
    problem: Callable[[], str | None] = group.problem
    assert problem() == "not polling"
    monkeypatch.setattr(consumer_module, "_POLL_TIMEOUT_MS", 1)
    await consumer.start([])
    await consumer._poll()
    yield clocks, problem, consumer
    group.task.cancel()


@pytest.mark.parametrize("step", [d * size for size in (SECOND, HOUR, DAY) for d in (1, -1)])
async def test_a_set_clock_changes_nothing_about_a_poll(polled: Any, step: int) -> None:
    clocks, problem, consumer = polled
    polled_at = clocks.wall
    clocks.step(step)
    assert problem() is None  # it has just polled
    clocks.advance(CONSUMER_POLL_MAX_AGE_SECONDS)
    assert problem() is None
    clocks.advance(0.5)
    assert problem() == "not polling"  # stuck, whatever the clock says
    assert consumer.metrics.last_poll_at == polled_at
