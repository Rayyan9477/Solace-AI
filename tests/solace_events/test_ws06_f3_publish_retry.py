"""WS-06.F3: the one retrier of the crisis events that the outbox did not take, for every service that pages.

``services/orchestrator_service/tests/test_mvp_167_crisis_event_contract.py`` tests the same class through the orchestrator:
the backoff, the four slots, hung and cancelled attempts. Here: what a service gives it, and what it must not mix up.
"""
from __future__ import annotations

import asyncio
import time
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid4

import pytest
from structlog.testing import capture_logs

from solace_common.enums import CrisisLevel
from solace_events import publish_retry
from solace_events.errors import EventPublishError
from solace_events.publish_retry import EventPublishRetrier, publish_within
from solace_events.schemas import CrisisDetectedEvent, EscalationTriggeredEvent, EventMetadata

pytestmark = pytest.mark.asyncio

TURN = UUID("4b6f1c2a-0000-4000-8000-000000000002")
MARKER = "zqxmarker"


def _crisis(*, turn: UUID = TURN, user: UUID | None = None, level: CrisisLevel = CrisisLevel.HIGH) -> CrisisDetectedEvent:
    return CrisisDetectedEvent(
        user_id=user or uuid4(), session_id=uuid4(), crisis_level=level, trigger_indicators=["self_harm"],
        detection_layer=1, confidence=Decimal("0.9"), escalation_action="page_on_call",
        metadata=EventMetadata(correlation_id=turn, source_service="svc-f3"))


class _Outbox:
    """Fails ``failures`` times, then takes the events."""

    def __init__(self, failures: int = 0) -> None:
        self.failures, self.tries, self.events = failures, [], []

    async def publish(self, event: Any) -> UUID:
        self.tries.append(event)
        if len(self.tries) <= self.failures:
            raise EventPublishError(MARKER)
        self.events.append(event)
        return event.metadata.event_id


def _retrier(outbox: Any, **kwargs: Any) -> EventPublishRetrier:
    return EventPublishRetrier(outbox.publish, service_name="svc-f3", log_prefix="svc_crisis",
                               **{"base_backoff_seconds": 0.0, **kwargs})


@pytest.fixture
def given_up(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []
    monkeypatch.setattr(publish_retry, "record_publish_failure", calls.append)
    return calls


async def test_ws06_f3_an_event_is_sent_once_with_its_first_id_after_two_failures() -> None:
    outbox = _Outbox(failures=2)
    retrier, event = _retrier(outbox), _crisis()
    assert retrier.submit(event) is True
    with capture_logs() as logs:
        assert [await retrier.run_once() for _ in range(4)] == [0, 0, 1, 0]
    assert outbox.events == [event] and all(tried is event for tried in outbox.tries) and retrier.pending() == 0
    assert [entry["event"] for entry in logs] == [
        "svc_crisis_publish_retry_failed", "svc_crisis_publish_retry_failed", "svc_crisis_event_emitted"]
    for entry in logs:
        assert (entry["event_id"], entry["correlation_id"], entry["user_id"], entry["session_id"]) == (
            str(event.metadata.event_id), str(TURN), str(event.user_id), str(event.session_id))
    assert MARKER not in str(logs)


async def test_ws06_f3_two_users_with_the_same_turn_id_are_two_pages() -> None:
    """The caller of a service names the turn, so the id alone must not let one user's page replace the other's."""
    outbox = _Outbox()
    retrier, events = _retrier(outbox, max_pending=2), [_crisis(), _crisis()]
    assert [retrier.submit(event) for event in events] == [True, True]
    assert await retrier.run_once() == 2 and outbox.events == events


async def test_ws06_f3_two_event_types_of_one_turn_are_two_entries() -> None:
    outbox, user = _Outbox(), uuid4()
    crisis = _crisis(user=user)
    escalation = EscalationTriggeredEvent(user_id=user, session_id=crisis.session_id, escalation_reason="crisis",
                                          priority="CRITICAL", metadata=crisis.metadata.model_copy())
    retrier = _retrier(outbox)
    assert retrier.submit(crisis) and retrier.submit(escalation) and retrier.pending() == 2
    assert await retrier.flush() == 0 and outbox.events == [crisis, escalation]


async def test_ws06_f3_an_entry_keeps_the_higher_level_of_its_turn() -> None:
    outbox, user = _Outbox(), uuid4()
    high, critical = (_crisis(user=user, level=level) for level in (CrisisLevel.HIGH, CrisisLevel.CRITICAL))
    retrier = _retrier(outbox, max_pending=1)
    assert [retrier.submit(event) for event in (high, critical, high)] == [True] * 3
    assert await retrier.run_once() == 1 and outbox.events == [critical]


async def test_ws06_f3_a_full_queue_names_what_it_loses() -> None:
    retrier, lost = _retrier(_Outbox(), max_pending=1), _crisis()
    assert retrier.submit(_crisis()) is True
    with capture_logs() as logs:
        assert retrier.submit(lost) is False
    [entry] = logs
    assert (entry["event"], entry["log_level"], entry["pending"]) == ("svc_crisis_publish_retry_full", "critical", 1)
    assert (entry["event_id"], entry["user_id"]) == (str(lost.metadata.event_id), str(lost.user_id))


async def test_ws06_f3_a_flush_in_an_outage_names_every_event_that_is_lost() -> None:
    retrier, events = _retrier(_Outbox(failures=99), base_backoff_seconds=60.0), [_crisis(), _crisis()]
    for event in events:
        retrier.submit(event)
    with capture_logs() as logs:
        assert await retrier.flush() == 2
    lost = [entry for entry in logs if entry["event"] == "svc_crisis_publish_retry_abandoned"]
    assert [entry["event_id"] for entry in lost] == [str(event.metadata.event_id) for event in events]
    assert {entry["log_level"] for entry in lost} == {"critical"} and MARKER not in str(logs)


async def test_ws06_f3_a_publish_that_hangs_ends_in_time_and_is_counted_for_its_service(given_up: list[str]) -> None:
    async def hangs(event: Any) -> UUID:
        return await asyncio.Event().wait()  # type: ignore[return-value]

    began = time.monotonic()
    assert await publish_within(hangs, _crisis(), 0.05, service_name="svc-f3") == "TimeoutError"
    assert time.monotonic() - began < 1.0 and given_up == ["svc-f3"]


async def test_ws06_f3_an_error_is_returned_by_its_type_and_not_counted_twice(given_up: list[str]) -> None:
    """The plane has counted an error that it raised."""
    assert await publish_within(_Outbox(failures=1).publish, _crisis(), 1.0, service_name="svc-f3") == "EventPublishError"
    assert await publish_within(_Outbox().publish, _crisis(), 1.0, service_name="svc-f3") is None
    assert given_up == []
