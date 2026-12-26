"""WS-13.F6: an attempt to erase a user that did not finish is in the audit trail with the stores that it emptied."""
from __future__ import annotations

import asyncio
import time
from uuid import uuid4

import pytest

from solace_events.errors import RetryableEventError
from solace_events.schemas import EventMetadata, UserDeletedKafkaEvent
from solace_infrastructure.gdpr import consumer as consumer_module
from solace_infrastructure.gdpr.consumer import handle_user_deleted
from solace_infrastructure.gdpr.erasure import UserDataErasure
from solace_security import audit_runtime
from solace_security.audit import AuditEventType, AuditOutcome

ERASED = AuditEventType.ACCOUNT_ERASED_IN_SERVICE


class _Plane:
    def __init__(self) -> None:
        self.published: list = []

    async def publish(self, event, *, conn=None) -> None:
        self.published.append(event)


class _Store:
    """``rows`` rows, which a delete takes; while it is ``down`` or ``slow`` a delete does not come to that."""

    def __init__(self, rows: int, *, down: bool = False, slow: bool = False) -> None:
        self.rows, self.down, self.slow, self.asked = rows, down, slow, asyncio.Event()

    async def delete(self, _user_id) -> int:
        self.asked.set()
        if self.slow:
            await asyncio.sleep(30)
        if self.down:
            raise ConnectionError("synthetic text of the store")
        gone, self.rows = self.rows, 0
        return gone


@pytest.fixture
def trail(monkeypatch) -> list:
    rows: list = []

    async def _audit(event_type, **kwargs) -> None:
        rows.append((event_type, kwargs))

    monkeypatch.setattr(audit_runtime, "audit", _audit)
    return rows


@pytest.fixture
def events(monkeypatch) -> _Store:
    events = _Store(2)
    monkeypatch.setattr(consumer_module, "erase_user_events", events.delete)
    return events


def _attempt(user, request, plane, purge_caches=None, **stores: _Store):
    erasure = UserDataErasure()
    for name, store in stores.items():
        erasure.register(name, store.delete)
    event = UserDeletedKafkaEvent(user_id=user, reason="user_request",
                                  metadata=EventMetadata(correlation_id=request, source_service="user-service"))
    return handle_user_deleted(event, plane=plane, service_name="safety-service", erasure=erasure,
                               purge_caches=purge_caches)


def _row(outcome: AuditOutcome, user, request, stores: str, count: int, **reason: str) -> tuple:
    return ERASED, {
        "actor_id": "safety-service", "actor_type": "service", "action": "erase_user_data", "outcome": outcome,
        "resource_type": "user_data", "subject_user_id": str(user),
        "details": {"service": "safety-service", "stores": stores, "count": count, "erasure_request_id": str(request),
                    **reason}}


async def test_what_a_failed_attempt_erased_is_in_a_partial_row_and_the_retry_has_its_own(trail, events) -> None:
    user, request, plane = uuid4(), uuid4(), _Plane()
    assessments, escalations = _Store(7), _Store(3, down=True)
    stores = {"safety_assessments": assessments, "escalations": escalations}
    with pytest.raises(RetryableEventError) as error:
        await _attempt(user, request, plane, **stores)
    assert (assessments.rows, escalations.rows, plane.published) == (0, 3, [])
    partial = _row(AuditOutcome.PARTIAL, user, request, "event_tables,safety_assessments", 9,
                   reason_code="erasure_incomplete")
    assert trail == [partial]
    assert error.value.__context__ is None
    assert audit_runtime.sanitize_details(trail[0][1]["details"]) == trail[0][1]["details"]

    escalations.down = False
    await _attempt(user, request, plane, **stores)
    assert trail == [partial, _row(AuditOutcome.SUCCESS, user, request, "escalations,event_tables,safety_assessments", 3)]
    assert len(plane.published) == 1


async def test_the_counts_of_five_failed_attempts_and_the_last_one_add_up_to_what_was_deleted(trail, events) -> None:
    """The consumer tries 5 times; the event is then a dead letter, which the reaper hands in again."""
    user, request, plane = uuid4(), uuid4(), _Plane()
    stores = {f"store_{i}": _Store(10 + i, down=i > 0) for i in range(6)}
    total = events.rows + sum(store.rows for store in stores.values())
    for i in range(1, 6):
        with pytest.raises(RetryableEventError):
            await _attempt(user, request, plane, **stores)
        stores[f"store_{i}"].down = False
    await _attempt(user, request, plane, **stores)
    assert [row["outcome"] for _, row in trail] == [AuditOutcome.PARTIAL] * 5 + [AuditOutcome.SUCCESS]
    assert sum(row["details"]["count"] for _, row in trail) == total and len(plane.published) == 1


async def test_an_attempt_that_emptied_nothing_is_an_error_row(trail, events) -> None:
    user, request = uuid4(), uuid4()
    events.down = True
    with pytest.raises(RetryableEventError):
        await _attempt(user, request, _Plane(), escalations=_Store(3, down=True))
    assert trail == [_row(AuditOutcome.ERROR, user, request, "", 0, reason_code="erasure_incomplete")]


async def test_caches_that_could_not_be_purged_leave_the_stores_in_a_partial_row(trail, events) -> None:
    user, request = uuid4(), uuid4()
    with pytest.raises(RetryableEventError):
        await _attempt(user, request, _Plane(), _Store(0, down=True).delete, escalations=_Store(3))
    assert trail == [_row(AuditOutcome.PARTIAL, user, request, "escalations,event_tables", 5,
                          reason_code="erasure_incomplete")]


@pytest.mark.parametrize("emptied", [0, 1, 2], ids=["none", "one-store", "all-but-the-events"])
async def test_an_attempt_that_is_cancelled_names_the_stores_that_were_emptied_by_then(trail, events, emptied) -> None:
    user, request = uuid4(), uuid4()
    first, second = _Store(7, slow=emptied == 0), _Store(3, slow=emptied == 1)
    events.slow = emptied == 2
    waits_in = (first, second, events)[emptied]
    attempt = asyncio.create_task(_attempt(user, request, _Plane(), first=first, second=second))
    await asyncio.wait_for(waits_in.asked.wait(), 5)
    attempt.cancel()
    with pytest.raises(asyncio.CancelledError):
        await attempt
    names, count = (("", 0), ("first", 7), ("first,second", 10))[emptied]
    assert trail == [_row(AuditOutcome.PARTIAL if emptied else AuditOutcome.ERROR, user, request, names, count,
                          reason_code="cancelled")]


async def test_a_trail_that_hangs_does_not_hold_up_a_cancelled_attempt(monkeypatch, events) -> None:
    begun, release = asyncio.Event(), asyncio.Event()

    async def _hangs(event_type, **kwargs) -> None:
        begun.set()
        await release.wait()

    monkeypatch.setattr(audit_runtime, "audit", _hangs)
    store = _Store(1, slow=True)
    attempt = asyncio.create_task(_attempt(uuid4(), uuid4(), _Plane(), store=store))
    await asyncio.wait_for(store.asked.wait(), 5)
    started = time.monotonic()
    attempt.cancel()
    done, _ = await asyncio.wait({attempt}, timeout=10)
    assert done and attempt.cancelled()
    assert begun.is_set() and time.monotonic() - started < 2
    release.set()


async def test_an_attempt_that_is_cancelled_after_the_erasure_has_one_row(trail, events) -> None:
    class _Hangs(_Plane):
        async def publish(self, event, *, conn=None) -> None:
            reached.set()
            await asyncio.sleep(30)

    user, request, reached = uuid4(), uuid4(), asyncio.Event()
    attempt = asyncio.create_task(_attempt(user, request, _Hangs(), escalations=_Store(3)))
    await asyncio.wait_for(reached.wait(), 5)
    attempt.cancel()
    with pytest.raises(asyncio.CancelledError):
        await attempt
    assert trail == [_row(AuditOutcome.SUCCESS, user, request, "escalations,event_tables", 5)]
