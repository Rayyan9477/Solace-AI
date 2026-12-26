"""MVP-054 (WS-06.11): a user's event rows go at erasure, old event rows are purged, and a service can report its erasure."""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid4

import pytest
from structlog.testing import capture_logs

from solace_events import service_plane
from solace_events.dead_letter import DeadLetterGoneError, DeadLetterRecord, DeadLetterStore
from solace_events.errors import EventPlaneNotStartedError
from solace_events.publisher import (
    InMemoryIdempotencyStore,
    InMemoryOutboxStore,
    OutboxRecord,
    OutboxStatus,
)
from solace_events.retention import (
    CRISIS_PAGE_EVENT_TYPES,
    DLQ_RESOLVED_RETENTION,
    OUTBOX_PUBLISHED_RETENTION,
    PROCESSED_EVENTS_RETENTION,
    PROTOCOL_EVENT_TYPES,
    RetentionPurger,
)
from solace_events.schemas import (
    EVENT_REGISTRY,
    CrisisDetectedEvent,
    CrisisLevel,
    EscalationTriggeredEvent,
    SessionStartedEvent,
    UserDeletedKafkaEvent,
    UserErasureCompletedKafkaEvent,
    deserialize_event,
    get_topic_for_event,
)
from solace_events.service_plane import (
    ServiceEventPlane,
    erase_user_events,
    get_or_create_service_event_plane,
    shutdown_service_event_plane,
    start_service_event_plane,
)

SERVICE = "svc-054"
OWN_GROUP = f"outbox:{SERVICE}"
GROUP = "g-054"
NOW = datetime.now(UTC)


@pytest.fixture(autouse=True)
async def _events_on(monkeypatch):
    monkeypatch.setenv("EVENTS_ENABLED", "true")
    yield
    await shutdown_service_event_plane()


def _crisis(user_id: UUID) -> CrisisDetectedEvent:
    return CrisisDetectedEvent(user_id=user_id, session_id=uuid4(), crisis_level=CrisisLevel.CRITICAL,
                               trigger_indicators=["synthetic_indicator"], detection_layer=1,
                               confidence=Decimal("0.9"), escalation_action="page_on_call")


def _escalation(user_id: UUID) -> EscalationTriggeredEvent:
    return EscalationTriggeredEvent(user_id=user_id, escalation_reason="synthetic_reason", priority="CRITICAL")


def _session(user_id: UUID) -> SessionStartedEvent:
    return SessionStartedEvent(user_id=user_id, session_number=1)


def _deleted(user_id: UUID) -> UserDeletedKafkaEvent:
    return UserDeletedKafkaEvent(user_id=user_id, reason="user_request")


@pytest.fixture(autouse=True)
def _rows_keep_the_age_the_setup_gave_them(monkeypatch: pytest.MonkeyPatch) -> None:
    """The store dates a row by its own clock (WS-04.F5); the rows these tests seed have an age of their own."""
    save = InMemoryOutboxStore.save

    async def seed(self: InMemoryOutboxStore, record: OutboxRecord, **kwargs: Any) -> None:
        since = record.created_at
        await save(self, record, **kwargs)
        record.created_at = since

    monkeypatch.setattr(InMemoryOutboxStore, "save", seed)


def _row(event: Any, status: OutboxStatus = OutboxStatus.PUBLISHED, **fields: Any) -> OutboxRecord:
    return OutboxRecord.from_event(event).model_copy(update={"status": status, **fields})


def _letter(event: Any, group: str = GROUP, **fields: Any) -> DeadLetterRecord:
    values: dict[str, Any] = {
        "original_topic": "solace.safety", "dlq_topic": "solace.safety.dlq", "original_event": event.to_dict(),
        "event_type": event.event_type, "event_id": event.metadata.event_id, "user_id": event.user_id,
        "consumer_group": group, "error_message": "synthetic", "error_type": "RuntimeError", **fields}
    return DeadLetterRecord(**values)


async def _save(store: Any, *records: Any) -> None:
    for record in records:
        await store.save(record)


async def _noop(event: Any) -> None: ...


async def _plane(**kwargs: Any) -> ServiceEventPlane:
    """A registered plane that is not started: nothing sends or redrives what a test stores."""
    plane = get_or_create_service_event_plane(SERVICE, pool=None, use_mock=True, **kwargs)
    plane.subscribe("solace.safety", ["safety.crisis.detected"], _noop, group_id=GROUP)
    return plane


# --- The event ------------------------------------------------------------------------------------------------------


def test_mvp_054_erasure_completed_event_is_registered():
    import solace_events

    ev = UserErasureCompletedKafkaEvent(user_id=uuid4(), service_name="memory-service", erasure_request_id=uuid4(),
                                        stores={"postgres": 3, "redis": 2}, completed_at=datetime.now(UTC))
    assert EVENT_REGISTRY["user.erasure.completed"] is UserErasureCompletedKafkaEvent
    assert get_topic_for_event(ev) == "solace.users"
    assert deserialize_event(ev.to_dict()) == ev
    for name, value in (("UserErasureCompletedKafkaEvent", UserErasureCompletedKafkaEvent),
                        ("erase_user_events", erase_user_events)):
        assert getattr(solace_events, name) is value and name in solace_events.__all__


def test_mvp_054_the_periods_and_types_of_d24():
    assert OUTBOX_PUBLISHED_RETENTION == timedelta(days=7)
    assert DLQ_RESOLVED_RETENTION == PROCESSED_EVENTS_RETENTION == timedelta(days=30)
    assert PROTOCOL_EVENT_TYPES == {"user.deleted", "user.erasure.completed"}
    assert CRISIS_PAGE_EVENT_TYPES == {"safety.crisis.detected", "safety.escalation.triggered"}
    assert PROTOCOL_EVENT_TYPES | CRISIS_PAGE_EVENT_TYPES <= EVENT_REGISTRY.keys()


# --- erase_user_events ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("page", [_crisis, _escalation])
async def test_mvp_054_erasure_takes_the_users_rows_and_leaves_a_page_that_nobody_got(page):
    plane, user, other = await _plane(), uuid4(), uuid4()
    outbox, dlq = plane._outbox_store, plane._dlq_store
    kept_rows = [_row(_deleted(user)), _row(_deleted(user), OutboxStatus.PENDING), _row(_session(other)),
                 *(_row(page(user), status) for status in
                   (OutboxStatus.PENDING, OutboxStatus.PUBLISHING, OutboxStatus.FAILED)),
                 _row(_session(user), source_service="another-service")]
    gone_rows = [_row(page(user)), *(_row(_session(user), status) for status in OutboxStatus)]
    kept_letters = [_letter(page(user)), _letter(page(user), OWN_GROUP),
                    _letter(page(user), is_retriable=False),  # parked: still a page that nobody got
                    _letter(_deleted(user)), _letter(_session(other)), _letter(_session(user), "g-of-another-service"),
                    _letter(_session(user), "outbox:another-service")]
    gone_letters = [_letter(page(user), resolved=True, resolved_at=NOW), _letter(_session(user)),
                    _letter(_session(user), OWN_GROUP), _letter(_session(user), event_type=None)]
    await _save(outbox, *kept_rows, *gone_rows)
    await _save(dlq, *kept_letters, *gone_letters)

    with capture_logs() as logs:
        assert await erase_user_events(user) == len(gone_rows) + len(gone_letters)
    assert set(outbox._records) == {r.id for r in kept_rows}
    assert set(dlq._records) == {r.id for r in kept_letters}
    assert [(e["log_level"], e["rows"]) for e in logs if e["event"] == "erasure_kept_unsent_crisis_rows"] == [("warning", 6)]
    assert str(user) not in repr(logs) and "synthetic" not in repr(logs)  # counts only
    assert await erase_user_events(user) == 0  # it is repeated 1 h and 23 h later


async def test_mvp_054_a_page_goes_with_the_next_erasure_once_it_was_sent():
    plane, user = await _plane(), uuid4()
    await plane._outbox_store.save(_row(_crisis(user), OutboxStatus.PENDING))
    assert await erase_user_events(user) == 0
    (claimed,) = await plane._outbox_store.get_pending()
    await plane._outbox_store.mark_published(claimed.id)
    with capture_logs() as logs:
        assert await erase_user_events(user) == 1
    assert [e for e in logs if e["log_level"] == "warning"] == []


async def test_mvp_054_an_event_that_the_reaper_writes_back_during_the_erasure_goes_too(monkeypatch):
    """The reaper holds a claimed dead letter in memory: the deleted row comes back as a row of the outbox."""
    plane, user = await _plane(), uuid4()
    letter = _letter(_session(user), OWN_GROUP)
    await plane._dlq_store.save(letter)
    first_delete = InMemoryOutboxStore.delete_for_user

    async def written_back_after(self, *args, **kwargs):
        deleted = await first_delete(self, *args, **kwargs)
        monkeypatch.undo()
        await service_plane.outbox_requeuer(self)(letter)
        return deleted

    monkeypatch.setattr(InMemoryOutboxStore, "delete_for_user", written_back_after)
    assert await erase_user_events(user) == 2
    assert plane._outbox_store._records == {}


@pytest.mark.parametrize("letter_after", ["erased", "resolved"])
async def test_mvp_054_the_reaper_puts_back_no_event_whose_dead_letter_is_gone(letter_after):
    """It claims ten dead letters and works through them for minutes: an erasure can end while it holds one."""
    plane, user = await _plane(), uuid4()
    outbox, dlq = plane._outbox_store, plane._dlq_store
    entered, finish = asyncio.Event(), asyncio.Event()

    async def slow(event: Any) -> None:
        entered.set()
        await finish.wait()

    plane.subscribe("solace.safety", ["safety.escalation.triggered"], slow, group_id="g-054-slow")
    held, page = _letter(_session(user), OWN_GROUP), _letter(_crisis(user), OWN_GROUP)
    await _save(dlq, _letter(_escalation(uuid4()), "g-054-slow", dlq_entry_at=NOW - timedelta(hours=1)), held, page)
    with capture_logs() as logs:
        run = asyncio.create_task(plane._reaper.run_once())
        await asyncio.wait_for(entered.wait(), 2)
        if letter_after == "erased":
            assert await erase_user_events(user) == 1
        else:
            await dlq.mark_resolved(held.id, "requeued")  # by the reaper of another replica
        finish.set()
        stats = await asyncio.wait_for(run, 2)
    assert (stats.redriven, stats.requeued) == (1, 1)
    assert [r.event_type for r in outbox._records.values()] == [page.event_type]  # the page still goes out
    assert [e["record_id"] for e in logs if e["event"] == "dlq_outbox_event_requeued"] == [str(page.id)]
    assert str(user) not in repr(logs)


async def test_mvp_054_only_the_service_of_a_dead_letter_puts_its_event_back():
    dlq = DeadLetterStore()
    outbox, foreign = (InMemoryOutboxStore(name, dead_letters=dlq) for name in (SERVICE, "another-service"))
    event = _session(uuid4())
    letter = _letter(event, OWN_GROUP)
    await dlq.save(letter)
    with pytest.raises(DeadLetterGoneError):
        await foreign.save(_row(event, OutboxStatus.PENDING), dead_letter_id=letter.id)
    await outbox.save(_row(event, OutboxStatus.PENDING), dead_letter_id=letter.id)
    assert (len(foreign._records), len(outbox._records)) == (0, 1)


async def test_mvp_054_erasure_without_one_clear_plane_is_an_error_and_not_a_zero():
    with pytest.raises(EventPlaneNotStartedError):
        await erase_user_events(uuid4())
    await _plane()
    get_or_create_service_event_plane("svc-054-second", pool=None, use_mock=True)
    with pytest.raises(EventPlaneNotStartedError):
        await erase_user_events(uuid4())


# --- The purge ------------------------------------------------------------------------------------------------------


async def test_mvp_054_the_purge_takes_only_what_is_finished_and_old():
    plane = await _plane()
    outbox, dlq, ledger = plane._outbox_store, plane._dlq_store, plane._idempotency_store
    assert isinstance(outbox, InMemoryOutboxStore) and isinstance(dlq, DeadLetterStore)
    assert isinstance(ledger, InMemoryIdempotencyStore)

    def ago(days: int) -> datetime:
        return NOW - timedelta(days=days)

    kept_rows = [_row(_session(uuid4()), published_at=ago(6)),
                 _row(_session(uuid4()), published_at=ago(8), source_service="another-service"),
                 *(_row(_session(uuid4()), status, created_at=ago(90)) for status in
                   (OutboxStatus.PENDING, OutboxStatus.PUBLISHING, OutboxStatus.FAILED))]
    kept_letters = [_letter(_session(uuid4()), resolved=True, resolved_at=ago(29)),
                    _letter(_session(uuid4()), dlq_entry_at=ago(100)),
                    _letter(_session(uuid4()), "g-of-another-service", resolved=True, resolved_at=ago(31))]
    await _save(outbox, *kept_rows, _row(_session(uuid4()), published_at=ago(8)))
    await _save(dlq, *kept_letters, _letter(_session(uuid4()), resolved=True, resolved_at=ago(31)),
                _letter(_session(uuid4()), OWN_GROUP, resolved=True, resolved_at=ago(31)))
    old, new = uuid4(), uuid4()
    for event_id, group in ((old, GROUP), (new, GROUP), (old, "g-of-another-service")):
        await ledger.mark_processed(event_id, group)
    for key in ((str(old), GROUP), (str(old), "g-of-another-service")):
        ledger._seen[key] = ago(31)

    assert await RetentionPurger(plane).run_once() == {"outbox": 1, "dlq": 2, "processed_events": 1}
    assert set(outbox._records) == {r.id for r in kept_rows}
    assert set(dlq._records) == {r.id for r in kept_letters}
    assert not await ledger.was_processed(old, GROUP)
    assert await ledger.was_processed(new, GROUP) and await ledger.was_processed(old, "g-of-another-service")


@pytest.mark.parametrize("error", [RuntimeError("synthetic_indicator"), asyncio.CancelledError()])
async def test_mvp_054_one_table_that_cannot_be_purged_does_not_stop_the_others(monkeypatch, error):
    plane = await _plane()

    async def fails(*args: Any, **kwargs: Any) -> int:
        raise error

    monkeypatch.setattr(plane._outbox_store, "purge_published", fails)
    await plane._dlq_store.save(_letter(_session(uuid4()), resolved=True, resolved_at=NOW - timedelta(days=31)))
    with capture_logs() as logs:
        assert await RetentionPurger(plane).run_once() == {"dlq": 1, "processed_events": 0}
    failed = [e for e in logs if e["event"] == "event_retention_purge_failed"]
    assert [(e["log_level"], e["table"], e["error_type"]) for e in failed] == [("error", "outbox", type(error).__name__)]
    assert "synthetic_indicator" not in repr(logs)


async def test_mvp_054_the_loop_outlives_an_error_and_stops_at_once(monkeypatch):
    plane, runs, hanging = await _plane(), 0, asyncio.Event()

    async def run_once() -> dict[str, int]:
        nonlocal runs
        runs += 1
        if runs < 3:
            raise RuntimeError("synthetic")
        hanging.set()
        await asyncio.Event().wait()
        return {}

    purger = RetentionPurger(plane, interval_seconds=0.01)
    monkeypatch.setattr(purger, "run_once", run_once)
    await purger.start()
    await purger.start()  # a second start does not make a second loop
    await asyncio.wait_for(hanging.wait(), 2)
    assert runs == 3
    async with asyncio.timeout(1):
        await purger.stop()
        await purger.stop()
    assert purger._task is not None and purger._task.done()


async def test_mvp_054_the_first_purge_waits_about_a_minute_and_not_equally_long_everywhere(monkeypatch):
    """Nine services boot together."""
    waits: list[float] = []
    loop = asyncio.get_running_loop()
    call_later = loop.call_later

    def record(delay: float, *args: Any, **kwargs: Any) -> asyncio.TimerHandle:
        waits.append(delay)
        return call_later(delay, *args, **kwargs)

    purgers = [RetentionPurger(await _plane()) for _ in range(20)]
    monkeypatch.setattr(loop, "call_later", record)
    for purger in purgers:
        await purger.start()
    await asyncio.sleep(0)
    monkeypatch.undo()
    for purger in purgers:
        await purger.stop()
    assert len(waits) == 20 and all(60 <= seconds <= 120 for seconds in waits) and len(set(waits)) > 1


async def test_mvp_054_the_plane_runs_the_purge_until_it_stops():
    plane = await start_service_event_plane(SERVICE, pool=None, strict=False, use_mock=True)
    task = plane.long_running_tasks()["retention_purger"]
    assert plane.background_tasks()["retention_purger"] is task and not task.done()
    await plane.stop()
    assert task.done()


async def test_mvp_054_a_disabled_plane_purges_nothing(monkeypatch):
    monkeypatch.setenv("EVENTS_ENABLED", "false")
    plane = await start_service_event_plane(SERVICE, pool=None, strict=False, use_mock=True)
    assert plane.background_tasks() == {} and plane._retention._task is None
