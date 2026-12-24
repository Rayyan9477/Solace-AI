"""MVP-054 (WS-06.11) on real PostgreSQL: the erasure of a user's event rows and the retention purge."""
from __future__ import annotations

import asyncio
from datetime import timedelta
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid4

import pytest
from structlog.testing import capture_logs

from solace_events import postgres_stores
from solace_events.dead_letter import DeadLetterGoneError, DeadLetterRecord
from solace_events.postgres_stores import (
    PostgresDLQStore,
    PostgresIdempotencyStore,
    PostgresOutboxStore,
)
from solace_events.publisher import OutboxRecord, OutboxStatus
from solace_events.retention import RetentionPurger
from solace_events.schemas import (
    CrisisDetectedEvent,
    CrisisLevel,
    EscalationTriggeredEvent,
    SessionStartedEvent,
    UserDeletedKafkaEvent,
)
from solace_events.service_plane import (
    ServiceEventPlane,
    erase_user_events,
    get_or_create_service_event_plane,
    shutdown_service_event_plane,
    start_service_event_plane,
)

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]


@pytest.fixture(autouse=True)
async def _no_plane_left():
    yield
    await shutdown_service_event_plane()


def _crisis(user_id: UUID | None = None) -> CrisisDetectedEvent:
    return CrisisDetectedEvent(user_id=user_id or uuid4(), session_id=uuid4(), crisis_level=CrisisLevel.CRITICAL,
                               trigger_indicators=["synthetic_indicator"], detection_layer=1,
                               confidence=Decimal("0.9"), escalation_action="page_on_call")


def _escalation(user_id: UUID) -> EscalationTriggeredEvent:
    return EscalationTriggeredEvent(user_id=user_id, escalation_reason="synthetic_reason", priority="CRITICAL")


def _session(user_id: UUID | None = None) -> SessionStartedEvent:
    return SessionStartedEvent(user_id=user_id or uuid4(), session_number=1)


def _row(event: Any, status: OutboxStatus = OutboxStatus.PENDING) -> OutboxRecord:
    return OutboxRecord.from_event(event).model_copy(update={"status": status})


def _dlq(event: Any, *, group: str, **fields: Any) -> DeadLetterRecord:
    values: dict[str, Any] = {
        "original_topic": "solace.safety", "dlq_topic": "solace.safety.dlq", "original_event": event.to_dict(),
        "event_type": event.event_type, "event_id": event.metadata.event_id, "user_id": event.user_id,
        "consumer_group": group, "error_message": "synthetic", "error_type": "RuntimeError", **fields}
    return DeadLetterRecord(**values)


def _names() -> tuple[str, str, str]:
    """A service, its outbox group and a consumer group, new for each test: the database is shared."""
    suffix = uuid4().hex[:6]
    return f"svc-054-{suffix}", f"outbox:svc-054-{suffix}", f"g-054-{suffix}"


async def _noop(event: Any) -> None: ...


def _idle_plane(pg: Any, service: str, group: str) -> ServiceEventPlane:
    """The plane of ``service``, registered and not started: nothing sends or redrives what a test stores."""
    plane = get_or_create_service_event_plane(service, pool=pg.app_pool, use_mock=True)
    plane.subscribe("solace.safety", ["safety.crisis.detected"], _noop, group_id=group)
    return plane


async def _outbox_ids(pg: Any, service: str) -> set[UUID]:
    return {r["id"] for r in await pg.superuser_fetch("SELECT id FROM event_outbox WHERE source_service = $1", service)}


async def _dlq_ids(pg: Any, *groups: str) -> set[UUID]:
    return {r["id"] for r in await pg.superuser_fetch(
        "SELECT id FROM event_dead_letter WHERE consumer_group = ANY($1::text[])", list(groups))}


async def _save_all(store: Any, *records: Any) -> None:
    for record in records:
        await store.save(record)


async def _backdate(pg: Any, table: str, column: str, record: Any, days: int) -> None:
    await pg.superuser_fetch(f"UPDATE {table} SET {column} = now() - $2::interval WHERE id = $1",  # noqa: S608
                             record.id, timedelta(days=days))


async def test_mvp_054_erase_user_events_removes_the_users_rows_only(pg_migrated):
    service, own_group, _ = _names()
    plane = await start_service_event_plane(service, pool=pg_migrated.app_pool, strict=False, use_mock=True)
    target, other = uuid4(), uuid4()
    for uid in (target, other):
        await plane.publish(_crisis(uid))
        await plane.publish(UserDeletedKafkaEvent(user_id=uid, reason="user_request"))
    async with asyncio.timeout(10):  # an unsent page would stay
        while await pg_migrated.superuser_fetch(
                "SELECT 1 FROM event_outbox WHERE source_service = $1 AND status <> 'PUBLISHED'", service):
            await asyncio.sleep(0.05)
    await PostgresDLQStore(pg_migrated.app_pool).save(_dlq(_crisis(target), group=own_group, resolved=True))

    assert await erase_user_events(target) == 2
    rows = await pg_migrated.superuser_fetch(
        "SELECT aggregate_id, event_type FROM event_outbox WHERE source_service = $1", service)
    assert sorted(r["event_type"] for r in rows if r["aggregate_id"] == target) == ["user.deleted"]
    assert sum(r["aggregate_id"] == other for r in rows) == 2
    assert await _dlq_ids(pg_migrated, own_group) == set()


@pytest.mark.parametrize("page", [_crisis, _escalation])
async def test_mvp_054_erasure_leaves_a_page_that_nobody_got_and_the_rows_of_others(pg_migrated, page):
    service, own_group, group = _names()
    _idle_plane(pg_migrated, service, group)
    foreign_service, foreign_group, _ = _names()
    outbox = PostgresOutboxStore(pg_migrated.app_pool, source_service=service)
    foreign, dlq = PostgresOutboxStore(pg_migrated.app_pool, source_service=foreign_service), PostgresDLQStore(pg_migrated.app_pool)
    user, other = uuid4(), uuid4()
    kept_rows = [_row(UserDeletedKafkaEvent(user_id=user)), _row(_session(other)), _row(page(other)),
                 *(_row(page(user), s) for s in OutboxStatus if s is not OutboxStatus.PUBLISHED)]
    gone_rows = [_row(page(user), OutboxStatus.PUBLISHED), *(_row(_session(user), s) for s in OutboxStatus)]
    kept_letters = [_dlq(page(user), group=group), _dlq(page(user), group=own_group),
                    _dlq(page(user), group=group, is_retriable=False),
                    _dlq(UserDeletedKafkaEvent(user_id=user), group=group), _dlq(_session(other), group=group),
                    _dlq(page(other), group=group)]
    gone_letters = [_dlq(page(user), group=group, resolved=True), _dlq(_session(user), group=own_group),
                    _dlq(_session(user), group=group, event_type=None)]
    foreign_rows = [_row(_session(user)), _row(page(user))]
    foreign_letters = [_dlq(_session(user), group=foreign_group), _dlq(page(user), group=foreign_group)]
    await _save_all(outbox, *kept_rows, *gone_rows)
    await _save_all(dlq, *kept_letters, *gone_letters, *foreign_letters)
    await _save_all(foreign, *foreign_rows)

    with capture_logs() as logs:
        assert await erase_user_events(user) == len(gone_rows) + len(gone_letters)
    assert [(e["log_level"], e["rows"]) for e in logs if e["event"] == "erasure_kept_unsent_crisis_rows"] == [
        ("warning", 3 + 3)]  # the unsent rows and the unresolved dead letters of this user's page
    assert await _outbox_ids(pg_migrated, service) == {r.id for r in kept_rows}
    assert await _dlq_ids(pg_migrated, group, own_group) == {r.id for r in kept_letters}
    assert await _outbox_ids(pg_migrated, foreign_service) == {r.id for r in foreign_rows}
    assert await _dlq_ids(pg_migrated, foreign_group) == {r.id for r in foreign_letters}
    assert await erase_user_events(user) == 0


async def test_mvp_054_a_failed_page_goes_together_with_its_resolved_dead_letter(pg_migrated):
    """Without its dead letter nothing would ever purge the FAILED row, and it holds the payload."""
    service, own_group, group = _names()
    _idle_plane(pg_migrated, service, group)
    outbox, dlq = PostgresOutboxStore(pg_migrated.app_pool, source_service=service), PostgresDLQStore(pg_migrated.app_pool)
    page = _crisis()
    letter = _dlq(page, group=own_group)
    await outbox.save(_row(page, OutboxStatus.FAILED))
    await dlq.save(letter)
    assert await erase_user_events(page.user_id) == 0
    await dlq.mark_resolved(letter.id, "requeued")
    assert await erase_user_events(page.user_id) == 2
    assert await _outbox_ids(pg_migrated, service) == set() == await _dlq_ids(pg_migrated, own_group)


@pytest.mark.parametrize("end", ["next erasure", "30 days"])
async def test_mvp_054_a_redriven_page_is_kept_until_the_next_erasure_or_30_days(pg_migrated, end):
    """The redrive only resolves a dead letter. The legal review (X-06) relies on these end dates."""
    service, own_group, group = _names()
    plane = _idle_plane(pg_migrated, service, group)
    outbox, dlq = PostgresOutboxStore(pg_migrated.app_pool, source_service=service), PostgresDLQStore(pg_migrated.app_pool)
    page, consumed = _crisis(), _crisis()
    failed, alone = _row(page, OutboxStatus.FAILED), _row(_crisis(page.user_id), OutboxStatus.FAILED)
    letters = [_dlq(page, group=own_group), _dlq(consumed.model_copy(update={"user_id": page.user_id}), group=group)]
    await _save_all(outbox, failed, alone)
    await _save_all(dlq, *letters)
    assert await erase_user_events(page.user_id) == 0

    stats = await plane._reaper.run_once()
    assert (stats.requeued, stats.redriven, stats.resolved) == (1, 1, 2)
    (sent_id,) = await _outbox_ids(pg_migrated, service) - {failed.id, alone.id}
    for letter in letters:
        stored = await dlq.get(letter.id)
        assert stored.resolved and stored.original_event == letter.original_event  # the whole payload is still there
        await _backdate(pg_migrated, "event_dead_letter", "resolved_at", letter, 29)
    await pg_migrated.superuser_fetch(
        "UPDATE event_outbox SET status = 'PUBLISHED', published_at = now() - interval '8 days' WHERE id = $1", sent_id)
    assert await RetentionPurger(plane).run_once() == {"outbox": 1, "dlq": 0, "processed_events": 0}
    assert await _outbox_ids(pg_migrated, service) == {failed.id, alone.id}  # 7 days are for the row that was sent
    assert await _dlq_ids(pg_migrated, group, own_group) == {letter.id for letter in letters}

    if end == "next erasure":
        assert await erase_user_events(page.user_id) == 3
    else:
        for letter in letters:
            await _backdate(pg_migrated, "event_dead_letter", "resolved_at", letter, 31)
        assert await RetentionPurger(plane).run_once() == {"outbox": 1, "dlq": 2, "processed_events": 0}
    assert await _dlq_ids(pg_migrated, group, own_group) == set()
    assert await _outbox_ids(pg_migrated, service) == {alone.id}  # a FAILED page without a dead letter has no end date


async def test_mvp_054_the_reaper_puts_back_no_event_whose_dead_letter_is_gone(pg_migrated):
    """It claims ten dead letters and works through them for minutes: an erasure can end while it holds one."""
    service, own_group, group = _names()
    plane = _idle_plane(pg_migrated, service, group)
    dlq, user = PostgresDLQStore(pg_migrated.app_pool), uuid4()
    held, resolved, page = (_dlq(e, group=own_group) for e in (_session(user), _session(), _crisis(user)))
    await _save_all(dlq, held, resolved, page)
    requeue = plane._reaper._outbox_requeue
    assert await erase_user_events(user) == 1
    await dlq.mark_resolved(resolved.id, "requeued")  # by the reaper of another replica
    for letter in (held, resolved):
        with pytest.raises(DeadLetterGoneError):
            await requeue(letter)
    assert await _outbox_ids(pg_migrated, service) == set()
    foreign = PostgresOutboxStore(pg_migrated.app_pool, source_service=f"{service}-x")
    with pytest.raises(DeadLetterGoneError):  # not a dead letter of that service
        await foreign.save(_row(_crisis(user)), dead_letter_id=page.id)
    await requeue(page)
    rows = await pg_migrated.superuser_fetch(
        "SELECT source_service, event_id, event_type, event_payload, aggregate_id, topic, partition_key, status,"
        " retry_count FROM event_outbox WHERE source_service LIKE $1 || '%'", service)
    assert len(rows) == 1
    row = dict(rows[0])
    assert row.pop("event_payload") == page.original_event
    assert row == {"source_service": service, "event_id": page.event_id, "event_type": page.event_type,
                   "aggregate_id": user, "topic": page.original_topic, "partition_key": str(user),
                   "status": "PENDING", "retry_count": 1}


async def test_mvp_054_a_requeue_waits_for_an_erasure_that_is_deleting_its_dead_letter(pg_migrated):
    service, own_group, group = _names()
    plane = _idle_plane(pg_migrated, service, group)
    letter = _dlq(_session(), group=own_group)
    await PostgresDLQStore(pg_migrated.app_pool).save(letter)
    async with pg_migrated.app_pool.acquire() as conn:
        async with conn.transaction():
            assert await conn.execute("DELETE FROM event_dead_letter WHERE id = $1", letter.id) == "DELETE 1"
            requeue = asyncio.create_task(plane._reaper._outbox_requeue(letter))
            done, _ = await asyncio.wait({requeue}, timeout=1)
            assert not done  # it reads nothing that the erasure has not committed yet
    with pytest.raises(DeadLetterGoneError):
        await asyncio.wait_for(requeue, 10)
    assert await _outbox_ids(pg_migrated, service) == set()


async def test_mvp_054_retention_purges_old_published_and_resolved_rows(pg_migrated, monkeypatch):
    monkeypatch.setattr(postgres_stores, "PURGE_BATCH_ROWS", 2)  # more old rows than one batch
    service, own_group, group = _names()
    plane = _idle_plane(pg_migrated, service, group)
    outbox, dlq = PostgresOutboxStore(pg_migrated.app_pool, source_service=service), PostgresDLQStore(pg_migrated.app_pool)
    foreign_service, foreign_group, _ = _names()
    foreign = PostgresOutboxStore(pg_migrated.app_pool, source_service=foreign_service)
    old_rows = [_row(_session(), OutboxStatus.PUBLISHED) for _ in range(5)]
    new_row, pending = _row(_session(), OutboxStatus.PUBLISHED), _row(_session())
    foreign_row = _row(_session(), OutboxStatus.PUBLISHED)
    await _save_all(outbox, *old_rows, new_row, pending)
    await foreign.save(foreign_row)
    for row, days in ((new_row, 6), (foreign_row, 8), *((r, 8) for r in old_rows)):
        await _backdate(pg_migrated, "event_outbox", "published_at", row, days)
    await _backdate(pg_migrated, "event_outbox", "created_at", pending, 30)
    old_letters = [_dlq(_session(), group=g, resolved=True) for g in (group, own_group, group)]
    new_letter, unresolved = _dlq(_session(), group=group, resolved=True), _dlq(_session(), group=group)
    foreign_letter = _dlq(_session(), group=foreign_group, resolved=True)
    await _save_all(dlq, *old_letters, new_letter, unresolved, foreign_letter)
    for letter, days in ((new_letter, 29), (foreign_letter, 31), *((r, 31) for r in old_letters)):
        await _backdate(pg_migrated, "event_dead_letter", "resolved_at", letter, days)
    await _backdate(pg_migrated, "event_dead_letter", "dlq_entry_at", unresolved, 100)
    ledger = PostgresIdempotencyStore(pg_migrated.app_pool)
    old_events, new_event = [uuid4() for _ in range(3)], uuid4()
    for event_id in (*old_events, new_event):
        await ledger.mark_processed(event_id, group)
        await ledger.mark_processed(event_id, foreign_group)
    await pg_migrated.superuser_fetch(
        "UPDATE processed_events SET processed_at = now() - interval '31 days' WHERE event_id = ANY($1::uuid[])", old_events)

    assert await RetentionPurger(plane).run_once() == {"outbox": 5, "dlq": 3, "processed_events": 3}
    assert await _outbox_ids(pg_migrated, service) == {new_row.id, pending.id}
    assert await _dlq_ids(pg_migrated, group, own_group) == {new_letter.id, unresolved.id}
    assert await _outbox_ids(pg_migrated, foreign_service) == {foreign_row.id}
    assert await _dlq_ids(pg_migrated, foreign_group) == {foreign_letter.id}
    assert [await ledger.was_processed(e, group) for e in (*old_events, new_event)] == [False, False, False, True]
    assert all([await ledger.was_processed(e, foreign_group) for e in old_events])
    assert await RetentionPurger(plane).run_once() == {"outbox": 0, "dlq": 0, "processed_events": 0}


async def test_mvp_054_a_failed_row_goes_with_its_old_dead_letter_and_one_without_is_reported(pg_migrated):
    service, own_group, group = _names()
    plane = _idle_plane(pg_migrated, service, group)
    outbox, dlq = PostgresOutboxStore(pg_migrated.app_pool, source_service=service), PostgresDLQStore(pg_migrated.app_pool)
    foreign_service, foreign_group, _ = _names()
    foreign = PostgresOutboxStore(pg_migrated.app_pool, source_service=foreign_service)
    rows, letters = [], []
    for days in (31, 29, None):  # since when the dead letter is resolved
        event = _session()
        rows.append(_row(event, OutboxStatus.FAILED))
        letters.append(_dlq(event, group=own_group, resolved=days is not None))
        await outbox.save(rows[-1])
        await dlq.save(letters[-1])
        if days is not None:
            await _backdate(pg_migrated, "event_dead_letter", "resolved_at", letters[-1], days)
    alone, foreign_failed = _row(_session(), OutboxStatus.FAILED), _row(_session(), OutboxStatus.FAILED)
    await outbox.save(alone)
    foreign_event = _session()
    foreign_old, foreign_letter = _row(foreign_event, OutboxStatus.FAILED), _dlq(foreign_event, group=foreign_group, resolved=True)
    await _save_all(foreign, foreign_failed, foreign_old)
    await dlq.save(foreign_letter)
    await _backdate(pg_migrated, "event_dead_letter", "resolved_at", foreign_letter, 31)

    with capture_logs() as logs:
        assert await RetentionPurger(plane).run_once() == {"outbox": 1, "dlq": 1, "processed_events": 0}
    assert await _outbox_ids(pg_migrated, service) == {rows[1].id, rows[2].id, alone.id}
    assert await _dlq_ids(pg_migrated, own_group) == {letters[1].id, letters[2].id}
    assert await _outbox_ids(pg_migrated, foreign_service) == {foreign_failed.id, foreign_old.id}
    assert [(e["log_level"], e["rows"]) for e in logs
            if e["event"] == "outbox_failed_rows_without_dead_letter"] == [("warning", 1)]


async def test_mvp_054_an_old_dead_letter_waits_for_its_failed_row(pg_migrated):
    """It can turn 30 days old between the two deletes of one run; the row would then stay for good."""
    service, own_group, _ = _names()
    outbox, dlq = PostgresOutboxStore(pg_migrated.app_pool, source_service=service), PostgresDLQStore(pg_migrated.app_pool)
    event = _session()
    letter = _dlq(event, group=own_group, resolved=True)
    await outbox.save(_row(event, OutboxStatus.FAILED))
    await dlq.save(letter)
    await _backdate(pg_migrated, "event_dead_letter", "resolved_at", letter, 31)
    month = timedelta(days=30)
    assert await dlq.purge_resolved([own_group], month) == 0
    assert await outbox.purge_failed(month) == 1
    assert await dlq.purge_resolved([own_group], month) == 1
