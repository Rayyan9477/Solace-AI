"""WS-14.F3 on Postgres: a repeat and its count commit together, and what was stored after an erasure goes with it."""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
import pytest_asyncio
import redis.asyncio as aioredis

from solace_common.request_context import acting_as_user
from solace_events.config import KafkaSettings
from solace_events.schemas import (
    ConsentChangedKafkaEvent,
    EventMetadata,
    UserDeletedKafkaEvent,
    UserErasureCompletedKafkaEvent,
)
from solace_events.service_plane import (
    erase_user_events,
    shutdown_service_event_plane,
    start_service_event_plane,
)

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]
DELAYS = (timedelta(hours=1), timedelta(hours=23))


@pytest_asyncio.fixture(loop_scope="session")
async def plane(cpm_default):
    yield await start_service_event_plane("user-service", pool=cpm_default, strict=False, use_mock=True)
    await shutdown_service_event_plane("user-service")


@pytest_asyncio.fixture(loop_scope="session")
async def svc(us, plane, superuser_conn):
    # A pass handles every due request of the database, so those of earlier tests are taken out of its way.
    await superuser_conn.execute("UPDATE erasure_requests SET repeat_count = 2")
    repo, svc_mod = us.mod("infrastructure.postgres_repository"), us.mod("domain.service")
    return svc_mod.UserService(
        user_repository=repo.PostgresUserRepository(), preferences_repository=repo.PostgresUserPreferencesRepository(),
        account_token_repository=repo.PostgresAccountTokenRepository(),
        erasure_request_repository=repo.PostgresErasureRequestRepository(), event_plane=plane,
        erase_events=erase_user_events,
        integration_settings=svc_mod.ServiceIntegrationSettings(notification_service_url="http://127.0.0.1:9"))


async def _erased(svc) -> tuple[UUID, UUID]:
    """The ids of a new account that was deleted just now, and of its erasure request."""
    created = await svc.create_user(email=f"r-{uuid4().hex[:8]}@test.invalid", password_hash="x", display_name="R")
    uid = created.user.user_id
    result = await svc.delete_user(uid, reason="admin_request")
    assert result.success is True
    return uid, result.erasure_request_id


async def _sent(conn, request_id) -> None:
    """Wait until the outbox poller has sent every user.deleted of the request."""
    async with asyncio.timeout(20):
        while await conn.fetchval(
                "SELECT count(*) FROM event_outbox AS e JOIN erasure_requests AS r ON r.user_id = e.aggregate_id "
                "WHERE r.id = $1 AND e.event_type = 'user.deleted' AND e.status <> 'PUBLISHED'", request_id):
            await asyncio.sleep(0.05)


async def _requested(conn, request_id, *, wait: bool = True, **ago: float) -> None:
    """Let time pass until the request is this old: it and the events that were sent for it move back together."""
    if wait:
        await _sent(conn, request_id)
    await conn.execute("""
        WITH request AS (SELECT id, user_id, requested_at - (now() - $2::interval) AS passed
                         FROM erasure_requests WHERE id = $1),
             moved AS (UPDATE event_outbox SET published_at = published_at - passed FROM request
                       WHERE aggregate_id = user_id AND event_type = 'user.deleted')
        UPDATE erasure_requests AS r SET requested_at = r.requested_at - passed FROM request WHERE r.id = request.id
    """, request_id, timedelta(**ago))


async def _request(conn, request_id) -> dict:
    return dict(await conn.fetchrow("SELECT * FROM erasure_requests WHERE id = $1", request_id))


async def _published(conn, uid) -> list[UserDeletedKafkaEvent]:
    rows = await conn.fetch("SELECT event_payload FROM event_outbox WHERE event_type = 'user.deleted' "
                            "AND aggregate_id = $1 AND source_service = 'user-service' ORDER BY created_at", uid)
    return [UserDeletedKafkaEvent.model_validate(row["event_payload"]) for row in rows]


async def test_ws14_f3_a_repeat_after_1_hour_and_after_23_hours_of_the_database_clock(svc, superuser_conn) -> None:
    uid, request_id = await _erased(svc)
    seen = []
    for minutes in (59, 61, 61, 23 * 60 - 1, 23 * 60 + 1, 23 * 60 + 1, 60 * 24 * 30):
        await _requested(superuser_conn, request_id, minutes=minutes)
        await svc.repeat_due_erasures(DELAYS)
        seen.append((len(await _published(superuser_conn, uid)),
                     (await _request(superuser_conn, request_id))["repeat_count"]))
    assert seen == [(1, 0), (2, 1), (2, 1), (2, 1), (3, 2), (3, 2), (3, 2)]
    events = await _published(superuser_conn, uid)
    assert {(e.user_id, e.reason, e.metadata.correlation_id) for e in events} == {(uid, "admin_request", request_id)}
    assert len({e.metadata.event_id for e in events}) == 3


async def test_ws14_f3_after_an_outage_the_overdue_repeats_come_an_hour_apart(svc, superuser_conn) -> None:
    uid, request_id = await _erased(svc)
    counts = []
    for hours in (72, 72.01, 72.98, 73.02, 73.03, 99):
        await _requested(superuser_conn, request_id, hours=hours)
        counts.append(await svc.repeat_due_erasures(DELAYS))
    assert counts == [1, 0, 0, 1, 0, 0]
    assert len(await _published(superuser_conn, uid)) == 3


async def test_ws14_f3_no_repeat_is_used_up_while_the_broker_is_down(svc, cpm_default, superuser_conn) -> None:
    """The repeats count from the time at which the other services could get the event."""
    await shutdown_service_event_plane("user-service")
    svc._event_plane = await start_service_event_plane(
        "user-service", pool=cpm_default, strict=False, kafka_settings=KafkaSettings(bootstrap_servers="127.0.0.1:9"))
    uid, request_id = await _erased(svc)
    counts = []
    for hours in (1.02, 23.02, 72):
        await _requested(superuser_conn, request_id, wait=False, hours=hours)
        counts.append(await svc.repeat_due_erasures(DELAYS))
    assert counts == [0, 0, 0] and len(await _published(superuser_conn, uid)) == 1
    assert (await _request(superuser_conn, request_id))["repeat_count"] == 0

    await shutdown_service_event_plane("user-service")
    svc._event_plane = await start_service_event_plane("user-service", pool=cpm_default, strict=False, use_mock=True)
    await superuser_conn.execute("UPDATE event_outbox SET next_retry_at = NULL WHERE aggregate_id = $1", uid)
    counts = []
    for hours in (72.01, 72.98, 73.02, 73.98, 74.05):
        await _requested(superuser_conn, request_id, hours=hours)
        counts.append(await svc.repeat_due_erasures(DELAYS))
    assert counts == [0, 0, 1, 0, 1] and len(await _published(superuser_conn, uid)) == 3


async def test_ws04_f6_only_open_requests_of_more_than_24_hours_are_not_confirmed(svc, superuser_conn) -> None:
    """By the clock of the database, the oldest first; a request that is complete is not among them."""
    await superuser_conn.execute("UPDATE erasure_requests SET status = 'complete', completed_at = now() WHERE status = 'fanout'")
    (_, older), (_, late), (_, young), (_, done) = [await _erased(svc) for _ in range(4)]
    for request_id, hours in ((older, 72), (late, 24.01), (young, 23.99), (done, 72)):
        await _requested(superuser_conn, request_id, hours=hours)
    await superuser_conn.execute("UPDATE erasure_requests SET status = 'complete', completed_at = now() WHERE id = $1", done)
    assert await svc._erasure_requests.unconfirmed(timedelta(hours=24)) == [older, late]


async def _set_event(conn, uid, state: str) -> None:
    """Put the user's sent user.deleted into another state. Its next try is later, so no poller or reaper changes it,
    except one "without a time", which is due at once."""
    status, days_ahead = state.split()[0], timedelta(days=2 if "2 days" in state else 0)
    if "without a time" in state:
        days_ahead = None
    await conn.execute(
        "UPDATE event_outbox SET status = $2::text, published_at = NULL, "
        "next_retry_at = now() + interval '4 minutes' + $3::interval, "
        "claimed_at = CASE WHEN $2::text = 'PUBLISHING' THEN now() END WHERE aggregate_id = $1", uid, status, days_ahead)
    if "dead letter" in state:
        resolved = "unresolved" not in state
        await conn.execute(
            "INSERT INTO event_dead_letter (id, consumer_group, original_topic, dlq_topic, original_event, event_type, "
            "event_id, user_id, error_message, error_type, next_retry_at, resolved, resolved_at) "
            "SELECT $2, 'outbox:user-service', topic, 'dlq', event_payload, event_type, event_id, aggregate_id, 'x', "
            "'x', now() + interval '1 hour' + $4::interval, $3, CASE WHEN $3 THEN now() END FROM event_outbox "
            "WHERE aggregate_id = $1", uid, uuid4(), resolved, days_ahead)


# After ten refused sends, some minutes, the row is FAILED; the reaper sends the event again from its dead letter. The
# next try is at most 30 s away for a row and 1 h for a dead letter: 2 days come from a service clock that was ahead.
@pytest.mark.parametrize(("state", "repeated"), [
    ("PENDING", 0), ("PUBLISHING", 0), ("FAILED with an unresolved dead letter", 0),
    ("FAILED with a resolved dead letter", 1), ("FAILED", 1),
    ("PENDING for 2 days", 1), ("FAILED with an unresolved dead letter for 2 days", 1)])
async def test_ws14_f3_a_repeat_waits_for_an_event_that_will_still_be_sent(
        svc, superuser_conn, state, repeated) -> None:
    uid, request_id = await _erased(svc)
    await _requested(superuser_conn, request_id, hours=72)
    await _set_event(superuser_conn, uid, state)
    assert await svc.repeat_due_erasures(DELAYS) == repeated
    assert (await _request(superuser_conn, request_id))["repeat_count"] == repeated


@pytest.mark.parametrize("ahead", [timedelta(hours=3), timedelta(days=2), timedelta(days=365)])
async def test_ws14_f3_a_service_clock_that_was_ahead_does_not_hold_the_repeats_up(svc, superuser_conn, ahead) -> None:
    """The service writes published_at by its own clock, and the clock is right again when the repeats are due."""
    uid, request_id = await _erased(svc)
    await _sent(superuser_conn, request_id)
    await superuser_conn.execute(
        "UPDATE event_outbox SET published_at = published_at + $2 WHERE aggregate_id = $1", uid, ahead)
    counts = []
    for hours in (0.98, 1.02, 1.1, 22.98, 23.02, 24):
        await _requested(superuser_conn, request_id, hours=hours)
        counts.append(await svc.repeat_due_erasures(DELAYS))
    assert counts == [0, 1, 0, 0, 1, 0] and len(await _published(superuser_conn, uid)) == 3


@pytest.mark.parametrize("state", ["PENDING", "FAILED with an unresolved dead letter", "PENDING without a time",
                                   "FAILED with an unresolved dead letter without a time", "just sent",
                                   "just sent by a clock 4 minutes ahead"])
async def test_ws14_f3_a_worker_that_read_the_request_earlier_does_not_send_the_next_repeat_at_once(
        us, svc, superuser_conn, state) -> None:
    """The count is right and the repeat was due when it was read, but not any more when it is recorded."""
    uid, request_id = await _erased(svc)
    await _requested(superuser_conn, request_id, hours=72)
    await shutdown_service_event_plane("user-service")  # so that nobody sends an event that is due at once
    repeat = us.mod("domain.erasure").ErasureRepeat(request_id, uid, "admin_request", 0)
    if state.startswith("just sent"):
        await superuser_conn.execute("UPDATE event_outbox SET published_at = now() + $2 WHERE aggregate_id = $1", uid,
                                     timedelta(minutes=4 if "ahead" in state else 0))
    else:
        await _set_event(superuser_conn, uid, state)
    published = []

    async def _publish(conn) -> None:
        published.append(conn)

    requests = us.mod("infrastructure.postgres_repository").PostgresErasureRequestRepository()
    assert await requests.record_repeat(repeat, gap=DELAYS[0], publish=_publish) is False
    assert published == [] and (await _request(superuser_conn, request_id))["repeat_count"] == 0


async def test_ws14_f3_only_the_events_of_this_user_and_service_hold_a_repeat_up(svc, superuser_conn) -> None:
    uid, request_id = await _erased(svc)
    await _requested(superuser_conn, request_id, minutes=61)
    for user_id, service, event_type in ((uuid4(), "user-service", "user.deleted"),
                                         (uid, "other-service", "user.deleted"),
                                         (uid, "user-service", "user.erasure.completed")):
        await superuser_conn.execute(
            "INSERT INTO event_outbox (id, source_service, event_id, event_type, event_payload, aggregate_id, topic, "
            "partition_key) VALUES ($1, $2, $1, $3, '{}'::jsonb, $4, 'solace.users', 'k')",
            uuid4(), service, event_type, user_id)
        await superuser_conn.execute(
            "INSERT INTO event_dead_letter (id, consumer_group, original_topic, dlq_topic, event_type, user_id, "
            "error_message, error_type, is_retriable) VALUES ($1, $2, 'solace.users', 'dlq', $3, $4, 'x', 'x', false)",
            uuid4(), "outbox:" + service, event_type, user_id)
    await superuser_conn.execute(  # a consumer's dead letter: the event was delivered
        "INSERT INTO event_dead_letter (id, consumer_group, original_topic, dlq_topic, event_type, user_id, "
        "error_message, error_type, is_retriable) VALUES ($1, 'solace-group-x', 'solace.users', 'dlq', 'user.deleted', "
        "$2, 'x', 'x', false)", uuid4(), uid)
    assert await svc.repeat_due_erasures(DELAYS) == 1


async def test_ws14_f3_a_crash_between_the_publish_and_the_commit_neither_loses_nor_doubles(
        svc, plane, superuser_conn, monkeypatch) -> None:
    uid, request_id = await _erased(svc)
    await _requested(superuser_conn, request_id, minutes=61)
    publish, stored = plane.publish, []

    async def _then_crash(event, *, conn=None):
        await publish(event, conn=conn)
        stored.append(await conn.fetchval("SELECT count(*) FROM event_outbox WHERE event_type = 'user.deleted' "
                                          "AND aggregate_id = $1", uid))
        raise RuntimeError("crash before the commit")

    with monkeypatch.context() as crash:
        crash.setattr(plane, "publish", _then_crash)
        assert await svc.repeat_due_erasures(DELAYS) == 0
    assert stored == [2] and len(await _published(superuser_conn, uid)) == 1
    assert (await _request(superuser_conn, request_id))["repeat_count"] == 0
    assert [await svc.repeat_due_erasures(DELAYS) for _ in range(2)] == [1, 0]
    assert len(await _published(superuser_conn, uid)) == 2


@pytest.mark.parametrize("first_worker", ["commits", "fails"])
async def test_ws14_f3_of_two_workers_one_publishes_the_repeat(
        svc, plane, superuser_conn, monkeypatch, first_worker) -> None:
    """The second one waits for the first, and takes over only when that failed."""
    uid, request_id = await _erased(svc)
    await _requested(superuser_conn, request_id, minutes=61)
    publish, second = plane.publish, []

    async def _publish(event, *, conn=None):
        if second:
            return await publish(event, conn=conn)
        second.append(asyncio.create_task(svc.repeat_due_erasures(DELAYS)))
        done, _ = await asyncio.wait(second, timeout=1.5)
        assert not done
        if first_worker == "fails":
            raise RuntimeError("the first worker stops here")
        return await publish(event, conn=conn)

    monkeypatch.setattr(plane, "publish", _publish)
    first = await svc.repeat_due_erasures(DELAYS)
    counts = (first, await asyncio.wait_for(second[0], 10))
    assert counts == ((1, 0) if first_worker == "commits" else (0, 1))
    assert len(await _published(superuser_conn, uid)) == 2
    assert (await _request(superuser_conn, request_id))["repeat_count"] == 1


async def test_ws14_f3_late_rows_of_this_service_go_with_the_repeat(
        svc, plane, cpm_default, superuser_conn, seed_user) -> None:
    (uid, request_id), other = await _erased(svc), await seed_user()
    await _requested(superuser_conn, request_id, minutes=61)
    for user_id in (uid, other):
        await superuser_conn.execute(
            "INSERT INTO user_preferences (id, user_id, created_at, updated_at) VALUES ($1, $2, now(), now())",
            uuid4(), user_id)
        await superuser_conn.execute(
            "INSERT INTO account_tokens (token_hash, user_id, purpose, created_at, expires_at) "
            "VALUES ($1, $2, 'email_verification', now(), now() + interval '1 hour')", uuid4().hex * 2, user_id)
        await plane.publish(ConsentChangedKafkaEvent(user_id=user_id, consent_type="research", action="granted",
                                                     metadata=EventMetadata(source_service="user-service")))
    # The delete runs as a role that row level security binds: as nobody, or as another user, it would remove 0 rows.
    assert await superuser_conn.fetchval("SELECT relforcerowsecurity FROM pg_class WHERE relname = 'user_preferences'")
    async with cpm_default.acquire() as conn:
        assert await conn.fetchval("SELECT count(*) FROM user_preferences WHERE user_id = $1", uid) == 0

    async def _rows(user_id) -> list[int]:
        return [await superuser_conn.fetchval(query, user_id) for query in (
            "SELECT count(*) FROM user_preferences WHERE user_id = $1",
            "SELECT count(*) FROM account_tokens WHERE user_id = $1",
            "SELECT count(*) FROM event_outbox WHERE aggregate_id = $1 AND event_type = 'user.consent_changed'")]

    assert await _rows(uid) == await _rows(other) == [1, 1, 1]
    assert await svc.repeat_due_erasures(DELAYS) == 1
    assert (await _rows(uid), await _rows(other)) == ([0, 0, 0], [1, 1, 1])


async def test_ws14_f3_a_repeat_and_its_reports_leave_the_tracker_as_it_was(us, svc, superuser_conn) -> None:
    uid, request_id = await _erased(svc)
    services = us.mod("domain.erasure").EXPECTED_ERASURE_SERVICES

    async def _report(rows: int) -> None:
        for name in services:
            await svc.handle_erasure_completed(UserErasureCompletedKafkaEvent(
                user_id=uid, service_name=name, erasure_request_id=request_id, stores={"rows": rows},
                completed_at=datetime.now(UTC)))

    await _report(1)
    await _requested(superuser_conn, request_id, minutes=61)
    closed, row = await svc.get_erasure_status(request_id), await _request(superuser_conn, request_id)
    assert closed.status == "complete"
    assert await svc.repeat_due_erasures(DELAYS) == 1
    await _report(9)
    assert await svc.get_erasure_status(request_id) == closed
    assert await _request(superuser_conn, request_id) == row | {"repeat_count": 1}


async def test_ws14_f3_only_a_request_that_finished_before_the_repeats_existed_is_left_alone(
        us, svc, superuser_conn) -> None:
    since = us.mod("domain.erasure").REPEATS_EXIST_SINCE
    waiting, old, at_the_limit = [await _erased(svc) for _ in range(3)]
    for (_, request_id), completed_at in ((waiting, None), (old, since - timedelta(seconds=1)), (at_the_limit, since)):
        await _requested(superuser_conn, request_id, minutes=61)
        await superuser_conn.execute(
            "UPDATE erasure_requests SET requested_at = $2, completed_at = $3, status = $4 WHERE id = $1", request_id,
            since - timedelta(days=9), completed_at, "complete" if completed_at else "fanout")
    assert await svc.repeat_due_erasures(DELAYS) == 2
    assert [len(await _published(superuser_conn, uid)) for uid, _ in (waiting, old, at_the_limit)] == [2, 1, 2]


# --- One other service, with its own handler ---


@pytest_asyncio.fixture(loop_scope="session")
async def memory(cpm_default, phi_codec, redis_url, monkeypatch):
    """The memory-service on the same Postgres and a real Redis."""
    from services.memory_service.src import main as memory_main

    monkeypatch.delenv("WEAVIATE_ENABLED", raising=False)
    client = aioredis.from_url(redis_url, decode_responses=True)
    try:
        service = memory_main.build_memory_service(
            SimpleNamespace(pg_pool=object(), redis=client, phi_codec=phi_codec, event_plane=None), memory_main.SETTINGS)
        await service._redis.initialize()  # as its lifespan does
        await service.initialize()
        yield service
    finally:
        await client.aclose()


async def _deliver_to_memory(memory, pool, monkeypatch, *events) -> None:
    """Hand the events to the handler that memory-service registers, on an event plane of its own."""
    from services.memory_service.src import main as memory_main

    handlers = []
    plane = await start_service_event_plane("memory-service", pool=pool, strict=False, use_mock=True)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(plane, "subscribe", lambda topic, types, handler, **_: handlers.append(handler))
            memory_main.register_memory_erasure(plane, memory)
        for event in events:
            await handlers[0](event)
    finally:
        await shutdown_service_event_plane("memory-service")


async def test_ws14_f3_a_turn_that_memory_stored_after_the_erasure_is_gone_after_the_repeat(
        svc, cpm_default, memory, superuser_conn, monkeypatch) -> None:
    uid, request_id = await _erased(svc)
    await _requested(superuser_conn, request_id, minutes=61)

    async def _stored() -> int:
        return await superuser_conn.fetchval("SELECT count(*) FROM memory_records WHERE user_id = $1", uid)

    async def _keys() -> list[str]:
        return [key async for key in memory._redis._client.scan_iter(match=f"*{uid}*")]

    # The repeat is made first, because a process has one event plane; it is delivered last.
    assert await svc.repeat_due_erasures(DELAYS) == 1
    first, repeat = await _published(superuser_conn, uid)
    await shutdown_service_event_plane("user-service")

    await _deliver_to_memory(memory, cpm_default, monkeypatch, first)
    with acting_as_user(uid):  # the chat turn that was still running
        session = await memory.start_session(uid, "therapy", {})
        await memory.add_message(user_id=uid, session_id=session.session_id, role="user",
                                 content="synthetic late turn", emotion_detected=None, importance_override=None,
                                 metadata={})
    assert await _stored() > 0 and await _keys() != []
    await _deliver_to_memory(memory, cpm_default, monkeypatch, repeat)
    assert await _stored() == 0 and await _keys() == []
    reports = await superuser_conn.fetch(
        "SELECT event_payload FROM event_outbox WHERE event_type = 'user.erasure.completed' AND aggregate_id = $1", uid)
    assert {row["event_payload"]["erasure_request_id"] for row in reports} == {str(request_id)} and len(reports) == 2
