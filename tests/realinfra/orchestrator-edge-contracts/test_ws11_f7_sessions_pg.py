"""WS-11.F7 on a real database: which session a turn begins and ends, and what reaches the outbox for analytics."""
from __future__ import annotations

import asyncio
import time
from urllib.parse import unquote, urlparse
from uuid import UUID, uuid4

import pytest
import pytest_asyncio
from pydantic import SecretStr

from services.orchestrator_service.src import api
from services.orchestrator_service.src import events as orchestrator_events
from services.orchestrator_service.src.events import EventBus, EventFactory, session_uuid
from services.orchestrator_service.src.infrastructure.event_bridge import KafkaEventBridge
from services.orchestrator_service.src.infrastructure.thread_registry import (
    EndedSession,
    PostgresThreadRegistry,
    TurnNote,
)
from services.orchestrator_service.src.langgraph.graph_builder import TurnResult
from solace_common.request_context import acting_as_user
from solace_events.config import KafkaSettings
from solace_events.service_plane import erase_user_events, shutdown_service_event_plane
from solace_infrastructure.database.connection_manager import ConnectionPoolManager
from solace_infrastructure.postgres import PostgresSettings

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]
POOL = "orchestrator_sessions_test"


@pytest_asyncio.fixture(loop_scope="session")
async def registry(pg_migrated):
    u = urlparse(pg_migrated.dsn_app)
    await ConnectionPoolManager.register_pool(POOL, PostgresSettings(
        host=u.hostname, port=u.port, database=u.path.lstrip("/"), user=unquote(u.username),
        password=SecretStr(unquote(u.password)), ssl_mode="disable"))
    yield PostgresThreadRegistry(pool_name=POOL)
    await ConnectionPoolManager.close_pool(POOL)


async def _bound(registry, user, *sessions):
    threads = [str(uuid4()) for _ in sessions]
    for thread, session in zip(threads, sessions, strict=True):
        await registry.bind_or_verify(thread_id=thread, user_id=user, session_id=session, channel="rest")
    return threads


async def test_ws_11_f7_the_first_turn_of_a_session_begins_it_and_ends_the_one_before(registry):
    user, other = str(uuid4()), str(uuid4())
    one, same, two, three = await _bound(registry, user, "s-1", "s-1", "s-2", "s-3")
    [theirs] = await _bound(registry, other, "s-1")
    notes = [await registry.record_turn(thread, user, uuid4()) for thread in (one, one, same, two, one, two, three)]
    assert [(note.session_id, note.session_number, note.ended and note.ended.session_id) for note in notes] == [
        ("s-1", 1, None), ("s-1", None, None), ("s-1", None, None), ("s-2", 2, "s-1"), ("s-1", None, None),
        ("s-2", None, None), ("s-3", 3, "s-2")]
    assert await registry.record_turn(theirs, user, uuid4()) is None  # row level security: it is nobody's for this user
    assert await registry.record_turn(theirs, other, uuid4()) == TurnNote("s-1", "rest", 1, None)
    assert await registry.record_turn(str(uuid4()), user, uuid4()) is None


async def test_ws_11_f7_a_session_is_as_long_as_from_its_first_turn_to_its_last(registry, pg_migrated):
    """The thread was made an hour before anything was said, and the person comes back a day later."""
    user = str(uuid4())
    one, two = await _bound(registry, user, "s-1", "s-2")
    ago = "UPDATE orchestrator_threads SET {} WHERE thread_id = $1"
    await pg_migrated.superuser_fetch(ago.format("created_at = now() - interval '25 hours'"), one)
    await registry.record_turn(one, user, uuid4(), took_seconds=4.0)
    [first] = await pg_migrated.superuser_fetch(
        "SELECT extract(epoch FROM last_turn_at - created_at)::float8 AS s FROM orchestrator_threads WHERE thread_id = $1", one)
    assert first["s"] == pytest.approx(4.0, abs=0.5)
    await pg_migrated.superuser_fetch(ago.format(
        "created_at = now() - interval '24 hours 10 minutes', last_turn_at = now() - interval '24 hours'"), one)
    note = await registry.record_turn(two, user, uuid4())
    assert note.ended == EndedSession("s-1", 600)


async def test_ws_11_f7_sessions_that_begin_at_once_are_each_begun_and_ended_once(registry):
    """A slow turn that is noted after a quick one came in before it, and still ends the quick one."""
    user = str(uuid4())
    threads = await _bound(registry, user, *(f"s-{n}" for n in range(12)))
    notes = await asyncio.gather(*(
        registry.record_turn(thread, user, uuid4(), took_seconds=float(n % 4) * 5) for n, thread in enumerate(threads)))
    assert sorted(note.session_number for note in notes) == list(range(1, 13))
    ended = [note.ended.session_id for note in notes if note.ended]
    assert len(ended) == len(set(ended)) == 11
    [last] = await _bound(registry, user, "last")
    note = await registry.record_turn(last, user, uuid4())
    assert {*ended, note.ended.session_id} == {f"s-{n}" for n in range(12)} and note.session_number == 13


async def test_ws_11_f7_two_first_turns_of_one_session_begin_it_once(registry):
    user = str(uuid4())
    threads = await _bound(registry, user, *["s-1"] * 6)
    notes = await asyncio.gather(*(registry.record_turn(thread, user, uuid4()) for thread in threads))
    assert [note.session_number for note in notes if note.session_number] == [1]
    assert not [note for note in notes if note.ended]


class _Builder:
    async def run_turn(self, **kw):
        return TurnResult(response_text="synthetic reply", crisis=None, degraded=[], agents=[], turn_id=kw["turn_id"],
                          safety_flags={}, crisis_watch_until=None)


async def test_ws_11_f7_the_events_are_in_the_outbox_while_kafka_is_down(registry, pg_migrated, monkeypatch):
    bus, user = EventBus(), str(uuid4())
    monkeypatch.setattr(orchestrator_events, "_event_bus", bus)
    bridge = KafkaEventBridge(event_bus=bus, postgres_pool=pg_migrated.app_pool,
                              kafka_settings=KafkaSettings(bootstrap_servers="127.0.0.1:1"))
    await bridge.start()
    try:
        turns = []
        for session in ("s-1", "s-2"):
            [thread] = await _bound(registry, user, session)
            place, turn_id, began = api._Place(thread, session, True), uuid4(), time.monotonic()
            await api._run_turn(_Builder(), registry, user, place, "a synthetic zebra", turn_id, "rest", api._now(), locale=None)
            assert time.monotonic() - began < 0.5
            await api.finish_usage_events()
            turns.append(turn_id)
        rows = await pg_migrated.superuser_fetch(
            "SELECT event_type, event_payload::text AS payload, source_service FROM event_outbox "
            "WHERE aggregate_id = $1 ORDER BY created_at", UUID(user))
    finally:
        await bridge.stop()
        await shutdown_service_event_plane("orchestrator-service")
    assert [row["event_type"] for row in rows] == [
        "session.started", "session.response.generated", "session.ended", "session.started", "session.response.generated"]
    assert {row["source_service"] for row in rows} == {"orchestrator-service"}
    text = " ".join(row["payload"] for row in rows)
    assert "zebra" not in text and "synthetic reply" not in text and str(session_uuid("s-1")) in rows[2]["payload"]
    assert str(turns[1]) in rows[2]["payload"]


async def test_ws_11_f7_an_event_on_its_way_during_an_erasure_does_not_stay_in_the_outbox(pg_migrated, monkeypatch):
    bus, gone, stays = EventBus(), uuid4(), uuid4()
    monkeypatch.setattr(orchestrator_events, "_event_bus", bus)
    bridge = KafkaEventBridge(event_bus=bus, postgres_pool=pg_migrated.app_pool,
                              kafka_settings=KafkaSettings(bootstrap_servers="127.0.0.1:1"))
    await bridge.start()
    under_way, may_go = asyncio.Event(), asyncio.Event()
    publish, stored = api._usage_events._publish, []

    async def slow(event):
        under_way.set()
        await may_go.wait()
        await publish(event)
        stored.extend(await pg_migrated.superuser_fetch(
            "SELECT 1 FROM event_outbox WHERE aggregate_id = $1", event.user_id))
    monkeypatch.setattr(api._usage_events, "_publish", slow)
    try:
        api._usage_events.add([EventFactory.message_processed(uuid4(), user, 1.0) for user in (gone, gone, stays)])
        await under_way.wait()
        assert api._usage_events.purge_user(gone) == 1
        with acting_as_user(gone):
            await erase_user_events(gone)
        may_go.set()
        await api.finish_usage_events()
        rows = await pg_migrated.superuser_fetch(
            "SELECT aggregate_id FROM event_outbox WHERE aggregate_id = ANY($1)", [gone, stays])
    finally:
        await bridge.stop()
        await shutdown_service_event_plane("orchestrator-service")
    assert len(stored) == 2  # it was there, and is gone again
    assert [row["aggregate_id"] for row in rows] == [stays]
