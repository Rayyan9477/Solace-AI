"""WS-11.F7: the orchestrator tells analytics that a session began and ended, and that a reply was made."""
from __future__ import annotations

import asyncio
import json
import time
from collections import deque
from uuid import UUID, uuid4

import httpx
import pytest
from structlog.testing import capture_logs

from services.orchestrator_service.src import api, events
from services.orchestrator_service.src import main as orchestrator_main
from services.orchestrator_service.src.events import (
    EventBus,
    EventFactory,
    UsageEvents,
    session_uuid,
    to_kafka_event,
)
from services.orchestrator_service.src.infrastructure.thread_registry import (
    EndedSession,
    InMemoryThreadRegistry,
    TurnNote,
)
from services.orchestrator_service.src.langgraph import crisis_screen as cs
from services.orchestrator_service.tests.test_mvp_070_thread_ownership import SlowRegistry
from services.orchestrator_service.tests.ws_wire import (
    CALM_TEXT,
    CRISIS_TEXT,
    USER,
    FakeBuilder,
    Wire,
    chat,
    make_app,
)
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user

BASE = "/api/v1/orchestrator"
FIRST = "11111111-0000-4000-8000-000000000001"
SECOND = "22222222-0000-4000-8000-000000000002"
THIRD = "33333333-0000-4000-8000-000000000003"

pytestmark = pytest.mark.timeout(60, func_only=True)


@pytest.fixture(scope="module", autouse=True)
def warm_lexicon():
    cs.warm_up()


@pytest.fixture
def bus(monkeypatch):
    fresh = EventBus()
    monkeypatch.setattr(events, "_event_bus", fresh)
    # Of this event loop: other tests of the same process leave theirs behind.
    monkeypatch.setattr(api, "_usage_notes", set())
    monkeypatch.setattr(api._usage_events, "_waiting", deque())
    monkeypatch.setattr(api._usage_events, "_erased", deque())
    monkeypatch.setattr(api._usage_events, "_sender", None)
    return fresh


@pytest.fixture
def sent(bus):
    """What the bridge would give to the outbox."""
    found = []

    async def capture(event):
        found.append(to_kafka_event(event))
    bus.subscribe_all(capture)
    return found


def _client(registry=None, builder=None):
    app = make_app(builder or FakeBuilder(), registry)
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(user_id=USER, token_type=TokenType.ACCESS)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://edge")


async def _say(client, thread, message=CALM_TEXT, **more):
    answer = await client.post(f"{BASE}/chat", json={"message": message, "thread_id": thread, **more})
    await api.finish_usage_events()
    return answer.json()


def _types(sent):
    return [event.event_type for event in sent]


# --- which session a turn begins and which it ends -------------------------------------------------------------------


async def _bind(registry, thread, session):
    await registry.bind_or_verify(thread_id=thread, user_id=USER, session_id=session, channel="rest")


async def test_ws_11_f7_the_first_turn_of_a_session_begins_it_and_ends_the_one_before():
    """The rule of the memory service: nothing ends a session but the first turn of the user's next one."""
    registry = InMemoryThreadRegistry()
    for thread, session in ((FIRST, "s-1"), (SECOND, "s-2"), (THIRD, "s-3")):
        await _bind(registry, thread, session)
    notes = [await registry.record_turn(thread, USER, uuid4()) for thread in (FIRST, FIRST, SECOND, FIRST, SECOND, THIRD)]
    assert [(note.session_id, note.session_number, note.ended and note.ended.session_id) for note in notes] == [
        ("s-1", 1, None), ("s-1", None, None), ("s-2", 2, "s-1"),
        ("s-1", None, None),  # taken up again: it has ended once, and is no new session
        ("s-2", None, None), ("s-3", 3, "s-2")]
    assert {note.channel for note in notes} == {"rest"}


async def test_ws_11_f7_two_threads_of_one_session_are_one_session():
    registry = InMemoryThreadRegistry()
    for thread in (FIRST, SECOND):
        await _bind(registry, thread, "s-1")
    notes = [await registry.record_turn(thread, USER, uuid4()) for thread in (FIRST, SECOND)]
    assert [note.session_number for note in notes] == [1, None] and notes[1].ended is None


async def test_ws_11_f7_a_session_is_as_long_as_from_its_first_turn_to_its_last(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr("services.orchestrator_service.src.infrastructure.thread_registry.monotonic", lambda: now[0])
    registry = InMemoryThreadRegistry()
    await _bind(registry, FIRST, "s-1")
    now[0] += 500  # the thread was made, and nothing was said
    await registry.record_turn(FIRST, USER, uuid4(), took_seconds=4.0)
    now[0] += 600
    await registry.record_turn(FIRST, USER, uuid4(), took_seconds=2.0)
    now[0] += 86_400  # the person comes back the next day
    await _bind(registry, SECOND, "s-2")
    note = await registry.record_turn(SECOND, USER, uuid4())
    assert note.ended == EndedSession("s-1", 604)


async def test_ws_11_f7_a_thread_of_nobody_or_of_another_user_is_no_session():
    registry = InMemoryThreadRegistry()
    assert await registry.record_turn(FIRST, USER, uuid4()) is None
    await _bind(registry, FIRST, "s-1")
    assert await registry.record_turn(FIRST, str(uuid4()), uuid4()) is None
    await registry.delete_user_threads(USER)
    await _bind(registry, SECOND, "s-2")
    assert (await registry.record_turn(SECOND, USER, uuid4())) == TurnNote("s-2", "rest", 1, None)  # nothing is left


# --- what is sent ----------------------------------------------------------------------------------------------------


async def test_ws_11_f7_a_chat_sends_its_beginning_its_replies_and_its_end(sent):
    async with _client() as client:
        first = await _say(client, FIRST, session_id="s-1")
        await _say(client, FIRST)
        await _say(client, SECOND, session_id="s-2")
    assert _types(sent) == ["session.started", "session.response.generated", "session.response.generated",
                            "session.ended", "session.started", "session.response.generated"]
    began, reply, _, ended, second, _ = sent
    assert {str(event.user_id) for event in sent} == {USER}
    assert began.session_id == ended.session_id == reply.session_id == session_uuid("s-1")
    assert (began.session_number, began.channel, second.session_number) == (1, "rest", 2)
    assert began.metadata.correlation_id == reply.metadata.correlation_id == UUID(first["turn_id"])
    assert reply.response_length == len(first["response"]) and 0 <= reply.generation_time_ms < 5000
    assert (ended.end_reason, ended.message_count) == ("system", None) and 0 <= ended.duration_seconds < 5
    assert reply.tokens_used is None  # nobody has counted them: a 0 would be a figure


async def test_ws_11_f7_a_socket_sends_the_same(sent, monkeypatch):
    from services.orchestrator_service.tests.ws_wire import accepted
    from solace_security import middleware

    class Manager:
        async def validate_access_token_async(self, token):
            return accepted()
    monkeypatch.setattr(middleware, "_get_jwt_manager", Manager)
    wire = Wire(make_app(FakeBuilder()))
    await wire.hear()
    for _ in range(2):
        wire.say(chat(CALM_TEXT))
        await wire.hear()
    wire.leave()
    await wire.ended()
    await api.finish_usage_events()
    assert _types(sent) == ["session.started", "session.response.generated", "session.response.generated"]
    assert (sent[0].channel, sent[0].session_id) == ("ws", session_uuid("s1"))


async def test_ws_11_f7_the_events_hold_no_word_of_the_message_or_the_reply(sent):
    async with _client() as client:
        for thread in (FIRST, SECOND):
            await _say(client, thread, "a synthetic zebra message", session_id="the zebra label")
    text = json.dumps([event.to_dict() for event in sent])
    assert sent and "zebra" not in text and '"ok"' not in text


async def test_ws_11_f7_a_batch_of_new_threads_begins_each_session_once(sent):
    async with _client() as client:
        await client.post(f"{BASE}/batch", json=[{"message": CALM_TEXT} for _ in range(5)])
        await api.finish_usage_events()
    counts = {kind: _types(sent).count(kind) for kind in set(_types(sent))}
    assert counts == {"session.started": 5, "session.response.generated": 5, "session.ended": 4}
    assert sorted(event.session_number for event in sent if event.event_type == "session.started") == [1, 2, 3, 4, 5]


async def test_ws_11_f7_a_failed_turn_and_an_unknown_thread_send_nothing(sent):
    class Broken(FakeBuilder):
        async def run_turn(self, **kw):
            raise RuntimeError("synthetic")
    async with _client(builder=Broken()) as client:
        await _say(client, FIRST)
    async with _client(SlowRegistry(0, exc=ConnectionError("down"))) as client:
        assert (await _say(client, FIRST))["response"] == "ok"
    assert sent == []


async def test_ws_11_f7_a_turn_on_a_stand_in_thread_counts_too(sent):
    registry = SlowRegistry(0.4)
    async with _client(registry) as client:
        answer = await client.post(f"{BASE}/chat", json={"message": CRISIS_TEXT, "thread_id": FIRST, "session_id": "s-1"})
        assert answer.json()["thread_id"] != FIRST
        await api.finish_usage_events()
    assert _types(sent) == ["session.started", "session.response.generated"]


# --- it never costs a reply ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("text", [CALM_TEXT, CRISIS_TEXT], ids=["calm", "crisis"])
async def test_ws_11_f7_no_reply_waits_for_the_outbox_or_the_registry(bus, monkeypatch, text):
    never = asyncio.Event()

    async def hangs(event):
        await never.wait()
    bus.subscribe_all(hangs)
    monkeypatch.setattr(api, "USAGE_STOP_SECONDS", 0.05)

    class SlowNote(InMemoryThreadRegistry):
        async def record_turn(self, *args, **kw):
            await asyncio.sleep(0 if fast else 60)
            return await super().record_turn(*args, **kw)
    for fast in (True, False):
        async with _client(SlowNote()) as client:
            started = time.monotonic()
            for _ in range(3):
                answer = (await client.post(f"{BASE}/chat", json={"message": text, "thread_id": FIRST})).json()
                assert answer["response"] == "ok" and (answer["crisis"] is not None) is (text == CRISIS_TEXT)
            assert time.monotonic() - started < 2
        await api.finish_usage_events()
        for task in [*api._registry_calls, *api._usage_notes]:
            task.cancel()


async def test_ws_11_f7_a_lost_event_is_logged_without_its_ids_text_and_costs_nothing(bus):
    async def broken(event):
        raise RuntimeError("quotes a person")
    bus.subscribe_all(broken)
    with capture_logs() as logs:
        async with _client() as client:
            assert (await _say(client, FIRST))["response"] == "ok"
    assert "quotes a person" not in str(logs)


# --- the queue -------------------------------------------------------------------------------------------------------


def _reply(user=None):
    return EventFactory.message_processed(uuid4(), user or uuid4(), 1.0)


async def _no_rows(user):
    return 0


async def test_ws_11_f7_one_event_at_a_time_takes_a_connection_and_the_rest_is_bounded():
    """The pages of a crisis use the same database: these events never take more than one connection of the pool."""
    running, most, done, go = 0, 0, [], asyncio.Event()

    async def publish(event):
        nonlocal running, most
        running, most = running + 1, max(most, running + 1)
        await go.wait()
        running -= 1
        done.append(event)
    usage = UsageEvents(publish, _no_rows, limit=3)
    made = [_reply() for _ in range(6)]
    with capture_logs() as logs:
        usage.add(made[:1])
        await asyncio.sleep(0)  # it is taken out of the queue
        await asyncio.sleep(0)
        usage.add(made[1:])
    go.set()
    await usage.finish(5)
    assert most == 1 and done == made[:4]
    [lost] = [line for line in logs if line["event"] == "orchestrator_usage_events_dropped"]
    assert lost["count"] == 2 and lost["log_level"] == "warning"


async def test_ws_11_f7_an_event_that_hangs_is_given_up_and_the_next_one_goes(monkeypatch):
    monkeypatch.setattr(events, "USAGE_PUBLISH_SECONDS", 0.05)
    seen = []

    async def publish(event):
        seen.append(event)
        if len(seen) == 1:
            await asyncio.sleep(60)
    usage = UsageEvents(publish, _no_rows)
    made = [_reply(), _reply()]
    usage.add(made)
    await usage.finish(5)
    assert seen == made


async def test_ws_11_f7_each_event_acts_as_its_own_user():
    from solace_common.request_context import acting_as_user, get_current_user_id
    acted = []

    async def publish(event):
        acted.append((get_current_user_id(), str(event.user_id)))
    usage = UsageEvents(publish, _no_rows)
    with acting_as_user(uuid4()):
        usage.add([_reply(), _reply()])
        await usage.finish(5)
    assert len(acted) == 2 and all(actor == user for actor, user in acted)


async def test_ws_11_f7_an_erasure_forgets_the_waiting_events_and_the_history(bus, sent):
    gone, stays = uuid4(), uuid4()
    for user in (gone, stays):
        await bus.publish(_reply(user))
    go = asyncio.Event()
    out = []

    async def publish(event):
        await go.wait()
        out.append(event.user_id)
    usage = UsageEvents(publish, _no_rows)
    usage.add([_reply(stays), _reply(gone), _reply(stays)])
    assert usage.purge_user(gone) == 1 and bus.purge_user(gone) == 1
    go.set()
    await usage.finish(5)
    assert out == [stays, stays] and [event.user_id for event in bus.get_history()] == [stays]
    usage.add([_reply(gone), _reply(stays)])  # a turn that ended after the erasure
    await usage.finish(5)
    assert out == [stays, stays, stays]


async def test_ws_11_f7_the_erasure_of_an_account_purges_them(bus, monkeypatch):
    from types import SimpleNamespace
    gone = uuid4()
    await bus.publish(_reply(gone))
    purged = []
    monkeypatch.setattr(orchestrator_main._usage_events, "purge_user", lambda user: purged.append(user) or 0)
    await orchestrator_main._purge_user(SimpleNamespace(state=SimpleNamespace(replay_buffer=None)), None, gone)
    assert purged == [gone] and bus.get_history() == []


@pytest.fixture
def erasure(monkeypatch):
    """The erasure as the service registers it, on a list in the place of its event rows: ``run(user, close_sockets)``."""
    from types import SimpleNamespace

    from solace_infrastructure.gdpr import consumer

    rows = []

    async def erase_rows(user, **_):
        gone = rows.count(user)
        rows[:] = [row for row in rows if row != user]
        await asyncio.sleep(0.12)  # it goes on to count what is left
        return gone

    async def no_checkpoints(user):
        return 0

    async def run(user, close_sockets=None):
        graph = asyncio.get_running_loop().create_future()
        graph.set_result(SimpleNamespace(delete_user_checkpoints=no_checkpoints))
        parts = {}
        monkeypatch.setattr(orchestrator_main, "register_user_erasure_consumer", lambda plane, **kw: parts.update(kw))
        app = SimpleNamespace(state=SimpleNamespace(thread_registry=InMemoryThreadRegistry(), replay_buffer=None))
        orchestrator_main._register_erasure(SimpleNamespace(event_plane=SimpleNamespace(long_running_tasks=dict)), app, graph,
                                            close_sockets=close_sockets)
        budget = consumer._NotingBudget(20.0, [*parts["erasure"].store_names, consumer.EVENT_TABLES, consumer.CACHES])
        _, failed = await consumer._erase_all(user, parts["erasure"], parts["purge_caches"], budget)
        assert failed == []

    monkeypatch.setattr(consumer, "erase_user_events", erase_rows)
    monkeypatch.setattr(api, "erase_user_events", erase_rows)
    return SimpleNamespace(run=run, rows=rows)


@pytest.mark.parametrize("publish_seconds", [0.05, 0.4], ids=["waiting", "under way"])
async def test_ws_11_f7_no_event_is_stored_for_a_user_whose_erasure_is_done(bus, erasure, publish_seconds):
    """The event rows go before the caches: what the queue stores from then on would stay (review of round 0)."""
    gone, stays = uuid4(), uuid4()

    async def store(event):
        await asyncio.sleep(publish_seconds)
        erasure.rows.append(event.user_id)
    bus.subscribe_all(store)

    async def slow_close(user):
        await asyncio.sleep(0.12)
    api._usage_events.add([_reply(gone), _reply(gone), _reply(stays), _reply(gone)])
    await asyncio.sleep(0.01)  # the first one is on its way
    await erasure.run(gone, slow_close)
    api._usage_events.add([_reply(gone)])  # a turn that ended meanwhile
    await api._usage_events.finish(5)
    assert erasure.rows == [stays]
    assert [event.user_id for event in bus.get_history()] == [stays]


async def test_ws_11_f7_an_event_that_was_given_up_can_be_stored_all_the_same(bus, erasure, monkeypatch):
    monkeypatch.setattr(events, "USAGE_PUBLISH_SECONDS", 0.2)
    gone = uuid4()

    async def store(event):
        await asyncio.sleep(0.1)
        erasure.rows.append(event.user_id)  # committed, and then no answer
        await asyncio.sleep(60)
    bus.subscribe_all(store)
    api._usage_events.add([_reply(gone)])
    await asyncio.sleep(0.01)
    await erasure.run(gone)
    await api._usage_events.finish(5)
    assert erasure.rows == []


@pytest.mark.parametrize("fault", ["raises", "hangs"])
async def test_ws_11_f7_rows_that_cannot_be_erased_again_are_logged_and_hold_nobody_up(monkeypatch, fault):
    monkeypatch.setattr(events, "USAGE_PUBLISH_SECONDS", 0.1)
    gone, stays, stored = uuid4(), uuid4(), []

    async def publish(event):
        await asyncio.sleep(0.05)
        stored.append(event.user_id)

    async def erase(user):
        if fault == "hangs":
            await asyncio.sleep(60)
        raise RuntimeError("quotes a person")
    usage = UsageEvents(publish, erase)
    usage.add([_reply(gone), _reply(stays)])
    await asyncio.sleep(0.01)
    usage.purge_user(gone)
    with capture_logs() as logs:
        await usage.finish(5)
    assert stored == [gone, stays]
    [line] = [line for line in logs if line["event"] == "orchestrator_usage_event_rows_not_erased"]
    assert line["log_level"] == "error" and "quotes a person" not in str(logs) and str(gone) not in str(logs)


async def test_ws_11_f7_a_stop_sends_what_waits_before_the_bridge_stops(bus, sent):
    stopped = []

    class Bridge:
        async def stop(self):
            stopped.append(_types(sent))
    async with _client() as client:
        await client.post(f"{BASE}/chat", json={"message": CALM_TEXT, "thread_id": FIRST})
        await orchestrator_main._stop_event_bridge(Bridge())
    assert stopped == [["session.started", "session.response.generated"]]


def test_ws_11_f7_every_factory_makes_an_event_that_the_schema_takes():
    """``reason`` was "normal", which the schema refuses: the bridge would have lost every such event."""
    made = [EventFactory.session_started(uuid4(), uuid4()), EventFactory.session_ended(uuid4(), uuid4()),
            EventFactory.message_processed(uuid4(), uuid4(), 5.0)]
    assert _types([to_kafka_event(event) for event in made]) == [
        "session.started", "session.ended", "session.response.generated"]
