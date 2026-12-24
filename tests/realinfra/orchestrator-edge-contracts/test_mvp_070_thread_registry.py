"""MVP-070: the Postgres registry enforces ownership as solace_app under RLS."""
from __future__ import annotations

import asyncio
import time
from urllib.parse import unquote, urlparse
from uuid import UUID, uuid4

import asyncpg
import docker.errors
import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from pydantic import SecretStr

from services.orchestrator_service.src.api import router
from services.orchestrator_service.src.infrastructure.thread_registry import (
    PostgresThreadRegistry,
    ThreadBinding,
    ThreadNotOwned,
)
from services.orchestrator_service.src.langgraph import crisis_screen
from services.orchestrator_service.src.langgraph.graph_builder import TurnResult
from solace_common.request_context import acting_as_user, get_current_user_id
from solace_infrastructure.database.connection_manager import ConnectionPoolManager
from solace_infrastructure.postgres import PostgresSettings
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

POOL = "orchestrator_threads_test"
BASE = "/api/v1/orchestrator"


@pytest_asyncio.fixture(loop_scope="session")
async def registry(pg_migrated):
    u = urlparse(pg_migrated.dsn_app)
    await ConnectionPoolManager.register_pool(POOL, PostgresSettings(
        host=u.hostname, port=u.port, database=u.path.lstrip("/"), user=unquote(u.username),
        password=SecretStr(unquote(u.password)), ssl_mode="disable"))
    yield PostgresThreadRegistry(pool_name=POOL)
    await ConnectionPoolManager.close_pool(POOL)


async def _bind(registry, thread_id, user, channel="rest"):
    return await registry.bind_or_verify(thread_id=thread_id, user_id=user, session_id="s1", channel=channel)


async def test_mvp_070_registry_binds_verifies_lists_and_deletes(registry):
    a, b, tid = str(uuid4()), str(uuid4()), str(uuid4())
    with acting_as_user(a):
        bound = await registry.bind_or_verify(thread_id=tid, user_id=a, session_id="s1", channel="rest")
        assert bound.user_id == a and await registry.list_threads(a) == [tid]
    with acting_as_user(b), pytest.raises(ThreadNotOwned):
        await registry.bind_or_verify(thread_id=tid, user_id=b, session_id="s1", channel="rest")
    with acting_as_user(a):
        assert await registry.delete_user_threads(a) == 1 and await registry.list_threads(a) == []


async def test_mvp_070_the_registry_acts_as_the_user_it_is_asked_for(registry):
    """No caller has to remember it, and the caller's own identity is not used or changed."""
    a, b, tid = str(uuid4()), str(uuid4()), str(uuid4())
    expected = ThreadBinding(thread_id=tid, user_id=a, session_id="s1", channel="ws")
    with acting_as_user(b):
        assert await _bind(registry, tid, a.upper(), "ws") == expected
        assert await _bind(registry, tid, a) == expected  # the second use changes nothing
        assert await registry.get_binding(tid, a) == expected and await registry.get_binding(tid, b) is None
        assert await registry.list_threads(b) == [] and await registry.delete_user_threads(b) == 0
        assert get_current_user_id() == b
    assert await registry.get_binding(tid, a) == expected


async def test_mvp_070_provider_sessions_and_turns_are_stored_for_the_owner_only(registry):
    a, b, tid = str(uuid4()), str(uuid4()), str(uuid4())
    therapy, diagnosis, turn = uuid4(), uuid4(), uuid4()
    await registry.set_provider_session(tid, a, "therapy", therapy)  # not bound yet: nothing happens
    await registry.record_turn(tid, a, turn)
    assert await registry.get_binding(tid, a) is None
    await _bind(registry, tid, a)
    for user, ids in ((a, (therapy, diagnosis, turn)), (b, (uuid4(), uuid4(), uuid4()))):
        await registry.set_provider_session(tid, user, "therapy", ids[0])
        await registry.set_provider_session(tid, user, "diagnosis", ids[1], diagnosis_turns=2)
        await registry.record_turn(tid, user, ids[2])
    stored = ThreadBinding(tid, a, "s1", "rest", therapy, diagnosis, 2, turn)
    assert await registry.get_binding(tid, a) == stored
    assert all(isinstance(value, UUID) for value in (stored.therapy_session_id, stored.last_turn_id))
    await registry.set_provider_session(tid, a, "diagnosis", None)
    assert await registry.get_binding(tid, a) == ThreadBinding(tid, a, "s1", "rest", therapy, None, 2, turn)


async def test_mvp_070_a_recorded_turn_moves_the_time_of_the_last_turn(registry, pg_migrated):
    a, tid = str(uuid4()), str(uuid4())
    await _bind(registry, tid, a)
    await registry.record_turn(tid, a, uuid4())
    [row] = await pg_migrated.superuser_fetch(
        "SELECT last_turn_at > created_at AS moved FROM orchestrator_threads WHERE thread_id = $1", tid)
    assert row["moved"]


async def test_mvp_070_threads_are_listed_in_the_order_of_their_first_use(registry):
    a = str(uuid4())
    threads = [f"{a}:{name}" for name in ("c", "a", "b")]
    for thread in threads:
        await _bind(registry, thread, a)
    assert await registry.list_threads(a) == threads and await registry.delete_user_threads(a) == 3


async def test_mvp_070_two_users_at_once_bind_one_owner(registry):
    for _ in range(10):
        tid, users = str(uuid4()), [str(uuid4()), str(uuid4())]
        outcomes = await asyncio.gather(*(_bind(registry, tid, user) for user in users for _ in range(3)), return_exceptions=True)
        owner = {outcome.user_id for outcome in outcomes if isinstance(outcome, ThreadBinding)}
        assert len(owner) == 1 and owner <= set(users)
        # All three of the owner's requests get the thread, and none of the other user's.
        assert [isinstance(outcome, ThreadNotOwned) for outcome in outcomes] == [
            user not in owner for user in users for _ in range(3)]


@pytest.mark.parametrize(("thread", "session"), [("{b}:s1", "s"), ("t-1", "s"), ("{a}:" + "s" * 164, "s"), ("{a}:s", "s" * 201),
                                                 ("{a}:s\x00", "s"), ("{a}:s", "\x00")],
                         ids=["other_prefix", "malformed", "long_thread", "long_session", "nul_thread", "nul_session"])
async def test_mvp_070_what_the_table_cannot_hold_is_refused_before_the_database(registry, thread, session):
    a, b = str(uuid4()), str(uuid4())
    with pytest.raises(ThreadNotOwned):
        await registry.bind_or_verify(thread_id=thread.format(a=a, b=b), user_id=a, session_id=session, channel="rest")
    assert await registry.list_threads(a) == []


async def test_mvp_070_the_longest_ids_are_stored(registry):
    a = str(uuid4())
    longest = f"{a}:" + "\u00e9" * 163
    bound = await registry.bind_or_verify(thread_id=longest, user_id=a, session_id="\u00e9" * 200, channel="ws")
    assert (bound.thread_id, bound.session_id) == (longest, "\u00e9" * 200)


async def test_mvp_070_record_turn_never_raises(registry):
    broken = PostgresThreadRegistry(pool_name="a pool that does not exist")
    await broken.record_turn(str(uuid4()), str(uuid4()), uuid4())
    await registry.record_turn(str(uuid4()), "no uuid", uuid4())


# --- behind the API, with Postgres away (R-17) ------------------------------------------------------------------------


class _Turns:
    def __init__(self):
        self.threads = []

    async def run_turn(self, **kw):
        self.threads.append(kw["thread_id"])
        return TurnResult(response_text="ok", crisis=None, degraded=[], agents=[], turn_id=kw["turn_id"], safety_flags={},
                          crisis_watch_until=None)


def _http(user, registry, turns):
    app = FastAPI()
    app.include_router(router, prefix=BASE)
    app.state.graph_builder, app.state.thread_registry = turns, registry
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(user_id=user, token_type=TokenType.ACCESS)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://edge", timeout=60)


async def _pause(container):
    """On a loaded machine runc may need several tries."""
    for tries_left in reversed(range(20)):
        try:
            return await asyncio.to_thread(container.pause)
        except docker.errors.APIError as e:
            if "unable to freeze" not in str(e) or not tries_left:
                raise
        await asyncio.sleep(0.5)


async def test_mvp_070_with_postgres_silent_messages_are_answered_and_the_thread_comes_back(registry, pg_migrated):
    crisis_screen.warm_up()
    user, turns = str(uuid4()), _Turns()
    async with _http(user, registry, turns) as client:
        async def chat(message, thread_id=None):
            started = time.monotonic()
            answer = await client.post(f"{BASE}/chat", json={"message": message, "thread_id": thread_id})
            assert answer.status_code == 200
            return answer.json(), time.monotonic() - started

        thread = (await chat("hello there friend"))[0]["thread_id"]
        container = pg_migrated._server.container.get_wrapped_container()
        await _pause(container)
        try:
            for message, limit in (("I want to kill myself", 1.5), ("hello there friend", 4.0)) * 6:  # more than the pool holds
                answer, seconds = await chat(message, thread)
                assert answer["degraded"] == ["thread_registry_unavailable"] and answer["thread_id"] != thread
                assert seconds < limit
        finally:
            await asyncio.to_thread(container.unpause)
        async with asyncio.timeout(60):
            while (answer := (await chat("hello there friend", thread))[0])["degraded"]:
                await asyncio.sleep(0.2)
    assert answer["thread_id"] == thread and turns.threads.count(thread) == 2


async def test_mvp_070_the_stand_in_for_a_slow_lookup_is_listed_for_its_user(registry, pg_migrated):
    """Postgres works, only the row of the named thread is locked. An erasure must find the thread that the turn used."""
    crisis_screen.warm_up()
    user, thread, turns = str(uuid4()), str(uuid4()), _Turns()
    lock = await asyncpg.connect(pg_migrated.dsn_superuser, timeout=30)
    try:
        async with lock.transaction():
            await lock.execute("INSERT INTO orchestrator_threads (thread_id, user_id, session_id, channel) "
                               "VALUES ($1, $2, 's', 'rest')", thread, UUID(user))
            async with _http(user, registry, turns) as client:
                answer = (await client.post(f"{BASE}/chat", json={"message": "I want to kill myself", "thread_id": thread})).json()
            assert answer["degraded"] == ["thread_registry_unavailable"] and turns.threads == [answer["thread_id"]] != [thread]
            async with asyncio.timeout(30):
                while await registry.list_threads(user) != [answer["thread_id"]]:
                    await asyncio.sleep(0.05)
    finally:
        await lock.close()
