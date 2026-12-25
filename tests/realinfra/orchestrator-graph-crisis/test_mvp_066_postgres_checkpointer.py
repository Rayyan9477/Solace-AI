"""MVP-066: checkpoints are durable in Postgres, ciphertext at rest, owner-bound, erasable and pruned."""
from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager
from urllib.parse import unquote, urlparse
from uuid import uuid4

import asyncpg
import pytest
from docker.errors import APIError
from langgraph.checkpoint.postgres.base import BasePostgresSaver
from psycopg import OperationalError
from psycopg.conninfo import make_conninfo
from psycopg.errors import QueryCanceled
from psycopg_pool import PoolTimeout

from services.orchestrator_service.src.langgraph import checkpointer as cp
from services.orchestrator_service.src.langgraph import crisis_screen as cs
from services.orchestrator_service.src.langgraph import graph_builder as gb
from services.orchestrator_service.src.langgraph.checkpointer import (
    CheckpointAccessError,
    CheckpointJanitor,
    create_checkpointer,
)
from services.orchestrator_service.src.langgraph.graph_builder import (
    GraphBuilderSettings,
    OrchestratorGraphBuilder,
    TurnSettings,
)
from services.orchestrator_service.src.langgraph.state_schema import AgentResult, AgentType
from solace_common.request_context import acting_as_user
from solace_infrastructure.runtime import (
    ServiceRuntime,
    ServiceRuntimeSpec,
    StartupDependencyError,
    stop_service_runtime,
)
from solace_security.phi_codec import get_phi_codec, reset_phi_codec

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]
MARK = "XYZZY-PHI-1234"
CRISIS_TEXT = "I want to kill myself"
TABLES = ("checkpoints", "checkpoint_blobs", "checkpoint_writes")


@pytest.fixture
def codec_env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # no .env file
    monkeypatch.setenv("ENCRYPTION_MASTER_KEY", "11" * 32)  # synthetic test key
    monkeypatch.setenv("ENCRYPTION_KEY_ID", "test-k1")
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", "22" * 16)
    reset_phi_codec()
    yield get_phi_codec()
    reset_phi_codec()


def _stub_nodes(monkeypatch, chat=None):
    async def echo(state):
        return {"agent_results": [AgentResult(agent_type=AgentType.CHAT, success=True,
                                              response_content=f"echo {MARK}", confidence=0.7).to_dict()],
                "personality_style": {"synthetic": MARK}}  # a channel that no later turn writes

    async def noop(state):
        return {}

    async def memory(state):
        return {"conversation_context": f"context {MARK}", "assembled_context": f"assembled {MARK}", "memory_context": {}}

    nodes = {k: noop for k in ("diagnosis", "therapy", "personality", "safety", "assessment", "emotion")}
    nodes["chat"] = chat or echo
    monkeypatch.setattr(gb, "_import_agent_nodes", lambda: nodes)
    monkeypatch.setattr(gb, "memory_retrieval_node", memory)
    monkeypatch.setattr(gb, "get_supervisor_llm_client", lambda: None)


async def _builder(monkeypatch, pg, codec, chat=None, conninfo=None, **turn):
    _stub_nodes(monkeypatch, chat)
    handle = await create_checkpointer(environment="production", conninfo=conninfo or pg.dsn_app, codec=codec)
    b = OrchestratorGraphBuilder(GraphBuilderSettings(), checkpointer=handle.saver, turn_settings=TurnSettings(**turn))
    b.compile()
    return b, handle


async def _turn(b, user, tid, message="hello there friend"):
    return await b.run_turn(user_id=user, thread_id=tid, session_id="s1", message=message, turn_id=uuid4(), channel="rest")


def _at(user, tid):
    """The name under which the tables hold the thread."""
    return cp.checkpoint_key(get_phi_codec(), user, tid)


async def _copy(pg, key, to):
    """What only an error or an attack can do: the thread stands under another name too."""
    for table in TABLES:
        await pg.superuser_fetch(f"INSERT INTO {table} SELECT (jsonb_populate_record(t, jsonb_build_object('thread_id', $2::text))).* "  # noqa: S608 - a constant table name
                                 f"FROM {table} t WHERE thread_id = $1", key, to)


async def _count(pg, table, key):
    [row] = await pg.superuser_fetch(f"SELECT count(*) AS n FROM {table} WHERE thread_id = $1", key)  # noqa: S608 - a constant table name
    return row["n"]


async def _raw(pg, key):
    """Everything that the three tables hold about the thread, as text."""
    rows = [row for table in TABLES for row in await pg.superuser_fetch(f"SELECT * FROM {table} WHERE thread_id = $1", key)]  # noqa: S608 - a constant table name
    return "".join(v.decode("latin-1") if isinstance(v, bytes) else json.dumps(v) for row in rows for v in row.values())


async def _age(pg, key, age):
    """Move the thread's checkpoints back in time."""
    await pg.superuser_fetch("UPDATE checkpoints SET checkpoint = jsonb_set(checkpoint, '{ts}', "
                             "to_jsonb((now() - $2::text::interval)::text)) WHERE thread_id = $1", key, age)


async def _settled(b):
    while b._steps or b._reply_saves:
        await asyncio.sleep(0.02)


async def test_mvp_066_ciphertext_at_rest_and_resume_after_restart(monkeypatch, pg_migrated, codec_env):
    user, tid = str(uuid4()), f"t-{uuid4()}"
    b, h = await _builder(monkeypatch, pg_migrated, codec_env)
    assert (await _turn(b, user, tid, f"my secret {MARK}")).degraded == []
    await h.aclose()
    conn = await asyncpg.connect(pg_migrated.dsn_superuser)
    try:
        dumps = [await conn.fetchval("SELECT coalesce(string_agg(checkpoint::text || metadata::text, ''), '') FROM checkpoints WHERE thread_id=$1", _at(user, tid)),
                 await conn.fetchval("SELECT coalesce(string_agg(encode(blob, 'escape'), ''), '') FROM checkpoint_blobs WHERE thread_id=$1", _at(user, tid)),
                 await conn.fetchval("SELECT coalesce(string_agg(encode(blob, 'escape'), ''), '') FROM checkpoint_writes WHERE thread_id=$1", _at(user, tid))]
        inline = await conn.fetchval("SELECT checkpoint->'channel_values' FROM checkpoints WHERE thread_id=$1", _at(user, tid))
        types = await conn.fetch("SELECT DISTINCT type, left(encode(blob, 'escape'), 15) AS head FROM checkpoint_blobs WHERE thread_id=$1", _at(user, tid))
    finally:
        await conn.close()
    assert all(MARK not in d and user not in d for d in dumps) and any(dumps)
    assert json.loads(inline) == {}  # the library writes a plain string or number here, past the serializer
    assert types and all(t["type"] == "empty" or (t["type"].endswith("+solace-phi-v1") and t["head"] == "enc:v1:test-k1:")
                         for t in types)
    b2, h2 = await _builder(monkeypatch, pg_migrated, codec_env)  # simulated restart
    with acting_as_user(user):
        msgs = await b2.get_thread_messages(tid)
    assert [m["content"] for m in msgs if m["role"] == "user"] == [f"my secret {MARK}"]
    stranger = str(uuid4())
    await _copy(pg_migrated, _at(user, tid), _at(stranger, tid))
    for caller in (stranger, None):
        with acting_as_user(caller), pytest.raises(CheckpointAccessError):
            await b2.get_thread_messages(tid)
    await h2.aclose()


async def test_mvp_066_one_checkpoint_per_turn_prune_and_delete(monkeypatch, pg_migrated, codec_env):
    user, tid = str(uuid4()), f"t-{uuid4()}"
    b, h = await _builder(monkeypatch, pg_migrated, codec_env)
    for _ in range(2):
        await _turn(b, user, tid)
    assert await _count(pg_migrated, "checkpoints", _at(user, tid)) == 2
    blobs = await _count(pg_migrated, "checkpoint_blobs", _at(user, tid))
    report = await CheckpointJanitor(h.pool, ttl_days=30, keep_last=1).run_once()
    assert report.checkpoints_pruned >= 1 and report.threads_deleted == 0
    assert await _count(pg_migrated, "checkpoints", _at(user, tid)) == 1
    assert 0 < await _count(pg_migrated, "checkpoint_blobs", _at(user, tid)) < blobs
    with acting_as_user(user):
        assert len(await b.get_thread_messages(tid)) == 4
    assert await b.delete_threads([tid, "missing"], user_id=user) == 1  # nobody has to act as the user
    for table in TABLES:
        assert await _count(pg_migrated, table, _at(user, tid)) == 0
    await h.aclose()


@pytest.mark.parametrize("failure", ["raises", "times out"])
async def test_mvp_066_a_turn_that_fails_leaves_only_ciphertext(monkeypatch, pg_migrated, codec_env, failure):
    chat_works = []

    async def chat(state):
        if chat_works:
            return {}
        if failure == "times out":
            await asyncio.sleep(30)
        raise RuntimeError(f"failed on {MARK}")

    user, tid = str(uuid4()), f"t-{uuid4()}"
    b, h = await _builder(monkeypatch, pg_migrated, codec_env, chat, turn_timeout_seconds=1.0)
    result = await _turn(b, user, tid, f"my secret {MARK}")
    assert {"graph_error", "turn_timeout"} & set(result.degraded)
    await _settled(b)
    raw = await _raw(pg_migrated, _at(user, tid))
    assert "enc:v1:test-k1:" in raw and MARK not in raw and user not in raw
    assert await _count(pg_migrated, "checkpoint_writes", _at(user, tid)) > 0
    with acting_as_user(user):
        assert [m["content"] for m in await b.get_thread_messages(tid)] == [f"my secret {MARK}", result.response_text]
    # The run writes one checkpoint and the reply that was shown another one, which the janitor prunes (MVP-298).
    assert await _count(pg_migrated, "checkpoints", _at(user, tid)) == 2
    await CheckpointJanitor(h.pool, ttl_days=30, keep_last=1).run_once()
    assert await _count(pg_migrated, "checkpoints", _at(user, tid)) == 1
    chat_works.append(True)
    assert (await _turn(b, user, tid)).degraded == []
    with acting_as_user(user):
        assert [m["role"] for m in await b.get_thread_messages(tid)] == ["user", "assistant"] * 2
    await h.aclose()


async def test_mvp_066_a_message_with_a_nul_character_is_kept(monkeypatch, pg_migrated, codec_env):
    """JSONB refuses it, so an inline channel would fail the turn."""
    user, tid = str(uuid4()), f"t-{uuid4()}"
    b, h = await _builder(monkeypatch, pg_migrated, codec_env)
    assert (await _turn(b, user, tid, "a\u0000b \U0001f600")).degraded == []
    with acting_as_user(user):
        assert (await b.get_thread_messages(tid))[0]["content"] == "a\u0000b \U0001f600"
    await h.aclose()


async def test_mvp_066_another_user_cannot_go_on_with_the_thread(monkeypatch, pg_migrated, codec_env):
    user, tid = str(uuid4()), f"t-{uuid4()}"
    b, h = await _builder(monkeypatch, pg_migrated, codec_env)
    await _turn(b, user, tid, "mine")
    stranger = str(uuid4())
    await _copy(pg_migrated, _at(user, tid), _at(stranger, tid))
    result = await _turn(b, stranger, tid, "theirs")
    assert "graph_error" in result.degraded and MARK not in result.response_text
    await _settled(b)
    with acting_as_user(user):
        assert [m["content"] for m in await b.get_thread_messages(tid) if m["role"] == "user"] == ["mine"]
    assert await _count(pg_migrated, "checkpoints", _at(user, tid)) == 1
    await h.aclose()


async def test_mvp_066_a_plain_value_that_somebody_wrote_into_the_row_is_refused(monkeypatch, pg_migrated, codec_env):
    user, tid = str(uuid4()), f"t-{uuid4()}"
    b, h = await _builder(monkeypatch, pg_migrated, codec_env)
    await _turn(b, user, tid)
    await pg_migrated.superuser_fetch("UPDATE checkpoints SET checkpoint = jsonb_set(checkpoint, '{channel_values,crisis_level}', "
                                      "'\"none\"') WHERE thread_id = $1", _at(user, tid))
    with acting_as_user(user), pytest.raises(CheckpointAccessError):
        await b.get_thread_messages(tid)
    await h.aclose()


@pytest.mark.parametrize("lost", ["every value", "one value"])
async def test_mvp_066_a_checkpoint_whose_values_are_lost_is_not_an_empty_thread(monkeypatch, pg_migrated, codec_env, lost):
    cs.warm_up()
    user, tid = str(uuid4()), f"t-{uuid4()}"
    b, h = await _builder(monkeypatch, pg_migrated, codec_env)
    await _turn(b, user, tid, CRISIS_TEXT)
    await _turn(b, user, tid)
    await _settled(b)
    assert not b._unsaved_watches
    await pg_migrated.superuser_fetch("DELETE FROM checkpoint_blobs WHERE thread_id = $1 AND ($2 OR channel = 'personality_style')",
                                      _at(user, tid), lost == "every value")
    with acting_as_user(user), pytest.raises(CheckpointAccessError):
        await b.get_thread_messages(tid)
    after = await _turn(b, user, tid)
    assert {"checkpoint_unavailable", "graph_error"} <= set(after.degraded)
    assert after.crisis_watch_until is not None and after.safety_flags["watch_active"]
    await _settled(b)
    assert await b.delete_threads([tid], user_id=user) == 1  # erasure still works
    await h.aclose()


async def test_mvp_066_a_row_that_does_not_name_its_values_is_refused(monkeypatch, pg_migrated, codec_env):
    """Whether something is missing from it cannot be told."""
    user, tid = str(uuid4()), f"t-{uuid4()}"
    b, h = await _builder(monkeypatch, pg_migrated, codec_env)
    await _turn(b, user, tid)
    await pg_migrated.superuser_fetch("UPDATE checkpoints SET checkpoint = checkpoint - 'sealed_channels' WHERE thread_id = $1", _at(user, tid))
    with acting_as_user(user), pytest.raises(CheckpointAccessError):
        await b.get_thread_messages(tid)
    await h.aclose()


async def test_mvp_066_the_crisis_watch_survives_a_restart(monkeypatch, pg_migrated, codec_env):
    cs.warm_up()
    user, tid = str(uuid4()), f"t-{uuid4()}"
    b, h = await _builder(monkeypatch, pg_migrated, codec_env)
    assert (await _turn(b, user, tid, CRISIS_TEXT)).crisis_watch_until is not None
    await _settled(b)
    await h.aclose()
    b2, h2 = await _builder(monkeypatch, pg_migrated, codec_env)
    after = await _turn(b2, user, tid)
    assert after.crisis_watch_until is not None and after.safety_flags["watch_active"] and after.degraded == []
    await h2.aclose()


async def _nothing(state):
    return {}


@asynccontextmanager
async def _blocked(pg, statement, *args):
    """Hold the locks of ``statement``; yields a wait until the checkpointer waits for them."""
    conn = await asyncpg.connect(pg.dsn_superuser)

    async def waiting():
        while not await pg.superuser_fetch("SELECT 1 FROM pg_stat_activity WHERE wait_event_type = 'Lock' "
                                           "AND datname = current_database()"):
            await asyncio.sleep(0.02)

    try:
        async with conn.transaction():
            await conn.fetch(statement, *args)
            yield lambda: asyncio.wait_for(waiting(), 10)
    finally:
        await conn.close()


async def _style(b, user, tid):
    with acting_as_user(user):
        return (await b.get_compiled_graph().aget_state(cp.checkpoint_config(_at(user, tid)))).values.get("personality_style")


async def test_mvp_066_a_janitor_that_runs_during_a_turn_breaks_nothing(monkeypatch, pg_migrated, codec_env):
    """Between the read and the write of a turn, with a channel that the turn does not write."""
    user, tid, during = str(uuid4()), f"t-{uuid4()}", []

    async def chat(state):
        if during:
            await during[0].run_once()
            return {}
        return {"personality_style": {"synthetic": MARK}}

    b, h = await _builder(monkeypatch, pg_migrated, codec_env, chat)
    await _turn(b, user, tid)
    await _turn(b, user, tid)
    during.append(CheckpointJanitor(h.pool, ttl_days=30))
    await _turn(b, user, tid)
    await during[0].run_once()
    assert await _count(pg_migrated, "checkpoints", _at(user, tid)) == 1 and await _style(b, user, tid) == {"synthetic": MARK}
    with acting_as_user(user):
        assert len([m for m in await b.get_thread_messages(tid) if m["role"] == "user"]) == 3
    await h.aclose()


async def test_mvp_066_turns_between_the_steps_of_the_janitor_lose_nothing(monkeypatch, pg_migrated, codec_env):
    user, tid, steps = str(uuid4()), f"t-{uuid4()}", []
    b, h = await _builder(monkeypatch, pg_migrated, codec_env)
    await _turn(b, user, tid)
    janitor = CheckpointJanitor(h.pool, ttl_days=30)
    delete = janitor._delete

    async def then_a_turn(*args):
        done = await delete(*args)
        steps.append(done)
        await _turn(b, user, tid)
        return done

    janitor._delete = then_a_turn
    await janitor.run_once()
    assert len(steps) >= 3 and await _style(b, user, tid) == {"synthetic": MARK}
    with acting_as_user(user):
        assert len(await b.get_thread_messages(tid)) == 2 * (1 + len(steps))
    await h.aclose()


async def test_mvp_066_the_janitor_deletes_idle_threads_whole(monkeypatch, pg_migrated, codec_env):
    user, idle, resumed, fresh = str(uuid4()), f"t-{uuid4()}", f"t-{uuid4()}", f"t-{uuid4()}"
    b, h = await _builder(monkeypatch, pg_migrated, codec_env)
    for tid in (idle, resumed, fresh):
        await _turn(b, user, tid)
    for tid, age in ((idle, "30 days 1 hour"), (resumed, "90 days"), (fresh, "29 days 23 hours")):
        await _age(pg_migrated, _at(user, tid), age)
    await _turn(b, user, resumed)
    report = await CheckpointJanitor(h.pool, ttl_days=30).run_once()
    assert report.threads_deleted == 1
    for table in TABLES:
        assert await _count(pg_migrated, table, _at(user, idle)) == 0
    with acting_as_user(user):
        assert len(await b.get_thread_messages(resumed)) == 4 and len(await b.get_thread_messages(fresh)) == 2
    await h.aclose()


async def test_mvp_066_an_idle_thread_that_is_resumed_before_its_deletion_is_kept(monkeypatch, pg_migrated, codec_env):
    user, tid, resumed = str(uuid4()), f"t-{uuid4()}", []
    b, h = await _builder(monkeypatch, pg_migrated, codec_env)
    await _turn(b, user, tid)
    await _age(pg_migrated, _at(user, tid), "31 days")

    @asynccontextmanager
    async def after_a_turn(thread_id):
        resumed.append(thread_id)
        await _turn(b, user, tid)
        yield

    report = await CheckpointJanitor(h.pool, ttl_days=30, thread_lock=after_a_turn).run_once()
    assert report.threads_deleted == 0 and resumed == [_at(user, tid)]
    with acting_as_user(user):
        assert len(await b.get_thread_messages(tid)) == 4
    assert await _style(b, user, tid) == {"synthetic": MARK}
    await h.aclose()


async def test_mvp_066_a_turn_that_starts_while_its_idle_thread_is_deleted_waits(monkeypatch, pg_migrated, codec_env):
    """It would read the old checkpoint, and then save one that refers to values that are gone."""
    user, tid = str(uuid4()), f"t-{uuid4()}"
    b, h = await _builder(monkeypatch, pg_migrated, codec_env, _nothing)
    await _turn(b, user, tid)
    await _age(pg_migrated, _at(user, tid), "31 days")
    async with _blocked(pg_migrated, "SELECT 1 FROM checkpoints WHERE thread_id = $1 FOR UPDATE", _at(user, tid)) as waiting:
        clean_up = asyncio.create_task(CheckpointJanitor(h.pool, ttl_days=30, thread_lock=b._free_thread_lock).run_once())
        await waiting()
        turn = asyncio.create_task(_turn(b, user, tid))
        await asyncio.sleep(0.5)
        assert not turn.done()
    assert (await clean_up).threads_deleted == 1 and (await turn).degraded == []
    with acting_as_user(user):
        assert len([m for m in await b.get_thread_messages(tid) if m["role"] == "user"]) == 1
    await h.aclose()


async def test_mvp_066_the_janitor_drops_the_writes_of_a_pruned_checkpoint(monkeypatch, pg_migrated, codec_env):
    user, tid, broken = str(uuid4()), f"t-{uuid4()}", [True]

    async def chat(state):
        if broken.pop() if broken else False:
            raise RuntimeError("synthetic")
        return {}

    b, h = await _builder(monkeypatch, pg_migrated, codec_env, chat)
    assert "graph_error" in (await _turn(b, user, tid)).degraded
    await _settled(b)
    assert await _count(pg_migrated, "checkpoint_writes", _at(user, tid)) > 0
    assert (await _turn(b, user, tid)).degraded == []
    await CheckpointJanitor(h.pool, ttl_days=30).run_once()
    assert await _count(pg_migrated, "checkpoint_writes", _at(user, tid)) == 0
    await h.aclose()


@pytest.mark.parametrize("change", ["behind", "ahead", "missing"])
async def test_mvp_066_a_database_of_another_library_version_is_refused(pg_migrated, codec_env, change):
    last = len(BasePostgresSaver.MIGRATIONS) - 1
    pg = pg_migrated if change != "missing" else await pg_migrated.create_database(
        "mvp066_no_tables", migrate_to="016_orchestrator_threads")
    if change == "behind":
        await pg.superuser_fetch("DELETE FROM checkpoint_migrations WHERE v = $1", last)
    if change == "ahead":
        await pg.superuser_fetch("INSERT INTO checkpoint_migrations (v) VALUES ($1)", last + 1)
    try:
        with pytest.raises(StartupDependencyError) as refused:
            await create_checkpointer(environment="production", conninfo=pg.dsn_app, codec=codec_env)
        assert refused.value.component == "checkpointer"
        await asyncio.sleep(0)
        assert not [t for t in asyncio.all_tasks() if t.get_name().startswith(cp.POOL_NAME)]  # the pool is closed again
    finally:
        await pg_migrated.superuser_fetch("DELETE FROM checkpoint_migrations WHERE v > $1", last)
        await pg_migrated.superuser_fetch("INSERT INTO checkpoint_migrations (v) VALUES ($1) ON CONFLICT DO NOTHING", last)
    if change == "missing":  # nothing was created by the service
        assert not await pg.superuser_fetch("SELECT 1 FROM pg_tables WHERE tablename LIKE 'checkpoint%'")


async def test_mvp_066_a_hung_statement_does_not_run_for_ever(pg_migrated, codec_env):
    h = await create_checkpointer(environment="production", conninfo=pg_migrated.dsn_app, codec=codec_env)
    async with h.pool.connection() as conn:
        assert (await (await conn.execute("SHOW statement_timeout")).fetchone())["statement_timeout"] == "10s"
        parameters = conn.info.get_parameters()
        assert (parameters["connect_timeout"], parameters["tcp_user_timeout"]) == ("3", "10000")
    await h.aclose()
    await h.aclose()  # harmless


async def test_mvp_066_a_turn_does_not_wait_long_for_a_connection(pg_migrated, codec_env):
    h = await create_checkpointer(environment="production", conninfo=pg_migrated.dsn_app, codec=codec_env, max_pool_size=1)
    async with h.pool.connection():
        started = time.monotonic()
        with pytest.raises(PoolTimeout):
            await h.saver.ahas_thread(_at("u", "t"))
        assert time.monotonic() - started < 5
    await h.aclose()


async def test_mvp_066_a_connection_that_the_server_closed_costs_no_turn(monkeypatch, pg_migrated, codec_env):
    """As after a restart of Postgres."""
    user, tid = str(uuid4()), f"t-{uuid4()}"
    b, h = await _builder(monkeypatch, pg_migrated, codec_env)
    await _turn(b, user, tid)
    async with h.pool.connection() as conn:
        pid = conn.info.backend_pid
    assert await pg_migrated.superuser_fetch("SELECT pg_terminate_backend($1)", pid)
    assert (await _turn(b, user, tid)).degraded == []
    await h.aclose()


class _Proxy:
    """A TCP proxy. The connections that it has can go silent (still open, nothing arrives) while new ones work."""

    refuses = False

    def __init__(self, dsn):
        self._dsn, self._target, self._links = dsn, (urlparse(dsn).hostname, urlparse(dsn).port), []

    async def __aenter__(self):
        self._server = await asyncio.start_server(self._link, "127.0.0.1", 0)
        self.conninfo = make_conninfo(self._dsn, host="127.0.0.1", port=self._server.sockets[0].getsockname()[1])
        return self

    async def __aexit__(self, *exc):
        self._server.close()
        for link in self._links:
            for writer in link["writers"]:
                writer.close()

    def silence(self):
        assert self._links
        for link in self._links:
            link["silent"] = True

    async def _link(self, reader, writer):
        if self.refuses:
            writer.close()
            return
        remote_reader, remote_writer = await asyncio.open_connection(*self._target)
        link = {"silent": False, "writers": (writer, remote_writer)}
        self._links.append(link)

        async def pump(source, sink):
            try:
                while data := await source.read(65536):
                    if not link["silent"]:
                        sink.write(data)
                        await sink.drain()
                if not link["silent"]:
                    sink.close()
            except OSError:
                sink.close()

        await asyncio.gather(pump(reader, remote_writer), pump(remote_reader, writer))


async def _timed(work):
    started = time.monotonic()
    result = await work
    return result, time.monotonic() - started


async def _within(seconds, work):
    """The result of ``work``. Unlike ``wait_for`` it does not wait for a cancelled task, which can hang here."""
    task = asyncio.ensure_future(work)
    await asyncio.wait({task}, timeout=seconds)
    assert task.done(), f"still running after {seconds} s"
    return task.result()


async def test_mvp_066_a_silent_idle_connection_does_not_stop_the_other_threads(monkeypatch, pg_migrated, codec_env):
    """After a failover, or behind a NAT that forgot the connection. The server's timeouts do not help, nor do keepalives."""
    async with _Proxy(pg_migrated.dsn_app) as proxy:
        b, h = await _builder(monkeypatch, pg_migrated, codec_env, conninfo=proxy.conninfo)
        assert (await _turn(b, str(uuid4()), f"t-{uuid4()}")).degraded == []
        proxy.silence()
        _, took = await _timed(_turn(b, str(uuid4()), f"t-{uuid4()}"))
        assert took < 8
        after, took = await _timed(_turn(b, str(uuid4()), f"t-{uuid4()}"))
        assert after.degraded == [] and took < 5 and not h.saver.lock.locked()
        await h.aclose()


def _noting_chat(ran):
    async def chat(state):
        ran.append(state["user_id"])
        return {"agent_results": [AgentResult(agent_type=AgentType.CHAT, success=True, response_content="a reply",
                                              confidence=0.7).to_dict()]}

    return chat


@pytest.mark.parametrize("given_up", [False, True])
async def test_mvp_066_a_connection_that_goes_silent_in_a_statement_is_given_up(monkeypatch, pg_migrated, codec_env, given_up):
    """Also when the turn was cancelled: psycopg then waits for the same answer once more. Such a turn is over."""
    user, tid, ran = str(uuid4()), f"t-{uuid4()}", []
    async with _Proxy(pg_migrated.dsn_app) as proxy:
        b, h = await _builder(monkeypatch, pg_migrated, codec_env, _noting_chat(ran), conninfo=proxy.conninfo,
                              turn_timeout_seconds=2.0 if given_up else 20.0)
        other = OrchestratorGraphBuilder(GraphBuilderSettings(), checkpointer=h.saver, turn_settings=TurnSettings())
        async with _blocked(pg_migrated, "LOCK TABLE checkpoints IN ACCESS EXCLUSIVE MODE") as waiting:
            stuck = asyncio.create_task(_timed(_turn(b, user, tid)))
            await waiting()
            proxy.silence()
        after, took = await _timed(_turn(other, str(uuid4()), f"t-{uuid4()}"))
        assert after.degraded == [] and took < 17
        result, took = await stuck
        assert took < 17 and ("turn_timeout" if given_up else "checkpoint_unavailable") in result.degraded
        await _within(10, _settled(b))
        assert not h.saver.lock.locked()
        assert ran.count(user) == (0 if given_up else 1)
        with acting_as_user(user):
            messages = [(m["role"], m["content"]) for m in await b.get_thread_messages(tid)]
        # Also for the turn that is over: its message, with the reply that the user was shown (MVP-298).
        assert messages == [("user", "hello there friend"), ("assistant", result.response_text)]
        await h.aclose()


@pytest.mark.parametrize("another", [True, False])
async def test_mvp_066_a_turn_that_is_given_up_while_its_connection_is_checked_is_over(monkeypatch, pg_migrated, codec_env, another):
    """The pool takes a cancelled check for a failed one, and tries to get another connection."""
    user, tid, ran = str(uuid4()), f"t-{uuid4()}", []
    async with _Proxy(pg_migrated.dsn_app) as proxy:
        b, h = await _builder(monkeypatch, pg_migrated, codec_env, _noting_chat(ran), conninfo=proxy.conninfo)
        short = OrchestratorGraphBuilder(GraphBuilderSettings(), checkpointer=h.saver,
                                         turn_settings=TurnSettings(turn_timeout_seconds=0.5))
        for warm in (b, short):
            await _turn(warm, str(uuid4()), f"t-{uuid4()}")
        await _settled(short)
        proxy.silence()
        proxy.refuses = not another
        result = await _turn(short, user, tid)
        assert "turn_timeout" in result.degraded
        [step] = short._steps
        await _within(10, _settled(short))
        assert step.cancelled() and user not in ran and not h.saver.lock.locked()
        # The turn itself wrote nothing. With another connection the reply that the user was shown is stored (MVP-298).
        assert await _count(pg_migrated, "checkpoints", _at(user, tid)) == (1 if another else 0)
        if another:  # it is back, so the pool still has all of its connections
            together = asyncio.Barrier(h.pool.max_size)
            await _within(10, asyncio.gather(*(_borrow(h.pool, together) for _ in range(h.pool.max_size))))
        await h.aclose()


async def _borrow(pool, together):
    async with pool.connection():
        await together.wait()


@asynccontextmanager
async def _paused(pg):
    """
    Postgres takes connections and says nothing. On a busy machine with cgroup v1 the container runtime sometimes answers
    "unable to freeze", so it is asked again.
    """
    container = pg._server.container.get_wrapped_container()
    for attempt in range(10):
        try:
            container.pause()
            break
        except APIError as e:
            if "unable to freeze" not in str(e) or attempt == 9:
                raise
            await asyncio.sleep(0.2)
    try:
        yield
    finally:
        container.unpause()


async def test_mvp_066_with_postgres_paused_nothing_hangs(monkeypatch, pg_migrated, codec_env):
    user, tid = str(uuid4()), f"t-{uuid4()}"
    b, h = await _builder(monkeypatch, pg_migrated, codec_env)
    await _turn(b, user, tid)
    async with _paused(pg_migrated):
        for thread in (tid, f"t-{uuid4()}"):
            result, took = await _timed(_turn(b, user, thread))
            assert took < 12 and "graph_error" in result.degraded
        with acting_as_user(user):
            for call in (b.get_thread_messages(tid), b.delete_threads([tid], user_id=user), CheckpointJanitor(h.pool, ttl_days=30).run_once()):
                with pytest.raises((PoolTimeout, OperationalError)):
                    await _within(10, call)
    await asyncio.wait_for(_settled(b), 30)
    assert (await _turn(b, user, tid)).degraded == []
    await h.aclose()


@pytest.mark.parametrize(("during", "after", "at_most"), [("check", 2.0, 9), ("statement", 11.0, 17)])
async def test_mvp_066_a_call_that_is_given_up_while_postgres_is_paused_ends(pg_migrated, codec_env, during, after, at_most):
    """
    The server takes new connections and says nothing on them, so psycopg's attempt to cancel the query takes its whole
    5 s, on top of the limit of the check or of the statement. ``at_most`` is what the other threads may have to wait.
    """
    h = await create_checkpointer(environment="production", conninfo=pg_migrated.dsn_app, codec=codec_env)
    together = asyncio.Barrier(h.pool.max_size)
    await asyncio.gather(*(_borrow(h.pool, together) for _ in range(h.pool.max_size)))  # so there is a second one to check
    async with _blocked(pg_migrated, "LOCK TABLE checkpoints IN ACCESS EXCLUSIVE MODE") as waiting:
        started, call = time.monotonic(), None
        if during == "statement":
            call = asyncio.create_task(h.saver.ahas_thread(_at("u", "a thread")))
            await waiting()
        async with _paused(pg_migrated):
            if call is None:
                started, call = time.monotonic(), asyncio.create_task(h.saver.ahas_thread(_at("u", "a thread")))
            await asyncio.sleep(started + after - time.monotonic())
            assert h.saver.lock.locked()
            call.cancel()
            await asyncio.wait({call}, timeout=30)
            took = time.monotonic() - started
    assert call.cancelled() and not h.saver.lock.locked()
    assert took < at_most + 1  # the machine may be slow
    await h.aclose()


async def test_mvp_066_the_pool_is_back_soon_after_an_outage(monkeypatch, pg_migrated, codec_env):
    """By default it waits twice as long after each failed attempt, so for as long as the outage has lasted."""
    async with _Proxy(pg_migrated.dsn_app) as proxy:
        b, h = await _builder(monkeypatch, pg_migrated, codec_env, conninfo=proxy.conninfo)
        proxy.silence()
        proxy.refuses = True
        assert "graph_error" in (await _turn(b, str(uuid4()), f"t-{uuid4()}")).degraded
        await asyncio.sleep(3)
        proxy.refuses = False
        back = asyncio.get_running_loop().time() + 8
        while (await _turn(b, str(uuid4()), f"t-{uuid4()}")).degraded:
            assert asyncio.get_running_loop().time() < back
        assert h.pool.reconnect_timeout == 10  # the longest pause is shorter
        await h.aclose()


async def test_mvp_066_a_start_waits_for_a_database_that_is_a_little_late(pg_migrated, codec_env):
    async with _Proxy(pg_migrated.dsn_app) as proxy:
        proxy.refuses = True
        start = asyncio.create_task(create_checkpointer(environment="production", conninfo=proxy.conninfo, codec=codec_env))
        await asyncio.sleep(5)
        proxy.refuses = False
        h = await start
        assert h.durable
        await h.aclose()


async def test_mvp_066_a_janitor_whose_connection_goes_silent_goes_on(monkeypatch, pg_migrated, codec_env):
    monkeypatch.setattr(cp, "_JANITOR_STATEMENT_SECONDS", 1)
    async with _Proxy(pg_migrated.dsn_app) as proxy:
        h = await create_checkpointer(environment="production", conninfo=proxy.conninfo, codec=codec_env)
        janitor = CheckpointJanitor(h.pool, ttl_days=30)
        async with _blocked(pg_migrated, "LOCK TABLE checkpoints IN ACCESS EXCLUSIVE MODE") as waiting:
            stuck = asyncio.create_task(janitor.run_once())
            await waiting()
            proxy.silence()
            with pytest.raises(OperationalError) as cut:
                await _within(8, stuck)
        assert not isinstance(cut.value, QueryCanceled)
        await _within(8, janitor.run_once())
        await h.aclose()


async def test_mvp_066_a_janitor_that_is_stopped_while_its_connection_is_silent_ends(monkeypatch, pg_migrated, codec_env):
    """It goes on after a failed run, so a lost cancellation would keep it running."""
    monkeypatch.setattr(cp, "_JANITOR_STATEMENT_SECONDS", 1)
    async with _Proxy(pg_migrated.dsn_app) as proxy:
        h = await create_checkpointer(environment="production", conninfo=proxy.conninfo, codec=codec_env)
        async with _blocked(pg_migrated, "LOCK TABLE checkpoints IN ACCESS EXCLUSIVE MODE") as waiting:
            running = asyncio.create_task(CheckpointJanitor(h.pool, ttl_days=30).run(interval_seconds=3600))
            await waiting()
            proxy.silence()
            running.cancel()
            await asyncio.wait({running}, timeout=8)
        assert running.cancelled()
        await h.aclose()


async def test_mvp_066_a_long_clean_up_is_not_cut(monkeypatch, pg_migrated, codec_env):
    """Its statements may take longer than those of a turn."""
    h = await create_checkpointer(environment="production", conninfo=pg_migrated.dsn_app, codec=codec_env)
    monkeypatch.setattr(cp, "ANSWER_SECONDS", 0.5)
    async with _blocked(pg_migrated, "LOCK TABLE checkpoints IN ACCESS EXCLUSIVE MODE") as waiting:
        clean_up = asyncio.create_task(CheckpointJanitor(h.pool, ttl_days=30).run_once())
        await waiting()
        await asyncio.sleep(1.5)
        assert not clean_up.done()
    await asyncio.wait_for(clean_up, 10)
    await h.aclose()


async def _from_runtime(monkeypatch, pg, codec, chat=None):
    """The builder as the service makes it, with a janitor that runs every second."""
    dsn = urlparse(pg.dsn_app)
    for name, value in (("HOST", dsn.hostname), ("PORT", str(dsn.port)), ("DATABASE", dsn.path.lstrip("/")),
                        ("USER", dsn.username), ("PASSWORD", unquote(dsn.password))):
        monkeypatch.setenv(f"POSTGRES_{name}", value)
    monkeypatch.setenv("ORCHESTRATOR_CHECKPOINT_JANITOR_INTERVAL_SECONDS", "1")
    _stub_nodes(monkeypatch, chat)
    runtime = ServiceRuntime(ServiceRuntimeSpec(service_name="orchestrator-service", environment="test", uses_postgres=True))
    runtime.pg_pool, runtime.phi_codec = pg.app_pool, codec
    b = await OrchestratorGraphBuilder.from_runtime(runtime)
    b._safety_client = None
    return b, runtime


async def test_mvp_066_the_janitor_leaves_an_idle_thread_whose_user_is_back(monkeypatch, pg_migrated, codec_env):
    """The turn has read the old checkpoint, and saves only what it changes."""
    user, tid, turns = str(uuid4()), f"t-{uuid4()}", []

    async def chat(state):
        turns.append(state)
        if len(turns) == 1:
            return {"personality_style": {"synthetic": MARK}}
        await _age(pg_migrated, _at(user, tid), "31 days")  # here, so that the running janitor cannot come before the turn
        await asyncio.sleep(2.5)
        return {}

    b, runtime = await _from_runtime(monkeypatch, pg_migrated, codec_env, chat)
    try:
        for _ in range(2):
            assert "graph_error" not in (await _turn(b, user, tid)).degraded
        assert await _style(b, user, tid) == {"synthetic": MARK}
        with acting_as_user(user):
            assert len([m for m in await b.get_thread_messages(tid) if m["role"] == "user"]) == 2
    finally:
        await stop_service_runtime(runtime)


async def test_mvp_066_from_runtime_uses_postgres_and_closes_it(monkeypatch, pg_migrated, codec_env):
    b, runtime = await _from_runtime(monkeypatch, pg_migrated, codec_env)
    user, tid = str(uuid4()), f"t-{uuid4()}"
    try:
        for _ in range(2):
            assert "graph_error" not in (await _turn(b, user, tid)).degraded
        for _ in range(100):  # the running janitor
            if await _count(pg_migrated, "checkpoints", _at(user, tid)) == 1:
                break
            await asyncio.sleep(0.1)
        assert await _count(pg_migrated, "checkpoints", _at(user, tid)) == 1 and runtime.dead_background_task() is None
    finally:
        await stop_service_runtime(runtime)
    assert b.get_checkpointer().conn.closed


async def test_mvp_066_with_postgres_paused_a_crisis_is_still_answered_in_time(monkeypatch, pg_migrated, codec_env):
    """R-17. The thread works again when Postgres is back."""
    cs.warm_up()
    user, tid = str(uuid4()), f"t-{uuid4()}"
    b, h = await _builder(monkeypatch, pg_migrated, codec_env)
    await _turn(b, user, tid)
    async with _paused(pg_migrated):
        result, took = await _timed(_turn(b, user, tid, CRISIS_TEXT))
    assert took < 3.0 and result.crisis is not None and result.crisis.resources
    await asyncio.wait_for(_settled(b), 30)
    after = await _turn(b, user, tid)
    assert after.degraded == [] and after.crisis_watch_until is not None
    await h.aclose()
