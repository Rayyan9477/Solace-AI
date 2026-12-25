"""WS-10.F1: whoever reads the checkpoint tables does not learn which user or thread had a crisis."""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
from uuid import UUID, uuid4

import asyncpg
import pytest
from psycopg.errors import QueryCanceled

from services.orchestrator_service.src.langgraph import checkpointer as cp
from services.orchestrator_service.src.langgraph import crisis_screen as cs
from services.orchestrator_service.src.langgraph import graph_builder as gb
from services.orchestrator_service.src.langgraph.checkpointer import CheckpointJanitor, create_checkpointer
from services.orchestrator_service.src.langgraph.graph_builder import (
    GraphBuilderSettings,
    OrchestratorGraphBuilder,
    TurnSettings,
)
from services.orchestrator_service.src.langgraph.state_schema import AgentResult, AgentType
from solace_common.request_context import acting_as_user
from solace_security.phi_codec import get_phi_codec, reset_phi_codec

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]
CALM_TEXT, CRISIS_TEXT = "hello there friend", "I want to kill myself"
TABLES = ("checkpoints", "checkpoint_blobs", "checkpoint_writes")
KEY = re.compile(r"[0-9a-f]{64}:[0-9a-f]{64}")


@pytest.fixture
def codec_env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # no .env file
    monkeypatch.setenv("ENCRYPTION_MASTER_KEY", "11" * 32)  # synthetic test key
    monkeypatch.setenv("ENCRYPTION_KEY_ID", "test-k1")
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", "22" * 16)
    reset_phi_codec()
    yield get_phi_codec()
    reset_phi_codec()


async def _builder(monkeypatch, pg, codec, chat=None):
    async def answer(state):
        return {"agent_results": [AgentResult(agent_type=AgentType.CHAT, success=True, response_content="Tell me more.",
                                              confidence=0.7).to_dict()]}

    async def noop(state):
        return {}

    async def memory(state):
        return {"conversation_context": "", "assembled_context": "", "memory_context": {}}

    nodes = {k: noop for k in ("diagnosis", "therapy", "personality", "safety", "assessment", "emotion")}
    nodes["chat"] = chat or answer
    monkeypatch.setattr(gb, "_import_agent_nodes", lambda: nodes)
    monkeypatch.setattr(gb, "memory_retrieval_node", memory)
    monkeypatch.setattr(gb, "get_supervisor_llm_client", lambda: None)
    handle = await create_checkpointer(environment="production", conninfo=pg.dsn_app, codec=codec)
    b = OrchestratorGraphBuilder(GraphBuilderSettings(), checkpointer=handle.saver, turn_settings=TurnSettings())
    b.compile()
    return b, handle


async def _turn(b, user, thread, message=CALM_TEXT, session="s1", turn_id=None):
    return await b.run_turn(user_id=user, thread_id=thread, session_id=session, message=message,
                            turn_id=turn_id or uuid4(), channel="rest")


async def _settled(b):
    async with asyncio.timeout(15):
        while b._steps or b._reply_saves:
            await asyncio.sleep(0.02)


async def _dump(pg) -> tuple[str, bytes, dict[str, list[dict]]]:
    """Every column of every checkpoint table, as text and JSON and as bytes."""
    names = [r["table_name"] for r in await pg.superuser_fetch(
        "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public' AND table_name LIKE 'checkpoint%'")]
    assert set(TABLES) < set(names)  # the fourth one holds the version of the library
    text, raw, rows = [], [], {}
    for name in names:
        rows[name] = [dict(r) for r in await pg.superuser_fetch(f"SELECT * FROM {name}")]  # noqa: S608 - from the catalogue
        text += [r["row"] for r in await pg.superuser_fetch(f"SELECT t::text AS row FROM {name} t")]  # noqa: S608
        text += [r["row"] for r in await pg.superuser_fetch(f"SELECT to_jsonb(t)::text AS row FROM {name} t")]  # noqa: S608
        for row in rows[name]:
            raw += [v if isinstance(v, bytes) else json.dumps(v, default=str).encode() for v in row.values()]
    return "\n".join(text), b"\n".join(raw), rows


def _spellings(value: str) -> set[bytes]:
    """How an id can stand in a table: as text, without hyphens, in capitals, as bytes, as hex of its text, unsalted."""
    spelled = {value, value.replace("-", ""), value.replace("-", "_")}
    found = {s.encode() for s in spelled} | {s.upper().encode() for s in spelled} | {s.lower().encode() for s in spelled}
    found |= {part.hex().encode() for part in set(found)}
    found |= {hashlib.new(kind, part).hexdigest().encode() for kind in ("md5", "sha1", "sha256") for part in set(found)}
    for part in value.split(":"):
        try:
            found.add(UUID(part).bytes)
        except ValueError:
            pass
    return found


async def test_ws10_f1_the_tables_name_no_user_and_no_thread(monkeypatch, pg_migrated, codec_env):
    cs.warm_up()
    pg = await pg_migrated.create_database("ws10f1_dump")
    broken = []

    async def chat(state):
        if broken:
            raise RuntimeError(f"synthetic failure of {state['user_id']} on {state['thread_id']}")
        return {}

    user, other, session, turn_ids = str(uuid4()), str(uuid4()), str(uuid4()), [uuid4() for _ in range(8)]
    plain, ws, theirs = str(uuid4()), f"{user}:{session}", str(uuid4())
    ids, done = iter(turn_ids), []
    b, h = await _builder(monkeypatch, pg, codec_env, chat)
    for who, thread, text in ((user, plain, CALM_TEXT), (user, plain, CRISIS_TEXT), (user.upper(), ws, CRISIS_TEXT),
                              (other, theirs, CALM_TEXT)):
        done.append(await _turn(b, who, thread, text, session, next(ids)))
    assert done[0].degraded == done[3].degraded == [] and done[1].crisis is not None and done[2].crisis is not None
    broken.append(True)
    assert "graph_error" in (await _turn(b, user, plain, CALM_TEXT, session, next(ids))).degraded
    assert "graph_error" in (await _turn(b, other, theirs, CALM_TEXT, session, next(ids))).degraded
    await _settled(b)
    await h.aclose()
    broken.clear()
    b, h = await _builder(monkeypatch, pg, codec_env, chat)  # a restart
    assert (await _turn(b, user, plain, CALM_TEXT, session, next(ids))).safety_flags["watch_active"]
    assert (await _turn(b, user, ws, CALM_TEXT, session, next(ids))).safety_flags["watch_active"]
    with acting_as_user(user):
        assert len([m for m in await b.get_thread_messages(plain) if m["role"] == "user"]) == 4
    text, raw, rows = await _dump(pg)
    await h.aclose()

    # It reads the rows that are meant: the library's bookkeeping still says that the crisis handler ran.
    assert "crisis_handler" in text and all(rows[name] for name in TABLES)
    flat = text.lower().replace("-", "").replace("_", "")
    ids_in_clear = {name: secret.lower().replace("-", "") in flat for name, secret in (
        ("user", user), ("other user", other), ("session", session), ("thread", plain), ("other thread", theirs), ("ws thread", ws))}
    assert not any(ids_in_clear.values()), ids_in_clear
    for secret in (user, other, session, plain, theirs, ws, *map(str, turn_ids)):
        assert [s for s in _spellings(secret) if s in raw or s.decode("latin-1") in text] == []
    keys = {row["thread_id"] for name in TABLES for row in rows[name]}
    assert keys == {cp.checkpoint_key(codec_env, who, thread) for who, thread in ((user, plain), (user, ws), (other, theirs))}
    assert all(KEY.fullmatch(key) for key in keys) and len({key.split(":")[0] for key in keys}) == 2
    assert all(row["metadata"] for row in rows["checkpoints"])


async def _rows(pg, key):
    return [(await pg.superuser_fetch(f"SELECT count(*) AS n FROM {name} WHERE thread_id = $1", key))[0]["n"]  # noqa: S608
            for name in TABLES]


async def test_ws10_f1_every_checkpoint_of_a_user_is_deleted_by_the_prefix(monkeypatch, pg_migrated, codec_env):
    async def chat(state):
        raise RuntimeError("synthetic")  # so that there are pending writes too

    user, other, shared = str(uuid4()), str(uuid4()), str(uuid4())
    b, h = await _builder(monkeypatch, pg_migrated, codec_env, chat)
    threads = [shared, f"{user}:{uuid4()}", "not in the registry"]
    for thread in threads:
        await _turn(b, user, thread)
    await _turn(b, other, shared)
    await _settled(b)
    keys, kept = [b._key(user, thread) for thread in threads], b._key(other, shared)
    before = await _rows(pg_migrated, kept)
    assert all(before) and all([all(await _rows(pg_migrated, key)) for key in keys])
    # What a lost checkpoint row leaves behind is the user's too.
    await pg_migrated.superuser_fetch("DELETE FROM checkpoints WHERE thread_id = $1", keys[2])

    b2, h2 = await _builder(monkeypatch, pg_migrated, codec_env)  # another process: nothing about the user in its memory
    assert await b2.delete_user_checkpoints(user.upper()) == 2  # asks for no acting user
    assert [await _rows(pg_migrated, key) for key in keys] == [[0, 0, 0]] * 3
    assert await _rows(pg_migrated, kept) == before
    assert await b2.delete_user_checkpoints(user) == 0
    with acting_as_user(other):
        assert len(await b.get_thread_messages(shared)) == 2
    await h.aclose()
    await h2.aclose()


async def test_ws10_f1_the_deletion_of_a_user_has_the_limits_of_a_turn(monkeypatch, pg_migrated, codec_env):
    """It holds the saver, for which every turn waits: the server ends a statement after 10 s, and nothing is reported as done."""
    user, thread = str(uuid4()), str(uuid4())
    b, h = await _builder(monkeypatch, pg_migrated, codec_env)
    await _turn(b, user, thread)
    blocker = await asyncpg.connect(pg_migrated.dsn_superuser)
    try:
        async with blocker.transaction():
            await blocker.execute("LOCK TABLE checkpoint_writes IN ACCESS EXCLUSIVE MODE")
            async with asyncio.timeout(20):
                with pytest.raises(QueryCanceled):
                    await b.delete_user_checkpoints(user)
    finally:
        await blocker.close()
    assert not h.saver.lock.locked() and b._thread_locks == {}
    assert await b.delete_user_checkpoints(user) == 1
    await h.aclose()


async def test_ws10_f1_a_deletion_waits_for_the_running_turn_of_the_user_only(monkeypatch, pg_migrated, codec_env):
    started, go_on, user, other = asyncio.Event(), asyncio.Event(), str(uuid4()), str(uuid4())

    async def chat(state):
        if state["user_id"] == user:
            started.set()
            await go_on.wait()
        return {}

    b, h = await _builder(monkeypatch, pg_migrated, codec_env, chat)
    await _turn(b, other, "t")
    turn = asyncio.create_task(_turn(b, user, "t"))
    await asyncio.wait_for(started.wait(), 10)
    deletion = asyncio.create_task(b.delete_user_checkpoints(user))
    assert await b.delete_user_checkpoints(other) == 1
    assert not deletion.done()
    go_on.set()
    await turn
    assert await deletion == 1 and await _rows(pg_migrated, b._key(user, "t")) == [0, 0, 0]
    await h.aclose()


async def test_ws10_f1_the_janitor_locks_the_thread_that_a_turn_locks(monkeypatch, pg_migrated, codec_env):
    """It knows the stored key only."""
    user, thread, asked = str(uuid4()), str(uuid4()), []
    b, h = await _builder(monkeypatch, pg_migrated, codec_env)
    await _turn(b, user, thread)
    key = b._key(user, thread)
    await pg_migrated.superuser_fetch("UPDATE checkpoints SET checkpoint = jsonb_set(checkpoint, '{ts}', "
                                      "to_jsonb((now() - interval '31 days')::text)) WHERE thread_id = $1", key)

    def lock(name):
        asked.append(name)
        return b._free_thread_lock(name)

    janitor = CheckpointJanitor(h.pool, ttl_days=30, thread_lock=lock)
    async with b._thread_lock(key):  # as a turn holds it
        assert (await janitor.run_once()).threads_deleted == 0
    assert (await janitor.run_once()).threads_deleted == 1 and asked == [key, key]
    await h.aclose()
