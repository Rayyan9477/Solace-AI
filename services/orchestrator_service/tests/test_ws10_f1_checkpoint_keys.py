"""WS-10.F1: checkpoints are stored under a keyed hash of their user and thread, so the tables do not show who had a crisis."""
from __future__ import annotations

import ast
import asyncio
import re
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.checkpoint.memory import InMemorySaver
from structlog.testing import capture_logs

from services.orchestrator_service.src import api
from services.orchestrator_service.src.langgraph import checkpointer as cp
from services.orchestrator_service.src.langgraph import crisis_screen as cs
from services.orchestrator_service.src.langgraph import graph_builder as gb
from services.orchestrator_service.src.langgraph.graph_builder import (
    GraphBuilderSettings,
    OrchestratorGraphBuilder,
    TurnSettings,
)
from services.orchestrator_service.src.langgraph.state_schema import AgentResult, AgentType, create_initial_state
from solace_common.request_context import acting_as_user
from solace_infrastructure.runtime import ServiceRuntimeSpec, StartupDependencyError, start_service_runtime
from solace_security.phi_codec import PHICodec, reset_phi_codec

ROOT = Path(__file__).resolve().parents[3]
USER, OTHER = "8a3f0d4e-aaaa-4bbb-8ccc-00000000f001", "8a3f0d4e-aaaa-4bbb-8ccc-00000000f002"
SESSION = "5e55104e-aaaa-4bbb-8ccc-00000000f003"
UUID_THREAD, WS_THREAD = "7b4ead1d-aaaa-4bbb-8ccc-00000000f004", f"{USER}:{SESSION}"
CALM_TEXT, CRISIS_TEXT = "hello there friend", "I want to kill myself"
KEY = re.compile(r"[0-9a-f]{64}:[0-9a-f]{64}")


@pytest.fixture(scope="module", autouse=True)
def warm_lexicon():
    cs.warm_up()


def _codec(salt: bytes = b"2" * 16) -> PHICodec:
    return PHICodec(active_key_id="test-k1", keys={"test-k1": b"\x11" * 32}, search_salt=salt, allow_plaintext=False)


def _shows(text: str, *ids: str) -> list[str]:
    """The ``ids`` that ``text`` holds, whatever their spelling."""
    plain = text.lower().replace("-", "")
    return [i for i in ids if i.lower().replace("-", "") in plain]


def _builder(monkeypatch, chat=None, checkpointing=True, saver=None, **limits):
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
    b = OrchestratorGraphBuilder(GraphBuilderSettings(enable_checkpointing=checkpointing), checkpointer=saver,
                                 turn_settings=TurnSettings(**limits))
    b.compile()
    return b


async def _turn(b, message=CALM_TEXT, *, user=USER, thread=UUID_THREAD):
    return await b.run_turn(user_id=user, thread_id=thread, session_id=SESSION, message=message, turn_id=uuid4(),
                            channel="rest")


async def _settled(b):
    async with asyncio.timeout(10):
        while b._steps or b._reply_saves:
            await asyncio.sleep(0.01)


async def _said(b, user=USER, thread=UUID_THREAD):
    with acting_as_user(user):
        return [m["content"] for m in await b.get_thread_messages(thread) if m["role"] == "user"]


# --- the key ----------------------------------------------------------------------------------------------------------


def test_ws10_f1_the_key_is_a_keyed_hash_of_the_user_and_one_of_the_thread():
    key = cp.checkpoint_key(_codec(), USER, WS_THREAD)
    user_part, thread_part = key.split(":")
    assert KEY.fullmatch(key) and _shows(key, USER, SESSION) == []
    assert cp.checkpoint_key(_codec(), USER, UUID_THREAD).split(":")[0] == user_part      # one user, one prefix
    assert cp.checkpoint_key(_codec(), OTHER, WS_THREAD).split(":")[0] != user_part
    assert cp.checkpoint_key(_codec(), USER, UUID_THREAD).split(":")[1] != thread_part
    same = cp.checkpoint_key(_codec(), USER, USER).split(":")
    assert same[0] != same[1]                                                             # a purpose of its own for each
    assert not {user_part, thread_part} & {_codec().search_hash(USER, purpose="users.email")}
    salted = cp.checkpoint_key(_codec(b"3" * 16), USER, WS_THREAD).split(":")
    assert salted[0] != user_part and salted[1] != thread_part                            # who has no salt learns nothing


def test_ws10_f1_every_spelling_of_a_user_id_is_one_user_and_a_thread_id_is_taken_as_it_is():
    key = cp.checkpoint_key(_codec(), USER, "Thread-A")
    for spelling in (USER.upper(), USER.replace("-", ""), UUID(USER)):
        assert cp.checkpoint_key(_codec(), spelling, "Thread-A") == key
    assert cp.checkpoint_key(_codec(), USER, "thread-a") != key  # the registry keeps them apart too
    assert cp.checkpoint_key(_codec(), "user-a", "t") != cp.checkpoint_key(_codec(), "user-A", "t")  # no UUIDs


@pytest.mark.asyncio
@pytest.mark.parametrize("thread", ["t-\ud800", "t-\x00", "", "x" * 5000], ids=["surrogate", "nul", "blank", "long"])
async def test_ws10_f1_no_thread_id_keeps_a_crisis_from_its_answer(monkeypatch, thread):
    b = _builder(monkeypatch)
    result = await _turn(b, CRISIS_TEXT, thread=thread)
    assert result.crisis is not None and result.crisis.resources and result.crisis_watch_until is not None
    assert (await _turn(b, thread=thread)).safety_flags["watch_active"]


def test_ws10_f1_a_config_and_the_postgres_saver_take_nothing_but_a_key():
    key = cp.checkpoint_key(_codec(), USER, UUID_THREAD)
    assert cp.checkpoint_config(key) == {"configurable": {"thread_id": key}}
    for raw in (UUID_THREAD, WS_THREAD, "", key.upper(), f"{key}\n", f"{key}:x", key.split(":")[0]):
        with pytest.raises(ValueError) as refused:
            cp.checkpoint_config(raw)
        assert not raw or raw.strip() not in str(refused.value)


@pytest.mark.asyncio
async def test_ws10_f1_the_postgres_saver_writes_no_row_under_a_raw_thread_id(monkeypatch):
    """Also for code that makes its own config: the check is before the database, which this saver does not have."""
    serde = cp.OwnerBoundEncryptedSerializer(cp.PHICodecCipher(_codec()))
    saver = cp.OwnerBoundPostgresSaver(object(), serde=serde)
    config = {"configurable": {"thread_id": WS_THREAD, "checkpoint_ns": "", "checkpoint_id": "1"}}
    with pytest.raises(ValueError, match="checkpoint key"):
        await saver.aput(config, empty_checkpoint(), {}, {})
    with pytest.raises(ValueError, match="checkpoint key"):
        await saver.aput_writes(config, [("messages", [])], "task")


@pytest.mark.asyncio
async def test_ws10_f1_the_postgres_saver_does_not_call_a_raw_thread_id_an_unknown_thread():
    """Nothing is stored under it, so a read or a deletion would answer "there is none" for a thread that exists."""
    saver = cp.OwnerBoundPostgresSaver(object(), serde=cp.OwnerBoundEncryptedSerializer(cp.PHICodecCipher(_codec())))
    key = cp.checkpoint_key(_codec(), USER, WS_THREAD)
    for raw in (WS_THREAD, UUID_THREAD, "", key.upper(), key.split(":")[0]):
        config = {"configurable": {"thread_id": raw, "checkpoint_ns": "", "checkpoint_id": "1"}}

        async def listed(config=config):
            return [entry async for entry in saver.alist(config)]

        for name, call in {
            "has_thread": lambda raw=raw: cp.has_thread(saver, raw),
            "has_thread in memory": lambda raw=raw: cp.has_thread(InMemorySaver(), raw),
            "ahas_thread": lambda raw=raw: saver.ahas_thread(raw),
            "aget_tuple": lambda config=config: saver.aget_tuple(config),
            "aget": lambda config=config: saver.aget(config),
            "alist": listed,
            "adelete_thread": lambda raw=raw: saver.adelete_thread(raw),
            "aget_delta_channel_history":
                lambda config=config: saver.aget_delta_channel_history(config=config, channels=["messages"]),
        }.items():
            with pytest.raises(ValueError, match="checkpoint key") as refused:
                await call()
            assert not raw or raw not in str(refused.value), name


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", [USER, "", ":", cp.checkpoint_key(_codec(), USER, UUID_THREAD).split(":")[0]])
async def test_ws10_f1_the_postgres_saver_searches_for_the_threads_of_one_user_only(prefix):
    """A raw user id would find nothing, and a blank prefix the threads of all users."""
    saver = cp.OwnerBoundPostgresSaver(object(), serde=cp.OwnerBoundEncryptedSerializer(cp.PHICodecCipher(_codec())))
    with pytest.raises(ValueError, match="checkpoint key"):
        await saver.auser_threads(prefix)


@pytest.mark.asyncio
async def test_ws10_f1_a_durable_saver_gives_the_key_of_the_codec_that_encrypts():
    """Threads must be found again after a restart; those in memory end with the process."""
    codec = _codec()
    saver = cp.OwnerBoundPostgresSaver(object(), serde=cp.OwnerBoundEncryptedSerializer(cp.PHICodecCipher(codec)))
    assert cp.key_codec(saver) is codec
    assert cp.key_codec(saver.with_allowlist(())) is codec
    memory = cp.key_codec(InMemorySaver())
    assert memory is cp.key_codec(InMemorySaver()) is cp.key_codec(None) and memory is not codec


# --- nobody makes a key, or a config, by themselves -------------------------------------------------------------------

# A table in a statement, with or without a schema and quotes, or its bare name for a statement that is put together later.
_NAME = r'(?:[^\s.,;]+\.)?"?checkpoint(?:s|_blobs|_writes)'
_TABLE = re.compile(rf"\b(?:FROM|INTO|UPDATE|TABLE|JOIN|USING|ONLY|EXISTS|COPY|TRUNCATE|LOCK)\s+{_NAME}\b|^\s*{_NAME}\"?\s*$",
                    re.IGNORECASE)
_PURPOSE_NAMES, _PURPOSES = {"_USER_PURPOSE", "_THREAD_PURPOSE"}, {cp._USER_PURPOSE, cp._THREAD_PURPOSE}
_CHECKPOINTER, _GRAPH = (f"services/orchestrator_service/src/langgraph/{name}.py" for name in ("checkpointer", "graph_builder"))
# What reaches a thread in the store, and the only functions that may use it.
_ONLY_IN = {
    "configurable": {(_CHECKPOINTER, "checkpoint_config"), (_CHECKPOINTER, "user_checkpoint_keys"),
                     (_CHECKPOINTER, "_require_key_in")},
    "purpose": {(_CHECKPOINTER, None), (_CHECKPOINTER, "checkpoint_key"), (_CHECKPOINTER, "_user_prefix")},
    "delete": {(_GRAPH, "_delete_stored"), (_CHECKPOINTER, "adelete_thread")},
    "table": {(_CHECKPOINTER, None), (_CHECKPOINTER, "ahas_thread"), (_CHECKPOINTER, "auser_threads")},
}


def _uses(source: str) -> set[tuple[str, str | None]]:
    """Each use of a thread's place in the store, with the function that it is in."""
    found: set[tuple[str, str | None]] = set()

    def visit(node: ast.AST, function: str | None) -> None:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            function = node.name
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value == "configurable":
                found.add(("configurable", function))
            if _TABLE.search(node.value):
                found.add(("table", function))
            if node.value in _PURPOSES:
                found.add(("purpose", function))
        if isinstance(node, ast.JoinedStr):  # as one text: a schema that is filled in stands between two parts of it
            text = "".join(str(part.value) if isinstance(part, ast.Constant) else "x" for part in node.values)
            if _TABLE.search(text):
                found.add(("table", function))
        if isinstance(node, ast.keyword) and node.arg == "configurable":
            found.add(("configurable", function))
        if (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in _PURPOSE_NAMES
                or isinstance(node, ast.Attribute) and node.attr in _PURPOSE_NAMES
                or isinstance(node, ast.alias) and node.name in _PURPOSE_NAMES):
            found.add(("purpose", function))
        if isinstance(node, ast.Attribute) and node.attr in ("adelete_thread", "delete_thread"):
            found.add(("delete", function))
        for child in ast.iter_child_nodes(node):
            visit(child, function)

    visit(ast.parse(source), None)
    return found


def test_ws10_f1_only_one_function_makes_a_key():
    files = [p for part in ("src", "scripts", "services") for p in (ROOT / part).rglob("*.py")
             if not {"tests", "node_modules", ".venv"} & set(p.relative_to(ROOT).parts)]
    assert ROOT / _CHECKPOINTER in files and ROOT / _GRAPH in files and len(files) > 200
    found = {(use, str(p.relative_to(ROOT)), function) for p in files
             for use, function in _uses(p.read_text(encoding="utf-8"))}
    assert sorted(map(str, {f for f in found if f[1:] not in _ONLY_IN[f[0]]})) == []
    assert {use for use, *_ in found} == set(_ONLY_IN)  # it does find what it looks for


@pytest.mark.parametrize(("source", "use"), [
    ("def f(t):\n    return {'configurable': {'thread_id': t}}", "configurable"),
    ("def f(t):\n    return dict(configurable=dict(thread_id=t))", "configurable"),
    ("async def f(s, t):\n    await s.adelete_thread(t)", "delete"),
    ("def f(c, u):\n    return c.search_hash(u, purpose=_USER_PURPOSE)", "purpose"),
    ("def f(c, u):\n    return c.search_hash(u, purpose='checkpoints.user_id')", "purpose"),
    ("def f(c, t):\n    return c.search_hash(t, purpose='checkpoints.thread_id')", "purpose"),
    ("def f(c, u):\n    return c.search_hash(u, purpose=cp._USER_PURPOSE)", "purpose"),
    ("def f(c, t):\n    from checkpointer import _THREAD_PURPOSE as p\n    return c.search_hash(t, purpose=p)", "purpose"),
    ("def f(t):\n    return f'DELETE FROM checkpoint_blobs WHERE thread_id = {t}'", "table"),
    ("def f():\n    return 'SELECT thread_id FROM public.checkpoints WHERE thread_id = %s'", "table"),
    ("def f():\n    return 'DELETE FROM \"public\".\"checkpoint_writes\" WHERE thread_id = %s'", "table"),
    ("def f(s):\n    return f'SELECT thread_id FROM {s}.checkpoints'", "table"),
    ("def f(s):\n    return SQL('SELECT thread_id FROM {}.checkpoints').format(s)", "table"),
    ("def f():\n    return 'TRUNCATE checkpoint_blobs'", "table"),
    ("def f():\n    return [f'SELECT * FROM {t}' for t in ('checkpoint_blobs',)]", "table"),
])
def test_ws10_f1_the_scan_sees_a_key_that_is_made_elsewhere(source, use):
    assert _uses(source) == {(use, "f")}


# --- the in-memory saver does the same --------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ws10_f1_memory_holds_no_id_in_a_key_or_in_the_metadata(monkeypatch):
    broken = []

    async def chat(state):
        if broken:
            raise RuntimeError("synthetic")
        return {}

    b = _builder(monkeypatch, chat)
    for thread in (UUID_THREAD, WS_THREAD):
        await _turn(b, thread=thread)
        await _turn(b, CRISIS_TEXT, thread=thread)
    broken.append(True)
    assert "graph_error" in (await _turn(b)).degraded
    broken.clear()
    await b.invoke(create_initial_state(USER, SESSION, CALM_TEXT, thread_id=WS_THREAD))
    await _settled(b)
    saver = b.get_checkpointer()
    keys = {key for key, namespaces in saver.storage.items() if namespaces}
    assert keys == {b._key(USER, UUID_THREAD), b._key(USER, WS_THREAD)}
    for place in (*saver.storage, *(k[0] for k in saver.writes), *(k[0] for k in saver.blobs)):
        assert KEY.fullmatch(place)
    metadata = [str((c.config, c.parent_config, c.metadata)) for key in keys
                async for c in saver.alist(cp.checkpoint_config(key))]
    assert len(metadata) >= 6 and _shows("".join(metadata), USER, SESSION, UUID_THREAD) == []


@pytest.mark.asyncio
async def test_ws10_f1_the_same_thread_id_of_two_users_is_two_threads(monkeypatch):
    """Of the crisis watch too: it is one person's."""
    b = _builder(monkeypatch)
    assert (await _turn(b, CRISIS_TEXT)).crisis_watch_until is not None
    theirs = await _turn(b, "mine only", user=OTHER)
    assert theirs.degraded == [] and theirs.crisis_watch_until is None and theirs.crisis is None
    assert (await _said(b), await _said(b, OTHER)) == ([CRISIS_TEXT], ["mine only"])
    assert (await _turn(b)).safety_flags["watch_active"]


@pytest.mark.asyncio
async def test_ws10_f1_one_user_with_two_spellings_has_one_thread(monkeypatch):
    b = _builder(monkeypatch)
    await _turn(b, CRISIS_TEXT)
    again = await _turn(b, "second", user=USER.upper())
    assert again.safety_flags["watch_active"] and await _said(b) == [CRISIS_TEXT, "second"]


@pytest.mark.asyncio
async def test_ws10_f1_a_restarted_builder_finds_the_threads_of_its_saver(monkeypatch):
    first = _builder(monkeypatch)
    await _turn(first, CRISIS_TEXT)
    second = _builder(monkeypatch, saver=first.get_checkpointer())
    assert await _said(second) == [CRISIS_TEXT] and (await _turn(second)).safety_flags["watch_active"]


@pytest.mark.asyncio
async def test_ws10_f1_the_logs_do_not_name_the_thread_or_its_key(monkeypatch):
    async def chat(state):
        raise RuntimeError("synthetic")

    b = _builder(monkeypatch, chat)
    with capture_logs() as logs:
        for text in (CALM_TEXT, CRISIS_TEXT):
            await _turn(b, text)
        await _settled(b)
        await b.delete_threads([UUID_THREAD], user_id=USER)
        await b.delete_user_checkpoints(USER)
    parts = b._key(USER, UUID_THREAD).split(":")
    assert logs and _shows(str(logs), UUID_THREAD, *parts) == []
    assert all(_shows(str(e), USER) == [] for e in logs if "deleted" in e["event"])


# --- deletion ---------------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ws10_f1_threads_are_deleted_for_one_user(monkeypatch):
    b = _builder(monkeypatch)
    for user in (USER, OTHER):
        await _turn(b, user=user)
    assert await b.delete_threads([UUID_THREAD], user_id=USER) == 1
    assert await _said(b) == [] and await _said(b, OTHER) == [CALM_TEXT]
    with pytest.raises(TypeError):
        await b.delete_threads([UUID_THREAD])


@pytest.mark.asyncio
@pytest.mark.parametrize("blank", ["", "  ", None])
async def test_ws10_f1_a_deletion_without_a_user_is_refused(monkeypatch, blank):
    """It would delete nothing and report success."""
    b = _builder(monkeypatch)
    with pytest.raises(ValueError, match="user"):
        await b.delete_user_checkpoints(blank)
    with pytest.raises(ValueError, match="user"):
        await b.delete_threads([UUID_THREAD], user_id=blank)


@pytest.mark.asyncio
async def test_ws10_f1_all_checkpoints_of_a_user_are_deleted_without_a_list_of_threads(monkeypatch):
    b = _builder(monkeypatch)
    for thread in (UUID_THREAD, WS_THREAD, "t-3"):
        await _turn(b, thread=thread)
    for thread in (UUID_THREAD, "t-4"):
        await _turn(b, user=OTHER, thread=thread)
    assert await b.delete_user_checkpoints(USER.upper()) == 3
    assert await b.delete_user_checkpoints(USER) == 0 and b._thread_locks == {}
    left = {key for key, namespaces in b.get_checkpointer().storage.items() if namespaces}
    assert left == {b._key(OTHER, UUID_THREAD), b._key(OTHER, "t-4")}
    for place in (*b.get_checkpointer().writes, *b.get_checkpointer().blobs):
        assert place[0] in left


@pytest.mark.asyncio
async def test_ws10_f1_the_deletion_waits_for_a_turn_whose_thread_is_not_stored_yet(monkeypatch):
    started, go_on = asyncio.Event(), asyncio.Event()

    async def chat(state):
        started.set()
        await go_on.wait()
        return {}

    b = _builder(monkeypatch, chat)
    turn = asyncio.create_task(_turn(b))
    await started.wait()
    deletion = asyncio.create_task(b.delete_user_checkpoints(USER))
    assert await asyncio.wait_for(b.delete_user_checkpoints(OTHER), 5) == 0  # it does not wait for others
    assert not deletion.done()
    go_on.set()
    await turn
    assert await deletion == 1 and await _said(b) == []


@pytest.mark.asyncio
async def test_ws10_f1_nothing_that_is_still_unsaved_brings_a_deleted_user_back(monkeypatch):
    """A crisis watch that no checkpoint holds, and a shown reply that waits for the thread."""
    async def chat(state):
        raise RuntimeError("synthetic")

    b = _builder(monkeypatch, chat)
    kept = b._unsaved_watches[b._key(OTHER, "t")] = {"started_at": "x"}
    b._unsaved_watches[b._key(USER, "t")] = {"started_at": "x"}
    real = b._watch_codes

    async def deleted_meanwhile(watch, deadline):
        await b.delete_user_checkpoints(USER)
        return await real(watch, deadline)

    monkeypatch.setattr(b, "_watch_codes", deleted_meanwhile)
    await _turn(b)
    await _settled(b)
    assert b._unsaved_watches == {b._key(OTHER, "t"): kept}
    assert not any(b.get_checkpointer().storage.values())


@pytest.mark.asyncio
@pytest.mark.parametrize("known_by", ["_thread_locks", "_open_turns", "_unsaved_watches", "_reply_saves"])
async def test_ws10_f1_the_deletion_of_a_user_takes_a_thread_that_only_one_map_knows(monkeypatch, known_by):
    b, taken = _builder(monkeypatch), []
    key, theirs = b._key(USER, "t"), b._key(OTHER, "t")
    mine, other = (gb._TurnWatch(key=k, entered_at=b._clock()) for k in (key, theirs))

    async def delete(name):
        taken.append(name)

    monkeypatch.setattr(b.get_checkpointer(), "adelete_thread", delete)
    release, pending = asyncio.Event(), []

    async def hold():
        async with b._thread_lock(key):
            await release.wait()

    if known_by == "_thread_locks":
        pending.append(asyncio.create_task(hold()))
        await asyncio.sleep(0)
    elif known_by == "_unsaved_watches":
        b._unsaved_watches.update({key: {"started_at": "x"}, theirs: {"started_at": "x"}})
    elif known_by == "_open_turns":
        b._open_turns.update({key: {mine}, theirs: {other}})
    else:
        pending += [asyncio.create_task(release.wait()) for _ in range(2)]
        b._reply_saves.update(zip(pending, (mine, other), strict=True))
    maps = ("_thread_locks", "_open_turns", "_unsaved_watches", "_reply_saves")
    assert [name for name in maps if getattr(b, name)] == [known_by]

    deletion = asyncio.create_task(b.delete_user_checkpoints(USER))
    await asyncio.sleep(0.05)
    assert deletion.done() is (known_by != "_thread_locks")  # a turn that holds the thread is waited for
    release.set()
    assert await deletion == 0 and taken == [key]            # no checkpoint, and yet it was taken
    assert mine.thread_deleted is (known_by in ("_open_turns", "_reply_saves")) and not other.thread_deleted
    assert key not in b._unsaved_watches
    await asyncio.gather(*pending)


@pytest.mark.asyncio
async def test_ws10_f1_a_turn_whose_checkpoint_failed_does_not_bring_a_deleted_user_back(monkeypatch):
    """It has left the thread lock, no row names its thread, and its reply is not on the way yet: only the turn knows."""
    b = _builder(monkeypatch)
    saver, broken, seen = b.get_checkpointer(), [True], []
    real_put, real_codes = saver.aput, b._watch_codes

    def stored():  # a read leaves an empty entry
        return any(rows for namespaces in saver.storage.values() for rows in namespaces.values())

    async def put(*args, **kwargs):
        if broken:
            raise RuntimeError("synthetic")
        return await real_put(*args, **kwargs)

    async def deleted_meanwhile(watch, deadline):
        seen.append((bool(b._thread_locks), stored(), bool(b._reply_saves), bool(b._unsaved_watches)))
        broken.clear()
        await b.delete_user_checkpoints(USER)
        return await real_codes(watch, deadline)

    monkeypatch.setattr(saver, "aput", put)
    monkeypatch.setattr(b, "_watch_codes", deleted_meanwhile)
    assert "graph_error" in (await _turn(b)).degraded
    assert len(b._reply_saves) == 1
    await _settled(b)
    assert seen == [(False, False, False, False)]
    assert not stored()


@pytest.mark.asyncio
async def test_ws10_f1_a_deletion_that_fails_is_raised_and_can_be_repeated(monkeypatch):
    b = _builder(monkeypatch)
    for thread in ("a", "b"):
        await _turn(b, thread=thread)
    saver, calls = b.get_checkpointer(), []
    real = saver.adelete_thread

    async def fails_once(key):
        calls.append(key)
        if len(calls) == 2:
            raise RuntimeError("synthetic")
        await real(key)

    monkeypatch.setattr(saver, "adelete_thread", fails_once)
    with pytest.raises(RuntimeError, match="synthetic"):
        await b.delete_user_checkpoints(USER)
    assert await b.delete_user_checkpoints(USER) == 1 and not any(saver.storage.values())


@pytest.mark.asyncio
async def test_ws10_f1_without_a_checkpointer_there_is_nothing_to_delete(monkeypatch):
    b = _builder(monkeypatch, checkpointing=False)
    await _turn(b)
    assert await b.delete_user_checkpoints(USER) == 0


def test_ws10_f1_no_route_can_delete_the_checkpoints_of_a_user():
    for name in ("api.py", "websocket.py", "main.py"):
        assert "delete_user_checkpoints" not in (Path(api.__file__).parent / name).read_text(encoding="utf-8")


# --- the salt ---------------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("salt", ["", "short"])
@pytest.mark.parametrize(("own", "bare"), [("production", "test"), ("test", "staging")])
async def test_ws10_f1_strict_does_not_start_without_a_usable_salt(monkeypatch, tmp_path, salt, own, bare):
    """The codec refuses it (guard: also before this task), and without a codec there is no store."""
    from fastapi import FastAPI

    monkeypatch.chdir(tmp_path)  # no .env file
    for name, value in {"ENVIRONMENT": bare, "ENCRYPTION_MASTER_KEY": "11" * 32, "ENCRYPTION_KEY_ID": "test-k1",
                        "ENCRYPTION_SEARCH_HASH_SALT": salt}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr("solace_security.production_guards.ProductionGuards.assert_startup", lambda *a, **k: None)
    reset_phi_codec()
    try:
        with pytest.raises(StartupDependencyError) as refused:
            await start_service_runtime(FastAPI(), ServiceRuntimeSpec(service_name="orchestrator-service", environment=own,
                                                                      handles_phi=True))
        assert refused.value.component == "phi_codec"
        with pytest.raises(StartupDependencyError):
            await cp.create_checkpointer(environment=own, conninfo="host=127.0.0.1", codec=None)
    finally:
        reset_phi_codec()
