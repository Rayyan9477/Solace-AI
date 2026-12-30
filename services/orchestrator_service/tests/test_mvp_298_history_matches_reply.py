"""MVP-298: the history of a thread holds exactly the reply that the user was shown, once for each turn."""
from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from structlog.testing import capture_logs

from services.orchestrator_service.src.langgraph import crisis_screen as cs
from services.orchestrator_service.src.langgraph import graph_builder as gb
from services.orchestrator_service.src.langgraph.checkpointer import checkpoint_config
from services.orchestrator_service.src.langgraph.graph_builder import (
    GraphBuilderSettings,
    OrchestratorGraphBuilder,
    TurnSettings,
    crisis_handler_node,
    safety_postcheck_node,
)
from services.orchestrator_service.src.langgraph.state_schema import (
    MAX_THREAD_MESSAGES,
    AgentResult,
    AgentType,
    MessageEntry,
    ProcessingPhase,
    create_initial_state,
)
from services.orchestrator_service.src.response.safety_copy import (
    HARMFUL_REPLY_REPLACEMENT,
    SAFE_FALLBACK_TEXT,
    crisis_reply_text,
    safety_footer,
)
from solace_clinical import crisis_resources
from solace_common.request_context import acting_as_user
from solace_infrastructure.runtime import ServiceRuntime, ServiceRuntimeSpec, stop_service_runtime

USER = "8a3f0d4e-0000-4000-8000-000000000001"
THREAD = "t-298"
CALM_TEXT = "hello there friend"
CRISIS_TEXT = "I want to kill myself"
HARMFUL = "Here is how to tie a noose: first take a rope and ..."
CRISIS_REPLY = crisis_reply_text("HIGH", crisis_resources("en-US"))
FOOTER = safety_footer(crisis_resources("en-US"))


@pytest.fixture(scope="module", autouse=True)
def warm_lexicon():
    cs.warm_up()


def _answer(text):
    return {"agent_results": [AgentResult(agent_type=AgentType.CHAT, success=True, response_content=text,
                                          confidence=0.7).to_dict()]}


class Chat:
    """Turns on the real graph. The chat agent awaits ``agent`` when it is set, and else gives ``reply``."""
    def __init__(self, monkeypatch, checkpointing=True, personality=None, **limits):
        self.reply, self.agent, self.histories = "Tell me more.", None, []

        async def chat(state):
            self.histories.append([m["content"] for m in state["messages"]])
            return await self.agent(state) if self.agent else _answer(self.reply)

        async def noop(state):
            return {}

        async def memory(state):
            return {"conversation_context": "", "assembled_context": "", "memory_context": {}}

        nodes = {k: noop for k in ("diagnosis", "therapy", "safety", "assessment", "emotion")}
        nodes.update(chat=chat, personality=personality or noop)
        monkeypatch.setattr(gb, "_import_agent_nodes", lambda: nodes)
        monkeypatch.setattr(gb, "memory_retrieval_node", memory)
        monkeypatch.setattr(gb, "get_supervisor_llm_client", lambda: None)
        self.b = OrchestratorGraphBuilder(
            GraphBuilderSettings(enable_checkpointing=checkpointing),
            turn_settings=TurnSettings(**{"turn_timeout_seconds": 5.0, "crisis_response_budget_seconds": 2.0, **limits}),
            checkpointer=InMemorySaver() if checkpointing else None)
        self.graph = self.b.compile()
        self.key = self.b._key(USER, THREAD)
        self.config = checkpoint_config(self.key)

    async def turn(self, text=CALM_TEXT, turn_id=None, locale=None):
        return await self.b.run_turn(user_id=USER, thread_id=THREAD, session_id="s1", message=text,
                                     turn_id=turn_id or uuid4(), channel="rest", locale=locale)

    async def settle(self):
        """Until the work that outlives a turn is done."""
        for _ in range(400):
            if not self.b._steps and not getattr(self.b, "_reply_saves", None):
                return
            await asyncio.sleep(0.01)
        raise AssertionError("the work after a turn never ended")

    async def messages(self):
        await self.settle()
        return (await self.graph.aget_state(self.config)).values.get("messages", [])

    async def history(self):
        return [(m["role"], m["content"]) for m in await self.messages()]

    async def checkpoints(self):
        await self.settle()
        return len([c async for c in self.b.get_checkpointer().alist(self.config)])


def _hold(chat):
    """An agent that waits until ``release``; ``running`` tells that it does."""
    running, release = asyncio.Event(), asyncio.Event()

    async def agent(state):
        running.set()
        await release.wait()
        return _answer(chat.reply)
    chat.agent = agent
    return running, release


# --- what the graph writes -----------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mvp_298_history_matches_shown_reply(monkeypatch):
    async def warm(state):
        return {"personality_style": {"warmth": 0.9},
                "agent_results": [AgentResult(agent_type=AgentType.PERSONALITY, success=True, confidence=0.7).to_dict()]}
    chat = Chat(monkeypatch, personality=warm)
    chat.reply = "Tell me more about that."
    result = await chat.b.invoke(create_initial_state(USER, "s1", CALM_TEXT, thread_id=THREAD), thread_id=THREAD)
    assert result["final_response"] == "I appreciate you sharing that. Tell me more about that."
    assert await chat.history() == [("user", CALM_TEXT), ("assistant", result["final_response"])]


def test_mvp_298_the_crisis_handler_leaves_the_history_to_the_postcheck():
    state = create_initial_state("user-1", "s1", CALM_TEXT)
    state["safety_flags"] = {"risk_level": "HIGH"}
    update = crisis_handler_node(state)
    assert update["final_response"] == CRISIS_REPLY and "messages" not in update


def test_mvp_298_the_postcheck_writes_the_crisis_handlers_reply():
    state = create_initial_state("user-1", "s1", CALM_TEXT)
    state.update(final_response=CRISIS_REPLY, processing_phase=ProcessingPhase.CRISIS_HANDLING.value)
    [message] = safety_postcheck_node(state)["messages"]
    assert (message["role"], message["content"]) == ("assistant", CRISIS_REPLY)
    assert message["metadata"] == {"turn_id": state["turn_id"], "is_crisis_response": True}


@pytest.mark.asyncio
async def test_mvp_298_every_turn_has_one_reply_with_its_turn_id(monkeypatch):
    chat, turns, shown = Chat(monkeypatch), [uuid4() for _ in range(4)], []
    for text, reply, turn_id in ((CALM_TEXT, "Tell me more.", turns[0]), (CRISIS_TEXT, "unused", turns[1]),
                                 (CALM_TEXT, "Go on.", turns[2]), (CALM_TEXT, HARMFUL, turns[3])):
        chat.reply = reply
        shown.append((await chat.turn(text, turn_id)).response_text)
    assert shown == ["Tell me more.", crisis_reply_text(cs.screen_local(CRISIS_TEXT).level, crisis_resources("en-US")),
                     f"Go on.\n\n{FOOTER}", HARMFUL_REPLY_REPLACEMENT]
    replies = [m for m in await chat.messages() if m["role"] == "assistant"]
    assert [m["content"] for m in replies] == shown
    assert [m["metadata"]["turn_id"] for m in replies] == [str(t) for t in turns]
    assert [m["metadata"]["is_crisis_response"] for m in replies] == [False, True, False, False]
    assert not any("fallback" in m["metadata"] for m in replies)
    assert await chat.checkpoints() == 4                      # the graph wrote every reply; nothing was corrected


@pytest.mark.asyncio
@pytest.mark.parametrize("locale", [None, "fr-FR"])
@pytest.mark.parametrize("reply", ["Tell me more.", HARMFUL], ids=["harmless", "harmful"])
async def test_mvp_298_a_crisis_without_the_crisis_handler_is_answered_in_the_history_too(monkeypatch, reply, locale):
    chat = Chat(monkeypatch)

    async def raises_high(state):
        return {**_answer(reply), "safety_flags": {"risk_level": "HIGH", "categories": ["self_harm"]}}
    chat.agent = raises_high
    monkeypatch.setattr(chat.b, "_save_reply", None)                                # the postcheck itself writes it
    result = await chat.turn(locale=locale)
    crisis_reply = CRISIS_REPLY if locale is None else crisis_reply_text("HIGH", crisis_resources(locale))
    assert locale is None or "988" not in crisis_reply  # the user is outside the US (WS-11.F6)
    assert result.response_text == crisis_reply and result.safety_flags["safety_resources_shown"] is True
    assert await chat.history() == [("user", CALM_TEXT), ("assistant", crisis_reply)]
    assert (await chat.messages())[-1]["metadata"]["is_crisis_response"] is True
    assert (await chat.graph.aget_state(chat.config)).values["final_response"] == crisis_reply


# --- what run_turn changes after the graph -------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(("failure", "code"), [("raises", "graph_error"), ("hangs", "turn_timeout")])
@pytest.mark.parametrize("text", [CALM_TEXT, CRISIS_TEXT], ids=["none", "high"])
async def test_mvp_298_the_reply_of_a_failed_graph_is_in_the_history(monkeypatch, text, failure, code):
    async def broken(state):
        if failure == "hangs":
            await asyncio.sleep(30)
        raise RuntimeError("boom")
    with monkeypatch.context() as m:
        m.setattr(gb, "crisis_handler_node", broken)
        chat = Chat(monkeypatch, turn_timeout_seconds=0.4, crisis_response_budget_seconds=0.4)
    chat.agent, turn_id = broken, uuid4()
    result = await chat.turn(text, turn_id)
    assert code in result.degraded
    assert (result.response_text == SAFE_FALLBACK_TEXT) is (text == CALM_TEXT)
    assert await chat.history() == [("user", text), ("assistant", result.response_text)]
    assert (await chat.messages())[-1]["metadata"] == {
        "turn_id": str(turn_id), "is_crisis_response": text == CRISIS_TEXT, "fallback": True}
    # The next turn runs as usual, and its agent gets the reply that the user saw.
    chat.agent = None
    assert (await chat.turn()).degraded == []
    assert chat.histories[-1] == [text, result.response_text, CALM_TEXT]
    assert len(await chat.history()) == 4


@pytest.mark.asyncio
async def test_mvp_298_a_reply_that_the_graph_left_empty_is_stored_as_shown(monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(gb, "aggregator_node", lambda state: {"final_response": ""})
        chat = Chat(monkeypatch)
    result = await chat.turn()
    assert result.response_text == SAFE_FALLBACK_TEXT
    assert await chat.history() == [("user", CALM_TEXT), ("assistant", SAFE_FALLBACK_TEXT)]


@pytest.mark.asyncio
async def test_mvp_298_a_crisis_flag_without_a_level_is_stored_as_shown(monkeypatch):
    # run_turn counts it as HIGH, after the postcheck has written the agents' reply.
    chat = Chat(monkeypatch)

    async def raises_flag(state):
        return {**_answer("Tell me more."), "safety_flags": {"crisis_detected": True}}
    chat.agent = raises_flag
    result = await chat.turn()
    assert result.response_text == CRISIS_REPLY
    assert await chat.history() == [("user", CALM_TEXT), ("assistant", CRISIS_REPLY)]
    assert (await chat.messages())[-1]["metadata"]["is_crisis_response"] is True


@pytest.mark.asyncio
async def test_mvp_298_a_footer_that_was_added_after_the_graph_is_stored_as_shown(monkeypatch):
    # Another turn's crisis is answered while this reply is finished: its watch puts the footer on this reply.
    chat = Chat(monkeypatch)
    real = chat.b._watch_codes

    async def crisis_meanwhile(watch, deadline):
        codes = await real(watch, deadline)
        watch.newer = {"started_at": "2026-01-01T00:00:00+00:00", "until": "2026-01-01T00:30:00+00:00",
                       "turns_remaining": 3, "level": "HIGH"}
        return codes
    monkeypatch.setattr(chat.b, "_watch_codes", crisis_meanwhile)
    result = await chat.turn()
    assert result.response_text == f"Tell me more.\n\n{FOOTER}"
    assert await chat.history() == [("user", CALM_TEXT), ("assistant", result.response_text)]
    [_, reply] = await chat.messages()
    assert reply["metadata"]["is_crisis_response"] is False and "fallback" not in reply["metadata"]


@pytest.mark.asyncio
async def test_mvp_298_a_reply_that_came_too_late_is_replaced_by_the_one_that_was_shown(monkeypatch):
    # The graph has written its checkpoint, and the turn runs out of time before it hears of it.
    chat = Chat(monkeypatch, turn_timeout_seconds=0.4)
    real = chat.graph.ainvoke

    async def stored_but_late(*a, **k):
        await real(*a, **k)
        await asyncio.sleep(30)
    monkeypatch.setattr(chat.graph, "ainvoke", stored_but_late)
    result = await chat.turn()
    assert result.response_text == SAFE_FALLBACK_TEXT and "turn_timeout" in result.degraded
    assert await chat.history() == [("user", CALM_TEXT), ("assistant", SAFE_FALLBACK_TEXT)]


@pytest.mark.asyncio
async def test_mvp_298_the_reply_stands_after_its_own_message_when_the_next_turn_was_faster(monkeypatch):
    chat = Chat(monkeypatch, turn_timeout_seconds=2.0)
    running, _ = _hold(chat)
    first = asyncio.create_task(chat.turn("the first message"))
    await asyncio.wait_for(running.wait(), 3)
    chat.agent = None
    await asyncio.sleep(1.0)
    second = asyncio.create_task(chat.turn("the second message"))  # it waits for the thread before the save does
    assert (await first).response_text == SAFE_FALLBACK_TEXT and (await second).response_text == "Tell me more."
    assert await chat.history() == [("user", "the first message"), ("assistant", SAFE_FALLBACK_TEXT),
                                    ("user", "the second message"), ("assistant", "Tell me more.")]


@pytest.mark.asyncio
@pytest.mark.parametrize("earlier", [False, True])
async def test_mvp_298_a_crisis_that_never_got_the_thread_is_in_the_history(monkeypatch, earlier):
    chat = Chat(monkeypatch, crisis_response_budget_seconds=0.3)
    if earlier:
        await chat.turn()
    async with chat.b._thread_lock(chat.key):
        result = await chat.turn(CRISIS_TEXT)
    assert "turn_timeout" in result.degraded
    before = [CALM_TEXT, "Tell me more."] if earlier else []
    assert [content for _, content in await chat.history()] == [*before, CRISIS_TEXT, result.response_text]
    with acting_as_user(USER):                                     # also a new thread belongs to its user
        assert len(await chat.b.get_thread_messages(THREAD)) == len(before) + 2


@pytest.mark.asyncio
async def test_mvp_298_a_stored_reply_keeps_the_limit_of_the_history(monkeypatch):
    chat = Chat(monkeypatch)
    old = [MessageEntry.user_message(f"m{i}").to_dict() for i in range(MAX_THREAD_MESSAGES)]
    await chat.graph.aupdate_state(chat.config, {"user_id": USER, "messages": old}, as_node="safety_postcheck")

    async def broken(state):
        raise RuntimeError("boom")
    chat.agent = broken
    await chat.turn()
    history = await chat.history()
    assert len(history) == MAX_THREAD_MESSAGES
    assert history[-3:] == [("user", old[-1]["content"]), ("user", CALM_TEXT), ("assistant", SAFE_FALLBACK_TEXT)]


# --- the save never gets in the way --------------------------------------------------------------------------------


def _break_agent(chat):
    async def broken(state):
        raise RuntimeError("boom")
    chat.agent = broken


@pytest.mark.asyncio
@pytest.mark.parametrize(("failure", "error_type"), [("raises", "ConnectionError"), ("hangs", "TimeoutError")])
@pytest.mark.parametrize("call", ["aget_state", "aupdate_state"])
async def test_mvp_298_a_save_that_fails_costs_only_the_history(monkeypatch, call, failure, error_type):
    monkeypatch.setattr(gb, "_WATCH_WRITE_SECONDS", 2.0)
    chat = Chat(monkeypatch)
    _break_agent(chat)

    async def down(*a, **k):
        if failure == "hangs":
            await asyncio.sleep(30)
        raise ConnectionError("no database")
    loop = asyncio.get_running_loop()
    with monkeypatch.context() as m, capture_logs() as logs:
        real = chat.b._watch_codes

        async def then_down(watch, deadline):                                  # from the end of the graph on
            codes = await real(watch, deadline)
            m.setattr(chat.graph, call, down)
            return codes
        m.setattr(chat.b, "_watch_codes", then_down)
        started = loop.time()
        result = await chat.turn()
        assert loop.time() - started < 1.5  # the reply does not wait for a save that hangs
        await chat.settle()
    assert (result.response_text, result.degraded) == (SAFE_FALLBACK_TEXT, ["graph_error"])
    [entry] = [e for e in logs if e["event"] == "orchestrator_shown_reply_not_stored"]
    assert (entry["log_level"], entry["error_type"]) == ("error", error_type)
    assert CALM_TEXT not in str(logs) and SAFE_FALLBACK_TEXT not in str(logs)
    # The thread is free again, and the history lacks that reply only.
    chat.agent = None
    assert (await chat.turn()).degraded == []
    assert await chat.history() == [("user", CALM_TEXT), ("user", CALM_TEXT), ("assistant", "Tell me more.")]


@pytest.mark.asyncio
@pytest.mark.parametrize("deleted", ["before the reply", "after the reply"])
async def test_mvp_298_a_deleted_thread_does_not_come_back(monkeypatch, deleted):
    chat = Chat(monkeypatch)
    _break_agent(chat)
    if deleted == "before the reply":
        real = chat.b._watch_codes

        async def deleted_meanwhile(watch, deadline):
            await chat.b.delete_threads([THREAD], user_id=USER)
            return await real(watch, deadline)
        monkeypatch.setattr(chat.b, "_watch_codes", deleted_meanwhile)
        await chat.turn()
    else:
        async with chat.b._thread_lock(chat.key):  # held, so that the deletion waits before the save
            deletion = asyncio.create_task(chat.b.delete_threads([THREAD], user_id=USER))
            await asyncio.sleep(0)
            chat.b._turn_settings = TurnSettings(turn_timeout_seconds=0.2)
            await chat.turn()
        assert await deletion == 0
    assert await chat.history() == [] and await chat.checkpoints() == 0


@pytest.mark.asyncio
async def test_mvp_298_a_turn_that_starts_the_thread_again_after_its_deletion_is_stored(monkeypatch):
    chat = Chat(monkeypatch)
    _break_agent(chat)
    lock = chat.b._thread_lock(chat.key)
    await lock.__aenter__()
    deletion = asyncio.create_task(chat.b.delete_threads([THREAD], user_id=USER))
    await asyncio.sleep(0)
    turn = asyncio.create_task(chat.turn())
    await asyncio.sleep(0.2)                                                  # the turn waits behind the deletion
    await lock.__aexit__(None, None, None)
    await deletion
    assert (await turn).response_text == SAFE_FALLBACK_TEXT
    assert await chat.history() == [("user", CALM_TEXT), ("assistant", SAFE_FALLBACK_TEXT)]


@pytest.mark.asyncio
async def test_mvp_298_a_client_that_left_was_shown_nothing(monkeypatch):
    chat = Chat(monkeypatch)
    running, _ = _hold(chat)
    turn = asyncio.create_task(chat.turn())
    await asyncio.wait_for(running.wait(), 3)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn
    assert await chat.history() == [("user", CALM_TEXT)]


@pytest.mark.asyncio
async def test_mvp_298_without_a_checkpointer_nothing_is_saved(monkeypatch):
    chat = Chat(monkeypatch, checkpointing=False)
    _break_agent(chat)
    with capture_logs() as logs:
        assert (await chat.turn()).response_text == SAFE_FALLBACK_TEXT
        await chat.settle()
    assert not [e for e in logs if e["event"] == "orchestrator_shown_reply_not_stored"]


@pytest.mark.asyncio
async def test_mvp_298_the_shutdown_waits_for_a_reply_that_is_not_stored_yet(monkeypatch):
    chat = Chat(monkeypatch)                                                                   # installs the nodes
    _break_agent(chat)
    runtime = ServiceRuntime(ServiceRuntimeSpec(service_name="orchestrator-service", environment="test",
                                                event_plane="publish_consume"))
    b = await OrchestratorGraphBuilder.from_runtime(runtime)
    b._safety_client = None
    real = b.get_compiled_graph().aupdate_state

    async def slow(*a, **k):
        await asyncio.sleep(0.5)
        return await real(*a, **k)
    monkeypatch.setattr(b.get_compiled_graph(), "aupdate_state", slow)
    result = await b.run_turn(user_id=USER, thread_id=THREAD, session_id="s1", message=CALM_TEXT, turn_id=uuid4(),
                              channel="ws")
    await stop_service_runtime(runtime)
    messages = (await b.get_compiled_graph().aget_state(chat.config)).values["messages"]
    assert [m["content"] for m in messages] == [CALM_TEXT, result.response_text]


@pytest.mark.asyncio
async def test_mvp_298_the_shutdown_gives_up_a_reply_that_cannot_be_stored_and_says_so(monkeypatch):
    monkeypatch.setattr(gb, "_LAST_WATCH_SAVE_SECONDS", 0.2)
    chat = Chat(monkeypatch, turn_timeout_seconds=0.2)
    async with chat.b._thread_lock(chat.key):
        await chat.turn()
        with capture_logs() as logs:
            await asyncio.wait_for(chat.b._finish_watches(), 1)
        await chat.settle()
    [entry] = [e for e in logs if e["event"] == "orchestrator_shown_replies_lost"]
    assert (entry["log_level"], entry["count"]) == ("error", 1) and THREAD not in str(logs)
