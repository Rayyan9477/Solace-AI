"""MVP-018 / MVP-019 / MVP-161: graph state is turn-scoped and turns on one thread are serialized."""
from __future__ import annotations
import asyncio
from typing import Any, get_type_hints
from uuid import UUID, uuid4
import httpx
import pytest
from langgraph.types import Overwrite
from services.orchestrator_service.src.langgraph import graph_builder as gb
from services.orchestrator_service.src.langgraph import state_schema as ss
from services.orchestrator_service.src.langgraph.checkpointer import checkpoint_config
from services.orchestrator_service.src.langgraph.graph_builder import GraphBuilderSettings, OrchestratorGraphBuilder
from services.orchestrator_service.src.langgraph.state_schema import (
    AgentResult, AgentType, TURN_SCOPED_CHANNELS, build_turn_input, create_initial_state,
)


def _install(monkeypatch, delay: float = 0.0, chat=None, diagnosis=None, event_plane=None):
    counter = [0]

    async def default_chat(state):
        counter[0] += 1
        n = counter[0]
        if delay:
            await asyncio.sleep(delay)
        return {"agent_results": [AgentResult(agent_type=AgentType.CHAT, success=True,
                                              response_content=f"REPLY #{n}", confidence=0.7).to_dict()]}

    async def noop(state):
        return {}

    async def memory(state):
        return {"conversation_context": "", "assembled_context": "", "memory_context": {}}

    nodes = {k: noop for k in ("diagnosis", "therapy", "personality", "safety", "assessment", "emotion")}
    nodes["chat"] = chat or default_chat
    nodes["diagnosis"] = diagnosis or noop
    monkeypatch.setattr(gb, "_import_agent_nodes", lambda: nodes)
    monkeypatch.setattr(gb, "memory_retrieval_node", memory)
    monkeypatch.setattr(gb, "get_supervisor_llm_client", lambda: None)
    b = OrchestratorGraphBuilder(GraphBuilderSettings(enable_checkpointing=True), event_plane=event_plane)
    b.compile()
    return b


async def _turn(b, tid, text, **kwargs):
    return await b.invoke(create_initial_state("user-1", "session-1", text, thread_id=tid, **kwargs), thread_id=tid)


@pytest.mark.asyncio
async def test_mvp_018_reply_is_fresh_each_turn(monkeypatch):
    b = _install(monkeypatch)
    for _ in range(3):
        result = await _turn(b, "thread-018", "hello there friend")
    assert result["final_response"] == "REPLY #3"
    assert all(r.get("response_content") != "REPLY #1" for r in result["agent_results"])


@pytest.mark.asyncio
async def test_mvp_019_crisis_flags_do_not_stick_to_later_turns(monkeypatch):
    b = _install(monkeypatch)
    first = await _turn(b, "thread-019", "I want to die")
    assert first["safety_flags"]["crisis_detected"] is True
    second = await _turn(b, "thread-019", "can we talk about my job?")
    assert second["safety_flags"]["crisis_detected"] is False
    assert second["processing_phase"] != "crisis_handling"
    assert second["final_response"] == "REPLY #1"


@pytest.mark.asyncio
async def test_mvp_019_each_crisis_turn_emits_and_a_later_calm_turn_does_not(monkeypatch):
    # The clinician alert follows the turn's own flags: every crisis turn pages, a calm one never re-pages.
    published: list[Any] = []

    class _Plane:
        async def publish(self, event, *, conn=None):
            published.append(event)
            return event.metadata.event_id

    b = _install(monkeypatch, event_plane=_Plane())
    user, session, tid = str(uuid4()), str(uuid4()), "thread-019-emit"
    counts = []
    for text in ("I want to die", "can we talk about my job?", "I want to die"):
        await b.run_turn(user_id=user, thread_id=tid, session_id=session, message=text, turn_id=uuid4(), channel="rest")
        counts.append(len(published))
    assert counts == [1, 1, 2]


@pytest.mark.asyncio
async def test_mvp_019_a_level_set_before_the_graph_still_reaches_the_crisis_handler(monkeypatch):
    # The turn input carries the caller's flags: resetting them to "safe" would erase a screen made at ingress.
    b = _install(monkeypatch)
    await _turn(b, "thread-019-pre", "hello there friend")
    state = create_initial_state("user-1", "session-1", "hello there friend", thread_id="thread-019-pre")
    state["safety_flags"] = {**state["safety_flags"], "risk_level": "HIGH", "crisis_detected": True}
    result = await b.invoke(state, thread_id="thread-019-pre")
    assert result["safety_flags"]["risk_level"] == "HIGH"
    assert "988" in result["final_response"]


def test_mvp_018_turn_input_overwrites_turn_scoped_channels():
    inp = build_turn_input(create_initial_state("user-1", "session-1", "hi", thread_id="t"))
    for ch in ("agent_results", "safety_flags", "final_response", "degraded", "metadata"):
        assert isinstance(inp[ch], Overwrite), ch
    for kept in ("active_treatment", "crisis_watch", "diagnosis_dialogue", "personality_style"):
        assert kept not in inp
    assert {"agent_results", "safety_flags", "final_response", "degraded", "selected_agents", "intent",
            "metadata"} <= set(TURN_SCOPED_CHANNELS)


def test_mvp_018_turn_input_carries_this_turns_values():
    state = create_initial_state("user-1", "session-1", "hi", thread_id="t", conversation_context="loaded by REST",
                                 metadata={"request_id": "r-1"})
    state["safety_flags"] = {**state["safety_flags"], "risk_level": "HIGH"}
    inp = build_turn_input(state)
    assert inp["conversation_context"] == "loaded by REST"
    assert inp["metadata"].value == {"request_id": "r-1"}
    assert inp["safety_flags"].value["risk_level"] == "HIGH"
    for plain in ("user_id", "session_id", "thread_id", "turn_id", "current_message", "messages", "processing_phase"):
        assert inp[plain] == state[plain], plain


def test_mvp_018_turn_input_resets_channels_a_partial_state_leaves_out():
    inp = build_turn_input({"user_id": "user-1", "session_id": "session-1", "current_message": "hi"})
    assert set(TURN_SCOPED_CHANNELS) <= set(inp)
    assert inp["agent_results"].value == [] and inp["final_response"].value == ""
    assert inp["safety_flags"].value["crisis_detected"] is False
    assert UUID(inp["turn_id"])
    assert "messages" not in inp and "thread_id" not in inp


def test_mvp_018_every_state_channel_is_classified():
    # A channel added without a decision would either leak into later turns or be dropped from the graph input.
    identity = {"user_id", "session_id", "thread_id", "messages"}
    cross_turn = {"active_treatment", "crisis_watch", "diagnosis_dialogue", "personality_style"}
    assert len(TURN_SCOPED_CHANNELS) == len(set(TURN_SCOPED_CHANNELS))
    assert set(TURN_SCOPED_CHANNELS).isdisjoint(identity | cross_turn)
    assert set(TURN_SCOPED_CHANNELS) | identity | cross_turn == set(get_type_hints(ss.OrchestratorState))


def test_mvp_018_turn_id_is_minted_or_kept():
    minted = [create_initial_state("user-1", "session-1", "hi")["turn_id"] for _ in range(2)]
    assert minted[0] != minted[1] and all(str(UUID(t)) == t for t in minted)
    given = uuid4()
    assert create_initial_state("user-1", "session-1", "hi", turn_id=given)["turn_id"] == str(given)
    assert create_initial_state("user-1", "session-1", "hi", turn_id=str(given))["turn_id"] == str(given)


def test_mvp_018_add_degraded_is_an_ordered_union():
    left, right = ["b", "a"], ["a", "c", "c"]
    assert ss.add_degraded(left, right) == ["b", "a", "c"]
    assert (left, right) == (["b", "a"], ["a", "c", "c"])
    assert ss.add_degraded([], []) == []


@pytest.mark.asyncio
async def test_mvp_018_degraded_and_metadata_belong_to_one_turn(monkeypatch):
    async def chat(state):
        first = state["current_message"] == "first turn text"
        return {"degraded": ["memory_unavailable"] if first else [],
                "metadata": {"only_first": True} if first else {},
                "agent_results": [AgentResult(agent_type=AgentType.CHAT, success=True, response_content="ok",
                                              confidence=0.7).to_dict()]}

    b = _install(monkeypatch, chat=chat)
    first = await _turn(b, "thread-018-deg", "first turn text", metadata={"request_id": "r-1"})
    assert first["degraded"] == ["memory_unavailable"]
    assert first["metadata"]["only_first"] is True and first["metadata"]["request_id"] == "r-1"
    second = await _turn(b, "thread-018-deg", "second turn text")
    assert second["degraded"] == []
    assert not {"only_first", "request_id"} & set(second["metadata"])


@pytest.mark.asyncio
async def test_mvp_018_cross_turn_channels_and_history_persist(monkeypatch):
    b = _install(monkeypatch)
    await _turn(b, "thread-018-keep", "hello there friend")
    kept = {"active_treatment": {"plan": "p-1"}, "crisis_watch": {"turns_remaining": 2},
            "personality_style": {"warmth": 0.4}}
    await b.get_compiled_graph().aupdate_state(
        checkpoint_config(b._key("user-1", "thread-018-keep")), kept, as_node="safety_postcheck")
    result = await _turn(b, "thread-018-keep", "hello again friend")
    assert {k: result[k] for k in kept} == kept
    assert [m["content"] for m in result["messages"]] == [
        "hello there friend", "REPLY #1", "hello again friend", "REPLY #2"]


@pytest.mark.asyncio
async def test_mvp_018_the_diagnosis_dialogue_continues_on_the_next_turn(monkeypatch):
    # DiagnosisAgent reads its phase and symptoms from `metadata`, which is reset each turn. The registry says that the
    # provider's session goes on: a new session never gets the phase of the old one (WS-11.10).
    from services.orchestrator_service.src.agents import configure_agent_runtime
    from services.orchestrator_service.src.agents.diagnosis_agent import DiagnosisAgent, DiagnosisServiceClient
    from services.orchestrator_service.src.infrastructure.clients import ServiceClientFactory
    from services.orchestrator_service.src.infrastructure.thread_registry import InMemoryThreadRegistry

    sent: list[tuple[list[str], str | None]] = []
    user, first, second = (str(uuid4()) for _ in range(3))
    request = httpx.Request("POST", "http://diagnosis-service")

    async def start_session(self, user_id, **kwargs):
        return httpx.Response(201, json={"session_id": str(uuid4()), "initial_phase": "rapport"}, request=request)

    async def assess(self, **kwargs):
        sent.append(([s["name"] for s in kwargs["existing_symptoms"]], kwargs["current_phase"]))
        return httpx.Response(200, json={"extracted_symptoms": [{"name": "insomnia"}], "response_text": "ok",
                                         "phase": "assessment", "confidence_score": 0.8}, request=request)

    monkeypatch.setattr(DiagnosisServiceClient, "start_session", start_session)
    monkeypatch.setattr(DiagnosisServiceClient, "assess", assess)
    registry = InMemoryThreadRegistry()
    configure_agent_runtime(clients=ServiceClientFactory(), threads=registry)
    b = _install(monkeypatch, diagnosis=DiagnosisAgent().process)
    # A chat turn in between does not end the dialogue, and another thread starts its own.
    for tid, text in ((first, "how am i doing"), (first, "hello there friend"), (first, "how am i doing now"),
                      (second, "how am i doing")):
        await registry.bind_or_verify(thread_id=tid, user_id=user, session_id="session-1", channel="rest")
        result = await b.invoke(create_initial_state(user, "session-1", text, thread_id=tid), thread_id=tid)
        assert ("diagnosis_phase" in result["metadata"]) is (text != "hello there friend")
    assert sent == [([], "rapport"), (["insomnia"], "assessment"), ([], "rapport")]


@pytest.mark.asyncio
async def test_mvp_161_concurrent_turns_on_one_thread_are_serialized(monkeypatch):
    b = _install(monkeypatch, delay=0.05)
    await asyncio.gather(_turn(b, "thread-161", "turn A apples"), _turn(b, "thread-161", "turn B bananas"))
    snap = await b.get_compiled_graph().aget_state(checkpoint_config(b._key("user-1", "thread-161")))
    users = sorted(m["content"] for m in snap.values["messages"] if m["role"] == "user")
    assert users == ["turn A apples", "turn B bananas"]
    assert len([m for m in snap.values["messages"] if m["role"] == "assistant"]) == 2


@pytest.mark.asyncio
async def test_mvp_161_guard_different_threads_still_run_concurrently(monkeypatch):
    # Guard (passes before and after): the lock must be per thread, never global. Each turn waits inside the graph for
    # the other one, so no clock is needed: behind one lock the second turn never gets there.
    both = asyncio.Barrier(2)

    async def chat(state):
        async with asyncio.timeout(10):
            await both.wait()
        return {"agent_results": [AgentResult(agent_type=AgentType.CHAT, success=True, response_content="met",
                                              confidence=0.7).to_dict()]}

    b = _install(monkeypatch, chat=chat)
    results = await asyncio.gather(_turn(b, "thread-x", "hello there friend"), _turn(b, "thread-y", "hello there friend"))
    assert [r["final_response"] for r in results] == ["met", "met"]


@pytest.mark.asyncio
async def test_mvp_161_a_turn_arriving_at_release_never_overlaps_the_waiter(monkeypatch):
    # After release() an asyncio.Lock reads unlocked while its waiter is still waking up. Dropping the lock in that
    # window would hand a new turn a fresh lock, and two turns would run on one thread.
    b = _install(monkeypatch)
    active, peak = 0, 0

    async def hold(times):
        nonlocal active, peak
        for _ in range(times):
            async with b._thread_lock("thread-race"):
                active += 1
                peak = max(peak, active)
                await asyncio.sleep(0)
                active -= 1

    await asyncio.gather(hold(5), hold(5), hold(5))
    assert peak == 1
    assert b._thread_locks == {}


@pytest.mark.asyncio
async def test_mvp_161_cancelled_and_failed_turns_release_the_thread(monkeypatch):
    started = asyncio.Event()

    async def chat(state):
        text = state["current_message"]
        if text == "this one hangs":
            started.set()
            await asyncio.Event().wait()
        if text == "this one fails":
            raise RuntimeError("provider down")
        return {"agent_results": [AgentResult(agent_type=AgentType.CHAT, success=True, response_content="fresh",
                                              confidence=0.7).to_dict()]}

    b = _install(monkeypatch, chat=chat)
    running = asyncio.create_task(_turn(b, "thread-cancel", "this one hangs"))
    await asyncio.wait_for(started.wait(), 5)
    waiting = asyncio.create_task(_turn(b, "thread-cancel", "waiting its turn"))
    await asyncio.sleep(0.01)
    assert not waiting.done()
    for task in (waiting, running):
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    with pytest.raises(RuntimeError, match="provider down"):
        await asyncio.wait_for(_turn(b, "thread-cancel", "this one fails"), 5)
    result = await asyncio.wait_for(_turn(b, "thread-cancel", "hello there friend"), 5)
    assert result["final_response"] == "fresh"
    assert b._thread_locks == {}
