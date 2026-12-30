"""MVP-073: the general-chat LLM sees the earlier turns of the same thread, and an LLM outage is reported."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from uuid import uuid4

import pytest
from prometheus_client import REGISTRY
from pydantic import ValidationError
from structlog.testing import capture_logs

from services.orchestrator_service.src import main
from services.orchestrator_service.src.agents import chat_agent
from services.orchestrator_service.src.agents.chat_agent import ChatAgent, ChatAgentSettings
from services.orchestrator_service.src.langgraph import crisis_screen as cs
from services.orchestrator_service.src.langgraph import graph_builder as gb
from services.orchestrator_service.src.langgraph.graph_builder import GraphBuilderSettings, OrchestratorGraphBuilder
from services.orchestrator_service.src.langgraph.state_schema import MessageEntry, create_initial_state
from services.shared.infrastructure.llm_client import LLMUnavailableError

FIRST = "my dog Max died yesterday and I am really sad about it"
REPLY = "I'm so sorry about Max."
CURRENT = "I keep thinking about him all the time lately honestly"


class RecordingLLM:
    def __init__(self, exc=None, available=True, delay=0.0):
        self.calls, self.exc, self.is_available, self.delay = [], exc, available, delay

    async def generate(self, **kwargs):
        self.calls.append(kwargs)
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.exc:
            raise self.exc
        return REPLY


def _user(text):
    return MessageEntry.user_message(text).to_dict()


def _assistant(text):
    return MessageEntry.assistant_message(text, metadata={"x": 1}).to_dict()


def _state(*messages):
    s = create_initial_state("user-1", "s1", CURRENT)
    s["messages"] = list(messages) or [_user(FIRST), _assistant(REPLY), _user(CURRENT)]
    return s


async def _history(*messages):
    llm = RecordingLLM()
    await ChatAgent(llm_client=llm).process(_state(*messages))
    return llm.calls[0]["conversation_history"]


def _fallbacks(reason):
    labels = {"service": "orchestrator-service", "reason": reason}
    return REGISTRY.get_sample_value("solace_llm_fallback_total", labels) or 0.0


@pytest.mark.asyncio
async def test_mvp_073_chat_llm_receives_prior_turns():
    assert await _history() == [{"role": "user", "content": FIRST}, {"role": "assistant", "content": REPLY}]


@pytest.mark.asyncio
async def test_mvp_073_the_first_turn_has_no_history():
    assert await _history(_user(CURRENT)) is None


@pytest.mark.asyncio
async def test_mvp_073_a_user_turn_without_a_reply_is_kept():
    # A turn that failed left its message in the thread, with no reply after it.
    assert await _history(_user(FIRST), _user("are you there?"), _user(CURRENT)) == [
        {"role": "user", "content": FIRST}, {"role": "user", "content": "are you there?"},
    ]


@pytest.mark.asyncio
async def test_mvp_073_a_message_sent_twice_is_in_the_history_once():
    assert await _history(_user(CURRENT), _user(CURRENT)) == [{"role": "user", "content": CURRENT}]


@pytest.mark.asyncio
@pytest.mark.parametrize("last", [_user("something else"), _assistant(CURRENT)], ids=["other text", "other role"])
async def test_mvp_073_a_last_entry_that_is_not_the_current_message_is_kept(last):
    history = await _history(_user(FIRST), last)
    assert history[-1] == {"role": last["role"], "content": last["content"]} and len(history) == 2


@pytest.mark.asyncio
async def test_mvp_073_system_and_blank_entries_are_left_out():
    system = {**_user("internal note"), "role": "system"}
    blank = [_assistant(""), _user("  \n"), {**_assistant("x"), "content": None}, {**_user("x"), "content": 7}]
    assert await _history(system, _user(FIRST), *blank, _user(CURRENT)) == [{"role": "user", "content": FIRST}]


@pytest.mark.asyncio
async def test_mvp_073_history_is_the_ten_newest_real_turns():
    turns = [(_user if i % 2 == 0 else _assistant)(f"turn {i}") for i in range(14)]
    # The entries that are left out do not use up the ten.
    history = await _history(*turns, _assistant(""), _user(CURRENT))
    assert [h["content"] for h in history] == [f"turn {i}" for i in range(4, 14)]


@pytest.mark.asyncio
async def test_mvp_073_memory_context_stays_apart_from_the_history():
    llm, state = RecordingLLM(), _state()
    state["assembled_context"] = "The user has a dog."
    await ChatAgent(llm_client=llm).process(state)
    [pinned] = llm.calls[0]["pinned_context"]  # data, never a part of our own prompt (WS-09.F7)
    assert pinned["role"] == "user" and pinned["content"].endswith("\n\nThe user has a dog.")
    assert "dog." not in str(llm.calls[0]["conversation_history"]) + llm.calls[0]["system_prompt"]
    assert llm.calls[0]["user_message"] == CURRENT and not llm.calls[0].get("context")
    assert "metadata" not in llm.calls[0]  # D-04: no ids leave the orchestrator


@pytest.mark.asyncio
async def test_mvp_073_llm_outage_is_degraded_not_silent():
    out = await ChatAgent(llm_client=RecordingLLM(exc=LLMUnavailableError("timeout"))).process(_state())
    template = await ChatAgent().process(_state())
    assert out["degraded"] == ["llm_unavailable"]
    assert out["agent_results"][0]["response_content"] == template["agent_results"][0]["response_content"]
    # The template is an answer of the chat agent: TurnResult.agents leaves out what is marked as a fallback.
    assert "fallback_mode" not in out["agent_results"][0]["metadata"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exc", "reason"),
    [
        *((LLMUnavailableError(r), r) for r in ("not_configured", "disabled", "timeout", "provider_error", "empty_response")),
        (RuntimeError("bug"), "error"),
    ],
    ids=lambda v: v if isinstance(v, str) else "",
)
async def test_mvp_073_each_failure_counts_once_under_its_reason(exc, reason):
    before = _fallbacks(reason)
    out = await ChatAgent(llm_client=RecordingLLM(exc=exc)).process(_state())
    assert _fallbacks(reason) == before + 1
    assert out["degraded"] == ["llm_unavailable"] and out["agent_results"][0]["response_content"]


@pytest.mark.asyncio
async def test_mvp_073_a_slow_llm_gives_the_template_in_time():
    before = _fallbacks("timeout")
    agent = ChatAgent(ChatAgentSettings(llm_timeout_seconds=0.05), llm_client=RecordingLLM(delay=30))
    out = await asyncio.wait_for(agent.process(_state()), 5)
    assert out["degraded"] == ["llm_unavailable"] and out["agent_results"][0]["response_content"]
    assert _fallbacks("timeout") == before + 1


def test_mvp_073_the_llm_timeout_stays_below_the_turn():
    # Up to 9 s of the 20 s turn are gone before the chat agent: safety check, memory, classifier.
    assert ChatAgentSettings().llm_timeout_seconds == 10.0
    for value in (0, 10.1):
        with pytest.raises(ValidationError):
            ChatAgentSettings(llm_timeout_seconds=value)


@pytest.fixture
def chat_module(monkeypatch):
    """The module's client and agent, empty as in a new process, and put back after the test."""
    monkeypatch.setattr(chat_agent, "_llm_client", None)
    monkeypatch.setattr(chat_agent, "_cached_chat_agent", None)
    return chat_agent


@pytest.mark.parametrize("client", [None, RecordingLLM(available=False), RecordingLLM()], ids=["no client", "LLM off", "LLM on"])
@pytest.mark.parametrize(
    ("name", "value"),
    [("LLM_TIMEOUT_SECONDS", "15"), ("LLM_TIMEOUT_SECONDS", "0"), ("LLM_TIMEOUT_SECONDS", "ten"),
     ("MAX_RESPONSE_LENGTH", "5"), ("DEFAULT_WARMTH", "2")],
)
def test_mvp_073_a_bad_setting_is_refused_when_the_client_is_configured(monkeypatch, chat_module, name, value, client):
    monkeypatch.setenv(f"ORCHESTRATOR_CHAT_AGENT_{name}", value)
    with pytest.raises(ValidationError):
        chat_module.configure_chat_agent_llm(client)
    assert chat_module._llm_client is None and chat_module._cached_chat_agent is None


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ["10", "15"])
async def test_mvp_073_the_service_does_not_start_with_a_bad_timeout(monkeypatch, chat_module, value):
    from fastapi import FastAPI

    from services.orchestrator_service.src.langgraph import supervisor
    from solace_infrastructure.runtime import ServiceRuntime

    async def nothing(*args, **kwargs):
        return None

    async def bridge(**kwargs):
        return SimpleNamespace(stop=nothing)

    @asynccontextmanager
    async def runtime(app, spec):
        started_runtime = ServiceRuntime(spec)
        started_runtime.pg_pool = object()
        yield started_runtime

    llm = SimpleNamespace(initialize=nothing, shutdown=nothing, readiness=nothing, is_available=False)
    monkeypatch.setattr(supervisor, "_supervisor_llm_client", None)
    monkeypatch.setattr(main, "service_runtime", runtime)
    monkeypatch.setattr(main, "initialize_event_bridge", bridge)
    monkeypatch.setattr(main, "UnifiedLLMClient", lambda settings: llm)
    monkeypatch.setenv("ORCHESTRATOR_CHAT_AGENT_LLM_TIMEOUT_SECONDS", value)
    started = False
    try:
        async with main.lifespan(FastAPI()):
            started = True
    except ValidationError as exc:
        assert exc.title == "ChatAgentSettings"
    assert started is (value == "10")


@pytest.mark.asyncio
async def test_mvp_073_turns_use_the_agent_that_start_up_checked(monkeypatch, chat_module):
    llm = RecordingLLM()
    chat_module.configure_chat_agent_llm(llm)
    agent = chat_module._cached_chat_agent
    # The turn does not read the settings again, so it cannot fail on them.
    monkeypatch.setenv("ORCHESTRATOR_CHAT_AGENT_LLM_TIMEOUT_SECONDS", "15")
    out = await chat_module.chat_agent_node(_state())
    assert out["agent_results"][0]["response_content"] == REPLY and len(llm.calls) == 1
    assert chat_module._cached_chat_agent is agent


@pytest.mark.asyncio
async def test_mvp_073_a_new_client_replaces_the_agent(chat_module):
    old, new = RecordingLLM(), RecordingLLM()
    chat_module.configure_chat_agent_llm(old)
    chat_module.configure_chat_agent_llm(new)
    await chat_module.chat_agent_node(_state())
    assert (len(old.calls), len(new.calls)) == (0, 1)


@pytest.mark.asyncio
async def test_mvp_073_cancellation_is_not_swallowed():
    task = asyncio.create_task(ChatAgent(llm_client=RecordingLLM(delay=30)).process(_state()))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
@pytest.mark.parametrize("llm", [None, RecordingLLM(available=False)], ids=["no client", "LLM off"])
async def test_mvp_073_templates_are_normal_while_the_llm_is_off(llm):
    out = await ChatAgent(llm_client=llm).process(_state())  # D-04
    assert "degraded" not in out and out["agent_results"][0]["response_content"]
    assert llm is None or not llm.calls


@pytest.mark.asyncio
async def test_mvp_073_an_answered_turn_is_not_degraded():
    out = await ChatAgent(llm_client=RecordingLLM()).process(_state())
    assert "degraded" not in out and out["agent_results"][0]["response_content"] == REPLY


@pytest.mark.asyncio
@pytest.mark.parametrize("exc", [None, RuntimeError(f"bad prompt: {CURRENT} {FIRST}"), LLMUnavailableError("timeout")])
async def test_mvp_073_the_log_has_no_message_text(exc):
    with capture_logs() as logs:
        await ChatAgent(llm_client=RecordingLLM(exc=exc)).process(_state())
    assert not any(text in repr(logs) for text in (CURRENT, FIRST, REPLY))
    failed = [entry for entry in logs if entry["event"] == "chat_agent_llm_failed"]
    if isinstance(exc, RuntimeError):
        assert (failed[0]["reason"], failed[0]["error_type"]) == ("error", "RuntimeError")
    assert len(failed) == (0 if exc is None else 1)


@pytest.mark.asyncio
async def test_mvp_073_through_the_graph_the_second_turn_has_the_first(monkeypatch):
    llm = RecordingLLM()
    agent = ChatAgent(llm_client=llm)

    async def noop(state):
        return {}

    async def memory(state):
        return {"conversation_context": "", "assembled_context": "", "memory_context": {}}

    nodes = {k: noop for k in ("diagnosis", "therapy", "personality", "safety", "assessment", "emotion")}
    monkeypatch.setattr(gb, "_import_agent_nodes", lambda: {**nodes, "chat": agent.process})
    monkeypatch.setattr(gb, "memory_retrieval_node", memory)
    monkeypatch.setattr(gb, "get_supervisor_llm_client", lambda: None)
    cs.warm_up()
    builder = OrchestratorGraphBuilder(GraphBuilderSettings(enable_checkpointing=True))
    builder.compile()

    user = str(uuid4())  # one user: the same thread id of another one is another thread

    async def turn(text):
        return await builder.run_turn(user_id=user, thread_id="t-073", session_id="s1", message=text,
                                      turn_id=uuid4(), channel="rest")

    first_text, second_text = "we went to the lake with the whole family", "the water was colder than we all expected"
    first = await turn(first_text)
    llm.exc = LLMUnavailableError("provider_error")
    second = await turn(second_text)
    assert first.degraded == [] and first.response_text == REPLY
    assert [call["conversation_history"] for call in llm.calls] == [
        None, [{"role": "user", "content": first_text}, {"role": "assistant", "content": REPLY}],
    ]
    assert second.degraded == ["llm_unavailable"] and second.response_text
    assert second.agents == first.agents == ["chat"]
