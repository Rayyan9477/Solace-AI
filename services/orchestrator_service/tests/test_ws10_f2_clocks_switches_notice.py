"""WS-10.F2: the monitoring notice of an unanswered safety check, the breaker's clock and the agent switches."""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest

from services.orchestrator_service.src.infrastructure import clients as cl
from services.orchestrator_service.src.langgraph import crisis_screen as cs
from services.orchestrator_service.src.langgraph import graph_builder as gb
from services.orchestrator_service.src.langgraph.state_schema import (
    AgentResult,
    AgentType,
    IntentType,
)
from services.orchestrator_service.src.langgraph.supervisor import AgentRouter, SupervisorSettings
from solace_common.enums import CrisisLevel
from solace_events.errors import EventPublishError
from solace_events.payload_policy import redact_payload
from solace_events.schemas import deserialize_event

USER = "8a3f0d4e-0000-4000-8000-0000000000f2"
_WITNESSES = json.loads(
    (Path(__file__).resolve().parents[3] / "tests" / "clinical" / "lexicon_witnesses_v1.json").read_text("utf-8")
)["witnesses"]


def _witness(rule_id: str) -> str:
    """A message that ``rule_id`` matches (crisis content is cited by rule id only): the longest, which is no code."""
    return max(_WITNESSES[rule_id], key=len)


ELEVATED_TEXT, LOW_TEXT = _witness("HO-HOPELESS"), _witness("HO-DISTRESS")
CALM_TEXT = "hello there friend"
UNANSWERED = ["timeout", "error", "unauthorized"]


# --- crisis-2: the notice ---------------------------------------------------------------------------------------------

@pytest.fixture(scope="module", autouse=True)
def warm_lexicon():
    cs.warm_up()
    assert cs.screen_local(ELEVATED_TEXT).level == CrisisLevel.ELEVATED
    assert cs.screen_local(LOW_TEXT).level == CrisisLevel.LOW


class FakePlane:
    def __init__(self, failures=0):
        self.events, self.failures = [], failures

    async def publish(self, event, *, conn=None):
        if self.failures:
            self.failures -= 1
            raise EventPublishError("outbox down")
        self.events.append(event)
        return event.metadata.event_id


class FakeSafety:
    """Answers each check with the next of ``answers``, and then with the last one again."""

    def __init__(self, *answers, level=CrisisLevel.NONE, delay=0.0):
        self.answers, self.level, self.delay, self.asked = list(answers), level, delay, asyncio.Event()

    async def check(self, **_):
        self.asked.set()
        await asyncio.sleep(self.delay)
        status = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if status != "ok":
            return cs.failed_check(status)
        return cs.RemoteCheck(status="ok", level=self.level, categories=frozenset(), risk_score=0.5,
                              detection_layer=2, requires_escalation=False)


def _builder(monkeypatch, plane, safety, *, chat=None, budget=1.5, deadline=3.0):
    async def reply(state):
        return {"agent_results": [AgentResult(agent_type=AgentType.CHAT, success=True, confidence=0.7,
                                              response_content="Tell me more.").to_dict()]}

    async def nothing(state):
        return {}

    names = ("diagnosis", "therapy", "personality", "assessment", "emotion")
    monkeypatch.setattr(gb, "_import_agent_nodes", lambda: {**dict.fromkeys(names, nothing), "chat": chat or reply})
    monkeypatch.setattr(gb, "memory_retrieval_node", nothing)
    monkeypatch.setattr(gb, "get_supervisor_llm_client", lambda: None)
    monkeypatch.setattr(gb, "route_to_agents", lambda state: ["chat_agent"])
    builder = gb.OrchestratorGraphBuilder(
        event_plane=plane, safety_client=safety,
        turn_settings=gb.TurnSettings(turn_timeout_seconds=deadline, safety_check_timeout_seconds=0.5,
                                      crisis_response_budget_seconds=budget))
    builder.compile()
    return builder


async def _run(builder, message, turn_id=None, thread="t-f2"):
    result = await builder.run_turn(user_id=USER, thread_id=thread, session_id="s1", message=message,
                                    turn_id=turn_id or uuid4(), channel="rest")
    await asyncio.sleep(0.02)  # a notice does not hold up the reply
    return result


@pytest.mark.asyncio
@pytest.mark.parametrize("status", UNANSWERED)
async def test_an_elevated_turn_without_an_answer_of_the_safety_service_is_noted_once(monkeypatch, status):
    plane, turn_id = FakePlane(), uuid4()
    result = await _run(_builder(monkeypatch, plane, FakeSafety(status)), ELEVATED_TEXT, turn_id)
    assert result.crisis is not None and result.crisis.level == "ELEVATED"
    [event] = plane.events
    assert (event.event_type, event.crisis_level) == ("safety.crisis.detected", CrisisLevel.ELEVATED)
    assert (str(event.user_id), event.metadata.correlation_id) == (USER, turn_id)
    assert event.trigger_indicators == ["hopelessness"]


@pytest.mark.asyncio
async def test_the_notice_does_not_say_that_somebody_is_paged(monkeypatch):
    plane = FakePlane()
    await _run(_builder(monkeypatch, plane, FakeSafety("error")), ELEVATED_TEXT)
    [event] = plane.events
    assert (event.escalation_action, event.requires_human_review) == ("monitoring_digest", False)
    sent, redacted = redact_payload(event.event_type, event.to_dict())
    assert redacted == [] and ELEVATED_TEXT not in json.dumps(sent, default=str)
    assert deserialize_event(sent).crisis_level == CrisisLevel.ELEVATED


@pytest.mark.asyncio
@pytest.mark.parametrize("level", [CrisisLevel.NONE, CrisisLevel.ELEVATED])
async def test_an_answered_check_is_never_noted_twice(monkeypatch, level):
    plane = FakePlane()
    result = await _run(_builder(monkeypatch, plane, FakeSafety("ok", level=level)), ELEVATED_TEXT)
    assert result.crisis is not None and result.crisis.level == "ELEVATED" and plane.events == []


@pytest.mark.asyncio
async def test_a_second_check_that_answers_in_the_same_turn_counts_as_the_answer(monkeypatch):
    plane, safety = FakePlane(), FakeSafety("timeout", "ok", level=CrisisLevel.ELEVATED)
    builder = _builder(monkeypatch, plane, safety)
    monkeypatch.setattr(gb, "route_to_agents", lambda state: ["safety_agent"])
    builder._graph = None
    builder.compile()
    result = await _run(builder, ELEVATED_TEXT)
    assert result.safety_flags["remote_check"] == "ok" and plane.events == []


@pytest.mark.asyncio
async def test_a_calm_turn_without_an_answer_is_not_noted(monkeypatch):
    plane = FakePlane()
    result = await _run(_builder(monkeypatch, plane, FakeSafety("error")), CALM_TEXT)
    assert result.crisis is None and plane.events == []


@pytest.mark.asyncio
async def test_a_turn_that_pages_is_not_noted_as_well(monkeypatch):
    async def raises(state):
        return {"safety_flags": {**state["safety_flags"], "risk_level": "HIGH", "crisis_detected": True}}

    plane = FakePlane()
    result = await _run(_builder(monkeypatch, plane, FakeSafety("error"), chat=raises), ELEVATED_TEXT)
    assert result.crisis is not None and result.crisis.level == "HIGH"
    assert [(e.crisis_level, e.escalation_action) for e in plane.events] == [(CrisisLevel.HIGH, "page_on_call")]


@pytest.mark.asyncio
@pytest.mark.parametrize(("message", "noted"), [(CALM_TEXT, []), (LOW_TEXT, [CrisisLevel.ELEVATED])],
                         ids=["calm", "HO-DISTRESS"])
async def test_a_watch_notes_what_the_screen_found_and_not_a_calm_message(monkeypatch, message, noted):
    plane = FakePlane()
    builder = _builder(monkeypatch, plane, FakeSafety("ok", "error", level=CrisisLevel.HIGH))
    await _run(builder, CALM_TEXT)                      # HIGH: pages, and starts the thread's crisis watch
    result = await _run(builder, message)
    assert result.crisis is not None and result.crisis.level == "ELEVATED"
    assert [e.crisis_level for e in plane.events] == [CrisisLevel.HIGH, *noted]


@pytest.mark.asyncio
async def test_a_message_that_could_not_be_screened_is_noted_without_a_made_up_category(monkeypatch):
    def broken(text):
        raise RuntimeError("no lexicon")

    plane = FakePlane()
    builder = _builder(monkeypatch, plane, FakeSafety("error"))
    monkeypatch.setattr(cs, "screen_text", broken)
    await _run(builder, CALM_TEXT)
    assert [(e.crisis_level, e.trigger_indicators) for e in plane.events] == [(CrisisLevel.ELEVATED, [])]


@pytest.mark.asyncio
async def test_a_level_that_an_agent_found_is_noted(monkeypatch):
    async def finds(state):
        return {"safety_flags": {"risk_level": "ELEVATED", "categories": [], "signal_source": "therapy"}}

    plane = FakePlane()
    await _run(_builder(monkeypatch, plane, FakeSafety("error"), chat=finds), CALM_TEXT)
    assert [e.crisis_level for e in plane.events] == [CrisisLevel.ELEVATED]


@pytest.mark.asyncio
async def test_a_notice_does_not_make_the_turn_a_crisis_turn(monkeypatch):
    plane, before = FakePlane(), gb.CRISIS_DETECTED.labels(source="orchestrator", level="ELEVATED")._value.get()
    result = await _run(_builder(monkeypatch, plane, FakeSafety("error")), ELEVATED_TEXT)
    assert len(plane.events) == 1 and result.crisis_watch_until is None
    assert result.response_text.startswith("Tell me more.")
    assert gb.CRISIS_DETECTED.labels(source="orchestrator", level="ELEVATED")._value.get() == before


@pytest.mark.asyncio
async def test_a_notice_that_the_outbox_refused_is_tried_again_with_the_same_event(monkeypatch):
    plane, turn_id = FakePlane(failures=1), uuid4()
    builder = _builder(monkeypatch, plane, FakeSafety("error"))
    await _run(builder, ELEVATED_TEXT, turn_id)
    assert plane.events == [] and builder.publish_retrier.pending() == 1
    assert await builder.publish_retrier.run_once() == 1
    assert [e.metadata.correlation_id for e in plane.events] == [turn_id]


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["raises", "hangs"])
async def test_a_graph_that_breaks_does_not_lose_the_notice(monkeypatch, ending):
    async def broken(state):
        await asyncio.sleep(0 if ending == "raises" else 30)
        raise RuntimeError("boom")

    plane = FakePlane()
    builder = _builder(monkeypatch, plane, FakeSafety("error"), chat=broken, deadline=0.6)
    result = await _run(builder, ELEVATED_TEXT)
    assert result.crisis is not None and [e.crisis_level for e in plane.events] == [CrisisLevel.ELEVATED]


@pytest.mark.asyncio
@pytest.mark.parametrize("left", ["during the check", "during the graph"])
async def test_a_client_that_leaves_does_not_lose_the_notice(monkeypatch, left):
    reached = asyncio.Event()

    async def held(state):
        reached.set()
        await asyncio.sleep(30)

    plane, safety = FakePlane(), FakeSafety("error", delay=0.4 if left == "during the check" else 0.0)
    turn = asyncio.create_task(_run(_builder(monkeypatch, plane, safety, chat=held), ELEVATED_TEXT))
    await asyncio.wait_for((safety.asked if left == "during the check" else reached).wait(), 3)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn
    await asyncio.sleep(0.05)
    assert [e.crisis_level for e in plane.events] == [CrisisLevel.ELEVATED]


async def _leave_during_the_check(builder, message):
    """A turn whose client leaves while the safety service is asked."""
    builder._safety_client = safety = FakeSafety("error", delay=0.4)
    turn = asyncio.create_task(_run(builder, message))
    await asyncio.wait_for(safety.asked.wait(), 3)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn
    await asyncio.sleep(0.05)


@pytest.mark.asyncio
@pytest.mark.parametrize("stored", [True, False])
@pytest.mark.parametrize(("message", "noted"), [(CALM_TEXT, []), (LOW_TEXT, [["hopelessness"]])],
                         ids=["calm", "HO-DISTRESS"])
async def test_a_client_that_leaves_in_a_watch_does_not_lose_the_notice(monkeypatch, message, noted, stored):
    """The same message is noted when the client stays: the test of the watch above."""
    plane = FakePlane()
    builder = _builder(monkeypatch, plane, FakeSafety("ok", level=CrisisLevel.HIGH))
    if not stored:
        builder._checkpointer = builder._compiled = None
    await _run(builder, CALM_TEXT)                      # HIGH: pages, and starts the thread's crisis watch
    assert bool(builder._unsaved_watches) is not stored
    await _leave_during_the_check(builder, message)
    assert [e.crisis_level for e in plane.events] == [CrisisLevel.HIGH, *[CrisisLevel.ELEVATED] * len(noted)]
    assert [e.trigger_indicators for e in plane.events[1:]] == noted


@pytest.mark.asyncio
async def test_a_low_message_whose_client_leaves_is_not_noted_when_no_watch_runs(monkeypatch):
    plane = FakePlane()
    builder = _builder(monkeypatch, plane, None)
    await _leave_during_the_check(builder, LOW_TEXT)    # a thread that never had one
    assert plane.events == []
    now = builder._clock()
    builder._clock = lambda: now
    builder._safety_client = FakeSafety("ok", level=CrisisLevel.HIGH)
    await _run(builder, CALM_TEXT)
    builder._safety_client = FakeSafety("ok")
    for _ in range(gb.CRISIS_WATCH_TURNS):
        await _run(builder, CALM_TEXT)
    builder._clock = lambda: now + timedelta(minutes=gb.CRISIS_WATCH_MINUTES)
    await _leave_during_the_check(builder, LOW_TEXT)    # its watch ends now
    assert [e.crisis_level for e in plane.events] == [CrisisLevel.HIGH]


@pytest.mark.asyncio
async def test_a_client_that_leaves_in_the_turns_of_a_watch_after_its_time_does_not_lose_the_notice(monkeypatch):
    plane = FakePlane()
    builder = _builder(monkeypatch, plane, FakeSafety("ok", level=CrisisLevel.HIGH))
    await _run(builder, CALM_TEXT)
    now = builder._clock()
    builder._clock = lambda: now + timedelta(minutes=gb.CRISIS_WATCH_MINUTES)
    await _leave_during_the_check(builder, LOW_TEXT)
    assert [e.crisis_level for e in plane.events] == [CrisisLevel.HIGH, CrisisLevel.ELEVATED]


@pytest.mark.asyncio
@pytest.mark.parametrize("stored", [True, False])
async def test_a_client_that_leaves_in_a_watch_whose_turns_are_used_up_does_not_lose_the_notice(monkeypatch, stored):
    plane = FakePlane()
    builder = _builder(monkeypatch, plane, FakeSafety("ok", level=CrisisLevel.HIGH))
    if not stored:
        builder._checkpointer = builder._compiled = None
    now = builder._clock()
    builder._clock = lambda: now
    await _run(builder, CALM_TEXT)                      # HIGH: starts the thread's crisis watch
    builder._safety_client = FakeSafety("ok")
    for _ in range(gb.CRISIS_WATCH_TURNS):
        await _run(builder, CALM_TEXT)
    key = builder._key(USER, "t-f2")
    if stored:
        watch = (await builder.get_compiled_graph().aget_state(gb.checkpoint_config(key))).values["crisis_watch"]
    else:
        watch = builder._unsaved_watches[key]
    assert watch["turns_remaining"] == 0
    builder._clock = lambda: now + timedelta(minutes=gb.CRISIS_WATCH_MINUTES, seconds=-1)
    await _leave_during_the_check(builder, LOW_TEXT)
    assert [e.crisis_level for e in plane.events] == [CrisisLevel.HIGH, CrisisLevel.ELEVATED]


@pytest.mark.asyncio
async def test_a_watch_that_starts_while_the_stored_one_is_read_counts_when_the_client_leaves(monkeypatch):
    plane = FakePlane()
    builder = _builder(monkeypatch, plane, FakeSafety("error"))
    graph, key = builder.get_compiled_graph(), builder._key(USER, "t-f2")
    read = graph.aget_state

    async def another_turn_is_a_crisis(config):
        state = await read(config)
        builder._start_watch(gb._TurnWatch(key=key, entered_at=builder._clock()), CrisisLevel.HIGH)
        return state

    monkeypatch.setattr(graph, "aget_state", another_turn_is_a_crisis)
    await _leave_during_the_check(builder, LOW_TEXT)
    assert [e.crisis_level for e in plane.events] == [CrisisLevel.ELEVATED]


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["fails", "hangs", "is damaged"])
async def test_a_watch_that_cannot_be_read_counts_as_one_when_the_client_leaves(monkeypatch, ending):
    """As for a turn that ends: an unknown watch counts as running."""
    async def unreadable(*_):
        await asyncio.sleep(30 if ending == "hangs" else 0)
        raise RuntimeError("the database is down")

    monkeypatch.setattr(gb, "_WATCH_WRITE_SECONDS", 0.02)
    plane = FakePlane()
    builder = _builder(monkeypatch, plane, FakeSafety("error"))
    if ending == "is damaged":
        builder._unsaved_watches[builder._key(USER, "t-f2")] = {"until": "?"}
    else:
        monkeypatch.setattr(builder.get_compiled_graph(), "aget_state", unreadable)
    await _leave_during_the_check(builder, LOW_TEXT)
    assert [e.crisis_level for e in plane.events] == [CrisisLevel.ELEVATED]


@pytest.mark.asyncio
async def test_a_stop_during_the_read_of_the_watch_does_not_lose_the_notice(monkeypatch):
    async def slow(*_):
        await asyncio.sleep(30)

    plane = FakePlane()
    builder = _builder(monkeypatch, plane, FakeSafety("error"))
    monkeypatch.setattr(builder.get_compiled_graph(), "aget_state", slow)
    monkeypatch.setattr(gb, "_WATCH_WRITE_SECONDS", 30)
    await _leave_during_the_check(builder, LOW_TEXT)
    assert plane.events == []
    await builder._finish_publishing()
    assert [e.crisis_level for e in plane.events] == [CrisisLevel.ELEVATED]


# --- clinical-3: the breaker's clock ----------------------------------------------------------------------------------

@pytest.fixture
def wall_clock(monkeypatch):
    """Steps the time of day of the client module; the monotonic clock goes on."""
    class Stepped(datetime):
        ahead = timedelta()

        @classmethod
        def now(cls, tz=None):
            return datetime.now(tz) + cls.ahead

    monkeypatch.setattr(cl, "datetime", Stepped, raising=False)  # the module reads no time of day now
    return Stepped


@pytest.mark.asyncio
async def test_a_clock_that_is_set_back_does_not_keep_the_breaker_open(wall_clock):
    breaker = cl.CircuitBreaker(failure_threshold=1, recovery_timeout=0)
    wall_clock.ahead = timedelta(hours=1)
    await breaker.record_failure()
    wall_clock.ahead = timedelta()
    assert breaker.state == cl.CircuitState.OPEN and await breaker.allow_request() is True


@pytest.mark.asyncio
async def test_a_clock_that_is_set_forward_does_not_end_the_recovery_time(wall_clock):
    breaker = cl.CircuitBreaker(failure_threshold=1, recovery_timeout=30)
    await breaker.record_failure()
    wall_clock.ahead = timedelta(hours=1)
    assert await breaker.allow_request() is False


# --- clinical-5: the switches and the limit of the agents -------------------------------------------------------------

THERAPY, DIAGNOSIS, CHAT, ASSESSMENT, EMOTION, PERSONALITY = (
    AgentType.THERAPY, AgentType.DIAGNOSIS, AgentType.CHAT, AgentType.ASSESSMENT, AgentType.EMOTION,
    AgentType.PERSONALITY)
_SWITCHES = {"enable_therapy_agent": THERAPY, "enable_diagnosis_agent": DIAGNOSIS,
             "enable_personality_adaptation": PERSONALITY}
_NORMAL_INTENTS = [intent for intent in IntentType if intent != IntentType.CRISIS_DISCLOSURE]


def _route(intent, *, plan=False, deteriorating=False, **settings):
    return AgentRouter(SupervisorSettings(**settings)).select_agents(intent, {}, plan, deteriorating)[0]


@pytest.mark.parametrize(("intent", "off", "expected"), [
    (IntentType.SYMPTOM_DISCUSSION, {"enable_therapy_agent"}, [DIAGNOSIS, CHAT]),
    (IntentType.SYMPTOM_DISCUSSION, {"enable_diagnosis_agent"}, [THERAPY]),
    (IntentType.SYMPTOM_DISCUSSION, {"enable_therapy_agent", "enable_diagnosis_agent"}, [CHAT]),
    (IntentType.PSYCHOEDUCATION, {"enable_therapy_agent"}, [DIAGNOSIS, CHAT]),
    (IntentType.PSYCHOEDUCATION, {"enable_diagnosis_agent"}, [THERAPY]),
    (IntentType.PSYCHOEDUCATION, {"enable_therapy_agent", "enable_diagnosis_agent"}, [CHAT]),
])
def test_a_clinical_message_goes_to_the_enabled_agents_or_to_chat(intent, off, expected):
    assert _route(intent, enable_personality_adaptation=False,
                  **dict.fromkeys(off, False)) == expected


@pytest.mark.parametrize("off", list(_SWITCHES))
@pytest.mark.parametrize("plan", [False, True])
@pytest.mark.parametrize("intent", _NORMAL_INTENTS)
def test_an_agent_that_is_switched_off_is_never_selected(intent, plan, off):
    assert _SWITCHES[off] not in _route(intent, plan=plan, deteriorating=True, **{off: False})


@pytest.mark.parametrize("diagnosis", [True, False])
@pytest.mark.parametrize("therapy", [True, False])
@pytest.mark.parametrize("limit", [1, 2, 3, 8])
@pytest.mark.parametrize("intent", _NORMAL_INTENTS)
def test_the_limit_always_leaves_an_agent_that_replies(intent, limit, therapy, diagnosis):
    agents = _route(intent, max_parallel_agents=limit, enable_therapy_agent=therapy, enable_diagnosis_agent=diagnosis)
    assert 1 <= len(agents) <= limit and {THERAPY, CHAT, EMOTION, ASSESSMENT} & set(agents)


def test_the_default_rows_are_as_before():
    assert _route(IntentType.SYMPTOM_DISCUSSION) == [DIAGNOSIS, THERAPY, PERSONALITY]
    assert _route(IntentType.PSYCHOEDUCATION) == [THERAPY, DIAGNOSIS, PERSONALITY]
    assert _route(IntentType.EMOTIONAL_SUPPORT) == [THERAPY, EMOTION, PERSONALITY]
    assert _route(IntentType.SYMPTOM_DISCUSSION, max_parallel_agents=1) == [THERAPY]
