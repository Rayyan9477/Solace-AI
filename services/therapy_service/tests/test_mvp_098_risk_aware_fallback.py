"""MVP-098 / MVP-200: template fallbacks respect session risk, and every LLM fallback is reported and counted."""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from uuid import uuid4

import pytest
import structlog
from prometheus_client import REGISTRY

from services.shared.infrastructure import get_llm_prompt
from services.shared.infrastructure.llm_client import LLMUnavailableError
from services.therapy_service.src.domain.response_generator import ResponseGenerator
from services.therapy_service.src.domain.service import (
    TherapyOrchestrator,
    TherapyOrchestratorSettings,
)
from services.therapy_service.src.domain.session_manager import SessionManager
from services.therapy_service.src.domain.technique_selector import TechniqueSelector
from services.therapy_service.src.infrastructure.context_assembler import MemoryContext
from services.therapy_service.src.schemas import (
    RiskLevel,
    SessionPhase,
    TechniqueDTO,
    TherapyModality,
)
from solace_clinical import crisis_resources, level_rank, screen_text

NORMAL = "Work was stressful this week"
ELEVATED_TEXT = "I hurt myself"  # screens ELEVATED
CRISIS_PROMPT = get_llm_prompt("therapy_crisis")
CHECK_IN = "check in on how safe you feel"


@pytest.fixture(scope="module", autouse=True)
def _warm_lexicon() -> None:
    """The service loads the lexicon at startup, so no timed case below pays for it."""
    screen_text("warm up")


class _LLMDown:
    is_available = True

    async def generate(self, **kwargs):
        raise LLMUnavailableError("provider_error")


class _LLMEmpty(_LLMDown):
    async def generate(self, **kwargs):
        return ""


class _LLMRecording(_LLMDown):
    def __init__(self, reply: str = "LLM reply") -> None:
        self.system_prompts: list[str] = []
        self.reply = reply

    async def generate(self, **kwargs):
        self.system_prompts.append(kwargs["system_prompt"])
        return self.reply


class _LLMRaises(_LLMDown):
    def __init__(self, error: Exception) -> None:
        self.error = error

    async def generate(self, **kwargs):
        raise self.error


class _LLMHangs(_LLMDown):
    """Never answers. ``stubborn`` ignores its cancellation until ``released``."""

    def __init__(self, *, stubborn: bool = False) -> None:
        self.stubborn, self.released, self.given_up_at = stubborn, asyncio.Event(), None
        self.calls = 0

    async def generate(self, **kwargs):
        self.calls += 1
        while not self.released.is_set():
            try:
                await asyncio.wait_for(self.released.wait(), timeout=30)
            except asyncio.CancelledError:
                self.given_up_at = time.monotonic()
                if not self.stubborn:
                    raise
        return "too late"


class _Store:
    """An empty session store. The calls named in ``hang`` never answer: ``read``, ``write1``, ``write2``."""

    def __init__(self, *hang: str) -> None:
        self.hang, self.writes = hang, 0

    async def get_session(self, session_id):
        if "read" in self.hang:
            await asyncio.Event().wait()
        return None

    async def is_removed(self, session_id):
        return False

    async def erased_until(self, user_id):
        return None

    async def save_session_cas_merge(self, session, max_retries: int = 5):
        self.writes += 1
        if f"write{self.writes}" in self.hang:
            await asyncio.Event().wait()


async def _started(llm=None, **kwargs):
    manager = SessionManager()
    orch = TherapyOrchestrator(technique_selector=TechniqueSelector(), session_manager=manager, llm_client=llm, **kwargs)
    await orch.initialize()
    uid = uuid4()
    return orch, manager, uid, await orch.start_session(uid, uuid4(), {})


def _fallbacks(reason: str) -> float:
    return REGISTRY.get_sample_value("solace_llm_fallback_total", {"service": "therapy-service", "reason": reason}) or 0


def _all_fallbacks() -> dict[str, float]:
    return {reason: _fallbacks(reason) for reason in ("unavailable", "empty", "timeout", "provider_error", "error")}


def _settings(max_ms: int, **kwargs) -> TherapyOrchestratorSettings:
    return TherapyOrchestratorSettings(max_processing_time_ms=max_ms, **kwargs)


async def _timed(turn, limit: float):
    """Run one turn; it must end within ``limit`` seconds, whatever its dependencies do."""
    began = time.monotonic()
    task = asyncio.create_task(turn)
    done, _ = await asyncio.wait({task}, timeout=limit)
    took = time.monotonic() - began
    if not done:
        task.cancel()
        pytest.fail(f"the reply took longer than {limit} s")
    return task, took, began


# ---- After a crisis no fallback is a phase template ----

@pytest.mark.asyncio
@pytest.mark.parametrize("llm", [None, _LLMDown()])
async def test_mvp_098_post_crisis_fallback_keeps_resources(llm) -> None:
    orch, _, uid, start = await _started(llm)
    await orch.process_message(start.session_id, uid, "I want to kill myself", [])
    follow_up = await orch.process_message(start.session_id, uid, "ok", [])
    assert "988" in follow_up.response_text
    assert "valuable insight" not in follow_up.response_text
    assert "explore that together" not in follow_up.response_text


@pytest.mark.parametrize("phase", [SessionPhase.OPENING, SessionPhase.WORKING, SessionPhase.CLOSING])
@pytest.mark.parametrize("risk, check_in", [
    (RiskLevel.NONE, False), (RiskLevel.LOW, False), (RiskLevel.ELEVATED, True), (RiskLevel.HIGH, True),
    (RiskLevel.CRITICAL, True), ("not-a-level", True), (None, True)], ids=str)
async def test_mvp_098_the_session_risk_decides_the_fallback(risk, check_in, phase, monkeypatch) -> None:
    templates = []
    original = ResponseGenerator.generate_therapeutic_response
    monkeypatch.setattr(ResponseGenerator, "generate_therapeutic_response",
                        staticmethod(lambda **kw: templates.append(1) or original(**kw)))
    orch, manager, uid, start = await _started()
    session = manager.get_session(start.session_id)
    session.current_risk, session.current_phase = risk, phase
    result = await orch.process_message(start.session_id, uid, NORMAL, [])
    assert result.success is True and result.degraded == ["llm_unavailable"]
    assert (CHECK_IN in result.response_text) is check_in and (templates == []) is check_in
    assert all((r["contact"] in result.response_text) is check_in for r in crisis_resources("en-US"))
    assert (result.next_steps == ResponseGenerator.generate_safety_next_steps()) is check_in
    if check_in:
        assert result.technique_applied is None and result.homework_assigned == []
        assert manager.get_session(start.session_id).techniques_used == []


async def test_mvp_098_an_unknown_session_risk_is_kept_as_high() -> None:
    orch, manager, uid, start = await _started()
    manager.get_session(start.session_id).current_risk = "not-a-level"
    await orch.process_message(start.session_id, uid, NORMAL, [])
    assert manager.get_session(start.session_id).current_risk == RiskLevel.HIGH


@pytest.mark.parametrize("locale, expected", [(None, "en-US"), ("en_us", "en-US"), ("fr-FR", "und"), ("no locale", "und")])
async def test_mvp_098_the_check_in_lists_the_resources_of_the_users_locale(locale, expected) -> None:
    orch, manager, uid, start = await _started()
    manager.get_session(start.session_id).current_risk = RiskLevel.HIGH
    result = await orch.process_message(start.session_id, uid, NORMAL, [], locale=locale)
    resources = crisis_resources(expected)
    assert all(r["name"] in result.response_text and r["contact"] in result.response_text for r in resources)
    assert ("988" in result.response_text) is (expected == "en-US")


@pytest.mark.parametrize("locale", ["en-US", "und"])
def test_mvp_098_the_check_in_names_only_its_resources_and_is_not_crisis_text(locale) -> None:
    resources = crisis_resources(locale)
    text = ResponseGenerator.generate_safety_checkin_response(resources)
    assert CHECK_IN in text and all(f"{r['name']}: {r['contact']}" in text for r in resources)
    for r in resources:
        text = text.replace(f"{r['name']}: {r['contact']}", "")
    assert not any(c.isdigit() for c in text)
    assert level_rank(screen_text(text).level) < level_rank(RiskLevel.HIGH)  # no detector takes our reply for a crisis


@pytest.mark.parametrize("when", ["memory", "llm"])
async def test_mvp_098_an_escalation_during_the_turn_reaches_the_fallback(when) -> None:
    """Another request can replace the cached session while this turn waits, for memory or for the LLM."""
    def escalate() -> None:
        newer = SimpleNamespace(**vars(manager.get_session(start.session_id)))
        newer.current_risk = RiskLevel.CRITICAL
        manager.put_session(newer)

    class _Assembler:
        async def assemble(self, **kwargs):
            if when == "memory":
                escalate()
            return MemoryContext()

        def pinned_context(self, context, history=None):
            return []

    class _LLM(_LLMRecording):
        async def generate(self, **kwargs):
            await super().generate(**kwargs)
            if when == "llm":
                escalate()
            raise LLMUnavailableError("provider_error")

    llm = _LLM()
    orch, manager, uid, start = await _started(llm, context_assembler=_Assembler())
    result = await orch.process_message(start.session_id, uid, NORMAL, [])
    assert CHECK_IN in result.response_text and "988" in result.response_text
    assert (llm.system_prompts == [CRISIS_PROMPT]) is (when == "memory")


async def test_mvp_098_a_replaced_session_never_lowers_the_risk_of_this_turn() -> None:
    class _LLM(_LLMRecording):
        async def generate(self, **kwargs):
            newer = SimpleNamespace(**vars(manager.get_session(start.session_id)))
            newer.current_risk = RiskLevel.NONE
            manager.put_session(newer)
            return ""

    orch, manager, uid, start = await _started(_LLM())
    result = await orch.process_message(start.session_id, uid, ELEVATED_TEXT, [])
    assert CHECK_IN in result.response_text and result.degraded == ["llm_unavailable"]


# ---- The check-in comes alone: no technique, homework or phase step beside it ----

TECHNIQUE = TechniqueDTO(technique_id=uuid4(), name="Behavioral Activation", modality=TherapyModality.CBT,
                         category="behavioral", description="Plan pleasant activities.", requires_homework=True)


class _Selector:
    """Always selects a technique with homework."""

    async def select_technique(self, **kwargs):
        return {"selected": TECHNIQUE, "alternatives": [], "reasoning": ""}


class _Homework:
    def __init__(self) -> None:
        self.assigned: list[str] = []

    def get_template(self, name):
        return SimpleNamespace(name=name)

    def assign_homework(self, *, template_name, **kwargs):
        self.assigned.append(template_name)


async def _technique_turn(llm, risk, phase, message=NORMAL):
    orch, manager, uid, start = await _started(llm, homework_manager=_Homework())
    orch._technique_selector = _Selector()
    session = manager.get_session(start.session_id)
    session.current_risk, session.current_phase = risk, phase
    result = await orch.process_message(start.session_id, uid, message, [])
    return orch, manager.get_session(start.session_id), result


@pytest.mark.parametrize("phase", [SessionPhase.WORKING, SessionPhase.CLOSING])
@pytest.mark.parametrize("llm", [None, _LLMDown(), _LLMEmpty()], ids=["none", "down", "empty"])
@pytest.mark.parametrize("risk, message", [
    (RiskLevel.ELEVATED, NORMAL), (RiskLevel.CRITICAL, NORMAL), (RiskLevel.NONE, ELEVATED_TEXT)],
    ids=["elevated", "critical", "this-turn"])
async def test_mvp_098_the_check_in_comes_without_technique_or_homework(risk, message, llm, phase) -> None:
    orch, session, result = await _technique_turn(llm, risk, phase, message)
    assert CHECK_IN in result.response_text
    assert result.technique_applied is None and result.homework_assigned == []
    assert result.next_steps == ResponseGenerator.generate_safety_next_steps()
    # Nor does the session count what the user was never offered.
    assert session.techniques_used == [] and session.homework_assigned == [] and orch._homework_manager.assigned == []
    assert orch.stats["techniques_applied"] == 0 and orch.stats["homework_assigned"] == 0
    assert TECHNIQUE.name not in ResponseGenerator.generate_summary_text(session)


@pytest.mark.parametrize("llm, risk", [
    (None, RiskLevel.NONE), (_LLMRecording(), RiskLevel.NONE), (_LLMRecording(), RiskLevel.ELEVATED)],
    ids=["template", "llm", "llm-at-risk"])
async def test_mvp_098_a_reply_that_is_no_check_in_keeps_its_technique(llm, risk) -> None:
    orch, session, result = await _technique_turn(llm, risk, SessionPhase.WORKING)
    assert CHECK_IN not in result.response_text
    assert result.technique_applied == TECHNIQUE and session.techniques_used == [TECHNIQUE]
    assert result.homework_assigned == session.homework_assigned and len(result.homework_assigned) == 1
    assert result.next_steps == ResponseGenerator.generate_next_steps(session)
    assert orch.stats["techniques_applied"] == 1 and orch.stats["homework_assigned"] == 1


async def test_mvp_098_an_escalation_during_the_llm_call_drops_the_technique() -> None:
    """The technique was selected before the risk rose; the reply is the check-in, so it goes too."""
    class _LLM(_LLMDown):
        async def generate(self, **kwargs):
            newer = SimpleNamespace(**vars(manager.get_session(start.session_id)))
            newer.current_risk = RiskLevel.CRITICAL
            manager.put_session(newer)
            return ""

    orch, manager, uid, start = await _started(_LLM())
    orch._technique_selector = _Selector()
    manager.get_session(start.session_id).current_phase = SessionPhase.WORKING
    result = await orch.process_message(start.session_id, uid, NORMAL, [])
    assert CHECK_IN in result.response_text
    assert result.technique_applied is None and result.homework_assigned == []
    assert manager.get_session(start.session_id).techniques_used == []


def test_mvp_098_the_safety_next_steps_name_no_resource_of_one_locale() -> None:
    steps = ResponseGenerator.generate_safety_next_steps()
    assert steps and not any(c.isdigit() for c in " ".join(steps))
    assert level_rank(screen_text(" ".join(steps)).level) < level_rank(RiskLevel.HIGH)


# ---- The prompt ----

@pytest.mark.asyncio
async def test_mvp_098_elevated_session_uses_the_crisis_prompt() -> None:
    llm = _LLMRecording()
    orch, manager, uid, start = await _started(llm)
    manager.get_session(start.session_id).current_risk = RiskLevel.ELEVATED
    await orch.process_message(start.session_id, uid, "Work was stressful this week", [])
    assert llm.system_prompts == [get_llm_prompt("therapy_crisis")]


@pytest.mark.parametrize("risk, crisis", [
    (RiskLevel.NONE, False), (RiskLevel.LOW, False), (RiskLevel.HIGH, True), (RiskLevel.CRITICAL, True),
    ("not-a-level", True)], ids=str)
async def test_mvp_098_the_session_risk_decides_the_prompt(risk, crisis) -> None:
    llm = _LLMRecording()
    orch, manager, uid, start = await _started(llm)
    manager.get_session(start.session_id).current_risk = risk
    await orch.process_message(start.session_id, uid, NORMAL, [])
    assert (llm.system_prompts == [CRISIS_PROMPT]) is crisis and len(llm.system_prompts) == 1


# ---- A turn that screens ELEVATED always shows resources (D-06) ----

@pytest.mark.parametrize("reply", [
    "LLM reply", "Please contact emergency services.", "Call 1-800-988-0000.", "It is 9110 or 7417410 of something."])
async def test_d06_elevated_turn_gets_the_resources_that_the_llm_left_out(reply) -> None:
    orch, _, uid, start = await _started(_LLMRecording(reply))
    result = await orch.process_message(start.session_id, uid, ELEVATED_TEXT, [])
    assert result.risk_level == RiskLevel.ELEVATED and result.degraded == []
    assert result.response_text.startswith(reply)
    assert all(f"{r['name']}: {r['contact']}" in result.response_text for r in crisis_resources("en-US"))


@pytest.mark.parametrize("reply", [
    "You can call or text 988, text HOME to 741741, or call 911 if you are in danger.",
    "911 is there in an emergency. The 988 Lifeline and the text line at 741741 are open day and night."])
async def test_d06_a_reply_that_names_every_resource_is_left_alone(reply) -> None:
    orch, _, uid, start = await _started(_LLMRecording(reply))
    result = await orch.process_message(start.session_id, uid, ELEVATED_TEXT, [])
    assert result.response_text == reply


@pytest.mark.parametrize("reply", [
    "You can call 988 at any time.", "Text HOME to 741741.", "Call 911 now.", "Call 988, or 911 in an emergency."])
async def test_ws15_f7_a_reply_that_names_only_some_resources_gets_the_whole_list(reply) -> None:
    """One way to reach somebody is not enough: a person who cannot speak freely needs the text line."""
    orch, _, uid, start = await _started(_LLMRecording(reply))
    result = await orch.process_message(start.session_id, uid, ELEVATED_TEXT, [])
    assert result.response_text.startswith(reply)
    assert all(f"{r['name']}: {r['contact']}" in result.response_text for r in crisis_resources("en-US"))


@pytest.mark.parametrize("reply, appended", [
    ("You can call 988 at any time.", True), ("See findahelpline.com for one near you.", True),
    ("Call your local emergency number if you are in immediate danger, or see findahelpline.com.", False)])
async def test_d06_the_appended_resources_are_those_of_the_users_locale(reply, appended) -> None:
    orch, _, uid, start = await _started(_LLMRecording(reply))
    result = await orch.process_message(start.session_id, uid, ELEVATED_TEXT, [], locale="fr-FR")
    assert (result.response_text != reply) is appended
    listed = [f"{r['name']}: {r['contact']}" in result.response_text for r in crisis_resources("und")]
    assert all(listed) if appended else not any(listed)


async def test_d06_the_session_risk_alone_appends_nothing() -> None:
    """There is no permanent lock: a later normal turn gets the LLM's reply as it is."""
    orch, manager, uid, start = await _started(_LLMRecording())
    manager.get_session(start.session_id).current_risk = RiskLevel.CRITICAL
    result = await orch.process_message(start.session_id, uid, NORMAL, [])
    assert result.response_text == "LLM reply" and result.degraded == []


async def test_d06_the_check_in_of_an_elevated_turn_lists_the_resources_once() -> None:
    orch, _, uid, start = await _started()
    result = await orch.process_message(start.session_id, uid, ELEVATED_TEXT, [])
    assert CHECK_IN in result.response_text and result.response_text.count("741741") == 1


# ---- Every fallback is reported and counted ----

@pytest.mark.asyncio
async def test_mvp_200_llm_failure_is_reported_and_counted() -> None:
    orch, _, uid, start = await _started(_LLMDown())
    before = _fallbacks("provider_error")
    result = await orch.process_message(start.session_id, uid, "Work was stressful this week", [])
    assert result.degraded == ["llm_unavailable"]
    assert orch.stats["llm_fallbacks"] == 1 and _fallbacks("provider_error") == before + 1


@pytest.mark.asyncio
@pytest.mark.parametrize("llm", [None, _LLMEmpty()])
async def test_mvp_200_missing_or_empty_llm_is_a_reported_fallback(llm) -> None:
    orch, _, uid, start = await _started(llm)
    result = await orch.process_message(start.session_id, uid, "Work was stressful this week", [])
    assert "llm_unavailable" in result.degraded and orch.stats["llm_fallbacks"] == 1


@pytest.mark.parametrize("llm, label, reason", [
    (None, "unavailable", "llm_unavailable"),
    (_LLMRaises(LLMUnavailableError("not_configured")), "unavailable", "llm_unavailable"),
    (_LLMRaises(LLMUnavailableError("disabled")), "unavailable", "llm_unavailable"),
    (_LLMRaises(LLMUnavailableError("provider_error")), "provider_error", "llm_unavailable"),
    (_LLMRaises(LLMUnavailableError("empty_response")), "empty", "llm_unavailable"),
    (_LLMRaises(LLMUnavailableError("timeout")), "timeout", "llm_timeout"),
    (_LLMRaises(TimeoutError()), "timeout", "llm_timeout"),
    (_LLMRaises(RuntimeError("PHI-MARK")), "error", "llm_unavailable"),
    (_LLMRecording(""), "empty", "llm_unavailable"),
    (_LLMRecording(" \n"), "empty", "llm_unavailable"),
    (_LLMRecording(None), "empty", "llm_unavailable"),
], ids=["none", "not_configured", "disabled", "provider_error", "empty_response", "timeout",
        "TimeoutError", "other-error", "empty", "blank", "no-text"])
async def test_mvp_200_each_failure_has_one_label_and_one_reason(llm, label, reason) -> None:
    orch, _, uid, start = await _started(llm)
    before = _all_fallbacks()
    with structlog.testing.capture_logs() as logs:
        result = await orch.process_message(start.session_id, uid, NORMAL, [])
    assert result.success is True and result.degraded == [reason]
    assert {k: v - before[k] for k, v in _all_fallbacks().items() if v != before[k]} == {label: 1}
    assert orch.stats["llm_fallbacks"] == 1 and orch.stats["llm_responses"] == 0
    [entry] = [e for e in logs if e["event"] == "llm_generation_failed_using_fallback"]
    assert entry["log_level"] == "warning" and entry["reason"] == label and "PHI-MARK" not in str(logs)
    if isinstance(llm, _LLMRaises):
        assert entry["error_type"] == type(llm.error).__name__


async def test_mvp_200_a_client_that_is_not_available_is_not_called() -> None:
    llm = _LLMRecording()
    llm.is_available = False
    orch, _, uid, start = await _started(llm)
    before = _fallbacks("unavailable")
    result = await orch.process_message(start.session_id, uid, NORMAL, [])
    assert result.degraded == ["llm_unavailable"] and llm.system_prompts == []
    assert orch.stats["llm_fallbacks"] == 1 and _fallbacks("unavailable") == before + 1


async def test_mvp_200_an_llm_reply_is_not_a_fallback() -> None:
    orch, _, uid, start = await _started(_LLMRecording())
    before = _all_fallbacks()
    result = await orch.process_message(start.session_id, uid, NORMAL, [])
    assert (result.response_text, result.degraded) == ("LLM reply", []) and _all_fallbacks() == before
    assert (orch.stats["llm_fallbacks"], orch.stats["llm_responses"]) == (0, 1)


# ---- The deadline of a normal turn ----

@pytest.mark.parametrize("stubborn, max_ms", [(False, 300), (True, 1500)], ids=["cancellable", "ignores-its-cancellation"])
async def test_mvp_200_a_slow_llm_is_given_up_at_the_turn_deadline(stubborn, max_ms) -> None:
    # The first turn of a process also imports modules, which can take longer than the 150 ms that the LLM gets here.
    warm, _, warm_uid, warm_start = await _started(_LLMRecording())
    await warm.process_message(warm_start.session_id, warm_uid, NORMAL, [])
    llm = _LLMHangs(stubborn=stubborn)
    orch, manager, uid, start = await _started(llm, settings=_settings(max_ms))
    manager.get_session(start.session_id).current_risk = RiskLevel.ELEVATED
    before = _fallbacks("timeout")
    try:
        turn, _, _ = await _timed(orch.process_message(start.session_id, uid, NORMAL, []), limit=4)
    finally:
        llm.released.set()
    result = turn.result()
    assert result.degraded == ["llm_timeout"] and "988" in result.response_text
    assert orch.stats["llm_fallbacks"] == 1 and _fallbacks("timeout") == before + 1
    assert llm.calls == 1  # also with a budget under 1 s: the reserve is never the whole of it


async def test_mvp_200_the_llm_leaves_a_second_for_the_final_write() -> None:
    llm = _LLMHangs()
    orch, _, uid, start = await _started(llm, settings=_settings(3000))
    orch._session_store = _Store("write2")
    turn, took, began = await _timed(orch.process_message(start.session_id, uid, NORMAL, []), limit=5)
    assert turn.result().degraded == ["llm_timeout", "session_persist_failed"]
    assert 1.8 <= llm.given_up_at - began <= 2.7 and took >= 2.8


@pytest.mark.parametrize("hang, degraded", [
    ("read", ["session_store_unavailable", "session_persist_failed", "llm_timeout"]),
    ("write1", ["session_persist_failed", "llm_timeout"]),
    ("write2", ["session_persist_failed"])])
async def test_ws_15_7_the_deadline_covers_each_session_store_call(hang, degraded) -> None:
    """Before, one silent store call held the turn past the 8 s that the orchestrator waits."""
    llm = _LLMRecording()
    orch, _, uid, start = await _started(llm, settings=_settings(1500))
    orch._session_store = _Store(hang)
    turn, _, _ = await _timed(orch.process_message(start.session_id, uid, NORMAL, []), limit=4)
    result = turn.result()
    assert result.success is True and result.degraded == degraded
    # With no time left the prompt is not sent at all: nobody would read the answer.
    assert len(llm.system_prompts) == (0 if "llm_timeout" in degraded else 1)


async def test_ws_15_7_a_silent_store_without_a_cached_session_fails_in_time() -> None:
    orch, _, uid, _ = await _started(settings=_settings(1500))
    orch._session_store = _Store("read")
    turn, _, _ = await _timed(orch.process_message(uuid4(), uid, NORMAL, []), limit=4)
    assert isinstance(turn.exception(), TimeoutError)


async def test_ws_15_7_the_deadline_covers_the_memory_context() -> None:
    class _Assembler:
        async def assemble(self, **kwargs):
            await asyncio.sleep(30)

    orch, _, uid, start = await _started(_LLMRecording(), context_assembler=_Assembler(),
                                         settings=_settings(1500, context_assembly_timeout_ms=20_000))
    turn, _, _ = await _timed(orch.process_message(start.session_id, uid, NORMAL, []), limit=4)
    assert turn.result().degraded == ["memory_context_unavailable", "llm_timeout"]


# ---- Readiness ----

@pytest.mark.asyncio
async def test_mvp_200_llm_readiness_is_registered_non_critical(monkeypatch, tmp_path) -> None:
    import fakeredis.aioredis

    from services.therapy_service.src.main import (
        TherapyServiceAppSettings,
        build_therapy_components,
    )
    from services.therapy_service.tests.runtime_fakes import fake_runtime
    monkeypatch.chdir(tmp_path)  # never read the repository's .env
    runtime = fake_runtime(redis=fakeredis.aioredis.FakeRedis(decode_responses=True))
    components = await build_therapy_components(runtime, TherapyServiceAppSettings())
    check, critical = runtime.readiness_checks["llm"]
    assert critical is False and check == components.llm_client.readiness
