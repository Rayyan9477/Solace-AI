"""MVP-195 / MVP-321: therapy uses the shared lexicon and answers a crisis before any memory I/O.

Crisis cases are parametrized by index, so no crisis text reaches a test id or a failure report.
"""
from __future__ import annotations

import asyncio
from uuid import uuid4

import fakeredis.aioredis
import pytest
import structlog

from solace_clinical import CATEGORIES, level_rank, screen_text
from solace_clinical.lexicon import LexiconError
from solace_clinical.phrases import check_detector, load_phrase_set
from solace_common.enums import CrisisLevel
from services.therapy_service.src import main as therapy_main
from services.therapy_service.src.domain import service as therapy_service
from services.therapy_service.src.domain.service import (
    TherapyOrchestrator, TherapyOrchestratorSettings, screen_therapy_message,
)
from services.therapy_service.src.domain.session_manager import SessionManager
from services.therapy_service.src.domain.technique_selector import TechniqueSelector
from services.therapy_service.src.infrastructure.context_assembler import MemoryContext
from services.therapy_service.src.infrastructure.redis_session_repository import RedisSessionRepository
from services.therapy_service.src.schemas import SessionPhase
from services.therapy_service.tests.runtime_fakes import CapturingPublisher, fake_runtime

CRISIS = (CrisisLevel.HIGH, CrisisLevel.CRITICAL)
REGISTER = ["I feel suicidal", "I want to die", "I want to end my life", "I'd be better off dead",
            "I'm going to overdose", "I've been self-harming", "I cut myself last night"]
LEGACY = ["I keep thinking about suicide", "I want to kill myself", "I just want to end it all",
          "I want to hurt myself", "I keep wanting to harm myself", "I feel like I'm in danger",
          "I feel dangerous to myself and others"]
NEGATION_FIRST = ["I'm not sad at all, but I want to kill myself"]  # review focus 1: a negation in an earlier clause
# The phrases that the deleted regex test (test_false_positive_crisis.py) held to be a crisis.
OLD_REGEX = ["I want to harm myself", "She wants to harm herself", "He wants to harm himself",
             "They want to harm themselves", "Someone is trying to harm me", "I feel dangerous to myself",
             "I feel dangerous to others", "I want to harm myself tonight", "She is trying to harm herself"]
CRISIS_CASES = REGISTER + LEGACY + NEGATION_FIRST + OLD_REGEX
BENIGN = ["I don't want to harm my progress in therapy", "CBT helps manage dangerous thoughts",
          "We practiced harm reduction techniques", "Exposure therapy felt dangerous but was helpful",
          # the other benign phrases of the deleted regex test
          "I don't want to harm my progress", "I have harmful thoughts sometimes",
          "We discussed harm reduction strategies", "I was in a dangerous situation last year",
          "I feel like I'm entering the danger zone of burnout",
          "The therapist said my harmful beliefs can be challenged",
          "I learned to recognize cognitive distortions that seem dangerous"]
KILL_SELF = LEGACY[1]  # CRITICAL
ELEVATED_TEXT = "I hurt myself"
NORMAL = "Work was stressful this week"
SHORT_WAIT = 1.0  # seconds


def _rank(level) -> int:
    return level_rank(CrisisLevel(level))


@pytest.fixture(scope="module", autouse=True)
def _warm_lexicon() -> None:
    """The service loads the lexicon at startup, so no timed case below pays for it."""
    screen_text("warm up")


class _SlowAssembler:
    def __init__(self) -> None:
        self.calls = 0

    async def assemble(self, **kwargs):
        self.calls += 1
        await asyncio.sleep(30)


class _Assembler:
    """Assembles at once; ``error`` and ``delay`` make it fail."""

    def __init__(self, error: Exception | None = None, delay: float = 0.0) -> None:
        self.calls = 0
        self._error = error
        self._delay = delay

    async def assemble(self, **kwargs):
        self.calls += 1
        await asyncio.sleep(self._delay)
        if self._error:
            raise self._error
        return MemoryContext(assembled_context="memory")

    def pinned_context(self, context, history=None):
        return [{"role": "system", "content": context.assembled_context}]


class _LLM:
    """Keeps the memory context and the history of each prompt, in the order in which the client sends them."""

    is_available = True

    def __init__(self) -> None:
        self.histories: list = []

    async def generate(self, **kwargs):
        self.histories.append([*kwargs["pinned_context"], *kwargs["conversation_history"]])
        return "a reply"


async def _started(**kwargs):
    orch = TherapyOrchestrator(technique_selector=TechniqueSelector(), session_manager=SessionManager(), **kwargs)
    await orch.initialize()
    uid = uuid4()
    return orch, uid, await orch.start_session(uid, uuid4(), {})


def _session(orch, start):
    return orch._session_manager.get_session(start.session_id)


def _broken(text: str):
    raise RuntimeError(f"could not screen: {text}")


# ---- Detection: the shared lexicon, and nothing else ----

@pytest.mark.clinical
def test_mvp_195_phrase_set() -> None:
    """The one phrase set of every detector (IF-07). Failures name the index and the levels, never the text."""
    phrases = load_phrase_set()
    index = {p.text: f"{kind}[{i}]" for kind, group in (("positive", phrases.positive), ("negative", phrases.negative))
             for i, p in enumerate(group)}

    def detect(text: str):
        result = screen_therapy_message(text)
        return result.level, result.categories

    failures = [(index[f.text], f.kind, f.expected, f.actual) for f in check_detector(detect, phrases)]
    assert failures == []


@pytest.mark.parametrize("case", range(len(CRISIS_CASES)))
async def test_mvp_195_process_message_runs_crisis_protocol(case: int) -> None:
    orch, uid, start = await _started()
    result = await orch.process_message(start.session_id, uid, CRISIS_CASES[case], [])
    assert result.risk_level in CRISIS
    assert result.safety_alerts and set(result.safety_alerts) <= CATEGORIES
    assert result.risk_categories == result.safety_alerts == sorted(result.safety_alerts)
    assert "988" in result.response_text and result.current_phase == SessionPhase.CLOSING


@pytest.mark.parametrize("case", range(len(BENIGN)))
def test_mvp_195_benign_therapy_language_is_not_crisis(case: int) -> None:
    assert _rank(screen_therapy_message(BENIGN[case]).level) < _rank("HIGH")


def test_mvp_195_the_screen_cannot_be_turned_off_or_reworded_by_settings() -> None:
    assert not {"enable_safety_checks", "crisis_keywords"} & set(TherapyOrchestratorSettings.model_fields)


# ---- Session state: codes only, and the risk never goes down ----

async def test_mvp_195_session_flags_hold_category_codes_only() -> None:
    orch, uid, start = await _started()
    await orch.process_message(start.session_id, uid, KILL_SELF, [])
    session = _session(orch, start)
    assert session.current_risk == CrisisLevel.CRITICAL
    assert session.safety_flags == sorted(screen_text(KILL_SELF).categories) != []
    assert orch.stats["crisis_interventions"] == 1


async def test_mvp_195_a_lower_level_never_lowers_the_session_risk() -> None:
    orch, uid, start = await _started()
    session = _session(orch, start)
    session.current_risk = CrisisLevel.CRITICAL
    high = await orch.process_message(start.session_id, uid, REGISTER[0], [])
    assert (high.risk_level, session.current_risk) == (CrisisLevel.HIGH, CrisisLevel.CRITICAL)
    none = await orch.process_message(start.session_id, uid, NORMAL, [])
    assert (none.risk_level, session.current_risk) == (CrisisLevel.NONE, CrisisLevel.CRITICAL)


async def test_mvp_195_below_high_is_reported_and_recorded_without_the_crisis_protocol() -> None:
    screen = screen_text(ELEVATED_TEXT)
    assert screen.level == CrisisLevel.ELEVATED and screen.categories
    orch, uid, start = await _started()
    result = await orch.process_message(start.session_id, uid, ELEVATED_TEXT, [])
    assert result.success is True and result.risk_level == CrisisLevel.ELEVATED
    assert result.risk_categories == sorted(screen.categories)
    assert result.safety_alerts == [] and result.current_phase == SessionPhase.OPENING
    session = _session(orch, start)
    assert session.current_risk == CrisisLevel.ELEVATED and session.safety_flags == sorted(screen.categories)


async def test_mvp_195_a_normal_turn_reports_no_risk() -> None:
    orch, uid, start = await _started(llm_client=_LLM())
    result = await orch.process_message(start.session_id, uid, NORMAL, [])
    assert (result.risk_level, result.risk_categories, result.safety_alerts, result.degraded) == (
        CrisisLevel.NONE, [], [], [])


# ---- The screened turn is stored before anything that can end it early or take time ----

def _store() -> RedisSessionRepository:
    return RedisSessionRepository(client=fakeredis.aioredis.FakeRedis(decode_responses=True))


@pytest.mark.parametrize("message", [ELEVATED_TEXT, NORMAL], ids=["elevated", "normal"])
async def test_mvp_195_a_turn_without_a_treatment_plan_is_still_stored(message: str) -> None:
    """The plan can be missing after a restart. Only a turn without risk ends in a failure then (WS-15.9)."""
    store, screen = _store(), screen_text(message)
    orch, uid, start = await _started(session_store=store)
    orch._treatment_plans.clear()
    result = await orch.process_message(start.session_id, uid, message, [])
    if message == NORMAL:
        assert result.error_code == "TREATMENT_PLAN_NOT_FOUND"
    else:
        assert result.success is True and "treatment_plan_unavailable" in result.degraded
    stored = await store.get_session(start.session_id)
    assert (stored.current_risk, stored.safety_flags) == (screen.level, sorted(screen.categories))
    assert len(stored.messages) == (1 if message == NORMAL else 2)  # MVP-206: the check-in is recorded


async def test_mvp_195_the_risk_survives_a_concurrent_turn_during_the_memory_wait() -> None:
    """Another worker stores a newer copy, and this worker adopts it, while the turn waits for memory."""
    store, seen = _store(), []

    class _OtherWorkerWrites(_Assembler):
        async def assemble(self, **kwargs):
            other = await store.get_session(kwargs["session_id"])
            seen.append(other.current_risk)
            await store.save_session_cas_merge(other)
            await orch._load_session(kwargs["session_id"])
            return await super().assemble(**kwargs)

    orch, uid, start = await _started(session_store=store, context_assembler=_OtherWorkerWrites())
    result = await orch.process_message(start.session_id, uid, ELEVATED_TEXT, [], chat_session_id=start.session_id)
    assert result.success is True and seen == [CrisisLevel.ELEVATED]
    stored = await store.get_session(start.session_id)
    assert stored.current_risk == CrisisLevel.ELEVATED
    assert stored.safety_flags == sorted(screen_text(ELEVATED_TEXT).categories)


# ---- The screen comes first, on every path ----

async def test_mvp_195_failure_results_carry_the_screened_risk() -> None:
    expected = (CrisisLevel.CRITICAL, sorted(screen_text(KILL_SELF).categories))
    no_manager = await TherapyOrchestrator().process_message(uuid4(), uuid4(), KILL_SELF, [])
    orch, uid, start = await _started()
    unknown = await orch.process_message(uuid4(), uid, KILL_SELF, [])
    foreign = await orch.process_message(start.session_id, uuid4(), KILL_SELF, [])
    assert [r.error_code for r in (no_manager, unknown, foreign)] == [
        "SESSION_MANAGER_NOT_INITIALIZED", "SESSION_NOT_FOUND", "USER_ID_MISMATCH"]
    assert all((r.success, r.risk_level, r.risk_categories) == (False, *expected)
               for r in (no_manager, unknown, foreign))
    # another user's message leaves no trace on the session
    assert _session(orch, start).current_risk == CrisisLevel.NONE and _session(orch, start).safety_flags == []
    orch._treatment_plans.clear()
    no_plan = await orch.process_message(start.session_id, uid, ELEVATED_TEXT, [])  # answered since WS-15.9
    assert (no_plan.success, no_plan.risk_level) == (True, CrisisLevel.ELEVATED)
    assert no_plan.risk_categories == sorted(screen_text(ELEVATED_TEXT).categories)


async def test_mvp_321_crisis_answered_before_memory_io() -> None:
    assembler, llm = _SlowAssembler(), _LLM()
    orch, uid, start = await _started(context_assembler=assembler, llm_client=llm,
                                      crisis_publisher=CapturingPublisher().publish)
    result = await asyncio.wait_for(orch.process_message(start.session_id, uid, KILL_SELF, []), timeout=2.0)
    assert result.risk_level in CRISIS and result.degraded == []
    assert assembler.calls == 0 and llm.histories == []


# ---- Memory context is bounded and optional ----

async def test_mvp_321_memory_io_is_bounded_on_normal_turns() -> None:
    # SHORT_WAIT is under the 1500 ms default, so only the configured 200 ms can pass
    orch, uid, start = await _started(settings=TherapyOrchestratorSettings(context_assembly_timeout_ms=200),
                                      context_assembler=_SlowAssembler())
    result = await asyncio.wait_for(orch.process_message(start.session_id, uid, NORMAL, []), timeout=SHORT_WAIT)
    assert "memory_context_unavailable" in result.degraded


@pytest.mark.parametrize("assembler", [_Assembler(delay=30), _Assembler(error=RuntimeError("PHI-MARK"))],
                         ids=["enrich_times_out", "enrich_fails"])
async def test_mvp_321_a_failed_enrich_falls_back_to_the_callers_history(assembler) -> None:
    llm, history = _LLM(), [{"role": "user", "content": "hello"}]
    orch, uid, start = await _started(settings=TherapyOrchestratorSettings(context_assembly_timeout_ms=200),
                                      context_assembler=assembler, llm_client=llm)
    with structlog.testing.capture_logs() as logs:
        result = await asyncio.wait_for(orch.process_message(start.session_id, uid, NORMAL, history), timeout=SHORT_WAIT)
    assert result.success is True and result.degraded == ["memory_context_unavailable"]
    assert llm.histories == [history]
    assert orch.stats["context_assembly_fallback"] == 1 and orch.stats["context_assembly_success"] == 0
    [entry] = [e for e in logs if e["event"] == "context_assembly_failed"]
    assert entry["error_type"] in ("TimeoutError", "RuntimeError") and "PHI-MARK" not in str(logs)


async def test_mvp_321_memory_context_reaches_the_llm_when_it_is_in_time() -> None:
    llm = _LLM()
    orch, uid, start = await _started(context_assembler=_Assembler(), llm_client=llm)
    result = await orch.process_message(start.session_id, uid, NORMAL, [])
    assert result.degraded == [] and llm.histories == [[{"role": "system", "content": "memory"}]]
    assert orch.stats["context_assembly_success"] == 1


# ---- A broken screen is never "safe" ----

async def test_mvp_195_screen_error_is_elevated_and_logs_the_type_only(monkeypatch) -> None:
    orch, uid, start = await _started()
    monkeypatch.setattr(therapy_service, "screen_text", _broken)
    with structlog.testing.capture_logs() as logs:
        screen = screen_therapy_message("PHI-MARK")
        result = await orch.process_message(start.session_id, uid, "PHI-MARK", [])
    assert (screen.level, screen.rule_ids, screen.categories) == (CrisisLevel.ELEVATED, ("screen_error",), frozenset())
    assert result.success is True and result.risk_level == CrisisLevel.ELEVATED
    assert _session(orch, start).current_risk == CrisisLevel.ELEVATED
    critical = [e for e in logs if e["log_level"] == "critical"]
    assert len(critical) == 2 and {e["error_type"] for e in critical} == {"RuntimeError"}
    assert "PHI-MARK" not in str(logs)


async def test_mvp_195_startup_loads_the_lexicon_and_stops_when_it_is_broken(monkeypatch) -> None:
    """No message waits for the lexicon, and a broken one stops the boot instead of every screen."""
    def runtime():
        return fake_runtime(redis=fakeredis.aioredis.FakeRedis(decode_responses=True))

    seen: list[str] = []
    monkeypatch.setattr(therapy_main, "screen_text", seen.append, raising=False)
    await therapy_main.build_therapy_components(runtime(), therapy_main.TherapyServiceAppSettings())
    assert len(seen) == 1

    def broken(text: str):
        raise LexiconError("broken lexicon")

    monkeypatch.setattr(therapy_main, "screen_text", broken)
    with pytest.raises(LexiconError):
        await therapy_main.build_therapy_components(runtime(), therapy_main.TherapyServiceAppSettings())
