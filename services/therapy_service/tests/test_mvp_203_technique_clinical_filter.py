"""MVP-203: the stage-1 filter follows the diagnosis, and risk contraindicates exposure work (D-05)."""
from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
from uuid import UUID, uuid4

import fakeredis.aioredis
import pytest

from solace_clinical import crisis_resources, screen_text
from services.shared.infrastructure.llm_client import LLMUnavailableError
from services.therapy_service.src.domain.response_generator import ResponseGenerator
from services.therapy_service.src.domain.service import TherapyOrchestrator, TherapyOrchestratorSettings
from services.therapy_service.src.domain.session_manager import SessionManager
from services.therapy_service.src.domain.technique_selector import TechniqueSelector, TechniqueSelectorSettings
from services.therapy_service.src.infrastructure.redis_session_repository import RedisSessionRepository
from services.therapy_service.src.schemas import (
    RiskLevel, SessionPhase, SeverityLevel, TechniqueDTO, TherapyModality,
)

EXPOSURE = "Exposure Hierarchy"
RISK_FLAGS = ["suicidal_ideation", "suicide_plan", "self_harm", "overdose", "means_access"]
AT_RISK = [RiskLevel.ELEVATED, RiskLevel.HIGH, RiskLevel.CRITICAL]
# Psychoeducation has no technique in the library.
MODALITIES = [m for m in TherapyModality if m != TherapyModality.PSYCHOEDUCATION]
TURNS = 6  # the recency penalty brings every CBT technique up within this many turns


@pytest.fixture(scope="module", autouse=True)
def _warm_lexicon() -> None:
    """The service loads the lexicon at startup, so no turn below pays for it."""
    screen_text("warm up")


def _candidates(diagnosis: str, modality: TherapyModality = TherapyModality.CBT) -> list[TechniqueDTO]:
    return TechniqueSelector()._stage1_clinical_filter(diagnosis, SeverityLevel.MODERATE, modality)


def _names(diagnosis: str, modality: TherapyModality = TherapyModality.CBT) -> set[str]:
    return {t.name for t in _candidates(diagnosis, modality)}


# ---- Stage 1 follows the diagnosis ----

def test_mvp_203_depression_cbt_excludes_exposure() -> None:
    names = _names("Depression")
    assert EXPOSURE not in names and {"Thought Record", "Behavioral Activation"} <= names


@pytest.mark.parametrize("diagnosis", ["unspecified", "", "Major depressive disorder", "PTSD", "Panic disorder"])
def test_mvp_203_a_diagnosis_without_a_rule_excludes_only_exposure(diagnosis: str) -> None:
    assert _names(diagnosis) == {"Thought Record", "Behavioral Activation", "Socratic Questioning"}


@pytest.mark.parametrize("diagnosis", ["Generalized anxiety", "ANXIETY", "Depression with anxiety"])
def test_mvp_203_anxiety_keeps_exposure(diagnosis: str) -> None:
    assert EXPOSURE in _names(diagnosis)


def test_mvp_203_a_matched_diagnosis_keeps_only_its_categories() -> None:
    assert _names("Trauma") == {"Thought Record", "Socratic Questioning"}
    assert _names("Trauma", TherapyModality.DBT) == {"STOP Skill", "Radical Acceptance"}


@pytest.mark.parametrize("modality", MODALITIES)
@pytest.mark.parametrize("diagnosis", ["depression", "stress", "trauma", "anxiety", "unspecified"])
def test_mvp_203_every_plan_keeps_a_technique_of_its_modality(diagnosis: str, modality: TherapyModality) -> None:
    candidates = _candidates(diagnosis, modality)
    assert any(t.modality == modality for t in candidates)
    assert diagnosis == "anxiety" or all(t.category != "exposure" for t in candidates)


def test_mvp_203_an_empty_match_falls_back_to_the_modality_without_exposure() -> None:
    assert _names("Depression", TherapyModality.SFBT) == {"Miracle Question", "Scaling Questions", "Exception Finding"}
    assert _names("Stress") == {"Thought Record", "Behavioral Activation", "Socratic Questioning"}


@pytest.mark.parametrize("diagnosis", ["Trauma", "Trauma and stress"])
def test_mvp_203_trauma_never_gets_a_technique_that_can_dissociate(diagnosis: str) -> None:
    selector = TechniqueSelector()
    unsafe = TechniqueDTO(technique_id=uuid4(), name="Unsafe", modality=TherapyModality.CBT, category="grounding",
                          description="synthetic", contraindications=["trauma_dissociation"])
    selector._technique_library[unsafe.technique_id] = unsafe
    names = {t.name for t in selector._stage1_clinical_filter(diagnosis, SeverityLevel.MODERATE, TherapyModality.CBT)}
    assert names and "Unsafe" not in names


@pytest.mark.parametrize("diagnosis, offered", [
    ("no anxiety", True), ("anxiety ruled out", True),
    ("panic disorder", False), ("phobia", False), ("OCD", False), ("PTSD", False)])
def test_mvp_203_the_clinical_document_states_the_limits_of_the_text_match(diagnosis: str, offered: bool) -> None:
    """A clinician signs the wording of the rule, so it names what the match gets wrong, in both directions."""
    document = (Path(__file__).resolve().parents[3] / "docs" / "CLINICAL-VALIDATION.md").read_text(encoding="utf-8")
    rule = " ".join(document.split("**Exposure rule")[1].split("\n\n")[0].split())
    does, does_not = rule.split("The diagnosis is matched as text:")[1].split("does not count")[0].split(", while ")
    assert (EXPOSURE in _names(diagnosis)) is offered
    assert diagnosis in (does if offered else does_not)


# ---- Risk contraindicates exposure ----

class _LLM:
    """Answers every turn, so that the turn names its technique; ``on_call`` runs while the turn waits."""

    is_available = True

    def __init__(self) -> None:
        self.contexts: list[str] = []
        self.on_call = lambda: None
        self.fails = False

    async def generate(self, **kwargs) -> str:
        self.contexts.append(kwargs["context"])
        if pending := self.on_call():
            await pending
        if self.fails:
            raise LLMUnavailableError("provider down")
        return "a reply"


async def _working_session(selector_settings: TechniqueSelectorSettings | None = None, **kwargs):
    manager, llm = SessionManager(), _LLM()
    orch = TherapyOrchestrator(
        technique_selector=TechniqueSelector(selector_settings), session_manager=manager, llm_client=llm, **kwargs)
    await orch.initialize()
    uid = uuid4()
    start = await orch.start_session(uid, uuid4(), {"diagnosis": "Generalized anxiety"})
    session = manager.get_session(start.session_id)
    session.current_phase = SessionPhase.WORKING
    return orch, llm, uid, session


async def _applied(orch: TherapyOrchestrator, uid: UUID, session_id: UUID) -> list:
    results = [await orch.process_message(session_id, uid, "I keep worrying about work", []) for _ in range(TURNS)]
    assert all(r.response_text.startswith("a reply") for r in results)
    return [r.technique_applied.name if r.technique_applied else None for r in results]


async def test_mvp_203_a_session_without_risk_still_gets_exposure() -> None:
    """The control of the cases below: without it they could pass because exposure never comes up."""
    orch, _, uid, session = await _working_session()
    assert EXPOSURE in await _applied(orch, uid, session.session_id)


@pytest.mark.parametrize("level", AT_RISK)
async def test_mvp_203_at_risk_session_never_gets_exposure(level: RiskLevel) -> None:
    orch, llm, uid, session = await _working_session()
    session.current_risk = level
    assert EXPOSURE not in await _applied(orch, uid, session.session_id)
    assert not any(EXPOSURE in context for context in llm.contexts)


async def test_mvp_203_an_unknown_risk_counts_as_risk() -> None:
    orch, _, uid, session = await _working_session()
    session.current_risk = "not-a-level"
    picked = [await _select(orch, session) for _ in range(TURNS)]
    assert EXPOSURE not in picked


@pytest.mark.parametrize("flag", RISK_FLAGS)
async def test_mvp_203_a_risk_flag_alone_excludes_exposure(flag: str) -> None:
    orch, llm, uid, session = await _working_session()
    session.safety_flags.append(flag)
    applied = await _applied(orch, uid, session.session_id)
    assert session.current_risk == RiskLevel.NONE
    assert EXPOSURE not in applied and any(applied)
    assert not any(EXPOSURE in context for context in llm.contexts)


async def test_mvp_203_the_strict_setting_cannot_allow_exposure_at_risk() -> None:
    orch, llm, uid, session = await _working_session(TechniqueSelectorSettings(enable_strict_contraindications=False))
    session.current_risk = RiskLevel.ELEVATED
    applied = await _applied(orch, uid, session.session_id)
    assert EXPOSURE not in applied and any(applied)
    assert not any(EXPOSURE in context for context in llm.contexts)


async def test_mvp_203_the_strict_setting_still_relaxes_the_other_contraindications() -> None:
    selector = TechniqueSelector(TechniqueSelectorSettings(enable_strict_contraindications=False))
    result = await selector.select_technique(
        uuid4(), "Depression", SeverityLevel.MODERATE, TherapyModality.CBT, SessionPhase.WORKING,
        {"contraindications": ["severe_cognitive_impairment"]}, {})
    assert result["selected"].name == "Thought Record"


async def _select(orch: TherapyOrchestrator, session) -> str | None:
    plan = await orch._get_plan(session.treatment_plan_id, session.user_id, timeout=1.0)
    technique = (await orch._select_technique(session, "text", plan, []))["technique"]
    return technique.name if technique else None


@pytest.mark.parametrize("raised", [{"current_risk": RiskLevel.ELEVATED}, {"safety_flags": ["self_harm"]}],
                         ids=["risk", "flag"])
async def test_mvp_203_the_cached_session_counts_too(raised: dict) -> None:
    """Another request may have replaced the session of this turn with one at risk."""
    orch, _, _, session = await _working_session()
    stale = replace(session, safety_flags=[])
    for name, value in raised.items():
        setattr(session, name, value)
    assert EXPOSURE not in [await _select(orch, stale) for _ in range(TURNS)]


async def _until_exposure(orch: TherapyOrchestrator, llm: _LLM, uid: UUID, session_id: UUID):
    """Run turns up to the first one whose prompt names exposure, and return its result."""
    for _ in range(TURNS):
        result = await orch.process_message(session_id, uid, "I keep worrying about work", [])
        if EXPOSURE in llm.contexts[-1]:
            return result
    pytest.fail("exposure never came up")


def _assert_withdrawn(result, session) -> None:
    """The turn answers with the safety check-in. Nothing of the exposure work is left, in the reply or elsewhere."""
    assert result.success is True
    assert result.response_text == ResponseGenerator.generate_safety_checkin_response(crisis_resources("en-US"))
    assert result.next_steps == ResponseGenerator.generate_safety_next_steps()
    assert result.technique_applied is None and result.homework_assigned == []
    assert all(t.name != EXPOSURE for t in session.techniques_used)
    assert not any(EXPOSURE in h.title for h in session.homework_assigned)


@pytest.mark.parametrize("llm_fails", [False, True], ids=["reply", "fallback"])
@pytest.mark.parametrize("raised", [{"current_risk": RiskLevel.ELEVATED}, {"safety_flags": ["self_harm"]}],
                         ids=["risk", "flag"])
async def test_mvp_203_risk_found_while_the_reply_is_written_withdraws_exposure(raised: dict, llm_fails: bool) -> None:
    """No part of the answer may be built on it: the session became at risk after the selection."""
    orch, llm, uid, session = await _working_session()

    def raise_risk() -> None:
        if EXPOSURE in llm.contexts[-1]:
            llm.fails = llm_fails
            for name, value in raised.items():
                setattr(session, name, value)

    llm.on_call = raise_risk
    result = await _until_exposure(orch, llm, uid, session.session_id)
    _assert_withdrawn(result, session)
    assert result.degraded == (["llm_unavailable"] if llm_fails else [])


@pytest.mark.parametrize("raised", [{"current_risk": RiskLevel.ELEVATED}, {"safety_flags": ["self_harm"]}],
                         ids=["risk", "flag"])
async def test_mvp_203_risk_stored_by_another_worker_meanwhile_withdraws_exposure(raised: dict) -> None:
    """The other worker writes to the shared store only, so this one has to look there before it offers exposure."""
    store = RedisSessionRepository(client=fakeredis.aioredis.FakeRedis(decode_responses=True))
    orch, llm, uid, session = await _working_session(session_store=store)

    async def raise_elsewhere() -> None:
        if EXPOSURE in llm.contexts[-1]:
            other = await store.get_session(session.session_id)
            for name, value in raised.items():
                setattr(other, name, value)
            await store.save_session_cas_merge(other)

    llm.on_call = raise_elsewhere
    _assert_withdrawn(await _until_exposure(orch, llm, uid, session.session_id), session)
    stored = await store.get_session(session.session_id)
    assert all(t.name != EXPOSURE for t in stored.techniques_used) and stored.safety_flags == session.safety_flags


async def _never(*args) -> None:
    await asyncio.Event().wait()


async def _broken(*args) -> None:
    raise ConnectionError("store down")


async def test_mvp_203_a_silent_store_withdraws_exposure_within_the_time_of_the_turn(monkeypatch) -> None:
    """Nobody can say whether another worker has stored a risk. The look into the store may not delay the answer."""
    store = RedisSessionRepository(client=fakeredis.aioredis.FakeRedis(decode_responses=True))
    orch, llm, uid, session = await _working_session(
        session_store=store, settings=TherapyOrchestratorSettings(max_processing_time_ms=2000))

    def silence() -> None:
        if EXPOSURE in llm.contexts[-1]:
            monkeypatch.setattr(store, "save_session_cas_merge", _never)

    llm.on_call = silence
    result = await asyncio.wait_for(_until_exposure(orch, llm, uid, session.session_id), timeout=10)
    _assert_withdrawn(result, session)
    assert result.degraded == ["session_persist_failed"] and result.processing_time_ms < 3000


@pytest.mark.parametrize("fault", [_never, _broken], ids=["silent", "broken"])
@pytest.mark.parametrize("raised", [{"current_risk": RiskLevel.ELEVATED}, {"safety_flags": ["self_harm"]}],
                         ids=["risk", "flag"])
async def test_mvp_203_a_store_that_fails_only_at_the_check_keeps_exposure_off_the_session_at_risk(
    raised: dict, fault, monkeypatch
) -> None:
    """The last write of the turn succeeds and merges the risk of the other worker: too late for the reply."""
    store = RedisSessionRepository(client=fakeredis.aioredis.FakeRedis(decode_responses=True))
    orch, llm, uid, session = await _working_session(
        session_store=store, settings=TherapyOrchestratorSettings(max_processing_time_ms=2000))
    save, faults = store.save_session_cas_merge, []

    async def fail_once(target) -> None:
        if not faults:
            faults.append(target)
            await fault()
        await save(target)

    async def raise_elsewhere() -> None:
        if EXPOSURE in llm.contexts[-1]:
            other = await store.get_session(session.session_id)
            for name, value in raised.items():
                setattr(other, name, value)
            await save(other)
            monkeypatch.setattr(store, "save_session_cas_merge", fail_once)

    llm.on_call = raise_elsewhere
    result = await asyncio.wait_for(_until_exposure(orch, llm, uid, session.session_id), timeout=10)
    assert faults
    _assert_withdrawn(result, session)
    stored = await store.get_session(session.session_id)
    _assert_withdrawn(result, stored)
    assert all(getattr(stored, name) == value for name, value in raised.items())


@pytest.mark.parametrize("how", ["ended", "erased"])
async def test_mvp_203_a_session_that_another_worker_has_taken_away_withdraws_exposure(how: str) -> None:
    """There is nothing left to merge with, so a risk that the other worker knew of cannot be seen."""
    store = RedisSessionRepository(client=fakeredis.aioredis.FakeRedis(decode_responses=True))
    orch, llm, uid, session = await _working_session(session_store=store)

    async def take_away() -> None:
        if EXPOSURE in llm.contexts[-1]:
            await (store.remove_session(session.session_id) if how == "ended" else store.delete_user_data(uid))

    llm.on_call = take_away
    _assert_withdrawn(await _until_exposure(orch, llm, uid, session.session_id), session)


async def test_mvp_203_while_the_store_is_down_the_user_gets_other_techniques(monkeypatch) -> None:
    """Without a store the risk is unconfirmed before the selection: offering exposure would end every turn of the
    outage in the check-in, because a withdrawn technique is not recorded and comes up again."""
    store = RedisSessionRepository(client=fakeredis.aioredis.FakeRedis(decode_responses=True))
    orch, llm, uid, session = await _working_session(session_store=store)
    monkeypatch.setattr(store, "save_session_cas_merge", _broken)
    applied = await _applied(orch, uid, session.session_id)
    assert EXPOSURE not in applied and all(applied)
    assert not any(EXPOSURE in context for context in llm.contexts)


def test_mvp_203_the_clinical_document_states_what_an_unconfirmed_risk_does() -> None:
    document = (Path(__file__).resolve().parents[3] / "docs" / "CLINICAL-VALIDATION.md").read_text(encoding="utf-8")
    rule = " ".join(document.split("**Exposure rule")[1].split("\n\n")[0].split())
    assert "A risk that cannot be confirmed, because the session store does not answer" in rule


@pytest.mark.parametrize("llm_fails", [False, True], ids=["reply", "fallback"])
async def test_mvp_203_without_new_risk_the_reply_built_on_exposure_stays(llm_fails: bool) -> None:
    """The control of the cases above."""
    orch, llm, uid, session = await _working_session()
    llm.fails = llm_fails
    result = await _until_exposure(orch, llm, uid, session.session_id)
    assert result.technique_applied.name == EXPOSURE
    assert EXPOSURE in result.response_text if llm_fails else result.response_text == "a reply"
