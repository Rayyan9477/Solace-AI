"""MVP-048: phases advance on met criteria at a bounded pace; intensifier-driven Adjustment Disorder cannot run to CLOSURE.

A finding, a differential whose primary hypothesis meets its criteria, moves a session on once (WS-16.15).
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import fakeredis
import fakeredis.aioredis
import pytest
from pydantic import ValidationError

from services.diagnosis_service.src.domain.differential import (
    DifferentialGenerator,
    DifferentialResult,
    DifferentialSettings,
)
from services.diagnosis_service.src.domain.models import SessionState
from services.diagnosis_service.src.domain.service import DiagnosisService, DiagnosisServiceSettings
from services.diagnosis_service.src.domain.symptom_extractor import SymptomExtractor, SymptomExtractorSettings
from services.diagnosis_service.src.infrastructure.redis_session_repository import (
    DiagnosisSessionStore,
    adopt_stored_copy,
    merge_concurrent_turns,
)
from services.diagnosis_service.src.schemas import (
    DiagnosisPhase,
    DifferentialDTO,
    HypothesisDTO,
    ReasoningStep,
    SymptomDTO,
    SymptomType,
)
from services.diagnosis_service.tests.runtime_fakes import ShowingCalibrator

RICH_MDD = ("I feel sad and empty, I've lost interest in everything, I can't sleep, I'm exhausted, "
            "I can't concentrate, I feel guilty and I'm not eating")
ADJ_INTENSIFIER = "I am extremely sad, extremely anxious, irritable, I can't concentrate, I can't sleep"
SMALL_TALK = "I'm fine, tell me a joke"
RAPPORT, HISTORY, ASSESSMENT, DIAGNOSIS, CLOSURE = ORDER = [
    DiagnosisPhase.RAPPORT, DiagnosisPhase.HISTORY, DiagnosisPhase.ASSESSMENT, DiagnosisPhase.DIAGNOSIS,
    DiagnosisPhase.CLOSURE]
CRISIS = DiagnosisPhase.CRISIS


class _Llm:
    is_available = True

    def __init__(self, *items: dict[str, Any]) -> None:
        self.answer = json.dumps({"hypotheses": list(items)})

    async def generate(self, **kwargs: Any) -> str:
        return self.answer


class _NamingLlm(_Llm):
    """Names one new symptom in each answer, then none."""

    def __init__(self, *names: str) -> None:
        self.names = list(names)

    async def generate(self, **kwargs: Any) -> str:
        return json.dumps({"symptoms": [{"name": self.names.pop(0), "confidence": 0.6}] if self.names else []})


class _Generator:
    """Gives its answers in turn, then the last one again: every symptom is a criterion of each hypothesis. It can be
    held."""

    def __init__(self, *answers: DifferentialResult) -> None:
        self.answers, self.entered, self.release = list(answers), asyncio.Event(), None

    async def generate(self, symptoms, user_context):
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        self.entered.set()
        if self.release is not None:
            await self.release.wait()
        met = {"criteria_met": [s.name for s in symptoms]}
        return DifferentialResult(hypotheses=[h.model_copy(update=met) for h in answer.hypotheses])


class _Extractor:
    """Finds the symptoms whose names stand in the message."""

    async def extract(self, message, history, existing):
        return SimpleNamespace(symptoms=[_symptom(w) for w in message.split() if "_" in w], temporal_info={},
                               contextual_factors=[], risk_indicators=[])


def _svc(generator=None, *, extractor=None, settings=None, store=None, calibrator=None) -> DiagnosisService:
    return DiagnosisService(settings, symptom_extractor=extractor or SymptomExtractor(SymptomExtractorSettings()),
                            differential_generator=generator or DifferentialGenerator(DifferentialSettings()),
                            session_store=store, calibrator=calibrator)


def _stub(*answers: DifferentialResult, **kwargs: Any) -> DiagnosisService:
    return _svc(_Generator(*answers), extractor=_Extractor(), **kwargs)


async def _started(svc):
    await svc.initialize()
    uid = uuid4()
    return uid, (await svc.start_session(uid, "assessment", {}, None)).session_id


async def _turn(svc, uid, sid, message):
    return await svc.assess(user_id=uid, session_id=sid, message=message, conversation_history=[],
                            existing_symptoms=[], current_phase=RAPPORT, current_differential=None, user_context={})


async def _phases(message: str, turns: int) -> list:
    svc = _svc()
    uid, sid = await _started(svc)
    results = [await _turn(svc, uid, sid, message) for _ in range(turns)]
    return [(r.phase, r.differential.primary) for r in results]


def _symptom(name: str) -> SymptomDTO:
    return SymptomDTO(symptom_id=uuid4(), name=name, description="d", symptom_type=SymptomType.EMOTIONAL,
                      confidence=Decimal("0.8"))


def _hypothesis(name: str = "Synthetic", confidence: str = "0.6", *, meets: bool = True, code: str = "F99"):
    return HypothesisDTO(hypothesis_id=uuid4(), name=name, confidence=confidence, criteria_met=["depressed_mood"],
                         dsm5_code=code, **({"meets_minimum_criteria": True} if meets else {}))


def _found(*hypotheses: HypothesisDTO) -> DifferentialResult:
    return DifferentialResult(hypotheses=list(hypotheses) or [_hypothesis()])


def _names(differential: DifferentialDTO) -> list[str]:
    return [h.name for h in [differential.primary, *differential.alternatives]]


# --- 1. the gate and its pace -------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mvp_048_rich_depressive_presentation_leaves_rapport() -> None:
    phases = await _phases(RICH_MDD, 2)
    assert phases[0][0] == RAPPORT
    assert phases[1][0] == HISTORY and "Depress" in phases[1][1].name


@pytest.mark.asyncio
async def test_mvp_048_intensifiers_cannot_run_the_session_to_closure() -> None:
    phases = await _phases(ADJ_INTENSIFIER, 4)
    idx = [ORDER.index(p) for p, _ in phases]
    assert CLOSURE not in [p for p, _ in phases] and max(idx) <= 2
    assert idx[0] == 0 and all(b - a <= 1 for a, b in zip(idx, idx[1:]))
    assert not any(b > a and c > b for a, b, c in zip(idx, idx[1:], idx[2:]))  # never two advances in a row
    for (phase, primary), prev in zip(phases[1:], idx):
        if primary is not None and "Adjustment" in primary.name:
            assert ORDER.index(phase) == prev


@pytest.mark.asyncio
async def test_mvp_048_a_finding_moves_the_session_on_once_and_the_reply_is_that_of_the_phase() -> None:
    svc = _svc()
    uid, sid = await _started(svc)
    results = [await _turn(svc, uid, sid, m) for m in (RICH_MDD, SMALL_TALK, SMALL_TALK, SMALL_TALK, SMALL_TALK)]
    assert [r.phase for r in results] == [RAPPORT, HISTORY, HISTORY, HISTORY, HISTORY]
    for r in results:
        assert r.response_text == svc._generate_response(r.phase, r.differential, r.next_question)
    assert (await _turn(svc, uid, sid, "I feel hopeless and restless")).phase is ASSESSMENT


@pytest.mark.asyncio
async def test_mvp_048_a_new_finding_on_every_turn_moves_on_every_second_turn() -> None:
    svc = _stub(_found())
    uid, sid = await _started(svc)
    phases = [(await _turn(svc, uid, sid, f"symptom_{'abcdefghi'[n]}")).phase for n in range(9)]
    assert phases == [RAPPORT, HISTORY, HISTORY, ASSESSMENT, ASSESSMENT, DIAGNOSIS, DIAGNOSIS, CLOSURE, CLOSURE]


# More than five disorders meet their criteria: a time that is stated later brings another one into the five places.
MANY = "I feel sad and anxious, I have intrusive thoughts, I avoid people, I can't sleep and I drink too much"


async def _conversation(messages, **kwargs: Any) -> tuple[list[DiagnosisPhase], SessionState]:
    svc = _svc(**kwargs)
    uid, sid = await _started(svc)
    return [(await _turn(svc, uid, sid, m)).phase for m in messages], svc._active_sessions[sid]


@pytest.mark.asyncio
@pytest.mark.parametrize("talk", [
    ("ok thanks", "I always like a good joke, tell me one", "haha ok", "My cousin visited for 3 weeks",
     "ok, tell me another", "The film started on Monday", "ok good", "bye", "ok"),
    ("My cousin visited for 3 weeks", "The film started on Monday", "I always like a good joke, tell me one", "ok",
     "ok good", "bye", "ok"),
    ("ok", "I am extremely sad", "ok", "I am severely exhausted", "ok", "ok"),
    ("ok", "I feel irritable", "ok", "ok"),
], ids=["timing-later", "timing-at-once", "more-severe", "criterion-of-a-disorder-that-is-not-met"])
async def test_mvp_048_a_word_that_adds_no_criterion_is_no_new_finding(talk) -> None:
    phases, session = await _conversation((RICH_MDD, *talk))
    assert phases == [RAPPORT] + [HISTORY] * len(talk) and not session.finding_pending
    assert session.differential.primary.meets_minimum_criteria


@pytest.mark.asyncio
async def test_mvp_048_a_symptom_of_the_llm_that_is_no_criterion_is_no_new_finding() -> None:
    llm = _NamingLlm("rumination", "dissociation", "hallucinations", "disorganization", "aggression",
                     "emotional_flatness", "interpersonal_conflict")
    talk = ("ok thanks", "tell me a joke", "haha", "another one", "good", "ok", "bye")
    phases, session = await _conversation(
        (RICH_MDD, *talk), extractor=SymptomExtractor(SymptomExtractorSettings(), llm_client=llm))
    assert llm.names == [] and {"rumination", "interpersonal_conflict"} <= {s.name for s in session.symptoms}
    assert phases == [RAPPORT] + [HISTORY] * len(talk) and not session.finding_pending


@pytest.mark.asyncio
async def test_mvp_048_other_disorders_in_the_five_places_are_no_new_finding() -> None:
    svc = _svc(calibrator=ShowingCalibrator())
    uid, sid = await _started(svc)
    first = await _turn(svc, uid, sid, MANY)
    assert (await _turn(svc, uid, sid, "ok")).phase is HISTORY
    timed = await _turn(svc, uid, sid, "My cousin visited for 3 weeks")
    before, after = set(_names(first.differential)), set(_names(timed.differential))
    assert after - before and all(
        h.meets_minimum_criteria for h in [timed.differential.primary, *timed.differential.alternatives])
    assert [(await _turn(svc, uid, sid, "ok")).phase for _ in range(3)] == [HISTORY] * 3


@pytest.mark.asyncio
async def test_mvp_048_a_new_criterion_is_a_new_finding_and_waits_for_its_turn() -> None:
    phases, session = await _conversation((RICH_MDD, "I feel hopeless", "The film started on Monday", "ok", "ok"))
    assert phases == [RAPPORT, HISTORY, HISTORY, HISTORY, HISTORY] and not session.finding_pending
    phases, _ = await _conversation((RICH_MDD, "ok", "I feel hopeless", "The film started on Monday", "ok", "ok"))
    assert phases == [RAPPORT, HISTORY, HISTORY, ASSESSMENT, ASSESSMENT, ASSESSMENT]


@pytest.mark.asyncio
async def test_mvp_048_a_finding_waits_while_the_differential_is_generated_again() -> None:
    talk = ("My cousin visited for 3 weeks", "The film started on Monday", "ok", "ok", "ok", "ok", "ok")
    phases, _ = await _conversation((RICH_MDD, *talk), settings=DiagnosisServiceSettings(min_turns_per_phase=4))
    assert phases == [RAPPORT] * 3 + [HISTORY] * 5


@pytest.mark.asyncio
async def test_mvp_048_confidence_alone_never_moves_the_session_on() -> None:
    svc = _stub(_found(_hypothesis(confidence="0.95", meets=False)))
    uid, sid = await _started(svc)
    assert {(await _turn(svc, uid, sid, f"symptom_{n}")).phase for n in "abcd"} == {RAPPORT}


@pytest.mark.asyncio
async def test_mvp_048_a_finding_that_no_longer_holds_moves_nothing() -> None:
    svc = _stub(_found(), _found(_hypothesis("Other", meets=False)))
    uid, sid = await _started(svc)
    phases = [(await _turn(svc, uid, sid, m)).phase for m in ("symptom_a", "symptom_b", SMALL_TALK)]
    assert phases == [RAPPORT] * 3 and not svc._active_sessions[sid].finding_pending


@pytest.mark.asyncio
async def test_mvp_048_the_pace_is_a_setting() -> None:
    svc = _stub(_found(), settings=DiagnosisServiceSettings(min_turns_per_phase=1))
    uid, sid = await _started(svc)
    assert [(await _turn(svc, uid, sid, f"symptom_{n}")).phase for n in "ab"] == [HISTORY, ASSESSMENT]


def test_mvp_048_the_setting_is_bounded_and_the_threshold_is_gone(monkeypatch) -> None:
    monkeypatch.delenv("DIAGNOSIS_SERVICE_MIN_TURNS_PER_PHASE", raising=False)
    assert DiagnosisServiceSettings().min_turns_per_phase == 2
    for turns in (0, 21):
        with pytest.raises(ValidationError):
            DiagnosisServiceSettings(min_turns_per_phase=turns)
    monkeypatch.setenv("DIAGNOSIS_SERVICE_MIN_TURNS_PER_PHASE", "5")
    assert DiagnosisServiceSettings().min_turns_per_phase == 5
    assert "phase_transition_threshold" not in DiagnosisServiceSettings.model_fields


@pytest.mark.asyncio
async def test_mvp_048_a_turn_that_timed_out_counts_and_moves_nothing() -> None:
    svc = _stub(_found(), settings=DiagnosisServiceSettings(max_reasoning_time_ms=300))
    uid, sid = await _started(svc)
    svc._differential_generator.release = asyncio.Event()
    assert (await _turn(svc, uid, sid, "symptom_a")).degraded == ["reasoning_timeout"]
    svc._differential_generator.release = None
    assert svc._active_sessions[sid].turns_in_phase == 1
    assert (await _turn(svc, uid, sid, "symptom_a")).phase is HISTORY
    assert svc._active_sessions[sid].turns_in_phase == 0


@pytest.mark.asyncio
async def test_mvp_048_a_safety_flag_or_crisis_leaves_no_way_on() -> None:
    svc = _svc()
    way = {"turns_in_phase": 9, "finding": True}
    assert svc._determine_next_phase(RAPPORT, _hypothesis(), **way) is HISTORY
    assert svc._determine_next_phase(RAPPORT, _hypothesis(), safety_flags=["synthetic"], **way) is CRISIS
    assert svc._determine_next_phase(CRISIS, _hypothesis(), **way) is CRISIS
    assert svc._determine_next_phase(CLOSURE, _hypothesis(), **way) is CLOSURE
    assert svc._determine_next_phase(RAPPORT, None, **way) is RAPPORT


# --- 2. the crisis watch ------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mvp_048_the_first_turn_after_a_crisis_watch_does_not_move_the_session_on() -> None:
    """The turns in CRISIS are no turns of the phase to which the session goes back."""
    svc = _stub(_found(), settings=DiagnosisServiceSettings(crisis_watch_turns=2, crisis_watch_seconds=1))
    uid, sid = await _started(svc)
    session = svc._active_sessions[sid]
    session.phase_before_crisis, session.phase = HISTORY, CRISIS
    svc._start_crisis_watch(session, session.started_at - timedelta(hours=1))
    results = [await _turn(svc, uid, sid, m) for m in ("symptom_a", "symptom_b", "symptom_c", SMALL_TALK, SMALL_TALK)]
    assert [r.phase for r in results] == [CRISIS, CRISIS, HISTORY, HISTORY, ASSESSMENT]


# --- 3. several turns, several workers ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mvp_048_a_slow_turn_does_not_bring_the_session_back_to_the_phase_it_began_in() -> None:
    generator = _Generator(_found())
    svc = _svc(generator, extractor=_Extractor())
    uid, sid = await _started(svc)
    await _turn(svc, uid, sid, "symptom_a")
    session = svc._active_sessions[sid]
    generator.answers = [_found(_hypothesis("Other", meets=False)), _found()]
    generator.entered, release = asyncio.Event(), asyncio.Event()
    generator.release = release
    slow = asyncio.create_task(_turn(svc, uid, sid, "symptom_b"))
    await asyncio.wait_for(generator.entered.wait(), 5)
    generator.release = None
    assert (await _turn(svc, uid, sid, SMALL_TALK)).phase is HISTORY
    release.set()
    await slow
    assert session.phase is HISTORY and session.turns_in_phase == 0  # it was no turn of HISTORY


@pytest.mark.asyncio
async def test_mvp_048_two_turns_at_once_move_the_session_one_phase_on() -> None:
    generator = _Generator(_found())
    svc = _svc(generator, extractor=_Extractor())
    uid, sid = await _started(svc)
    await _turn(svc, uid, sid, "symptom_a")
    generator.entered, release = asyncio.Event(), asyncio.Event()
    generator.release = release
    slow = asyncio.create_task(_turn(svc, uid, sid, "symptom_b"))
    await asyncio.wait_for(generator.entered.wait(), 5)
    generator.release = None
    fast = await _turn(svc, uid, sid, "symptom_c")
    release.set()
    assert fast.phase is (await slow).phase is HISTORY
    assert (await _turn(svc, uid, sid, SMALL_TALK)).phase is HISTORY


def _store(server: fakeredis.FakeServer) -> DiagnosisSessionStore:
    return DiagnosisSessionStore(client=fakeredis.aioredis.FakeRedis(server=server, decode_responses=True))


@pytest.mark.asyncio
async def test_mvp_048_the_pace_and_the_finding_reach_another_worker() -> None:
    server = fakeredis.FakeServer()
    first, second, third = (_svc(store=_store(server)) for _ in range(3))
    uid, sid = await _started(first)
    assert (await _turn(first, uid, sid, RICH_MDD)).phase is RAPPORT
    stored = await _store(server).get_session(sid)
    assert (stored.turns_in_phase, stored.finding_pending) == (1, True)
    assert (await _turn(second, uid, sid, SMALL_TALK)).phase is HISTORY
    stored = await _store(server).get_session(sid)
    assert (stored.turns_in_phase, stored.finding_pending) == (0, False)
    assert [(await _turn(w, uid, sid, SMALL_TALK)).phase for w in (third, first, second)] == [HISTORY] * 3


@pytest.mark.asyncio
async def test_mvp_048_a_stored_session_of_an_older_version_waits_for_a_new_finding() -> None:
    server = fakeredis.FakeServer()
    store = _store(server)
    svc = _svc(store=store)
    uid, sid = await _started(svc)
    await _turn(svc, uid, sid, RICH_MDD)
    blob = json.loads(await store._client.get(store._session_key(sid)))
    del blob["turns_in_phase"], blob["finding_pending"]
    for hypothesis in [blob["differential"]["primary"], *blob["differential"]["alternatives"]]:
        del hypothesis["meets_minimum_criteria"]
    await store._client.set(store._session_key(sid), json.dumps(blob))
    old = await store.get_session(sid)
    assert (old.turns_in_phase, old.finding_pending) == (0, False)
    other = _svc(store=_store(server))
    assert [(await _turn(other, uid, sid, m)).phase for m in (SMALL_TALK, SMALL_TALK, "I feel hopeless")] == [
        RAPPORT, RAPPORT, HISTORY]


def _copy(phase: DiagnosisPhase, turns: int, pending: bool) -> SessionState:
    return SessionState(phase=phase, turns_in_phase=turns, finding_pending=pending)


@pytest.mark.parametrize(("ours", "theirs", "merged"), [
    ((RAPPORT, 1, True), (RAPPORT, 3, True), (RAPPORT, 1, True)),
    ((RAPPORT, 3, True), (RAPPORT, 1, False), (RAPPORT, 1, False)),
    ((RAPPORT, 3, False), (RAPPORT, 1, True), (RAPPORT, 1, False)),
    ((RAPPORT, 2, True), (HISTORY, 1, False), (HISTORY, 0, False)),
    ((HISTORY, 1, False), (RAPPORT, 2, True), (HISTORY, 0, False)),
    ((HISTORY, 1, True), (RAPPORT, 2, True), (HISTORY, 0, True))])
def test_mvp_048_two_copies_are_merged_to_the_slower_pace(ours, theirs, merged) -> None:
    target = _copy(*ours)
    merge_concurrent_turns(target, _copy(*theirs))
    assert (target.phase, target.turns_in_phase, target.finding_pending) == merged


def _watched(before: DiagnosisPhase | None, minutes: int, *, turns: int = 3) -> SessionState:
    session = _copy(CRISIS, 1, True)
    session.phase_before_crisis, session.crisis_watch_turns_left = before, turns
    session.crisis_watch_until = datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=minutes)
    return session


def _calm(phase: DiagnosisPhase, ended: int | None = None) -> SessionState:
    session = _copy(phase, 0, False)
    if ended is not None:
        session.crisis_watch_until = _watched(None, ended).crisis_watch_until
    return session


@pytest.mark.parametrize("swap", [False, True], ids=["ours-first", "theirs-first"])
@pytest.mark.parametrize(("one", "other", "phase", "before"), [
    (lambda: _calm(HISTORY), lambda: _watched(RAPPORT, 9), CRISIS, HISTORY),
    (lambda: _calm(HISTORY), lambda: _watched(None, 9), CRISIS, HISTORY),
    (lambda: _calm(HISTORY), lambda: _watched(ASSESSMENT, 9), CRISIS, ASSESSMENT),
    (lambda: _calm(HISTORY, ended=5), lambda: _watched(RAPPORT, 9), CRISIS, HISTORY),
    (lambda: _watched(HISTORY, 5), lambda: _watched(RAPPORT, 9), CRISIS, HISTORY),
    (lambda: _watched(HISTORY, 9), lambda: _watched(RAPPORT, 9), CRISIS, HISTORY),
    (lambda: _calm(RAPPORT, ended=9), lambda: _watched(HISTORY, 9), HISTORY, None),
    (lambda: _calm(HISTORY, ended=9), lambda: _watched(RAPPORT, 5), HISTORY, None),
], ids=["moved-on", "phase-not-known", "crisis-copy-is-later", "after-an-older-watch", "two-watches", "one-watch",
        "watch-over-in-the-earlier-copy", "stale-watch"])
def test_mvp_048_a_crisis_in_one_copy_does_not_take_a_step_back(one, other, phase, before, swap) -> None:
    ours, theirs = (other(), one()) if swap else (one(), other())
    merge_concurrent_turns(ours, theirs)
    assert ours.phase is phase and (phase is not CRISIS or ours.phase_before_crisis is before)


def test_mvp_048_a_crisis_that_only_this_copy_has_goes_with_the_phase_of_the_stored_copy() -> None:
    """The crisis of ``_settle_unread_crisis`` brings no turn that is not stored yet."""
    ours, stored = _watched(RAPPORT, 9), _calm(HISTORY)
    adopt_stored_copy(ours, stored)
    assert (ours.phase, ours.phase_before_crisis) == (CRISIS, HISTORY)


@pytest.mark.asyncio
async def test_mvp_048_a_step_and_a_crisis_at_once_end_in_the_later_phase() -> None:
    server = fakeredis.FakeServer()
    one, two = _svc(store=_store(server)), _svc(store=_store(server))
    uid, sid = await _started(one)
    await _turn(one, uid, sid, RICH_MDD)
    crisis = await _store(server).get_session(sid)
    assert (await _turn(two, uid, sid, SMALL_TALK)).phase is HISTORY
    crisis.phase_before_crisis, crisis.phase = crisis.phase, CRISIS
    two._start_crisis_watch(crisis, crisis.started_at)
    await _store(server).save_session_cas_merge(crisis)
    stored = await _store(server).get_session(sid)
    assert (stored.phase, stored.phase_before_crisis) == (CRISIS, HISTORY)


@pytest.mark.parametrize("news", [True, False], ids=["another-worker", "older-copy"])
def test_mvp_048_a_turn_that_is_not_stored_yet_is_merged_with_the_stored_copy(news) -> None:
    ours, stored = _copy(HISTORY, 3, True), _copy(HISTORY, 1, False)
    ours.messages = [{"role": "user", "content": "ours"}]
    stored.write_id = "other"
    if news:
        stored.messages = [{"role": "user", "content": "theirs"}]
    adopt_stored_copy(ours, stored)
    assert (ours.phase, ours.turns_in_phase, ours.finding_pending) == (
        (HISTORY, 1, False) if news else (HISTORY, 3, True))


# --- 4. what meets its criteria, and the residual diagnosis --------------------------------------------------


@pytest.mark.asyncio
async def test_mvp_048_adjustment_never_outranks_a_disorder_that_meets_criteria() -> None:
    (_, first), = await _phases(RICH_MDD, 1)
    assert first is not None and first.meets_minimum_criteria and "Adjustment" not in first.name


async def _rule_hypotheses(*names: str, **settings: Any) -> dict[str, HypothesisDTO]:
    result = await DifferentialGenerator(DifferentialSettings(**settings)).generate([_symptom(n) for n in names], {})
    return {h.name: h for h in result.hypotheses}


@pytest.mark.asyncio
async def test_mvp_048_no_required_symptoms_never_meets_minimum() -> None:
    names = ["depressed_mood", "anxiety", "irritability", "concentration_difficulty", "sleep_disturbance"]
    hyps = (await DifferentialGenerator(DifferentialSettings()).generate([_symptom(n) for n in names], {})).hypotheses
    adjustment = [h for h in hyps if "Adjustment" in h.name]
    assert adjustment and adjustment[0].meets_minimum_criteria is False


@pytest.mark.asyncio
@pytest.mark.parametrize(("names", "meets"), [
    (("depressed_mood", "anhedonia", "fatigue", "guilt"), False),  # four of five
    (("depressed_mood", "sleep_disturbance", "fatigue", "guilt", "appetite_change"), False),  # a required one is missing
    (("depressed_mood", "anhedonia", "fatigue", "guilt", "sleep_disturbance"), True)])
async def test_mvp_048_the_required_symptoms_and_the_number_both_count(names, meets) -> None:
    assert (await _rule_hypotheses(*names))["Major Depressive Disorder"].meets_minimum_criteria is meets


@pytest.mark.asyncio
async def test_mvp_048_a_disorder_that_meets_its_criteria_is_not_cut_off() -> None:
    """A high confidence without the criteria does not push it out of the five places."""
    names = ("depressed_mood", "anhedonia", "anxiety", "social_withdrawal", "elevated_mood", "intrusive_thoughts",
             "food_restriction", "body_image_distortion", "fear", "avoidance", "physical_tension")
    every = await _rule_hypotheses(*names, max_hypotheses=50)
    by_confidence = sorted(every.values(), key=lambda h: h.confidence, reverse=True)
    least = min((h for h in every.values() if h.meets_minimum_criteria), key=lambda h: h.confidence)
    ahead = by_confidence[:by_confidence.index(least)]
    assert any(not h.meets_minimum_criteria for h in ahead)
    count = sum(h.meets_minimum_criteria for h in every.values())
    assert set(await _rule_hypotheses(*names, max_hypotheses=count)) == {
        h.name for h in every.values() if h.meets_minimum_criteria}


@pytest.mark.asyncio
async def test_mvp_048_the_flag_survives_the_calibration() -> None:
    hypothesis = _hypothesis().model_copy(update={"contra_evidence": ["synthetic"]})
    [calibrated] = await _svc()._calibrate_confidence([hypothesis], {})
    changed = {"confidence", "confidence_interval", "confidence_level"}
    assert calibrated.model_dump(exclude=changed) == hypothesis.model_dump(exclude=changed)
    assert calibrated.meets_minimum_criteria and calibrated.confidence != hypothesis.confidence


@pytest.mark.asyncio
@pytest.mark.parametrize("residual", [("Adjustment Disorder", "F43.2"), ("Adjustment disorder with anxiety", "F43.22"),
                                      ("Reaction to stress", "F43.21")])
@pytest.mark.parametrize("meets", [True, False])
async def test_mvp_048_adjustment_is_left_only_when_nothing_else_meets_its_criteria(residual, meets) -> None:
    found = _found(_hypothesis(residual[0], "0.95", meets=False, code=residual[1]), _hypothesis("Weak", "0.4", meets=meets),
                   _hypothesis("Strong", "0.9", meets=False))
    svc = _stub(found, calibrator=ShowingCalibrator())
    uid, sid = await _started(svc)
    turn = _names((await _turn(svc, uid, sid, "symptom_a")).differential)
    route = _names((await svc.generate_differential(uid, sid, [_symptom("symptom_a")], {}, None)).differential)
    assert turn == route == (["Weak", "Strong"] if meets else [residual[0], "Strong", "Weak"])
    # Nor do the events and the steps of the turn name it.
    [step] = [s for s in svc._active_sessions[sid].reasoning_history if s.step is ReasoningStep.HYPOTHESIZE]
    assert sorted(h.name for h in step.details["hypotheses"]) == sorted(turn)


@pytest.mark.asyncio
async def test_mvp_048_an_hypothesis_of_the_llm_never_meets_its_criteria_and_moves_nothing() -> None:
    llm = _Llm({"name": "Synthetic", "dsm5_code": "F99", "confidence": 0.95, "criteria_met": ["depressed_mood"],
                "meets_minimum_criteria": True})
    svc = _svc(DifferentialGenerator(DifferentialSettings(), llm_client=llm))
    uid, sid = await _started(svc)
    first = await _turn(svc, uid, sid, "I feel sad")
    [synthetic] = [h for h in [first.differential.primary, *first.differential.alternatives] if h.name == "Synthetic"]
    assert not synthetic.meets_minimum_criteria
    assert (await _turn(svc, uid, sid, "I feel alone")).phase is RAPPORT
