"""MVP-130: ESCALATE-tier hypotheses are withheld; LOW-tier ones are flagged for clinician review end to end."""
from __future__ import annotations

import asyncio
import json
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import fakeredis
import fakeredis.aioredis
import pytest
from pydantic import TypeAdapter

from services.diagnosis_service.src.domain.advocate import ChallengeResult
from services.diagnosis_service.src.domain.confidence import CalibrationResult, ConfidenceCalibrator, without_escalated
from services.diagnosis_service.src.domain.differential import DifferentialGenerator, DifferentialResult
from services.diagnosis_service.src.domain.models import AssessmentResult, SessionState
from services.diagnosis_service.src.domain.service import DiagnosisService, DiagnosisServiceSettings
from services.diagnosis_service.src.domain.symptom_extractor import SymptomExtractor
from services.diagnosis_service.src.domain.value_objects import ConfidenceScore
from services.diagnosis_service.src.events import (
    DiagnosisRecordedEvent,
    HypothesisGeneratedEvent,
    to_kafka_event,
)
from services.diagnosis_service.src.infrastructure.redis_session_repository import (
    DiagnosisSessionStore,
    adopt_stored_copy,
    has_unstored,
    merge_concurrent_turns,
)
from services.diagnosis_service.src.schemas import (
    ConfidenceLevel,
    DiagnosisPhase,
    DifferentialDTO,
    HypothesisDTO,
    SeverityLevel,
    SymptomDTO,
    SymptomType,
)
from services.diagnosis_service.tests.fixtures import InMemoryDiagnosisRepository
from services.diagnosis_service.tests.runtime_fakes import CapturingDispatcher, CapturingPublisher

SMALL_TALK = "We planted tomatoes"
ESCALATE, LOW, MEDIUM, HIGH = (ConfidenceLevel.ESCALATE, ConfidenceLevel.LOW, ConfidenceLevel.MEDIUM,
                               ConfidenceLevel.HIGH)
# The advocate names these two, and only for its hypothesis "Panic Disorder".
PANIC_WORDS = ("panic", "specific_phobia")


def _hyp(conf: str) -> HypothesisDTO:
    return HypothesisDTO(hypothesis_id=uuid4(), name="Persistent Depressive Disorder", confidence=Decimal(conf),
                         criteria_met=["depressed_mood"],
                         criteria_missing=["fatigue", "sleep_disturbance", "appetite_change", "hopelessness"])


def _named(name: str, confidence: str = "0.5", *, met: tuple[str, ...] = ("low_mood",), meets: bool = False,
           level: ConfidenceLevel | None = None) -> HypothesisDTO:
    return HypothesisDTO(hypothesis_id=uuid4(), name=name, dsm5_code=f"code of {name}", confidence=confidence,
                         criteria_met=list(met), meets_minimum_criteria=meets, supporting_evidence=[f"for {name}"],
                         **({} if level is None else {"confidence_level": level}))


def _symptom(name: str, **details: Any) -> SymptomDTO:
    return SymptomDTO(symptom_id=uuid4(), name=name, description="d", symptom_type=SymptomType.EMOTIONAL, **details)


class _FixedCalibrator:
    def __init__(self, value: str, level: ConfidenceLevel) -> None:
        self._value, self._level = Decimal(value), level

    async def calibrate(self, hypothesis, symptoms, context):
        return CalibrationResult(calibrated_confidence=self._value, confidence_level=self._level,
                                 confidence_interval=(self._value, self._value))


class _ByName(ConfidenceCalibrator):
    """Gives each hypothesis the confidence that stands for its name, which a test may change between two turns."""

    def __init__(self, **values: str) -> None:
        super().__init__()
        self.values = values

    async def calibrate(self, hypothesis, symptoms, context):
        value = Decimal(self.values[hypothesis.name.split()[0]])
        return CalibrationResult(calibrated_confidence=value, confidence_interval=(value, value),
                                 confidence_level=self._determine_confidence_level(float(value)))


class _Extractor:
    """Finds the symptoms whose names stand in the message, spelled as they are there."""

    async def extract(self, message, history, existing):
        return SimpleNamespace(symptoms=[_symptom(w) for w in message.split() if "_" in w], temporal_info={},
                               contextual_factors=[], risk_indicators=[])


class _Generator:
    """The next of its answers on each call, and the last one again after that."""

    def __init__(self, *answers: list[HypothesisDTO]) -> None:
        self.answers, self.calls = list(answers), 0

    async def generate(self, symptoms, user_context):
        self.calls += 1
        hypotheses = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        return DifferentialResult(hypotheses=list(hypotheses), missing_info=["duration"])


def _svc(calibrator, *answers, advocate: bool = False, **parts) -> DiagnosisService:
    return DiagnosisService(DiagnosisServiceSettings(enable_anti_sycophancy=advocate), symptom_extractor=_Extractor(),
                            differential_generator=_Generator(*answers), calibrator=calibrator, **parts)


async def _started(svc):
    await svc.initialize()
    uid = uuid4()
    return uid, (await svc.start_session(uid, "assessment", {}, None)).session_id


async def _turn(svc, uid, sid, message: str = "low_mood") -> AssessmentResult:
    return await svc.assess(user_id=uid, session_id=sid, message=message, conversation_history=[], existing_symptoms=[],
                            current_phase=DiagnosisPhase.RAPPORT, current_differential=None, user_context={})


def _json(result: AssessmentResult) -> str:
    return TypeAdapter(AssessmentResult).dump_json(result).decode()


def _store(server=None) -> DiagnosisSessionStore:
    return DiagnosisSessionStore(client=fakeredis.aioredis.FakeRedis(server=server or fakeredis.FakeServer(),
                                                                     decode_responses=True))


# --- 1. the tier of a hypothesis ----------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mvp_130_escalate_tier_is_withheld() -> None:
    svc = DiagnosisService(calibrator=_FixedCalibrator("0.12", ESCALATE))
    assert await svc._calibrate_confidence([_hyp("0.40")], {}, working_symptoms=[_symptom("depressed_mood")]) == []


@pytest.mark.asyncio
async def test_mvp_130_low_tier_is_kept_with_its_level() -> None:
    svc = DiagnosisService(calibrator=_FixedCalibrator("0.40", LOW))
    (kept,) = await svc._calibrate_confidence([_hyp("0.40")], {}, working_symptoms=[_symptom("depressed_mood")])
    assert kept.confidence_level == LOW and kept.confidence == Decimal("0.40")


@pytest.mark.asyncio
@pytest.mark.parametrize(("calibrated", "level", "adjustment", "kept"), [
    ("0.75", HIGH, "0", HIGH), ("0.75", HIGH, "-0.06", MEDIUM), ("0.75", HIGH, "-0.30", LOW),
    ("0.55", MEDIUM, "-0.30", None),  # the advocate takes it below the limit
    ("0.30", LOW, "0", LOW), ("0.30", LOW, "-0.01", None),
    ("0.45", LOW, "0.10", LOW),  # the advocate raises no level
    ("0.30", ESCALATE, "0", None)])  # 0.2999, rounded: the calibrator has seen the exact value
async def test_mvp_130_the_level_is_the_lower_one_of_the_calibrator_and_the_final_value(
        calibrated, level, adjustment, kept) -> None:
    hypothesis = _hyp("0.40")
    found = await DiagnosisService(calibrator=_FixedCalibrator(calibrated, level))._calibrate_confidence(
        [hypothesis], {"per_hypothesis_adjustments": {hypothesis.hypothesis_id: Decimal(adjustment)}})
    assert [(h.confidence_level, h.confidence) for h in found] == (
        [] if kept is None else [(kept, Decimal(calibrated) + Decimal(adjustment))])


@pytest.mark.parametrize("value", ["0", "0.29", "0.2999", "0.30", "0.49", "0.50", "0.69", "0.70", "1"])
def test_mvp_130_every_place_reads_the_same_limits(value) -> None:
    from services.diagnosis_service.src.domain.confidence import confidence_tier
    assert (confidence_tier(Decimal(value)) is confidence_tier(float(value))
            is ConfidenceCalibrator()._determine_confidence_level(float(value))
            is ConfidenceScore.create(Decimal(value)).level)


@pytest.mark.asyncio
async def test_mvp_130_a_confidence_is_never_negative() -> None:
    """The floor of 0.1 is gone, and the advocate takes up to 0.30 off."""
    class _Harsh:
        async def challenge_hypothesis(self, hypothesis, symptoms, context):
            return ChallengeResult(hypothesis_id=hypothesis.hypothesis_id, confidence_adjustment=Decimal("-0.30"))

        async def analyze_bias(self, hypotheses, symptoms, history):
            return SimpleNamespace(detected_biases=[])

    repo = InMemoryDiagnosisRepository()
    svc = _svc(_ByName(Weak="0.25"), [_named("Weak")], advocate=True, repository=repo)
    svc._advocate = _Harsh()
    uid, sid = await _started(svc)
    assert (await _turn(svc, uid, sid)).confidence_score == 0
    await svc.end_session(uid, sid, True)
    assert [r.confidence for r in await repo.list_user_records(uid)] == [0]


# --- 2. a withheld hypothesis leaves no name ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_mvp_130_a_withheld_hypothesis_is_named_nowhere() -> None:
    """Not in the answer with its reasoning chain, not in the stored session, not in an event, a log of events or the
    history of the user."""
    store, dispatcher, publisher, repo = (_store(), CapturingDispatcher(), CapturingPublisher(),
                                          InMemoryDiagnosisRepository())
    svc = _svc(_ByName(Panic="0.25", Other="0.10"), [_named("Panic Disorder"), _named("Other Disorder")],
               advocate=True, session_store=store, event_dispatcher=dispatcher, event_publisher=publisher.publish,
               repository=repo)
    uid, sid = await _started(svc)
    turn = await _turn(svc, uid, sid)
    blob = await store._client.get(store._session_key(sid))
    assert "low_mood" in blob and len(turn.reasoning_chain) == 4
    await svc.end_session(uid, sid, True)
    [saved], [record] = repo._sessions.values(), await repo.list_user_records(uid)
    left = {"answer": _json(turn), "blob": blob, "history": str(svc._user_history), "session": repr(saved),
            "record": repr(record), "events": repr(dispatcher.events), "bus": repr(publisher.events)}
    assert {where: word for where, text in left.items() for word in ("Disorder", *PANIC_WORDS)
            if word.lower() in text.lower()} == {}
    assert turn.differential.primary is None and turn.differential.alternatives == []
    assert turn.differential.missing_info == ["duration"] and "duration" in turn.next_question
    assert not [e for e in dispatcher.events if isinstance(e, HypothesisGeneratedEvent)]


@pytest.mark.asyncio
async def test_mvp_130_the_chain_keeps_what_belongs_to_the_hypotheses_that_are_shown() -> None:
    dispatcher = CapturingDispatcher()
    shown, hidden = _named("Major Depressive Disorder", "0.6"), _named("Panic Disorder", "0.7")
    svc = _svc(_ByName(Major="0.60", Panic="0.25"), [hidden, shown], advocate=True, event_dispatcher=dispatcher)
    alone = _svc(_ByName(Major="0.60"), [shown], advocate=True)
    turn, reference = [await _turn(s, *await _started(s)) for s in (svc, alone)]
    assert [h.name for h in turn.reasoning_chain[1].details["hypotheses"]] == [shown.name]
    challenges, expected = [t.reasoning_chain[2].details for t in (turn, reference)]
    challenges["bias_analysis"].analysis_id = expected["bias_analysis"].analysis_id  # random
    assert challenges == expected
    assert turn.reasoning_chain[2].details["challenges"] and turn.reasoning_chain[2].details["alternatives"]
    assert not any(word in _json(turn).lower() for word in PANIC_WORDS)
    assert [e.hypothesis_name for e in dispatcher.events if isinstance(e, HypothesisGeneratedEvent)] == [shown.name]
    assert turn.differential.primary.confidence_level is MEDIUM and turn.confidence_score == Decimal("0.55")


@pytest.mark.asyncio
async def test_mvp_130_a_turn_that_runs_out_of_time_has_told_nobody_of_a_hypothesis() -> None:
    dispatcher = CapturingDispatcher()
    svc = _svc(_ByName(Weak="0.60"), [_named("Weak")], event_dispatcher=dispatcher)
    svc._settings.max_reasoning_time_ms = 100
    uid, sid = await _started(svc)

    async def _never(*args, **kwargs):
        await asyncio.Event().wait()

    svc._step3_challenge = _never
    assert (await _turn(svc, uid, sid)).degraded == ["reasoning_timeout"]
    assert not [e for e in dispatcher.events if isinstance(e, HypothesisGeneratedEvent)]


@pytest.mark.asyncio
async def test_mvp_130_the_differential_route_withholds_too() -> None:
    """Its confidences are not calibrated, so they get no level."""
    svc = _svc(ConfidenceCalibrator(), [_named("Weak", "0.29", meets=True), _named("Strong", "0.30")])
    found = (await svc.generate_differential(uuid4(), uuid4(), [_symptom("low_mood")], {}, None)).differential
    assert found.primary.name == "Strong" and found.alternatives == [] and found.primary.confidence_level is None


# --- 3. the session -----------------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(("values", "primary", "score", "review"), [
    ({"First": "0.60"}, "First", "0.60", False), ({"First": "0.49"}, "First", "0.49", True),
    ({"First": "0.60", "Second": "0.40"}, "First", "0.60", False),  # a LOW alternative asks for no review
    ({"First": "0.60", "Second": "0.29"}, "First", "0.60", True),
    ({"First": "0.12", "Second": "0.29"}, None, "0.29", True)])
async def test_mvp_130_the_session_says_whether_a_clinician_has_to_look(values, primary, score, review) -> None:
    repo, publisher = InMemoryDiagnosisRepository(), CapturingPublisher()
    svc = _svc(_ByName(**values), [_named(name) for name in values], repository=repo, event_publisher=publisher.publish)
    uid, sid = await _started(svc)
    turn = await _turn(svc, uid, sid)
    assert (turn.differential.primary.name if turn.differential.primary else None) == primary
    assert turn.confidence_score == Decimal(score)
    assert svc._active_sessions[sid].requires_clinical_review is review
    await svc.end_session(uid, sid, True)
    [record], [event] = await repo.list_user_records(uid), publisher.events
    assert record.requires_clinical_review is event.requires_clinical_review is review


@pytest.mark.asyncio
async def test_mvp_130_a_turn_without_any_finding_asks_for_no_review() -> None:
    svc = _svc(_ByName(), [])
    uid, sid = await _started(svc)
    assert (await _turn(svc, uid, sid)).confidence_score == Decimal("0.5")
    assert svc._active_sessions[sid].requires_clinical_review is False


@pytest.mark.asyncio
async def test_mvp_130_a_withheld_finding_replaces_the_diagnosis_before_it() -> None:
    calibrator, repo = _ByName(Panic="0.60"), InMemoryDiagnosisRepository()
    svc = _svc(calibrator, [_named("Panic Disorder")], repository=repo)
    uid, sid = await _started(svc)
    first = (await _turn(svc, uid, sid)).differential.primary
    calibrator.values["Panic"] = "0.20"
    turn = await _turn(svc, uid, sid, "no_sleep")
    session = svc._active_sessions[sid]
    assert turn.differential.primary is None and turn.confidence_score == Decimal("0.20")
    assert session.differential.primary is None and session.requires_clinical_review
    assert (await svc.challenge_hypothesis(sid, first.hypothesis_id, uid)).challenges == []
    end = await svc.end_session(uid, sid, True)
    assert end.final_differential.primary is None and "undetermined" in end.summary
    assert [r.primary_diagnosis for r in await repo.list_user_records(uid)] == ["undetermined"]


@pytest.mark.asyncio
async def test_mvp_130_the_need_for_review_follows_the_differential() -> None:
    """It is computed anew with each differential, and small talk leaves both as they are."""
    calibrator = _ByName(First="0.20")
    svc = _svc(calibrator, [_named("First")])
    uid, sid = await _started(svc)
    withheld = await _turn(svc, uid, sid)
    calm = await _turn(svc, uid, sid, SMALL_TALK)
    assert calm.confidence_score == withheld.confidence_score == Decimal("0.20")
    assert calm.differential == withheld.differential == svc._active_sessions[sid].differential
    assert svc._differential_generator.calls == 1  # MVP-124: nothing new was said
    assert svc._active_sessions[sid].requires_clinical_review
    calibrator.values["First"] = "0.60"
    assert (await _turn(svc, uid, sid, "no_sleep")).differential.primary.name == "First"
    session = svc._active_sessions[sid]
    assert not session.requires_clinical_review and session.withheld_confidence is None
    await _turn(svc, uid, sid, SMALL_TALK)
    assert not session.requires_clinical_review and session.differential.primary.name == "First"


@pytest.mark.asyncio
async def test_mvp_130_a_generator_that_finds_nothing_does_not_end_the_review() -> None:
    svc = _svc(_ByName(First="0.20"), [_named("First")], [])
    uid, sid = await _started(svc)
    await _turn(svc, uid, sid)
    turn, session = await _turn(svc, uid, sid, "no_sleep"), svc._active_sessions[sid]
    assert turn.confidence_score == session.withheld_confidence == Decimal("0.20") and session.requires_clinical_review


@pytest.mark.asyncio
async def test_mvp_130_a_slow_turn_does_not_answer_with_a_diagnosis_that_was_withheld_meanwhile() -> None:
    calibrator = _ByName(First="0.60")
    svc = _svc(calibrator, [_named("First")])
    uid, sid = await _started(svc)
    await _turn(svc, uid, sid)
    step3, entered, release = svc._step3_challenge, asyncio.Event(), asyncio.Event()

    async def _held(*args, **kwargs):
        if not entered.is_set():
            entered.set()
            await release.wait()
        return await step3(*args, **kwargs)

    svc._step3_challenge = _held
    slow = asyncio.create_task(_turn(svc, uid, sid, SMALL_TALK))
    await asyncio.wait_for(entered.wait(), 5)
    calibrator.values["First"] = "0.20"
    await _turn(svc, uid, sid, "no_sleep")
    release.set()
    late = await slow
    assert late.differential.primary is None and late.confidence_score == Decimal("0.20")
    assert "First" not in _json(late) and len(late.reasoning_chain) == 4  # nor in what the turn has thought


@pytest.mark.asyncio
async def test_mvp_130_the_evidence_of_a_withheld_finding_moves_no_phase() -> None:
    """The one that is shown meets its criteria too, but on evidence that has moved the session on already."""
    second = _named("Second", met=("known_one",), meets=True)
    svc = _svc(_ByName(First="0.20", Second="0.60"), [second], [second], [_named("First", meets=True), second])
    uid, sid = await _started(svc)
    phases = [(await _turn(svc, uid, sid, m)).phase for m in ("known_one", "no_energy", "no_energy", "low_mood", "ok")]
    assert phases == [DiagnosisPhase.RAPPORT] + [DiagnosisPhase.HISTORY] * 4


@pytest.mark.asyncio
@pytest.mark.parametrize("pace", [2, 5])
async def test_mvp_130_a_finding_that_is_shown_at_last_moves_the_session_on(pace) -> None:
    """At once, or when the phase has had its turns: until then it waits."""
    calibrator = _ByName(First="0.20")
    svc = _svc(calibrator, [_named("First", meets=True)])
    svc._settings.min_turns_per_phase = pace
    uid, sid = await _started(svc)
    phases = [(await _turn(svc, uid, sid, m)).phase for m in ("low_mood", "no_sleep")]
    calibrator.values["First"] = "0.40"
    phases.append((await _turn(svc, uid, sid, "no_energy")).phase)  # no criterion: the evidence is that of before
    assert phases == [DiagnosisPhase.RAPPORT] * 2 + [DiagnosisPhase.HISTORY if pace == 2 else DiagnosisPhase.RAPPORT]
    if pace == 5:
        assert [(await _turn(svc, uid, sid, SMALL_TALK)).phase for _ in range(2)] == [
            DiagnosisPhase.RAPPORT, DiagnosisPhase.HISTORY]


@pytest.mark.asyncio
async def test_mvp_130_a_finding_that_is_withheld_while_it_waits_moves_nothing() -> None:
    calibrator = _ByName(First="0.40")
    svc = _svc(calibrator, [_named("First", meets=True)])
    svc._settings.min_turns_per_phase = 3
    uid, sid = await _started(svc)
    await _turn(svc, uid, sid)
    assert svc._active_sessions[sid].finding_pending
    calibrator.values["First"] = "0.20"
    phases = [(await _turn(svc, uid, sid, m)).phase for m in ("no_sleep", SMALL_TALK, SMALL_TALK)]
    assert phases == [DiagnosisPhase.RAPPORT] * 3 and not svc._active_sessions[sid].finding_pending


# --- 4. the record and the event ----------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mvp_130_low_tier_record_and_event_require_review() -> None:
    repo = InMemoryDiagnosisRepository()
    svc = DiagnosisService(repository=repo)
    await svc.initialize()
    uid = uuid4()
    sid = (await svc.start_session(uid, "assessment", {}, None)).session_id
    session = svc._active_sessions[sid]
    session.symptoms = [_symptom("depressed_mood")]
    session.differential = DifferentialDTO(primary=_hyp("0.40").model_copy(update={"confidence_level": LOW}))
    await svc.end_session(uid, sid, False)
    record = (await repo.list_user_records(uid))[0]
    assert record.requires_clinical_review is True and record.confidence_level == "low"
    kafka = to_kafka_event(DiagnosisRecordedEvent(user_id=uid, session_id=sid, primary_diagnosis="x",
                                                  requires_clinical_review=True))
    assert kafka.requires_clinical_review is True


@pytest.mark.asyncio
async def test_mvp_130_a_session_with_withheld_findings_only_leaves_a_record_for_review() -> None:
    """Without it nobody would ever see that the session needs a clinician."""
    repo, dispatcher, publisher = InMemoryDiagnosisRepository(), CapturingDispatcher(), CapturingPublisher()
    svc = _svc(_ByName(Weak="0.12", Second="0.29"), [_named("Weak"), _named("Second")], repository=repo,
               event_dispatcher=dispatcher, event_publisher=publisher.publish)
    uid, sid = await _started(svc)
    await _turn(svc, uid, sid, "low_mood no_sleep")
    svc._active_sessions[sid].symptoms[1].severity = SeverityLevel.SEVERE
    await svc.end_session(uid, sid, True)
    [record], [event] = await repo.list_user_records(uid), publisher.events
    assert (record.primary_diagnosis, record.dsm5_code, record.icd11_code) == ("undetermined", None, None)
    assert (record.confidence, record.confidence_level) == (Decimal("0.29"), "escalate")
    assert record.requires_clinical_review is event.requires_clinical_review is True
    assert record.symptom_summary == ["low_mood", "no_sleep"] and record.recommendations
    assert record.supporting_evidence == record.differential_diagnoses == []
    assert record.severity is SeverityLevel.SEVERE  # of the symptoms: nothing says that the state is mild
    assert event.primary_hypothesis is None and event.assessment_id == record.id
    [local] = [e for e in dispatcher.events if isinstance(e, DiagnosisRecordedEvent)]
    assert (local.primary_diagnosis, local.confidence_level) == ("", "escalate")
    saved = await repo.get_session(sid)
    assert saved.hypotheses == [] and saved.primary_hypothesis_id is None and "undetermined" in saved.summary


@pytest.mark.asyncio
async def test_mvp_130_a_withheld_finding_without_a_symptom_leaves_no_record() -> None:
    repo, publisher = InMemoryDiagnosisRepository(), CapturingPublisher()
    svc = _svc(_ByName(Weak="0.12"), [_named("Weak")], repository=repo, event_publisher=publisher.publish)
    uid, sid = await _started(svc)
    await _turn(svc, uid, sid)
    svc._active_sessions[sid].symptoms = []
    await svc.end_session(uid, sid, True)
    assert await repo.list_user_records(uid) == publisher.events == []


@pytest.mark.asyncio
async def test_mvp_130_the_record_the_event_and_the_session_row_have_the_level_of_the_hypothesis() -> None:
    """The calibrator can say less than the number does."""
    repo, dispatcher = InMemoryDiagnosisRepository(), CapturingDispatcher()
    svc = _svc(_FixedCalibrator("0.75", LOW), [_named("First"), _named("Second")], repository=repo,
               event_dispatcher=dispatcher)
    uid, sid = await _started(svc)
    await _turn(svc, uid, sid)
    await svc.end_session(uid, sid, True)
    [record], saved = await repo.list_user_records(uid), await repo.get_session(sid)
    [event] = [e for e in dispatcher.events if isinstance(e, DiagnosisRecordedEvent)]
    assert record.confidence_level == event.confidence_level == "low" and record.requires_clinical_review
    assert [h.confidence_level for h in saved.hypotheses] == [LOW, LOW]


# --- 5. the stored session and two workers ------------------------------------------------------------------


def _copy(name: str | None = None, confidence: str = "0.60", *, withheld: str | None = None, review: bool = False,
          symptoms: tuple[str, ...] = ("low_mood",)) -> SessionState:
    """One copy of a session. ``name`` None: its differential has no hypothesis, or it has none at all."""
    differential = None if name is None and withheld is None else DifferentialDTO(
        primary=None if name is None else _named(name, confidence, level=MEDIUM))
    found = [_symptom(s) for s in symptoms]
    return SessionState(symptoms=found, differential=differential,
                        differential_symptoms=None if differential is None else found,
                        withheld_confidence=None if withheld is None else Decimal(withheld),
                        requires_clinical_review=review)


def _state(session: SessionState) -> tuple[str | None, Decimal | None, bool]:
    primary = session.differential.primary if session.differential else None
    return primary.name if primary else None, session.withheld_confidence, session.requires_clinical_review


@pytest.mark.asyncio
@pytest.mark.parametrize("session", [
    _copy(withheld="0.20", review=True), _copy("Synthetic", withheld="0.20", review=True), _copy("Synthetic")], ids=["withheld", "both", "shown"])
async def test_mvp_130_the_store_keeps_the_review_flag_and_what_was_withheld(session) -> None:
    store = _store()
    await store.save_session_cas_merge(session)
    loaded = await store.get_session(session.session_id)
    assert loaded == session and not has_unstored(loaded, store.settings)


@pytest.mark.asyncio
@pytest.mark.parametrize(("name", "confidence", "read"), [
    ("Synthetic", "0.60", ("Synthetic", None, True)),  # unknown means yes
    ("Synthetic", "0.12", (None, Decimal("0.12"), True)),  # the older version kept what is withheld now
    (None, "0", (None, None, False))])
async def test_mvp_130_a_blob_of_an_older_version_is_read_with_the_rule_of_today(name, confidence, read) -> None:
    store, session = _store(), _copy(name, confidence)
    await store.save_session_cas_merge(session)
    key = store._session_key(session.session_id)
    blob = json.loads(await store._client.get(key))
    del blob["requires_clinical_review"], blob["withheld_confidence"]
    if name is not None:
        del blob["differential"]["primary"]["confidence_level"]
    await store._client.set(key, json.dumps(blob))
    loaded = await store.get_session(session.session_id)
    assert _state(loaded) == read
    if read[0]:
        assert loaded.differential.primary.confidence_level is MEDIUM


@pytest.mark.asyncio
async def test_mvp_130_a_blob_of_an_older_version_does_not_keep_the_llm_copy_of_a_withheld_disorder() -> None:
    store, session = _store(), _copy("Synthetic", "0.60")
    rule = _named("Major Depressive Disorder", "0.12").model_copy(update={"dsm5_code": "F32", "icd11_code": "6A70"})
    of_llm = _named("Major Depressive Disorder", "0.50").model_copy(update={"dsm5_code": "F32.1"})
    session.differential.alternatives = [of_llm, rule]
    await store.save_session_cas_merge(session)
    key = store._session_key(session.session_id)
    blob = json.loads(await store._client.get(key))
    del blob["requires_clinical_review"], blob["withheld_confidence"]
    await store._client.set(key, json.dumps(blob))
    loaded = await store.get_session(session.session_id)
    assert _state(loaded) == ("Synthetic", Decimal("0.12"), True) and loaded.differential.alternatives == []
    assert loaded.differential.primary.supporting_evidence == ["d"]


@pytest.mark.parametrize(("ours", "stored", "merged"), [
    # The stored differential is the better one unless ours knows a symptom that it lacks. The flag is that of either.
    (_copy("Ours"), _copy(withheld="0.20", review=True), (None, Decimal("0.20"), True)),
    (_copy(withheld="0.20", review=True), _copy("Theirs"), ("Theirs", None, True)),
    (_copy(withheld="0.20", review=True, symptoms=("low_mood", "no_sleep")), _copy("Theirs"),
     (None, Decimal("0.20"), True)),
    (_copy("Ours", symptoms=("low_mood", "no_sleep")), _copy(withheld="0.20", review=True), ("Ours", None, True)),
    (_copy(withheld="0.20", review=True), _copy(), (None, Decimal("0.20"), True)),
    (_copy(symptoms=("low_mood", "no_sleep")), _copy(withheld="0.20", review=True), (None, Decimal("0.20"), True)),
    (_copy("Ours"), _copy("Theirs"), ("Theirs", None, False))],
    ids=["withheld-there", "withheld-here", "withheld-here-later", "shown-here-later", "only-here", "only-there",
         "shown"])
def test_mvp_130_a_merge_loses_neither_the_flag_nor_what_was_withheld(ours, stored, merged) -> None:
    from copy import deepcopy
    target = deepcopy(ours)
    merge_concurrent_turns(target, deepcopy(stored))
    assert _state(target) == merged


@pytest.mark.parametrize("news", [False, True])
def test_mvp_130_an_older_stored_copy_does_not_bring_a_diagnosis_back(news) -> None:
    """This worker has a turn that is not stored. Without news the stored copy is older, and our differential stands."""
    session, stored = _copy(withheld="0.20", review=True), _copy("Old")
    session.messages = [{"role": "user", "content": "ours"}]
    if news:
        stored.messages = [{"role": "user", "content": "theirs"}]
    adopt_stored_copy(session, stored)
    assert _state(session) == (("Old", None, True) if news else (None, Decimal("0.20"), True))


@pytest.mark.asyncio
async def test_mvp_130_another_worker_ends_the_session_with_its_record() -> None:
    server, repo, publisher = fakeredis.FakeServer(), InMemoryDiagnosisRepository(), CapturingPublisher()
    here, there = [_svc(_ByName(Weak="0.12"), [_named("Weak")], repository=repo, session_store=_store(server),
                        event_publisher=publisher.publish) for _ in range(2)]
    uid, sid = await _started(here)
    await _turn(here, uid, sid)
    await there.end_session(uid, sid, True)
    [record] = await repo.list_user_records(uid)
    assert (record.primary_diagnosis, record.confidence, record.requires_clinical_review) == (
        "undetermined", Decimal("0.12"), True)
    assert publisher.events[0].primary_hypothesis is None


# --- 6. a disorder is withheld, not one hypothesis of it ----------------------------------------------------

LOW_SPIRITS = "I feel sad, I can't sleep at night, I have no energy and I feel guilty"  # Major depression: 0.21
SHY = "I worry all the time, I am restless, tense and irritable and I avoid people"  # GAD is withheld, social anxiety not


class _LLM:
    is_available = True

    def __init__(self, *items: dict[str, Any]) -> None:
        self.items = list(items)

    async def generate(self, **kwargs):
        return json.dumps({"hypotheses": self.items})


def _said(name: str, code: str, reasoning: str = "synthetic reasoning", confidence: float = 0.7) -> dict[str, Any]:
    return {"name": name, "dsm5_code": code, "confidence": confidence, "criteria_met": ["depressed_mood"],
            "reasoning": reasoning}


def _real(*items: dict[str, Any], **parts) -> DiagnosisService:
    """The parts of production, with a model that gives these ``items``."""
    return DiagnosisService(DiagnosisServiceSettings(max_reasoning_time_ms=6000), symptom_extractor=SymptomExtractor(),
                            differential_generator=DifferentialGenerator(llm_client=_LLM(*items)), **parts)


def _names(result: AssessmentResult) -> list[str]:
    return [h.name for h in DiagnosisService._hypotheses_of(result.differential)]


MDD, PTSD = ("Major Depressive Disorder", "F32"), ("Ptsd", "F43.10")
ADHD, MANIA, HYPOMANIA = ("Adhd Combined", "F90.2"), ("Bipolar I Disorder", "F31"), ("Bipolar Ii Disorder", "F31.81")
ALCOHOL, SUBSTANCE = ("Alcohol Use Disorder", "F10.2"), ("Substance Use Disorder", "F19.2")


@pytest.mark.asyncio
@pytest.mark.parametrize(("rule", "name", "code"), [
    (MDD, "Major Depressive Disorder", "F32.1"), (MDD, "major depressive  disorder", "F99"),
    (MDD, "Major Depressive Disorder, Recurrent, Moderate", "F33.1"), (MDD, "Recurrent depressive episode", "F33.1"),
    (MDD, "Depressive episode", "F32.9"), (MDD, "MDD", "F99"), (MDD, "Depressive disorder", "F99"),
    (PTSD, "Post-traumatic stress disorder", "F99"), (PTSD, "Posttraumatic Stress Disorder", "F99"),
    (PTSD, "Trauma syndrome", "F43.12"), (PTSD, "PTSD, chronic", "F99"),
    (ADHD, "ADHD, predominantly inattentive", "F90.0"), (MANIA, "Bipolar disorder", "F31.9"),
    # One disorder with codes that lie side by side: each by its code alone, and by its name alone.
    (ALCOHOL, "Alcohol Abuse", "F10.10"), (ALCOHOL, "Problem drinking", "F10.10"), (ALCOHOL, "Problem drinking", "F10.9"),
    (ALCOHOL, "Problem drinking", "F10"), (ALCOHOL, "Alcohol abuse", "F99"), (ALCOHOL, "Alcoholism", "F99"),
    (ALCOHOL, "Alcohol dependence, severe", "F99"), (SUBSTANCE, "Drug problem", "F19.10"),
    (SUBSTANCE, "Cannabis Use Disorder, mild", "F12.10"), (SUBSTANCE, "Opioid Use Disorder", "F11.20"),
    (SUBSTANCE, "Substance abuse", "F99"), (SUBSTANCE, "Drug addiction", "F99"),
    (MANIA, "Manic Episode", "F30.2"), (MANIA, "Elated state", "F30.2"), (MANIA, "Manic episode, severe", "F99"),
    (MANIA, "Mania", "F99"), (HYPOMANIA, "Hypomanic state", "F30.8"), (HYPOMANIA, "Hypomania", "F99"),
    (HYPOMANIA, "Elated state", "F31.2"), (ADHD, "Inattentive type", "F90.0"),
    (ADHD, "Attention Deficit Disorder", "F99")])
async def test_mvp_130_the_llm_does_not_bring_back_a_disorder_that_the_rules_have_withheld(rule, name, code) -> None:
    """The generator drops an item of the LLM only if its code is exactly that of a rule."""
    withheld = _named(rule[0]).model_copy(update={"dsm5_code": rule[1], "icd11_code": "6X"})
    of_llm = _named(name).model_copy(update={"dsm5_code": code})
    other = _named("Avoidant Personality Disorder").model_copy(update={"dsm5_code": "F60.6"})

    class _Rule(ConfidenceCalibrator):
        async def calibrate(self, hypothesis, symptoms, context):
            value = Decimal("0.21" if hypothesis.hypothesis_id == withheld.hypothesis_id else "0.53")
            return CalibrationResult(calibrated_confidence=value, confidence_interval=(value, value),
                                     confidence_level=self._determine_confidence_level(float(value)))

    svc = _svc(_Rule(), [withheld, of_llm, other], advocate=True)
    uid, sid = await _started(svc)
    turn = await _turn(svc, uid, sid)
    assert _names(turn) == [other.name] and name not in _json(turn)
    # That of the rule: 0.48, which the LLM's has, would be no "escalate" in the record.
    assert svc._active_sessions[sid].withheld_confidence == Decimal("0.16")


@pytest.mark.asyncio
@pytest.mark.parametrize("item", [("Major Depressive Disorder", "F32.1"), ("Recurrent depressive episode", "F33.1")])
async def test_mvp_130_a_withheld_disorder_of_the_real_parts_is_in_no_answer_blob_or_record(item) -> None:
    store, repo = _store(), InMemoryDiagnosisRepository()
    svc = _real(_said(*item), session_store=store, repository=repo)
    uid, sid = await _started(svc)
    turn = await _turn(svc, uid, sid, LOW_SPIRITS)
    blob = await store._client.get(store._session_key(sid))
    await svc.end_session(uid, sid, True)
    [record] = await repo.list_user_records(uid)
    assert _names(turn) == [] and record.primary_diagnosis == "undetermined" and record.requires_clinical_review
    assert not [text for text in (_json(turn), blob, repr(record), repr(repo._sessions)) if item[0] in text]
    assert record.confidence < Decimal("0.30")


@pytest.mark.asyncio
@pytest.mark.parametrize(("message", "met", "name", "code"), [
    ("I drink too much", "substance_use", "Alcohol Abuse", "F10.10"),
    ("I drink too much", "substance_use", "Cannabis Use Disorder", "F12.10"),
    ("I feel euphoric and impulsive", "elevated_mood", "Manic Episode", "F30.2")])
async def test_mvp_130_a_sibling_code_does_not_become_the_diagnosis_of_the_record(message, met, name, code) -> None:
    repo = InMemoryDiagnosisRepository()
    svc = _real(_said(name, code) | {"criteria_met": [met]}, repository=repo)
    uid, sid = await _started(svc)
    turn = await _turn(svc, uid, sid, message)
    await svc.end_session(uid, sid, True)
    [record] = await repo.list_user_records(uid)
    assert met in [s.name for s in turn.extracted_symptoms] and _names(turn) == []
    assert (record.primary_diagnosis, record.requires_clinical_review) == ("undetermined", True)


@pytest.mark.asyncio
async def test_mvp_130_an_unsure_llm_withholds_no_disorder_that_the_rules_show() -> None:
    rule = _named("Major Depressive Disorder", "0.6").model_copy(update={"dsm5_code": "F32", "icd11_code": "6A70"})
    of_llm = _named("major depressive disorder", "0.3").model_copy(update={"dsm5_code": "F32.1"})
    shown, highest = without_escalated([rule, of_llm.model_copy(update={"confidence": Decimal("0.2")})], [])
    assert [h.hypothesis_id for h in shown] == [rule.hypothesis_id] and highest == Decimal("0.2")


@pytest.mark.parametrize(("one", "other"), [
    (("Panic Disorder", "F41.0"), ("Generalized Anxiety Disorder", "F41.1")), (("Bulimia Nervosa", "F50.2"), ("Anorexia Nervosa", "F50.0")),
    (("Persistent Depressive Disorder", "F34.1"), ("Major Depressive Disorder", "F32")),
    (("Ptsd", "F43.10"), ("Adjustment Disorder", "F43.2")), (("", ""), ("Panic Disorder", "F41.0")),
    (("Substance Use Disorder", "F19.2"), ("Alcohol Use Disorder", "F10.2")),
    (ALCOHOL, ("Cannabis Use Disorder", "F12.20")), (MANIA, MDD), (MDD, ("Manic Episode", "F30.2")),
    (MANIA, ("Cyclothymic Disorder", "F34.0")), (PTSD, ("Acute Stress Disorder", "F43.0")),
    (("Generalized Anxiety Disorder", "F41.1"), ("Social Anxiety Disorder", "F40.10")),
    (("Bulimia Nervosa", "F50.2"), ("Binge Eating Disorder", "F50.81"))])
def test_mvp_130_two_disorders_stay_two(one, other) -> None:
    low, high = [_named(name).model_copy(update={"dsm5_code": code, "confidence": Decimal(value)})
                 for (name, code), value in ((one, "0.2"), (other, "0.6"))]
    assert [h.name for h in without_escalated([high, low], [])[0]] == [other[0]]


@pytest.mark.asyncio
async def test_mvp_130_the_differential_route_withholds_a_disorder_too() -> None:
    rule = _named("Major Depressive Disorder", "0.29").model_copy(update={"dsm5_code": "F32", "icd11_code": "6A70"})
    of_llm, other = _named("Major Depressive Disorder", "0.70"), _named("Synthetic", "0.40")
    other.supporting_evidence = ["rather than Major Depressive Disorder"]
    found = await _svc(ConfidenceCalibrator(), [rule, of_llm, other]).generate_differential(
        uuid4(), uuid4(), [_symptom("low_mood")], {}, None)
    assert (found.differential.primary.name, found.differential.alternatives) == ("Synthetic", [])
    assert found.differential.primary.supporting_evidence == ["d"]


# --- 7. no text about a shown hypothesis names a withheld one -----------------------------------------------


@pytest.mark.asyncio
async def test_mvp_130_the_reasoning_of_the_llm_does_not_name_what_is_withheld() -> None:
    """The prompt names the hypotheses of the rules, so the model may write about them, and in words of its own."""
    store, repo, words = _store(), InMemoryDiagnosisRepository(), "better explained than by a major depression"
    svc = _real(_said("Avoidant Personality Disorder", "F60.6", words), session_store=store, repository=repo)
    uid, sid = await _started(svc)
    turn = await _turn(svc, uid, sid, LOW_SPIRITS)
    assert _names(turn) == ["Avoidant Personality Disorder"]
    [depressed] = [s for s in turn.extracted_symptoms if s.name == "depressed_mood"]
    assert turn.differential.primary.supporting_evidence == [depressed.description]  # as a rule gives it
    blob = await store._client.get(store._session_key(sid))
    await svc.end_session(uid, sid, True)
    assert not [text for text in (_json(turn), blob, repr(repo._records), repr(repo._sessions)) if words in text]


@pytest.mark.asyncio
async def test_mvp_130_the_reasoning_of_the_llm_stays_if_nothing_is_withheld() -> None:
    svc = _svc(_ByName(First="0.60"), [_named("First")])
    assert (await _turn(svc, *await _started(svc))).differential.primary.supporting_evidence == ["for First"]


@pytest.mark.asyncio
async def test_mvp_130_the_advice_about_a_shown_hypothesis_does_not_name_a_withheld_one() -> None:
    """The real parts. The advice is fixed: it names other disorders whether they are withheld or not."""
    store = _store()
    svc = _real(session_store=store)
    uid, sid = await _started(svc)
    turn = await _turn(svc, uid, sid, SHY)
    assert _names(turn) == ["Social Anxiety Disorder"]
    advice = turn.reasoning_chain[2].details
    assert advice["alternatives"] == ["avoidant_personality_disorder", "autism_spectrum_disorder"]
    assert advice["challenges"] and "generalized" not in _json(turn).lower()
    # Small talk: nobody knows any more which names were withheld.
    calm = await _turn(svc, uid, sid, SMALL_TALK)
    assert _names(calm) == _names(turn) and len(calm.reasoning_chain) == 4
    assert "generalized" not in (_json(calm) + await store._client.get(store._session_key(sid))).lower()


@pytest.mark.asyncio
@pytest.mark.parametrize("copy", [False, True])
async def test_mvp_130_the_advice_stays_whole_if_no_disorder_is_withheld(copy) -> None:
    """Also if an unsure LLM repeats the disorder that the rules show: its name is shown."""
    rule = _named("Major Depressive Disorder").model_copy(update={"dsm5_code": "F32", "icd11_code": "6A70"})
    of_llm = _named("depressive disorder").model_copy(update={"dsm5_code": "F32.1"})
    svc = _svc(_ByName(Major="0.60", depressive="0.20"), [rule, of_llm] if copy else [rule], advocate=True)
    uid, sid = await _started(svc)
    turns = [await _turn(svc, uid, sid), await _turn(svc, uid, sid, SMALL_TALK)]
    advice = [t.reasoning_chain[2].details for t in turns]
    assert any("MDD" in c for c in advice[0]["challenges"]) and len(advice[0]["alternatives"]) == 3
    assert _names(turns[1]) == [rule.name]
    if not copy:
        assert (advice[1]["challenges"], advice[1]["alternatives"]) == (advice[0]["challenges"],
                                                                        advice[0]["alternatives"])


@pytest.mark.asyncio
async def test_mvp_130_no_pair_of_disorders_gives_a_name_away() -> None:
    """Every disorder of the rules shown, with every other one withheld, against the words of the fixed advice."""
    generator, abbreviations = DifferentialGenerator(), {"Major Depressive Disorder": "mdd", "Ptsd": "ptsd",
                                                         "Bipolar I Disorder": "bipolar", "Bipolar Ii Disorder": "bipolar"}
    rules = [_named(generator._format_disorder_name(key)).model_copy(update={
        "dsm5_code": rule["dsm5_code"], "icd11_code": rule["icd11_code"]})
        for key, rule in generator._dsm5_criteria.items()]
    named = 0
    for shown in rules:
        for hidden in rules:
            if hidden is shown or {shown.name[:7], hidden.name[:7]} == {"Bipolar"}:
                continue
            svc = _svc(SimpleNamespace(calibrate=None), [shown, hidden], advocate=True)

            async def _calibrate(hypothesis, symptoms, context, shown=shown):
                value = Decimal("0.6" if hypothesis.name == shown.name else "0.2")
                return CalibrationResult(calibrated_confidence=value, confidence_level=ESCALATE if value < 0.3 else MEDIUM)

            svc._calibrator.calibrate = _calibrate
            uid, sid = await _started(svc)
            turn = await _turn(svc, uid, sid)
            text = " ".join([*turn.reasoning_chain[2].details["alternatives"],
                             *turn.reasoning_chain[2].details["challenges"]]).lower().replace("_", " ")
            assert _names(turn) == [shown.name] and hidden.name.lower() not in text, (shown.name, hidden.name)
            assert abbreviations.get(hidden.name, "-none-") not in text, (shown.name, hidden.name)
            named += bool(turn.reasoning_chain[2].details["alternatives"])
    assert named


@pytest.mark.asyncio
async def test_mvp_130_a_challenge_of_a_shown_hypothesis_names_no_other_disorder_if_one_is_withheld() -> None:
    svc = _svc(_ByName(Synthetic="0.60", Other="0.20"), [_named("Synthetic trauma"), _named("Other")], advocate=True)
    alone = _svc(_ByName(Synthetic="0.60"), [_named("Synthetic trauma")], advocate=True)
    found = []
    for each in (svc, alone):
        uid, sid = await _started(each)
        primary = (await _turn(each, uid, sid)).differential.primary
        found.append((await each.challenge_hypothesis(sid, primary.hypothesis_id, uid)).challenges)
    naming = [c for c in found[1] if "adjustment disorder" in c]
    assert naming and found[0] == [c for c in found[1] if c not in naming] != []


# --- 8. two turns at once -----------------------------------------------------------------------------------


@pytest.mark.parametrize(("ours", "stored", "merged"), [
    # Ours has seen that the known symptom is three days old; the stored diagnosis has not.
    ((None, "0.20", {"duration": "3 days"}), ("Theirs", None, {}), (None, Decimal("0.20"), True)),
    ((None, "0.20", {"severity": SeverityLevel.SEVERE}), ("Theirs", None, {}), (None, Decimal("0.20"), True)),
    (("Ours", None, {"triggers": ["work"]}), ("Theirs", None, {}), ("Ours", None, True)),
    ((None, "0.20", {}), ("Theirs", None, {"onset": "in May"}), ("Theirs", None, True)),
    # Each has seen what the other has not: what is withheld is not shown again.
    ((None, "0.20", {"duration": "3 days"}), ("Theirs", None, {"onset": "in May"}), (None, Decimal("0.20"), True)),
    (("Ours", None, {"duration": "3 days"}), (None, "0.20", {"onset": "in May"}), (None, Decimal("0.20"), True)),
    (("Ours", None, {"duration": "3 days"}), ("Theirs", None, {"onset": "in May"}), ("Theirs", None, True))],
    ids=["duration", "severity", "triggers", "theirs", "both-ours-withheld", "both-theirs-withheld", "both-shown"])
def test_mvp_130_a_merge_does_not_bring_an_outdated_diagnosis_back(ours, stored, merged) -> None:
    target, committed = [_copy(name, withheld=withheld, review=True) for name, withheld, _ in (ours, stored)]
    for copy, (_, _, details) in ((target, ours), (committed, stored)):
        copy.symptoms = copy.differential_symptoms = [_symptom("low_mood", **details)]
    merge_concurrent_turns(target, committed)
    assert _state(target) == merged


@pytest.mark.parametrize(("theirs", "merged"), [
    ((None, "0.20"), (None, Decimal("0.20"), True)), (("Theirs", None), ("Ours", None, True))])
def test_mvp_130_a_new_symptom_here_does_not_replace_what_was_withheld_there_on_a_newer_time(theirs, merged) -> None:
    target = _copy("Ours", symptoms=("low_mood", "no_sleep"))
    committed = _copy(theirs[0], withheld=theirs[1], review=True)
    committed.symptoms = committed.differential_symptoms = [_symptom("low_mood", duration="3 days")]
    merge_concurrent_turns(target, committed)
    assert _state(target) == merged


def _finding(names: tuple[str, ...], withheld: str | None, **details: Any) -> SessionState:
    """A copy whose differential shows these disorders. No other copy has the ``details`` of its symptom."""
    session = _copy(withheld=withheld, review=True)
    shown = [_named(name, "0.40", level=LOW) for name in names]
    session.differential = DifferentialDTO(primary=shown[0] if shown else None, alternatives=shown[1:])
    session.symptoms = session.differential_symptoms = [_symptom("low_mood", **details)]
    return session


# Both withhold something, and neither has seen everything. The one that shows less may have withheld the rest.
LESS_AND_MORE = pytest.mark.parametrize(("less", "more"), [
    ((), ("First",)), ((), ("First", "Second")), (("First",), ("First", "Second")), (("Second",), ("First", "Second"))])


@LESS_AND_MORE
@pytest.mark.parametrize("new_symptom", [False, True])
@pytest.mark.parametrize("less_is_ours", [False, True])
def test_mvp_130_a_merge_does_not_show_what_the_other_turn_may_have_withheld(
        less, more, new_symptom, less_is_ours) -> None:
    seen_less, seen_more = _finding(less, "0.25", duration="3 days"), _finding(more, "0.12", onset="in May")
    target, committed = (seen_less, seen_more) if less_is_ours else (seen_more, seen_less)
    if new_symptom:
        target.symptoms = target.differential_symptoms = [*target.symptoms, _symptom("no_sleep")]
    merge_concurrent_turns(target, committed)
    assert [h.name for h in DiagnosisService._hypotheses_of(target.differential)] == list(less)
    assert target.withheld_confidence == Decimal("0.25") and target.requires_clinical_review
    # The next turn does not take it for the differential of all that the session says.
    assert not DiagnosisService._same_content(target.differential_symptoms, target.symptoms)


@pytest.mark.parametrize("new_symptom", [False, True])
@pytest.mark.parametrize(("ours", "theirs", "withheld"), [
    # Neither shows only what the other shows. The session does not say which names were withheld (4.6).
    (("First",), ("Second",), ("0.12", "0.25")), (("First",), ("First",), ("0.12", "0.25")),
    # Nothing was withheld, so there is nothing to bring back.
    (("First",), ("First", "Second"), (None, None)), (("First", "Second"), ("First",), (None, None))])
def test_mvp_130_else_the_stored_finding_stands_unless_ours_has_a_new_symptom(
        ours, theirs, withheld, new_symptom) -> None:
    target = _finding(ours, withheld[0], onset="in May")
    committed = _finding(theirs, withheld[1], duration="3 days")
    if new_symptom:
        target.symptoms = target.differential_symptoms = [*target.symptoms, _symptom("no_sleep")]
    merge_concurrent_turns(target, committed)
    names, value = (ours, withheld[0]) if new_symptom else (theirs, withheld[1])
    assert [h.name for h in DiagnosisService._hypotheses_of(target.differential)] == list(names)
    assert target.withheld_confidence == (None if value is None else Decimal(value))
    assert target.requires_clinical_review


async def _overlapping(first: tuple[str, Any], second: tuple[str, Any], calibrator: _ByName, *answers):
    """Two turns at once in one worker, each with its message and its confidence (one value, or one for each name).
    Both have begun before either ends; ``first`` ends first."""
    svc = _svc(calibrator, *answers)
    uid, sid = await _started(svc)
    step3, waiting, release = svc._step3_challenge, [], asyncio.Event()

    async def _held(hypotheses, symptoms):
        gate = asyncio.Event()
        waiting.append(gate)
        if len(waiting) == 2:
            release.set()
        await gate.wait()
        return await step3(hypotheses, symptoms)

    svc._step3_challenge = _held
    tasks = []
    for number, (message, _) in enumerate((first, second), 1):
        tasks.append(asyncio.create_task(_turn(svc, uid, sid, message)))
        while len(waiting) < number:
            await asyncio.sleep(0)
    svc._step3_challenge = step3
    for gate, task, (_, value) in zip(waiting, tasks, (first, second), strict=True):
        calibrator.values = (calibrator.values | value if isinstance(value, dict)
                             else dict.fromkeys(calibrator.values, value))
        gate.set()
        await task
    return svc, uid, sid


@pytest.mark.asyncio
async def test_mvp_130_a_turn_that_has_not_seen_the_other_one_does_not_end_the_review() -> None:
    """The first one was LOW, on a symptom that the second one does not know."""
    svc, uid, sid = await _overlapping(("low_mood", "0.40"), ("no_sleep", "0.60"), _ByName(First="0"), [_named("First")])
    session = svc._active_sessions[sid]
    assert session.differential.primary.confidence == Decimal("0.60") and session.requires_clinical_review
    # The next turn sees everything, so it says anew whether a clinician has to look.
    await _turn(svc, uid, sid, SMALL_TALK)
    assert svc._differential_generator.calls == 3 and not session.requires_clinical_review


@pytest.mark.asyncio
async def test_mvp_130_a_turn_that_has_not_seen_the_other_one_does_not_bring_a_withheld_finding_back() -> None:
    svc, uid, sid = await _overlapping(("low_mood", "0.20"), ("no_sleep", "0.60"), _ByName(First="0"), [_named("First")])
    session = svc._active_sessions[sid]
    assert _state(session) == (None, Decimal("0.20"), True)
    await _turn(svc, uid, sid, SMALL_TALK)
    assert _state(session) == ("First", None, False)


@pytest.mark.asyncio
@pytest.mark.parametrize(("values", "names", "highest"), [
    # The turn that ends first withholds both, or one of them.
    ({"First": "0.20", "Second": "0.25"}, [], "0.25"), ({"First": "0.40", "Second": "0.25"}, ["First"], "0.25")])
async def test_mvp_130_a_later_turn_with_a_withheld_finding_of_its_own_brings_nothing_back(
        values, names, highest) -> None:
    calibrator = _ByName(First="0", Second="0", Weak="0.10")
    svc, uid, sid = await _overlapping(
        ("low_mood", values), ("no_sleep", {"First": "0.60", "Second": "0.60"}), calibrator,
        [_named("First"), _named("Second")], [_named("First"), _named("Second"), _named("Weak")])
    session = svc._active_sessions[sid]
    assert [h.name for h in DiagnosisService._hypotheses_of(session.differential)] == names
    assert session.withheld_confidence == Decimal(highest) and session.requires_clinical_review
    # The next turn sees everything.
    await _turn(svc, uid, sid, SMALL_TALK)
    assert {h.name for h in DiagnosisService._hypotheses_of(session.differential)} == {"First", "Second"}


@pytest.mark.asyncio
async def test_mvp_130_the_steps_of_an_earlier_turn_stay_in_the_live_session_only() -> None:
    """As 4.6 says: they are what was shown then. No later answer, record or event has them."""
    calibrator, store = _ByName(Panic="0.60"), _store()
    repo, publisher = InMemoryDiagnosisRepository(), CapturingPublisher()
    svc = _svc(calibrator, [_named("Panic Disorder")], session_store=store, repository=repo,
               event_publisher=publisher.publish)
    uid, sid = await _started(svc)
    await _turn(svc, uid, sid)
    calibrator.values["Panic"] = "0.20"
    later = await _turn(svc, uid, sid, "no_sleep")
    history = svc._active_sessions[sid].reasoning_history
    assert ["Panic" in str(step.details) for step in history] == [False, True, False, True] + [False] * 4
    await svc.end_session(uid, sid, True)
    left = [_json(later), repr(await repo.list_user_records(uid)), repr(repo._sessions), str(svc._user_history),
            repr(publisher.events)]
    assert not [text for text in left if "Panic" in text] and await store._client.get(store._session_key(sid)) is None


# --- 9. the clinical record ---------------------------------------------------------------------------------


def test_mvp_130_the_clinical_record_states_the_rules_as_provisional() -> None:
    doc = (Path(__file__).resolve().parents[3] / "docs" / "CLINICAL-VALIDATION.md").read_text(encoding="utf-8")
    section = " ".join(doc.split("\n### 4.6 ")[1].split("\n## 5.")[0].split())
    assert section.split(" ###")[0].startswith("From symptoms to a differential") and "PROVISIONAL" in section
    for rule in ("undetermined", "requires_clinical_review", "nobody is told", "Bulimia Nervosa",
                 "Binge Eating Disorder", "both core symptoms", "base-rate", "at least two turns", "×0.7", "×0.5",
                 "A disorder is withheld, not one hypothesis of it", "stay in the encrypted live session",
                 "in another wording and with an unrelated code is not recognised",
                 "the one that shows only disorders that the other shows too stands"):
        assert rule in section, rule
