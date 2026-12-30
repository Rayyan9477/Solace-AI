"""MVP-124 / MVP-125 / MVP-131: the differential reflects the whole session, empty input is not a diagnosis, stated timing is kept."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest

from services.diagnosis_service.src.domain.differential import (
    DifferentialGenerator,
    DifferentialResult,
    DifferentialSettings,
)
from services.diagnosis_service.src.domain.service import DiagnosisService, DiagnosisServiceSettings
from services.diagnosis_service.src.domain.symptom_extractor import (
    SymptomExtractor,
    SymptomExtractorSettings,
)
from services.diagnosis_service.src.events import (
    DiagnosisRecordedEvent,
    HypothesisGeneratedEvent,
    SymptomExtractedEvent,
)
from services.diagnosis_service.src.schemas import (
    DiagnosisPhase,
    HypothesisDTO,
    SeverityLevel,
    SymptomDTO,
    SymptomType,
)
from services.diagnosis_service.tests.fixtures import InMemoryDiagnosisRepository
from services.diagnosis_service.tests.runtime_fakes import CapturingDispatcher, ShowingCalibrator

SMALL_TALK = "I'm fine, tell me a joke"


async def _svc_and_session(repo=None, dispatcher=None, *, extractor=None, generator=None, settings=None):
    svc = DiagnosisService(settings, symptom_extractor=extractor or SymptomExtractor(SymptomExtractorSettings()),
                           differential_generator=generator or DifferentialGenerator(DifferentialSettings()),
                           repository=repo, event_dispatcher=dispatcher, calibrator=ShowingCalibrator())
    await svc.initialize()
    uid = uuid4()
    return svc, uid, (await svc.start_session(uid, "assessment", {}, None)).session_id


async def _turn(svc, uid, sid, message, *, history=(), existing=()):
    return await svc.assess(user_id=uid, session_id=sid, message=message, conversation_history=list(history),
                            existing_symptoms=list(existing), current_phase=DiagnosisPhase.RAPPORT,
                            current_differential=None, user_context={})


def _symptom(name: str, **details: Any) -> SymptomDTO:
    return SymptomDTO(symptom_id=uuid4(), name=name, description=name, symptom_type=SymptomType.EMOTIONAL, **details)


class _Generator:
    """The real generator, or a fixed answer. It keeps the symptoms of each call, and can be held."""

    def __init__(self, *answers: DifferentialResult) -> None:
        self.real = DifferentialGenerator(DifferentialSettings())
        self.answers, self.calls = list(answers), []
        self.entered, self.release = asyncio.Event(), None

    async def generate(self, symptoms, user_context):
        self.calls.append(list(symptoms))
        self.entered.set()
        if self.release is not None:
            await self.release.wait()
        return self.answers.pop(0) if self.answers else await self.real.generate(symptoms, user_context)


class _Extractor:
    """Finds the symptoms whose names stand in the message, spelled as they are there."""

    async def extract(self, message, history, existing):
        return SimpleNamespace(symptoms=[_symptom(w) for w in message.split() if "_" in w], temporal_info={},
                               contextual_factors=[], risk_indicators=[])


class _LLM:
    is_available = True

    def __init__(self, answer: Any) -> None:
        self.answer, self.calls = answer, 0

    async def generate(self, **kwargs):
        self.calls += 1
        return json.dumps(self.answer)


def _hypothesis(name: str, confidence: str = "0.6") -> HypothesisDTO:
    return HypothesisDTO(hypothesis_id=uuid4(), name=name, confidence=confidence, criteria_met=["depressed_mood"])


def _coded(code: str, confidence: str) -> HypothesisDTO:
    return _hypothesis("Synthetic", confidence).model_copy(update={"dsm5_code": code})


def _ids(differential) -> dict[str, Any]:
    return {h.name: h.hypothesis_id for h in [differential.primary, *differential.alternatives]}


def _of_name(name: str, differential) -> dict[str, Any]:
    """The ids of the hypotheses of one name by their code, in the order of the differential."""
    return {h.dsm5_code: h.hypothesis_id for h in [differential.primary, *differential.alternatives] if h.name == name}


# --- 1. the differential is that of the whole session -------------------------------------------------------


@pytest.mark.asyncio
async def test_mvp_124_small_talk_does_not_replace_the_differential() -> None:
    svc, uid, sid = await _svc_and_session()
    await _turn(svc, uid, sid, "I feel sad and hopeless and tired all the time")
    second = await _turn(svc, uid, sid, "I can't sleep at night either")
    assert {"depressed_mood", "sleep_disturbance"} <= set(second.differential.primary.criteria_met)  # working set, not this turn only
    await _turn(svc, uid, sid, SMALL_TALK)
    kept = svc._active_sessions[sid].differential.primary
    assert kept is not None and kept.hypothesis_id == second.differential.primary.hypothesis_id


@pytest.mark.asyncio
async def test_mvp_124_a_turn_without_clinical_content_answers_with_the_differential_of_the_session() -> None:
    generator, dispatcher = _Generator(), CapturingDispatcher()
    svc, uid, sid = await _svc_and_session(dispatcher=dispatcher, generator=generator)
    first = await _turn(svc, uid, sid, "I feel sad and hopeless and tired all the time")
    dispatcher.events.clear()
    calm = await _turn(svc, uid, sid, SMALL_TALK)
    assert calm.differential == first.differential and calm.confidence_score == first.differential.primary.confidence
    assert len(calm.reasoning_chain) == 4 and calm.extracted_symptoms == []
    assert len(generator.calls) == 1
    assert not [e for e in dispatcher.events if isinstance(e, HypothesisGeneratedEvent)]


@pytest.mark.asyncio
async def test_mvp_124_a_symptom_that_is_named_again_is_no_new_content() -> None:
    generator = _Generator()
    svc, uid, sid = await _svc_and_session(generator=generator)
    first = await _turn(svc, uid, sid, "I feel sad")
    second = await _turn(svc, uid, sid, "I feel sad")
    assert len(generator.calls) == 1 and second.differential == first.differential
    assert [s.name for s in svc._active_sessions[sid].symptoms] == ["depressed_mood"]


@pytest.mark.asyncio
async def test_mvp_124_small_talk_does_not_move_a_confident_session_on() -> None:
    """The finding that is kept moves the session once, at the second turn (MVP-048). It must not do so again."""
    generator = _Generator()
    svc, uid, sid = await _svc_and_session(generator=generator)
    first = await _turn(svc, uid, sid, "I feel sad and hopeless")
    calm = [await _turn(svc, uid, sid, SMALL_TALK) for _ in range(4)]
    assert first.phase is DiagnosisPhase.RAPPORT and first.differential.primary.meets_minimum_criteria
    assert [r.phase for r in calm] == [DiagnosisPhase.HISTORY] * 4
    assert all("experiences" in r.response_text for r in calm)  # the reply is that of the same phase
    assert (await _turn(svc, uid, sid, "I can't sleep")).phase is DiagnosisPhase.ASSESSMENT


@pytest.mark.asyncio
async def test_mvp_124_the_generator_gets_each_symptom_of_the_session_once() -> None:
    generator = _Generator()
    svc, uid, sid = await _svc_and_session(extractor=_Extractor(), generator=generator)
    await _turn(svc, uid, sid, "depressed_mood fatigue_one")
    first_id = svc._active_sessions[sid].symptoms[0].symptom_id
    await _turn(svc, uid, sid, "Depressed_Mood sleep_disturbance Sleep_Disturbance")
    assert [s.name for s in generator.calls[-1]] == ["depressed_mood", "fatigue_one", "sleep_disturbance"]
    stored = svc._active_sessions[sid].symptoms
    assert [s.name for s in stored] == [s.name for s in generator.calls[-1]] and stored[0].symptom_id == first_id


@pytest.mark.asyncio
async def test_mvp_124_a_hypothesis_keeps_its_id_when_the_symptoms_change() -> None:
    """The id that the user interface shows stays valid for ``/challenge``, and the event of the turn carries it."""
    dispatcher = CapturingDispatcher()
    svc, uid, sid = await _svc_and_session(dispatcher=dispatcher)
    first = _ids((await _turn(svc, uid, sid, "I feel sad and hopeless")).differential)
    dispatcher.events.clear()
    second = _ids((await _turn(svc, uid, sid, "I can't sleep at night either")).differential)
    shared = first.keys() & second.keys()
    assert shared and all(first[name] == second[name] for name in shared)
    assert len(set(second.values())) == len(second)
    events = {e.hypothesis_name: e.hypothesis_id for e in dispatcher.events if isinstance(e, HypothesisGeneratedEvent)}
    assert events == second
    name, hypothesis_id = next(iter(first.items()))
    assert name in second and (await svc.challenge_hypothesis(sid, hypothesis_id, uid)).challenges


@pytest.mark.asyncio
async def test_mvp_124_two_hypotheses_of_one_name_do_not_share_an_id() -> None:
    generator = _Generator(DifferentialResult(hypotheses=[_hypothesis("Synthetic")]),
                           DifferentialResult(hypotheses=[_hypothesis("synthetic"), _hypothesis("Synthetic", "0.5")]))
    svc, uid, sid = await _svc_and_session(extractor=_Extractor(), generator=generator)
    first = (await _turn(svc, uid, sid, "depressed_mood")).differential.primary
    second = (await _turn(svc, uid, sid, "sleep_disturbance")).differential
    assert second.primary.hypothesis_id == first.hypothesis_id != second.alternatives[0].hypothesis_id


@pytest.mark.asyncio
async def test_mvp_124_hypotheses_of_one_name_keep_their_ids_when_calibration_reverses_them() -> None:
    """The LLM gives a disorder under a finer code than the rule, so one name can stand for two hypotheses."""
    name = "Major Depressive Disorder"
    llm = _LLM({"hypotheses": [{"name": name, "dsm5_code": "F32.1", "confidence": 0.7, "criteria_met": ["depressed_mood"]}]})
    dispatcher = CapturingDispatcher()
    svc, uid, sid = await _svc_and_session(
        dispatcher=dispatcher, generator=DifferentialGenerator(DifferentialSettings(), llm_client=llm))
    first = _of_name(name, (await _turn(svc, uid, sid, "I feel sad")).differential)
    assert list(first) == ["F32.1"]
    dispatcher.events.clear()
    reply = (await _turn(svc, uid, sid, "I can't sleep, I have no energy and I feel guilty")).differential
    second = _of_name(name, reply)
    events = {e.dsm5_code: e.hypothesis_id for e in dispatcher.events
              if isinstance(e, HypothesisGeneratedEvent) and e.hypothesis_name == name}
    assert (list(events), list(second)) == (["F32", "F32.1"], ["F32.1", "F32"])  # the order is reversed
    assert second == events and second["F32"] != second["F32.1"] == first["F32.1"]
    assert svc._active_sessions[sid].differential == reply


@pytest.mark.asyncio
@pytest.mark.parametrize(("code", "keeps"), [("X2", "X2"), ("X3", "X1")])
async def test_mvp_124_one_of_two_hypotheses_of_one_name_keeps_one_id(code, keeps) -> None:
    """That of its code, or else that of the first one. The event and the reply have the same."""
    generator = _Generator(DifferentialResult(hypotheses=[_coded("X1", "0.6"), _coded("X2", "0.5")]),
                           DifferentialResult(hypotheses=[_coded(code, "0.6")]))
    dispatcher = CapturingDispatcher()
    svc, uid, sid = await _svc_and_session(dispatcher=dispatcher, extractor=_Extractor(), generator=generator)
    first = _of_name("Synthetic", (await _turn(svc, uid, sid, "depressed_mood")).differential)
    assert list(first) == ["X1", "X2"]
    second = (await _turn(svc, uid, sid, "sleep_disturbance")).differential.primary
    [*_, event] = [e for e in dispatcher.events if isinstance(e, HypothesisGeneratedEvent)]
    assert second.hypothesis_id == event.hypothesis_id == first[keeps]


@pytest.mark.asyncio
async def test_mvp_124_an_empty_result_does_not_replace_the_differential() -> None:
    generator = _Generator(DifferentialResult(hypotheses=[_hypothesis("Synthetic")], missing_info=["duration"]),
                           DifferentialResult(missing_info=["onset"]))
    svc, uid, sid = await _svc_and_session(extractor=_Extractor(), generator=generator)
    first = await _turn(svc, uid, sid, "depressed_mood")
    second = await _turn(svc, uid, sid, "sleep_disturbance")
    stored = svc._active_sessions[sid].differential
    assert stored.primary == first.differential.primary == second.differential.primary
    # What is missing is that of the new set: the answer to a question is not asked for again.
    assert stored.missing_info == ["onset"] and "onset" in second.next_question


@pytest.mark.asyncio
async def test_mvp_124_a_timeout_does_not_replace_the_differential() -> None:
    generator = _Generator()
    svc, uid, sid = await _svc_and_session(
        generator=generator, settings=DiagnosisServiceSettings(max_reasoning_time_ms=300))
    first = await _turn(svc, uid, sid, "I feel sad and hopeless")
    generator.release = asyncio.Event()
    late = await _turn(svc, uid, sid, "I can't sleep")
    assert late.degraded == ["reasoning_timeout"]
    assert svc._active_sessions[sid].differential == first.differential == late.differential


@pytest.mark.asyncio
async def test_mvp_124_a_slow_turn_does_not_bring_an_older_differential_back() -> None:
    """Two turns at once: the slow one has nothing new, so it leaves what the other one found."""
    svc, uid, sid = await _svc_and_session()
    await _turn(svc, uid, sid, "I feel sad and hopeless")
    step3, entered, release = svc._step3_challenge, asyncio.Event(), asyncio.Event()

    async def _held_step3(*args, **kwargs):
        if not entered.is_set():  # the slow turn has read the differential of the session by now
            entered.set()
            await release.wait()
        return await step3(*args, **kwargs)

    svc._step3_challenge = _held_step3
    slow = asyncio.create_task(_turn(svc, uid, sid, SMALL_TALK))
    await asyncio.wait_for(entered.wait(), 5)
    newer = await _turn(svc, uid, sid, "I can't sleep and I have no energy")
    release.set()
    late = await slow
    assert late.degraded == []
    assert svc._active_sessions[sid].differential == newer.differential
    # The reply shows what the session holds, not what it held when the turn began.
    assert late.differential == newer.differential
    assert late.confidence_score == newer.differential.primary.confidence


@pytest.mark.asyncio
async def test_mvp_124_symptoms_without_a_differential_get_one() -> None:
    """A turn that timed out can leave symptoms without a differential: the next turn makes up for it."""
    svc, uid, sid = await _svc_and_session()
    svc._active_sessions[sid].symptoms.append(_symptom("depressed_mood"))
    result = await _turn(svc, uid, sid, SMALL_TALK)
    assert result.differential.primary.criteria_met == ["depressed_mood"]
    assert svc._active_sessions[sid].differential == result.differential


@pytest.mark.asyncio
@pytest.mark.parametrize("sent_back", [True, False])
async def test_mvp_124_a_symptom_that_got_worse_reaches_the_differential(sent_back) -> None:
    generator, dispatcher = _Generator(), CapturingDispatcher()
    svc, uid, sid = await _svc_and_session(dispatcher=dispatcher, generator=generator)
    first = await _turn(svc, uid, sid, "I feel a little sad for 3 weeks")
    [mild] = svc._active_sessions[sid].symptoms
    assert mild.severity is SeverityLevel.MINIMAL
    dispatcher.events.clear()
    second = await _turn(svc, uid, sid, "I feel extremely sad", existing=first.extracted_symptoms if sent_back else [])
    [worse] = svc._active_sessions[sid].symptoms
    assert worse == mild.model_copy(update={"severity": SeverityLevel.SEVERE})  # the id and the duration stay
    assert generator.calls[1:] == [[worse]] and svc._active_sessions[sid].differential == second.differential
    assert second.differential.primary.confidence > first.differential.primary.confidence
    # The client and the subscribers hear of it, also when the client has listed the milder one.
    assert [s.severity for s in second.extracted_symptoms] == [SeverityLevel.SEVERE]
    assert [e.severity for e in dispatcher.events if isinstance(e, SymptomExtractedEvent)] == [SeverityLevel.SEVERE]


@pytest.mark.asyncio
async def test_mvp_124_a_milder_word_does_not_lower_a_symptom() -> None:
    generator = _Generator()
    svc, uid, sid = await _svc_and_session(generator=generator)
    await _turn(svc, uid, sid, "I feel extremely sad")
    await _turn(svc, uid, sid, "I feel a little sad")
    assert [s.severity for s in svc._active_sessions[sid].symptoms] == [SeverityLevel.SEVERE]
    assert len(generator.calls) == 1


@pytest.mark.asyncio
async def test_mvp_124_the_list_of_the_client_does_not_hide_what_the_message_says() -> None:
    """The session is new, but the client still lists the symptoms of the last one."""
    repo, dispatcher = InMemoryDiagnosisRepository(), CapturingDispatcher()
    svc, uid, sid = await _svc_and_session(repo, dispatcher)
    result = await _turn(svc, uid, sid, "I still feel sad for 3 weeks",
                         existing=[_symptom("depressed_mood"), _symptom("anxiety")])
    assert result.differential.primary.criteria_met == ["depressed_mood"]
    # What the client lists and nobody has said in this session stays out of it.
    assert [(s.name, s.duration) for s in svc._active_sessions[sid].symptoms] == [("depressed_mood", "for 3 weeks")]
    assert [s.name for s in result.extracted_symptoms] == ["depressed_mood"]
    assert [e.symptom_name for e in dispatcher.events if isinstance(e, SymptomExtractedEvent)] == ["depressed_mood"]
    await svc.end_session(uid, sid, True)
    assert [r.symptom_summary for r in await repo.list_user_records(uid)] == [["depressed_mood"]]


@pytest.mark.asyncio
async def test_mvp_124_the_list_of_the_client_does_not_hide_a_symptom_of_the_llm() -> None:
    llm = _LLM({"symptoms": [{"name": "rumination", "type": "SOMATIC", "severity": "SEVERE", "confidence": 0.9},
                             {"name": "dissociation", "confidence": 0.01}]})
    svc, uid, sid = await _svc_and_session(extractor=SymptomExtractor(SymptomExtractorSettings(), llm_client=llm))
    result = await _turn(svc, uid, sid, "Something odd for 3 weeks",
                         existing=[_symptom("rumination"), _symptom("dissociation")])
    [symptom] = svc._active_sessions[sid].symptoms
    assert (symptom.name, symptom.severity, symptom.duration) == (
        "rumination", SeverityLevel.SEVERE, "for 3 weeks")
    assert result.extracted_symptoms == [symptom]


@pytest.mark.asyncio
async def test_mvp_124_a_symptom_that_client_and_session_know_is_not_reported_again() -> None:
    dispatcher = CapturingDispatcher()
    svc, uid, sid = await _svc_and_session(dispatcher=dispatcher)
    first = await _turn(svc, uid, sid, "I feel sad")
    dispatcher.events.clear()
    second = await _turn(svc, uid, sid, "I feel sad and I can't sleep", existing=first.extracted_symptoms)
    assert [s.name for s in second.extracted_symptoms] == ["sleep_disturbance"]
    assert [e.symptom_name for e in dispatcher.events if isinstance(e, SymptomExtractedEvent)] == ["sleep_disturbance"]
    assert "named_again" not in second.reasoning_chain[0].details


@pytest.mark.asyncio
async def test_mvp_124_known_symptoms_do_not_keep_a_message_from_the_llm() -> None:
    """The LLM is asked when the rules find little that is new. A crisis that only it sees depends on that."""
    llm = _LLM({"symptoms": []})
    extractor = SymptomExtractor(SymptomExtractorSettings(), llm_client=llm)
    result = await extractor.extract("I feel sad and I can't sleep", [],
                                     [_symptom("depressed_mood"), _symptom("sleep_disturbance")])
    assert llm.calls == 1 and result.symptoms == []
    assert [s.name for s in result.named_again] == ["depressed_mood", "sleep_disturbance"]


async def _two_turns_at_once(svc, uid, sid, generator, slow_message, fast_message):
    """Both turns start from the same session; the slow one ends last."""
    generator.entered, generator.release = asyncio.Event(), asyncio.Event()
    release = generator.release
    slow = asyncio.create_task(_turn(svc, uid, sid, slow_message))
    await asyncio.wait_for(generator.entered.wait(), 5)
    generator.release = None
    fast = await _turn(svc, uid, sid, fast_message)
    release.set()
    return await slow, fast


@pytest.mark.asyncio
async def test_mvp_124_two_turns_at_once_get_a_differential_of_both_at_the_next_turn() -> None:
    generator = _Generator()
    svc, uid, sid = await _svc_and_session(generator=generator)
    await _two_turns_at_once(svc, uid, sid, generator, "I can't sleep", "I feel sad")
    session = svc._active_sessions[sid]
    assert [s.name for s in session.symptoms] == ["depressed_mood", "sleep_disturbance"]
    calm = await _turn(svc, uid, sid, SMALL_TALK)
    assert generator.calls[2:] == [session.symptoms]
    assert {"depressed_mood", "sleep_disturbance"} <= set(calm.differential.primary.criteria_met)
    assert session.differential == calm.differential
    await _turn(svc, uid, sid, SMALL_TALK)
    assert len(generator.calls) == 3  # once


@pytest.mark.asyncio
async def test_mvp_124_a_worse_severity_of_a_turn_at_the_same_time_is_made_up_for_too() -> None:
    generator = _Generator()
    svc, uid, sid = await _svc_and_session(generator=generator)
    await _turn(svc, uid, sid, "I feel a little sad")
    await _two_turns_at_once(svc, uid, sid, generator, "I can't sleep", "I feel extremely sad")
    await _turn(svc, uid, sid, SMALL_TALK)
    assert {s.name: s.severity for s in generator.calls[-1]}["depressed_mood"] is SeverityLevel.SEVERE
    assert len(generator.calls) == 4


@pytest.mark.asyncio
async def test_mvp_124_making_up_for_a_gap_does_not_replace_a_newer_differential() -> None:
    generator = _Generator()
    svc, uid, sid = await _svc_and_session(generator=generator)
    await _two_turns_at_once(svc, uid, sid, generator, "I can't sleep", "I feel sad")
    late, newer = await _two_turns_at_once(svc, uid, sid, generator, SMALL_TALK, "I have no energy")
    assert [len(c) for c in generator.calls[2:]] == [2, 3]
    assert svc._active_sessions[sid].differential == newer.differential == late.differential
    assert late.confidence_score == newer.differential.primary.confidence


@pytest.mark.asyncio
async def test_mvp_124_every_reply_to_a_message_that_was_sent_twice_can_be_challenged() -> None:
    """Both turns start without a differential, and each makes ids of its own."""
    generator = _Generator()
    svc, uid, sid = await _svc_and_session(generator=generator)
    late, first = await _two_turns_at_once(svc, uid, sid, generator, "I feel sad", "I feel sad")
    assert len(generator.calls) == 2
    assert late.differential == first.differential == svc._active_sessions[sid].differential
    for reply in (first, late):
        assert (await svc.challenge_hypothesis(sid, reply.differential.primary.hypothesis_id, uid)).challenges


@pytest.mark.asyncio
async def test_mvp_124_a_hypothesis_of_two_turns_at_once_has_one_id() -> None:
    """The later turn replaces the differential of the other, whose reply the caller holds already."""
    generator = _Generator(*(DifferentialResult(hypotheses=[_hypothesis(n) for n in ("Synthetic", "Other", own)])
                             for own in ("First", "Late")))
    svc, uid, sid = await _svc_and_session(extractor=_Extractor(), generator=generator)
    late, first = await _two_turns_at_once(svc, uid, sid, generator, "sleep_disturbance", "depressed_mood")
    stored = svc._active_sessions[sid].differential
    assert stored == late.differential
    known, ids = _ids(first.differential), _ids(stored)
    assert (known.keys(), ids.keys()) == ({"Synthetic", "Other", "First"}, {"Synthetic", "Other", "Late"})
    assert all(known[name] == ids[name] for name in ("Synthetic", "Other"))


@pytest.mark.asyncio
async def test_mvp_124_hypotheses_of_one_name_of_two_turns_at_once_keep_the_ids_of_the_first_reply() -> None:
    generator = _Generator(DifferentialResult(hypotheses=[_coded("X2", "0.6"), _coded("X1", "0.3")]),
                           DifferentialResult(hypotheses=[_coded("X1", "0.6"), _coded("X2", "0.3")]))
    svc, uid, sid = await _svc_and_session(extractor=_Extractor(), generator=generator)
    late, first = await _two_turns_at_once(svc, uid, sid, generator, "sleep_disturbance", "depressed_mood")
    known, ids = _of_name("Synthetic", first.differential), _of_name("Synthetic", late.differential)
    assert len(set(ids.values())) == 2 and known == ids
    assert svc._active_sessions[sid].differential == late.differential


@pytest.mark.asyncio
async def test_mvp_124_a_set_that_yields_nothing_is_judged_once() -> None:
    generator = _Generator(DifferentialResult(hypotheses=[_hypothesis("Synthetic")]), DifferentialResult())
    svc, uid, sid = await _svc_and_session(extractor=_Extractor(), generator=generator)
    await _turn(svc, uid, sid, "depressed_mood")
    await _turn(svc, uid, sid, "sleep_disturbance")
    await _turn(svc, uid, sid, SMALL_TALK)
    assert len(generator.calls) == 2


@pytest.mark.asyncio
async def test_mvp_124_a_listed_symptom_of_a_turn_that_timed_out_counts_once_the_user_names_it() -> None:
    """Such a turn takes nothing from the client's list (WS-16.F3), which may come from another session. What the message
    itself says is kept (WS-15.F7)."""
    generator = _Generator()
    svc, uid, sid = await _svc_and_session(
        generator=generator, settings=DiagnosisServiceSettings(max_reasoning_time_ms=300))
    await _turn(svc, uid, sid, "I feel sad")
    generator.release = asyncio.Event()
    late = await _turn(svc, uid, sid, "I can't sleep", existing=[_symptom("fatigue")])
    assert late.degraded == ["reasoning_timeout"]
    generator.release = None
    assert [s.name for s in svc._active_sessions[sid].symptoms] == ["depressed_mood", "sleep_disturbance"]
    await _turn(svc, uid, sid, "I am so tired", existing=[_symptom("fatigue")])
    assert [s.name for s in generator.calls[-1]] == ["depressed_mood", "sleep_disturbance", "fatigue"]


# --- 2. no symptom, no diagnosis ----------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mvp_125_greeting_only_session_records_nothing() -> None:
    repo, dispatcher = InMemoryDiagnosisRepository(), CapturingDispatcher()
    svc, uid, sid = await _svc_and_session(repo, dispatcher)
    result = await _turn(svc, uid, sid, "hello there")
    assert result.differential.primary is None
    ended = await svc.end_session(uid, sid, True)
    assert await repo.list_user_records(uid) == []
    assert not [e for e in dispatcher.events if isinstance(e, DiagnosisRecordedEvent)]
    assert ended.messages_exchanged == 2 and "undetermined" in ended.summary and sid not in svc._active_sessions


@pytest.mark.asyncio
async def test_mvp_125_a_session_with_symptoms_is_recorded_once_with_the_diagnosis_of_the_session() -> None:
    repo, dispatcher = InMemoryDiagnosisRepository(), CapturingDispatcher()
    svc, uid, sid = await _svc_and_session(repo, dispatcher)
    primary = (await _turn(svc, uid, sid, "I feel sad and hopeless and tired")).differential.primary
    await _turn(svc, uid, sid, SMALL_TALK)
    await svc.end_session(uid, sid, True)
    [record] = await repo.list_user_records(uid)
    [event] = [e for e in dispatcher.events if isinstance(e, DiagnosisRecordedEvent)]
    assert record.primary_diagnosis == event.primary_diagnosis == primary.name
    assert record.symptom_summary == ["depressed_mood", "fatigue", "hopelessness"]


@pytest.mark.asyncio
async def test_mvp_125_a_greeting_is_not_asked_about_the_duration_of_nothing() -> None:
    svc, uid, sid = await _svc_and_session()
    result = await _turn(svc, uid, sid, "hello there")
    assert result.next_question == "How have you been feeling overall lately?" and len(result.reasoning_chain) == 4


@pytest.mark.asyncio
async def test_mvp_125_no_symptoms_no_hypotheses() -> None:
    assert (await DifferentialGenerator(DifferentialSettings()).generate([], {})).hypotheses == []


@pytest.mark.asyncio
async def test_mvp_125_without_symptoms_the_llm_is_not_asked() -> None:
    llm = _LLM({"hypotheses": [{"name": "Synthetic", "dsm5_code": "F99", "confidence": 0.9, "criteria_met": ["anxiety"]}]})
    result = await DifferentialGenerator(DifferentialSettings(), llm_client=llm).generate([], {})
    assert result.hypotheses == [] and result.degraded == [] and llm.calls == 0


@pytest.mark.asyncio
async def test_mvp_125_no_hypothesis_without_a_met_criterion() -> None:
    generator = DifferentialGenerator(DifferentialSettings(min_confidence_threshold=0.0, max_hypotheses=50))
    assert (await generator.generate([_symptom("synthetic_complaint")], {})).hypotheses == []
    some = (await generator.generate([_symptom("anxiety")], {})).hypotheses
    assert some and all(h.criteria_met == ["anxiety"] for h in some)


@pytest.mark.asyncio
@pytest.mark.parametrize("criteria", [[], None, "anxiety", [""], [" ", 3]])
async def test_mvp_125_an_llm_hypothesis_without_a_met_criterion_is_dropped_alone(criteria) -> None:
    item = {"name": "Synthetic", "dsm5_code": "F99", "confidence": 0.9}
    llm = _LLM({"hypotheses": [{**item, "criteria_met": criteria}, item,
                               {**item, "dsm5_code": "F98", "name": "Supported", "criteria_met": ["synthetic_complaint"]}]})
    result = await DifferentialGenerator(DifferentialSettings(), llm_client=llm).generate(
        [_symptom("synthetic_complaint")], {})
    assert [(h.name, h.criteria_met) for h in result.hypotheses] == [("Supported", ["synthetic_complaint"])]
    assert result.degraded == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("criteria", "met"), [
    (["elevated_mood", "grandiosity"], None), (["mood"], None), (["not synthetic_complaint"], None),
    (["grandiosity", "synthetic_complaint"], ["synthetic_complaint"]),
    ([" Synthetic Complaint ", "synthetic_complaint", "OTHER-one"], ["synthetic_complaint", "Other_One"])])
async def test_mvp_125_an_llm_criterion_that_nobody_reported_does_not_count(criteria, met) -> None:
    """The model may only name what it was given. The names are then spelled as those of the session."""
    llm = _LLM({"hypotheses": [{"name": "Synthetic", "dsm5_code": "F99", "confidence": 0.9, "criteria_met": criteria}]})
    result = await DifferentialGenerator(DifferentialSettings(), llm_client=llm).generate(
        [_symptom("synthetic_complaint"), _symptom("Other_One")], {})
    assert [h.criteria_met for h in result.hypotheses] == ([met] if met else [])


@pytest.mark.asyncio
async def test_mvp_125_an_invented_hypothesis_never_becomes_the_diagnosis_of_the_session() -> None:
    llm = _LLM({"hypotheses": [{"name": "Invented", "dsm5_code": "F99", "confidence": 0.95,
                                "criteria_met": ["elevated_mood", "grandiosity"]}]})
    repo = InMemoryDiagnosisRepository()
    svc, uid, sid = await _svc_and_session(repo, generator=DifferentialGenerator(DifferentialSettings(), llm_client=llm))
    first = await _turn(svc, uid, sid, "I feel sad")
    assert llm.calls == 1 and "Invented" not in _ids(first.differential)
    await svc.end_session(uid, sid, True)
    [record] = await repo.list_user_records(uid)
    assert record.primary_diagnosis == first.differential.primary.name


# --- 3. stated timing ---------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mvp_131_stated_timing_is_attached_and_not_asked_again() -> None:
    svc, uid, sid = await _svc_and_session()
    result = await _turn(svc, uid, sid, "I have felt sad and hopeless for 3 weeks, since my divorce, it started suddenly")
    assert result.extracted_symptoms and all(s.duration == "for 3 weeks" for s in result.extracted_symptoms)
    assert all(s.onset == "suddenly" and s.triggers == ["relationship"] for s in result.extracted_symptoms)
    assert not {"duration", "onset", "triggers"} & set(result.differential.missing_info)
    assert "timing" not in result.reasoning_chain[0].details  # "temporal" has it already
    assert "duration" not in (result.next_question or "").lower()


@pytest.mark.asyncio
async def test_mvp_131_follow_up_timing_reaches_earlier_symptoms() -> None:
    svc, uid, sid = await _svc_and_session()
    first = await _turn(svc, uid, sid, "I feel sad and hopeless")
    assert "duration" in first.next_question
    second = await _turn(svc, uid, sid, "It has been like this for 2 months")
    assert len(svc._active_sessions[sid].symptoms) == 2
    assert all(s.duration == "for 2 months" for s in svc._active_sessions[sid].symptoms)
    assert "duration" not in (second.next_question or "").lower()
    assert _ids(second.differential) == _ids(first.differential)


@pytest.mark.asyncio
@pytest.mark.parametrize("sent_back", [True, False])
async def test_mvp_131_a_follow_up_that_names_a_known_symptom_reaches_all(sent_back) -> None:
    """The orchestrator returns the symptoms of the last turn, and the extractor skips those. The result is the same."""
    svc, uid, sid = await _svc_and_session()
    first = await _turn(svc, uid, sid, "I feel sad and hopeless")
    await _turn(svc, uid, sid, "I have been sad for 2 months", existing=first.extracted_symptoms if sent_back else [])
    assert [s.duration for s in svc._active_sessions[sid].symptoms] == ["for 2 months"] * 2


@pytest.mark.asyncio
@pytest.mark.parametrize("sent_back", [True, False])
async def test_mvp_131_a_known_symptom_brings_its_triggers_to_this_very_turn(sent_back) -> None:
    generator = _Generator()
    svc, uid, sid = await _svc_and_session(generator=generator)
    first = await _turn(svc, uid, sid, "I feel sad")
    second = await _turn(svc, uid, sid, "I feel sad about my job", existing=first.extracted_symptoms if sent_back else [])
    assert [s.triggers for s in generator.calls[-1]] == [["work_related"]]
    assert generator.calls[-1] == svc._active_sessions[sid].symptoms
    assert "triggers" not in second.differential.missing_info


@pytest.mark.asyncio
async def test_mvp_131_timing_that_is_known_is_not_overwritten() -> None:
    svc, uid, sid = await _svc_and_session()
    await _turn(svc, uid, sid, "I feel sad for 3 weeks")
    await _turn(svc, uid, sid, "I have been married for 9 years, it started suddenly and I feel it daily")
    [symptom] = svc._active_sessions[sid].symptoms
    assert (symptom.duration, symptom.onset, symptom.frequency) == ("for 3 weeks", "suddenly", "daily")


@pytest.mark.asyncio
@pytest.mark.parametrize("sent_back", [True, False])
async def test_mvp_131_the_timing_of_a_new_symptom_is_not_given_to_the_others(sent_back) -> None:
    """Only a known symptom that the message names again gets it too, whether or not the client lists it."""
    svc, uid, sid = await _svc_and_session()
    first = await _turn(svc, uid, sid, "I feel sad and I worry, I am anxious")
    await _turn(svc, uid, sid, "I feel sad and I can't sleep for 4 days",
                existing=first.extracted_symptoms if sent_back else [])
    assert {s.name: s.duration for s in svc._active_sessions[sid].symptoms} == {
        "depressed_mood": "for 4 days", "anxiety": None, "sleep_disturbance": "for 4 days"}


@pytest.mark.asyncio
async def test_mvp_131_an_older_message_does_not_date_a_new_symptom() -> None:
    history = [{"role": "user", "content": "I was at my job for 9 years, it started suddenly, often"}]
    extractor = SymptomExtractor(SymptomExtractorSettings())
    result = await extractor.extract("I can't sleep", history, [])
    [symptom] = result.symptoms
    assert (symptom.duration, symptom.onset, symptom.frequency, symptom.triggers) == (None, None, None, [])
    assert result.temporal_info["duration"] == "for 9 years"  # the context stays what it was
    svc, uid, sid = await _svc_and_session()
    await _turn(svc, uid, sid, "I can't sleep")
    before = svc._active_sessions[sid].symptoms[0]
    await _turn(svc, uid, sid, SMALL_TALK, history=history)
    assert svc._active_sessions[sid].symptoms == [before]


@pytest.mark.asyncio
@pytest.mark.parametrize(("words", "field", "value"), [
    ("since last month, it came suddenly", "onset", "since last month"), ("it came gradually", "onset", "gradually"),
    ("often", "frequency", "often"), ("every day", "frequency", "every day"),
    ("getting worse", "onset", None), ("in the morning", "frequency", None),
    ("I have never told anyone", "frequency", None),  # "never" is not how often a symptom comes that is there
    ("my voice softens", "frequency", None), ("I meet them biweekly", "frequency", None)])  # parts of other words
async def test_mvp_131_what_the_message_says_is_attached(words, field, value) -> None:
    result = await SymptomExtractor(SymptomExtractorSettings()).extract(f"I feel sad, {words}", [], [])
    assert [getattr(s, field) for s in result.symptoms] == [value]


@pytest.mark.asyncio
async def test_mvp_131_a_symptom_of_the_llm_gets_the_timing_too() -> None:
    llm = _LLM({"symptoms": [{"name": "rumination", "type": "SOMATIC", "confidence": 0.9}]})
    result = await SymptomExtractor(SymptomExtractorSettings(), llm_client=llm).extract(
        "Something odd at my job for 3 weeks", [], [])
    assert [(s.name, s.duration, s.triggers) for s in result.symptoms] == [
        ("rumination", "for 3 weeks", ["work_related"])]


@pytest.mark.asyncio
async def test_mvp_131_no_timing_is_attached_when_its_extraction_is_off() -> None:
    svc, uid, sid = await _svc_and_session(
        extractor=SymptomExtractor(SymptomExtractorSettings(enable_temporal_extraction=False)))
    await _turn(svc, uid, sid, "I feel sad for 3 weeks")
    await _turn(svc, uid, sid, "It has been like this for 2 months")
    assert [s.duration for s in svc._active_sessions[sid].symptoms] == [None]
