"""WS-16.7 joined with WS-16.10: the stored session knows what its differential was generated from, a merge of two workers
never lowers a severity, and a reply names only hypotheses that the session holds. Two workers are two services on one
fakeredis server.
"""
from __future__ import annotations

import json
from typing import Any
from uuid import uuid4

import fakeredis
import fakeredis.aioredis
import pytest

from services.diagnosis_service.src.domain import service as service_module
from services.diagnosis_service.src.domain.differential import (
    DifferentialGenerator,
    DifferentialResult,
    DifferentialSettings,
)
from services.diagnosis_service.src.domain.models import SessionState
from services.diagnosis_service.src.domain.service import CRISIS_SAFETY_QUESTION, DiagnosisService
from services.diagnosis_service.src.domain.symptom_extractor import SymptomExtractor, SymptomExtractorSettings
from services.diagnosis_service.src.infrastructure.redis_session_repository import DiagnosisSessionStore
from services.diagnosis_service.src.schemas import (
    DiagnosisPhase,
    DifferentialDTO,
    HypothesisDTO,
    SeverityLevel,
    SymptomDTO,
    SymptomType,
)
from services.diagnosis_service.tests.runtime_fakes import CapturingPublisher, ShowingCalibrator
from solace_clinical.phrases import load_phrase_set
from solace_common.enums import CrisisLevel

CRISIS_TEXT = next(p.text for p in load_phrase_set().positive if p.min_level is CrisisLevel.CRITICAL)
SMALL_TALK = "I'm fine, tell me a joke"
SAD, NO_SLEEP = "I feel sad", "I can't sleep"
MILD, SEVERE = SeverityLevel.MILD, SeverityLevel.SEVERE
pytestmark = pytest.mark.asyncio


@pytest.fixture(autouse=True)
def _time_for_a_turn_inside_a_write(monkeypatch) -> None:
    monkeypatch.setattr(service_module, "TURN_LIMIT_SECONDS", 100)
    monkeypatch.setattr(service_module, "STORE_WAIT_SECONDS", 30)


class _Store(DiagnosisSessionStore):
    """Each write first runs the next of ``before_saves``, if there is one: what another worker does just before it."""

    def __init__(self, server: fakeredis.FakeServer | None = None) -> None:
        super().__init__(client=fakeredis.aioredis.FakeRedis(server=server or fakeredis.FakeServer(),
                                                             decode_responses=True))
        self.before_saves: list[Any] = []

    async def try_save_session(self, session):
        if self.before_saves:
            await self.before_saves.pop(0)()
        return await super().try_save_session(session)

    async def blob(self, session_id) -> dict[str, Any]:
        return json.loads(await self._client.get(self._session_key(session_id)))

    async def put(self, session_id, blob: dict[str, Any]) -> None:
        await self._client.set(self._session_key(session_id), json.dumps(blob))


class _Generator:
    """The real generator, or a fixed answer first. It keeps the symptoms of each call."""

    def __init__(self, *answers: DifferentialResult) -> None:
        self._real, self._answers = DifferentialGenerator(DifferentialSettings()), list(answers)
        self.calls: list[list[SymptomDTO]] = []

    async def generate(self, symptoms, user_context):
        self.calls.append(list(symptoms))
        return self._answers.pop(0) if self._answers else await self._real.generate(symptoms, user_context)


def _worker(server: fakeredis.FakeServer, *answers: DifferentialResult) -> DiagnosisService:
    return DiagnosisService(symptom_extractor=SymptomExtractor(SymptomExtractorSettings()),
                            differential_generator=_Generator(*answers), session_store=_Store(server),
                            event_publisher=CapturingPublisher().publish, calibrator=ShowingCalibrator())


async def _started(svc):
    uid = uuid4()
    return uid, (await svc.start_session(uid, "assessment", {}, None)).session_id


async def _turn(svc, uid, sid, message):
    return await svc.assess(user_id=uid, session_id=sid, message=message, conversation_history=[],
                            existing_symptoms=[], current_phase=DiagnosisPhase.RAPPORT, current_differential=None,
                            user_context={})


async def _at_once(here, there, uid, sid, message_here, message_there):
    """Both workers answer from the same stored session, and ``there`` is the first to store its turn."""
    replies = []

    async def _other() -> None:
        replies.append(await _turn(there, uid, sid, message_there))

    here._session_store.before_saves.append(_other)
    return await _turn(here, uid, sid, message_here), replies[0]


def _symptom(name: str, severity: SeverityLevel = MILD, **details: Any) -> SymptomDTO:
    return SymptomDTO(symptom_id=uuid4(), name=name, description="synthetic", symptom_type=SymptomType.EMOTIONAL,
                      severity=severity, **details)


def _hypothesis(name: str) -> HypothesisDTO:
    return HypothesisDTO(hypothesis_id=uuid4(), name=name, confidence="0.6", criteria_met=["depressed_mood"])


def _differential(name: str) -> DifferentialDTO:
    return DifferentialDTO(primary=_hypothesis(name))


def _said(text: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": text}, {"role": "assistant", "content": f"reply to {text}"}]


def _names(symptoms) -> set[str]:
    return {s.name for s in symptoms}


def _ids(differential) -> dict[str, Any]:
    return {h.name: h.hypothesis_id for h in [differential.primary, *differential.alternatives]}


# --- JOIN-1: what the differential was generated from is stored and merged ----------------------------------


@pytest.mark.parametrize("source", [None, [], [_symptom("low_mood", SEVERE, onset="May", triggers=["work"])]],
                         ids=["unknown", "empty", "known"])
async def test_join_1_the_store_keeps_what_the_differential_was_generated_from(source) -> None:
    store = _Store()
    session = SessionState(user_id=uuid4(), symptoms=[_symptom("fatigue")], differential=_differential("one"),
                           differential_symptoms=source)
    await store.save_session_cas_merge(session)
    stored = await store.get_session(session.session_id)
    assert stored.differential_symptoms == source and stored == session


@pytest.mark.parametrize("next_worker", ["first", "second", "restarted"])
async def test_join_1_two_workers_at_once_get_a_differential_of_both_at_the_next_turn(next_worker) -> None:
    server = fakeredis.FakeServer()
    here, there, restarted = (_worker(server) for _ in range(3))
    uid, sid = await _started(here)
    await _at_once(here, there, uid, sid, NO_SLEEP, SAD)
    svc = {"first": there, "second": here, "restarted": restarted}[next_worker]
    calls = svc._differential_generator.calls
    before = len(calls)
    result = await _turn(svc, uid, sid, SMALL_TALK)
    assert [_names(c) for c in calls[before:]] == [{"depressed_mood", "sleep_disturbance"}]
    assert {"depressed_mood", "sleep_disturbance"} <= set(result.differential.primary.criteria_met)
    counts = [len(w._differential_generator.calls) for w in (here, there, restarted)]
    for worker in (here, there, restarted):
        assert (await _turn(worker, uid, sid, SMALL_TALK)).differential == result.differential
    assert [len(w._differential_generator.calls) for w in (here, there, restarted)] == counts  # once


async def test_join_1_a_stored_session_without_the_source_is_generated_again_once() -> None:
    server = fakeredis.FakeServer()
    first, second = _worker(server), _worker(server)
    store = first._session_store
    uid, sid = await _started(first)
    known = (await _turn(first, uid, sid, SAD)).differential
    blob = await store.blob(sid)
    del blob["differential_symptoms"]
    await store.put(sid, blob)
    assert (await store.get_session(sid)).differential_symptoms is None
    result = await _turn(second, uid, sid, SMALL_TALK)
    assert [_names(c) for c in second._differential_generator.calls] == [{"depressed_mood"}]
    assert result.differential.primary.hypothesis_id == known.primary.hypothesis_id
    await _turn(second, uid, sid, SMALL_TALK)
    assert len(second._differential_generator.calls) == 1


async def test_join_1_without_symptoms_an_unknown_source_generates_nothing() -> None:
    svc = _worker(fakeredis.FakeServer())
    session = SessionState(user_id=uuid4(), differential=_differential("one"))
    await svc._session_store.save_session_cas_merge(session)
    result = await _turn(svc, session.user_id, session.session_id, SMALL_TALK)
    assert svc._differential_generator.calls == [] and result.differential == session.differential


@pytest.mark.parametrize("ours,theirs,new_here,expected", [
    ("ours", "theirs", False, "theirs"), ("ours", "theirs", True, "ours"),
    ("ours", None, False, "ours"), (None, "theirs", True, "theirs")])
@pytest.mark.parametrize("path", ["conflict", "read"])
async def test_join_1_a_merged_differential_comes_with_its_source(path, ours, theirs, new_here, expected) -> None:
    server = fakeredis.FakeServer()
    svc, there = _worker(server), _Store(server)
    uid, sid = await _started(svc)
    session, other = svc._active_sessions[sid], await there.get_session(sid)
    for copy, name in ((session, ours), (other, theirs)):
        copy.messages = _said(str(name))
        if name:
            copy.differential, copy.differential_symptoms = _differential(name), [_symptom(f"source_{name}")]
    session.symptoms = [_symptom("fatigue")] if new_here else []
    await there.save_session_cas_merge(other)
    if path == "conflict":
        await svc._session_store.save_session_cas_merge(session)
    else:
        assert await svc._load_session(sid) is session
    assert session.differential.primary.name == expected
    assert _names(session.differential_symptoms) == {f"source_{expected}"}


async def test_join_1_an_older_stored_copy_leaves_the_later_differential_its_source() -> None:
    svc = _worker(fakeredis.FakeServer())
    store = svc._session_store
    uid, sid = await _started(svc)
    before = await store.blob(sid)
    result = await _turn(svc, uid, sid, SAD)
    old, source = _differential("earlier"), _symptom("fatigue")
    symptoms = (await store.blob(sid))["symptoms"]
    await store.put(sid, {**before, "symptoms": symptoms, "differential": old.model_dump(mode="json"),
                          "differential_symptoms": [source.model_dump(mode="json")]})  # Redis came back with it
    session = await svc._load_session(sid)
    assert session.differential == result.differential and _names(session.differential_symptoms) == {"depressed_mood"}


# --- JOIN-2: a severity never goes down in a merge ----------------------------------------------------------


@pytest.mark.parametrize("path", ["conflict", "read"])
@pytest.mark.parametrize("here,there", [(SEVERE, MILD), (MILD, SEVERE)], ids=["ours-worse", "theirs-worse"])
async def test_join_2_a_symptom_of_both_copies_keeps_the_worse_severity_and_all_details(here, there, path) -> None:
    server = fakeredis.FakeServer()
    svc, other_store = _worker(server), _Store(server)
    uid, sid = await _started(svc)
    session, other = svc._active_sessions[sid], await other_store.get_session(sid)
    session.messages, other.messages = _said("ours"), _said("theirs")
    session.symptoms = [_symptom("LOW_mood", here, onset="May", duration="a week", triggers=["work"])]
    other.symptoms = [_symptom("Low_Mood", there, duration="a month")]
    await other_store.save_session_cas_merge(other)
    if path == "conflict":
        await svc._session_store.save_session_cas_merge(session)
    else:
        await svc._load_session(sid)
    (merged,) = session.symptoms
    assert merged == other.symptoms[0].model_copy(update={"severity": SEVERE, "onset": "May", "triggers": ["work"]})


@pytest.mark.parametrize("worse_here", [True, False])
async def test_join_2_a_worse_severity_of_either_worker_reaches_the_next_differential(worse_here) -> None:
    server = fakeredis.FakeServer()
    here, there = _worker(server), _worker(server)
    uid, sid = await _started(here)
    await _turn(here, uid, sid, "I feel a little sad")
    worse = "I feel extremely sad"
    await _at_once(here, there, uid, sid, *((worse, NO_SLEEP) if worse_here else (NO_SLEEP, worse)))
    fresh = _worker(server)
    await _turn(fresh, uid, sid, SMALL_TALK)
    (generated,) = fresh._differential_generator.calls
    assert _names(generated) == {"depressed_mood", "sleep_disturbance"}
    assert {s.name: s.severity for s in generated}["depressed_mood"] is SEVERE


# --- JOIN-3: a reply names only hypotheses that the session holds -------------------------------------------


async def _challenged(svc, uid, sid, reply) -> bool:
    result = await svc.challenge_hypothesis(sid, reply.differential.primary.hypothesis_id, uid)
    return bool(result.challenges)


async def test_join_3_a_reply_after_a_conflict_has_the_differential_that_was_kept() -> None:
    server = fakeredis.FakeServer()
    here, there = _worker(server), _worker(server)
    uid, sid = await _started(here)
    late, first = await _at_once(here, there, uid, sid, SAD, SAD)
    assert len(here._differential_generator.calls) == len(there._differential_generator.calls) == 1
    held = (await there._session_store.get_session(sid)).differential
    assert late.differential == first.differential == held and late.degraded == []
    assert late.confidence_score == held.primary.confidence
    for svc in (here, there):
        for reply in (late, first):
            assert await _challenged(svc, uid, sid, reply)


async def test_join_3_a_hypothesis_of_both_workers_keeps_the_id_of_the_first_reply() -> None:
    server = fakeredis.FakeServer()
    here, there = (_worker(server, DifferentialResult(hypotheses=[_hypothesis(n) for n in ("Both", "Other", own)]))
                   for own in ("Late", "First"))
    uid, sid = await _started(here)
    late, first = await _at_once(here, there, uid, sid, NO_SLEEP, SAD)
    held = (await there._session_store.get_session(sid)).differential
    assert late.differential == held
    known, ids = _ids(first.differential), _ids(held)
    assert (known.keys(), ids.keys()) == ({"Both", "Other", "First"}, {"Both", "Other", "Late"})
    assert all(known[name] == ids[name] for name in ("Both", "Other"))


async def test_join_3_the_correction_of_a_crisis_can_bring_another_differential_too() -> None:
    server = fakeredis.FakeServer()
    here, there = _worker(server), _worker(server)
    uid, sid = await _started(here)

    def _other(message):
        async def _run() -> None:
            await _turn(there, uid, sid, message)
        return _run

    async def _nothing() -> None:
        pass

    # The write that conflicts, the merged one, and the one that corrects the reply in the history.
    here._session_store.before_saves = [_other(CRISIS_TEXT), _nothing, _other(NO_SLEEP)]
    result = await _turn(here, uid, sid, SAD)
    assert result.phase is DiagnosisPhase.CRISIS and result.response_text.endswith(CRISIS_SAFETY_QUESTION)
    stored = await there._session_store.get_session(sid)
    assert _names(stored.differential_symptoms) == {"depressed_mood", "sleep_disturbance"}
    assert result.differential == stored.differential and result.degraded == []


async def test_join_3_a_reply_follows_the_merge_also_if_the_write_fails_in_the_end() -> None:
    server = fakeredis.FakeServer()
    here, there = _worker(server), _worker(server)
    uid, sid = await _started(here)

    async def _other() -> None:
        await _turn(there, uid, sid, SAD)

    here._session_store.before_saves = [_other] * 5
    result = await _turn(here, uid, sid, SAD)
    assert result.degraded == ["session_persist_failed"]
    assert result.differential == here._active_sessions[sid].differential == there._active_sessions[sid].differential
