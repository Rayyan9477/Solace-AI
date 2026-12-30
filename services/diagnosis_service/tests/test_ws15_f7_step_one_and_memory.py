"""WS-15.F7 in the diagnosis service.

A turn whose later steps are too slow, or fail, keeps what its first step has found: the caller and the session get it. And
a session leaves the memory of the worker, where its words are in clear, when nobody has used it for a while. Synthetic data.
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import timedelta
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI

from services.diagnosis_service.src import main
from services.diagnosis_service.src.domain import service as service_module
from services.diagnosis_service.src.domain.service import DiagnosisService, DiagnosisServiceSettings
from services.diagnosis_service.src.domain.symptom_extractor import (
    SymptomExtractor,
    SymptomExtractorSettings,
)
from services.diagnosis_service.src.infrastructure import event_bridge
from services.diagnosis_service.src.schemas import DiagnosisPhase
from services.diagnosis_service.tests.runtime_fakes import fake_runtime
from services.diagnosis_service.tests.test_mvp_049_symptom_and_llm_risk import (
    _LLM,
    _extractor,
    _HangingDifferential,
    _item,
)
from services.diagnosis_service.tests.test_mvp_251_session_lifecycle import (
    CALM,
    CRISIS_TEXT,
    _assess,
    _fails,
    _start,
    _store,
    _svc,
)
from services.diagnosis_service.tests.test_ws16_f3_symptoms_of_this_session import (
    _Deployment,
    _old,
    _started,
    _turn,
)

pytestmark = pytest.mark.asyncio
SAID = "I can't sleep and I feel sad and hopeless for 3 weeks"


class _FailingDifferential:
    async def generate(self, symptoms, user_context):
        raise RuntimeError("synthetic")


def _slow_later(deployment: _Deployment, extractor: SymptomExtractor | None = None, differential=None) -> DiagnosisService:
    """A worker of the deployment that is fast in step 1 and gets no differential."""
    worker = deployment.worker(extractor or SymptomExtractor(SymptomExtractorSettings()))
    worker._settings = DiagnosisServiceSettings(max_reasoning_time_ms=800)
    worker._differential_generator = differential or _HangingDifferential()
    return worker


# ---- What step 1 has found (AUD-H7-4) ----

async def test_a_slow_differential_costs_the_turn_no_symptom_and_no_timing() -> None:
    """The second message only brings the time of what the first one said."""
    slow, fast = _Deployment(), _Deployment()
    kept = []
    for workers, turn in ((slow, _slow_later), (fast, _Deployment.reader)):
        uid, sid = await _started(workers.reader())
        results = [await _turn(turn(workers), uid, sid, message, [])
                   for message in ("I feel sad and hopeless", "It has been like this for 2 months")]
        assert [r.degraded for r in results] == [["reasoning_timeout"] if workers is slow else []] * 2
        kept.append(([s.name for r in results for s in r.extracted_symptoms],
                     [(s.name, s.duration) for s in (await workers.stored(sid)).symptoms]))
    assert kept[0] == kept[1] == (["depressed_mood", "hopelessness"],
                                  [("depressed_mood", "for 2 months"), ("hopelessness", "for 2 months")])


async def test_a_late_turn_keeps_the_details_of_a_symptom_that_client_and_session_know() -> None:
    """The message names it again, next to one that is new, so it is no news but brings its time."""
    kept = []
    for turn in (_slow_later, _Deployment.reader):
        workers = _Deployment()
        uid, sid = await _started(workers.reader())
        first = await _turn(workers.reader(), uid, sid, "I feel sad", [])
        result = await _turn(turn(workers), uid, sid, "I can't sleep and I have felt sad for 3 weeks", first.extracted_symptoms)
        assert [s.name for s in result.extracted_symptoms] == ["sleep_disturbance"]
        kept.append([(s.name, s.duration) for s in (await workers.stored(sid)).symptoms])
    assert kept[0] == kept[1] == [("depressed_mood", "for 3 weeks"), ("sleep_disturbance", "for 3 weeks")]


async def test_the_next_turn_reasons_about_what_the_late_one_has_found() -> None:
    workers = _Deployment()
    uid, sid = await _started(workers.reader())
    late = await _turn(_slow_later(workers), uid, sid, SAID, [])
    assert late.differential.primary is None and (await workers.stored(sid)).differential is None
    after = await _turn(workers.reader(), uid, sid, CALM, [])
    assert after.differential.primary is not None


async def test_the_list_of_the_client_still_makes_no_symptom_of_the_session() -> None:
    workers = _Deployment()
    uid, sid = await _started(workers.reader())
    late = await _turn(_slow_later(workers), uid, sid, "I can't sleep", _old())
    assert [s.name for s in late.extracted_symptoms] == ["sleep_disturbance"]
    assert [s.name for s in (await workers.stored(sid)).symptoms] == ["sleep_disturbance"]


@pytest.mark.parametrize(("differential", "reason"), [
    (_HangingDifferential, "reasoning_timeout"), (_FailingDifferential, "reasoning_failed")], ids=["slow", "fails"])
async def test_a_crisis_that_only_the_extractor_finds_keeps_its_symptoms(differential, reason) -> None:
    workers = _Deployment()
    uid, sid = await _started(workers.reader())
    worker = _slow_later(workers, _extractor(_LLM({"symptoms": [_item("suicidal_ideation"), _item("fatigue")]})), differential())
    result = await _turn(worker, uid, sid, CALM, [])
    assert result.degraded == [reason] and result.phase is DiagnosisPhase.CRISIS
    assert {s.name for s in result.extracted_symptoms} == {"suicidal_ideation", "fatigue"}
    stored = await workers.stored(sid)
    assert {s.name for s in stored.symptoms} == {"suicidal_ideation", "fatigue"} and stored.phase is DiagnosisPhase.CRISIS


# ---- Sessions in memory ----

@pytest.fixture
def later(monkeypatch):
    """Move the clock of the service on by some minutes."""
    now, moved = service_module._now, timedelta()

    def _by(minutes: float) -> None:
        nonlocal moved
        moved += timedelta(minutes=minutes)
    monkeypatch.setattr(service_module, "_now", lambda: now() + moved)
    return _by


@pytest.mark.parametrize("message", [CALM, CRISIS_TEXT], ids=["calm", "crisis"])
async def test_a_session_that_nobody_uses_leaves_the_memory_and_comes_back_from_the_store(later, message) -> None:
    svc, uid = await _svc(session_store=_store()), uuid4()
    sid = (await _start(svc, uid)).session_id
    await _assess(svc, uid, sid, message)
    later(89)
    await svc.drop_unused_sessions()
    assert sid in svc._active_sessions
    later(2)
    await svc.drop_unused_sessions()
    assert svc._active_sessions == {}
    assert (await svc.get_session_state(sid, uid))["phase"] == ("crisis" if message == CRISIS_TEXT else "rapport")
    await svc.drop_unused_sessions()
    assert sid in svc._active_sessions  # used again


async def test_a_crisis_that_is_not_stored_and_a_session_in_use_stay(later) -> None:
    store, uid = _store(), uuid4()
    svc = await _svc(session_store=store)
    crisis, running = [(await _start(svc, uid)).session_id for _ in range(2)]
    works, store.save_session_cas_merge = store.save_session_cas_merge, _fails
    await _assess(svc, uid, crisis, CRISIS_TEXT)
    store.save_session_cas_merge = works
    later(15 * 1440)
    with svc._using(running):
        await svc.drop_unused_sessions()
    assert set(svc._active_sessions) == {crisis, running}


async def test_a_worker_without_a_store_keeps_its_sessions(later) -> None:
    svc, uid = await _svc(), uuid4()
    sid = (await _start(svc, uid)).session_id
    later(15 * 1440)
    await svc.drop_unused_sessions()
    assert sid in svc._active_sessions


async def test_the_sweep_goes_on_after_an_error(monkeypatch) -> None:
    monkeypatch.setattr(service_module, "MEMORY_SWEEP_SECONDS", 0.01)
    svc, rounds = await _svc(session_store=_store()), []

    async def _round() -> None:
        rounds.append(1)
        raise RuntimeError("synthetic")
    svc.drop_unused_sessions = _round
    task = asyncio.create_task(svc.run_memory_sweep())
    await asyncio.sleep(0.2)
    assert len(rounds) > 1 and not task.done()
    task.cancel()


@pytest.mark.parametrize("has_store", [True, False])
async def test_the_service_runs_the_sweep_when_it_has_a_store(monkeypatch, has_store) -> None:
    runtime, svc = fake_runtime(), await _svc()

    @asynccontextmanager
    async def _bracket(app, spec):
        yield runtime

    async def _components(runtime, settings):
        return SimpleNamespace(service=svc, llm_client=object(), event_dispatcher=object(),
                               session_store=object() if has_store else None, crisis_retrier=None)

    async def _bridge(**kwargs):
        return SimpleNamespace(stop=None)
    monkeypatch.setattr(main, "service_runtime", _bracket)
    monkeypatch.setattr(main, "build_diagnosis_components", _components)
    monkeypatch.setattr(event_bridge, "initialize_event_bridge", _bridge)
    async with main.lifespan(FastAPI()):
        assert ("diagnosis_memory_sweep" in runtime.background_tasks) is has_store
        for task in runtime.background_tasks.values():
            assert not task.done()
            task.cancel()
