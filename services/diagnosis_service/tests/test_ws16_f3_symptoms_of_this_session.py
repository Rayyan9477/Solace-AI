"""WS-16.F3 (clinical-1): what the client lists is no symptom of the session unless this session's own extraction found it,
also when the extraction is too slow or fails. The list still goes back to the caller. Every turn, and the end, is on a
worker of its own: they share one fakeredis server and one repository.
"""
from __future__ import annotations

import asyncio
from uuid import uuid4

import fakeredis
import fakeredis.aioredis
import pytest

from services.diagnosis_service.src.domain.differential import (
    DifferentialGenerator,
    DifferentialSettings,
)
from services.diagnosis_service.src.domain.service import DiagnosisService, DiagnosisServiceSettings
from services.diagnosis_service.src.domain.symptom_extractor import (
    SymptomExtractor,
    SymptomExtractorSettings,
)
from services.diagnosis_service.src.events import HypothesisGeneratedEvent, SymptomExtractedEvent
from services.diagnosis_service.src.infrastructure.redis_session_repository import (
    DiagnosisSessionStore,
)
from services.diagnosis_service.src.schemas import (
    DiagnosisPhase,
    SeverityLevel,
    SymptomDTO,
    SymptomType,
)
from services.diagnosis_service.tests.fixtures import InMemoryDiagnosisRepository
from services.diagnosis_service.tests.runtime_fakes import (
    CapturingDispatcher,
    CapturingPublisher,
    ShowingCalibrator,
)
from solace_common.enums import CrisisLevel

SMALL_TALK = "I'm fine, tell me a joke"
OLD_NAMES = ["depressed_mood", "anhedonia", "fatigue", "guilt", "sleep_disturbance"]
pytestmark = pytest.mark.asyncio


class _SlowExtractor(SymptomExtractor):
    async def extract(self, message, conversation_history, existing_symptoms):
        await asyncio.sleep(30)


class _FailingExtractor(SymptomExtractor):
    async def extract(self, message, conversation_history, existing_symptoms):
        raise RuntimeError("synthetic")


# How the first turn gets no extraction, and what its reply says about it
UNREAD = {"timeout": (lambda: _SlowExtractor(SymptomExtractorSettings()), ["reasoning_timeout"]),
          "error": (lambda: _FailingExtractor(SymptomExtractorSettings()), []),
          "no extractor": (lambda: None, [])}
unread = pytest.mark.parametrize(("extractor", "degraded"), UNREAD.values(), ids=UNREAD)


class _Deployment:
    """Workers that share the store, the repository, the publisher and the dispatcher."""

    def __init__(self) -> None:
        self.server, self.repository = fakeredis.FakeServer(), InMemoryDiagnosisRepository()
        self.publisher, self.dispatcher = CapturingPublisher(), CapturingDispatcher()

    def worker(self, extractor=None) -> DiagnosisService:
        client = fakeredis.aioredis.FakeRedis(server=self.server, decode_responses=True)
        return DiagnosisService(
            DiagnosisServiceSettings(max_reasoning_time_ms=300 if isinstance(extractor, _SlowExtractor) else 6000),
            symptom_extractor=extractor, differential_generator=DifferentialGenerator(DifferentialSettings()),
            repository=self.repository, event_dispatcher=self.dispatcher, session_store=DiagnosisSessionStore(client=client),
            event_publisher=self.publisher.publish, calibrator=ShowingCalibrator())

    def reader(self) -> DiagnosisService:
        """A worker whose extraction works."""
        return self.worker(SymptomExtractor(SymptomExtractorSettings()))

    async def stored(self, sid):
        return await self.worker()._session_store.get_session(sid)


def _old() -> list[SymptomDTO]:
    return [SymptomDTO(symptom_id=uuid4(), name=name, description="synthetic", symptom_type=SymptomType.EMOTIONAL,
                       severity=SeverityLevel.SEVERE) for name in OLD_NAMES]


async def _started(service):
    uid = uuid4()
    return uid, (await service.start_session(uid, "assessment", {}, None)).session_id


async def _turn(service, uid, sid, message, listed):
    return await service.assess(user_id=uid, session_id=sid, message=message, conversation_history=[],
                                existing_symptoms=listed, current_phase=DiagnosisPhase.RAPPORT,
                                current_differential=None, user_context={})


@unread
async def test_ws16_f3_the_list_of_the_client_makes_no_record_of_a_new_session(extractor, degraded) -> None:
    all_workers, listed = _Deployment(), _old()
    uid, sid = await _started(all_workers.reader())
    first = await _turn(all_workers.worker(extractor()), uid, sid, SMALL_TALK, listed)
    assert first.extracted_symptoms == listed and first.degraded == degraded  # the caller keeps its list
    assert first.risk_level is CrisisLevel.NONE
    assert (await all_workers.stored(sid)).symptoms == []
    second = await _turn(all_workers.reader(), uid, sid, SMALL_TALK, listed)
    assert second.differential.primary is None and (await all_workers.stored(sid)).differential is None
    ended = await all_workers.reader().end_session(uid, sid, True)
    assert ended.final_differential is None or ended.final_differential.primary is None
    assert await all_workers.repository.list_user_records(uid) == [] and all_workers.publisher.events == []


@pytest.mark.parametrize("extractor", [UNREAD["error"][0], UNREAD["no extractor"][0]], ids=["error", "no extractor"])
async def test_ws16_f3_a_failed_extraction_draws_no_conclusion_from_the_list(extractor) -> None:
    all_workers = _Deployment()
    uid, sid = await _started(all_workers.reader())
    result = await _turn(all_workers.worker(extractor()), uid, sid, SMALL_TALK, _old())
    assert result.differential.primary is None and result.phase is DiagnosisPhase.RAPPORT
    assert [e for e in all_workers.dispatcher.events
            if isinstance(e, SymptomExtractedEvent | HypothesisGeneratedEvent)] == []
    # Nor does the trace of the turn, which the session keeps, say that the message had them.
    assert result.reasoning_chain[0].details["symptoms"] == []
    assert "Extracted 0 symptoms" == result.reasoning_chain[0].output_summary


@unread
async def test_ws16_f3_a_turn_without_an_extraction_leaves_the_findings_of_the_session(extractor, degraded) -> None:
    all_workers = _Deployment()
    uid, sid = await _started(all_workers.reader())
    said = await _turn(all_workers.reader(), uid, sid, "I feel sad and hopeless", [])
    before = await all_workers.stored(sid)
    assert before.symptoms and before.differential.primary
    listed = [*said.extracted_symptoms, *_old()]
    result = await _turn(all_workers.worker(extractor()), uid, sid, SMALL_TALK, listed)
    after = await all_workers.stored(sid)
    assert after.symptoms == before.symptoms and after.differential == before.differential == result.differential
    assert result.extracted_symptoms == listed and after.messages_total == before.messages_total + 2


async def test_ws16_f3_a_listed_symptom_that_the_user_says_again_is_of_this_session() -> None:
    all_workers = _Deployment()
    uid, sid = await _started(all_workers.reader())
    await _turn(all_workers.worker(UNREAD["timeout"][0]()), uid, sid, SMALL_TALK, _old())
    await _turn(all_workers.reader(), uid, sid, "I can't sleep", _old())
    assert [s.name for s in (await all_workers.stored(sid)).symptoms] == ["sleep_disturbance"]
