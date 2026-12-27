"""M1 gate P0: end_session must not silently swallow a clinical-record persist failure.

REV-04 fixed the specific NOT-NULL trigger that used to guarantee the save failed,
but the broad ``try/except`` around the save in ``end_session`` still caught
*any* persistence failure (pool exhaustion, transient outage, a future constraint),
logged a warning, and returned a normal ``SessionEndResult``. The caller saw a
successful session end with a summary while the diagnosis record never landed in
Postgres — clinical data silently lost.

The record write must fail loud so the caller/API surfaces it and can retry.

MVP-128 / MVP-253: the session row, the record and the ``diagnosis.completed`` event go to the repository in one call,
and a session without symptoms or without a primary hypothesis has neither record nor event.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from decimal import Decimal
from uuid import uuid4

import fakeredis.aioredis
import pytest
import redis.exceptions
from structlog.testing import capture_logs

from services.diagnosis_service.src import main as diagnosis_main
from services.diagnosis_service.src.domain.differential import (
    DifferentialGenerator,
    DifferentialSettings,
)
from services.diagnosis_service.src.domain.service import (
    DiagnosisService,
    DiagnosisServiceSettings,
)
from services.diagnosis_service.src.domain.symptom_extractor import (
    SymptomExtractor,
    SymptomExtractorSettings,
)
from services.diagnosis_service.src.events import DiagnosisRecordedEvent, to_kafka_event
from services.diagnosis_service.src.infrastructure.postgres_repository import (
    PostgresDiagnosisRepository,
)
from services.diagnosis_service.src.infrastructure.redis_session_repository import (
    build_session_store,
)
from services.diagnosis_service.src.main import (
    DiagnosisServiceAppSettings,
    build_diagnosis_components,
)
from services.diagnosis_service.src.schemas import (
    DiagnosisPhase,
    DifferentialDTO,
    HypothesisDTO,
    SeverityLevel,
)
from services.diagnosis_service.tests.fixtures import InMemoryDiagnosisRepository
from services.diagnosis_service.tests.runtime_fakes import (
    CapturingDispatcher,
    CapturingPublisher,
    fake_runtime,
)
from solace_events.payload_policy import redact_payload
from solace_infrastructure.runtime import StartupDependencyError

MARKER = "zqxmarker"
MESSAGE = f"I feel sad and hopeless and tired all the time {MARKER}"


class _FailingRepo:
    """Repository whose save_completed_session fails (e.g. transient DB outage)."""

    async def save_completed_session(self, session, record, *, event=None, publish=None, is_erased=None):
        raise RuntimeError(f"DB pool exhausted {MARKER}")

    async def list_user_sessions(self, user_id, limit=10):
        return []


def _service_with_repo(repo, **parts) -> DiagnosisService:
    return DiagnosisService(
        settings=DiagnosisServiceSettings(),
        symptom_extractor=SymptomExtractor(SymptomExtractorSettings()),
        differential_generator=DifferentialGenerator(DifferentialSettings()),
        repository=repo,
        **parts,
    )


async def _with_symptoms(service):
    """A session with one turn that names symptoms: its user and its id."""
    await service.initialize()
    owner = uuid4()
    sid = (await service.start_session(owner, "assessment", {}, None)).session_id
    await service.assess(user_id=owner, session_id=sid, message=MESSAGE, conversation_history=[], existing_symptoms=[],
                         current_phase=DiagnosisPhase.RAPPORT, current_differential=None, user_context={})
    return owner, sid


@pytest.mark.asyncio
async def test_end_session_propagates_persistence_failure() -> None:
    service = _service_with_repo(_FailingRepo())
    await service.initialize()
    owner = uuid4()
    started = await service.start_session(
        user_id=owner,
        session_type="assessment",
        initial_context={},
        previous_session_id=None,
    )
    # Only a session with a symptom has a record to write (MVP-125).
    await service.assess(
        user_id=owner, session_id=started.session_id, message="I feel sad", conversation_history=[],
        existing_symptoms=[], current_phase=started.initial_phase, current_differential=None, user_context={},
    )

    # A persistence failure must NOT be swallowed into a successful SessionEndResult.
    with pytest.raises(Exception):
        await service.end_session(
            user_id=owner, session_id=started.session_id, generate_summary=False
        )


@pytest.mark.asyncio
async def test_end_session_failure_records_no_history() -> None:
    dispatcher, publisher = CapturingDispatcher(), CapturingPublisher()
    service = _service_with_repo(_FailingRepo(), event_dispatcher=dispatcher, event_publisher=publisher.publish)
    owner, sid = await _with_symptoms(service)
    with capture_logs() as logs, pytest.raises(RuntimeError, match="DB pool exhausted"):
        await service.end_session(owner, sid, True)
    assert service._user_history == {} and publisher.events == [] and list(service._active_sessions) == [sid]
    assert not [e for e in dispatcher.events if isinstance(e, DiagnosisRecordedEvent)]
    assert [e["error_type"] for e in logs if e["event"] == "session_record_persist_failed"] == ["RuntimeError"]
    assert MARKER not in str(logs)
    service._repository = InMemoryDiagnosisRepository()
    await service.end_session(owner, sid, True)
    assert len(service._user_history[owner]) == 1 and len(publisher.events) == 1


@pytest.mark.asyncio
async def test_mvp_253_the_event_names_the_record_and_is_sent_once() -> None:
    dispatcher, publisher, repo = CapturingDispatcher(), CapturingPublisher(), InMemoryDiagnosisRepository()
    service = _service_with_repo(repo, event_dispatcher=dispatcher, event_publisher=publisher.publish)
    owner, sid = await _with_symptoms(service)
    end = await service.end_session(owner, sid, True)
    [event], [record] = publisher.events, await repo.list_user_records(owner)
    assert (event.event_type, event.assessment_id, event.session_id, event.user_id) == (
        "diagnosis.completed", record.id, sid, owner)
    assert record.primary_diagnosis == end.final_differential.primary.name != event.primary_hypothesis.condition_name
    # In this process the event is dispatched as before.
    [local] = [e for e in dispatcher.events if isinstance(e, DiagnosisRecordedEvent)]
    assert local.record_id == record.id and local.event_id == event.metadata.event_id


@pytest.mark.asyncio
@pytest.mark.parametrize("lacks", ["symptoms", "primary"])
async def test_mvp_128_a_session_without_a_finding_has_no_record_and_no_event(lacks) -> None:
    dispatcher, publisher, repo = CapturingDispatcher(), CapturingPublisher(), InMemoryDiagnosisRepository()
    service = _service_with_repo(repo, event_dispatcher=dispatcher, event_publisher=publisher.publish)
    owner, sid = await _with_symptoms(service)
    if lacks == "symptoms":
        service._active_sessions[sid].symptoms = []
    else:
        service._active_sessions[sid].differential = DifferentialDTO()
    await service.end_session(owner, sid, True)
    assert publisher.events == [] and await repo.list_user_records(owner) == []
    assert not [e for e in dispatcher.events if isinstance(e, DiagnosisRecordedEvent)]
    saved = await repo.get_session(sid)
    assert saved.is_active is False and saved.ended_at is not None and len(saved.messages) == 2


@pytest.mark.asyncio
async def test_mvp_253_a_record_without_an_event_plane_is_kept_and_said_to_be_unpublished() -> None:
    repo = InMemoryDiagnosisRepository()
    service = _service_with_repo(repo)
    owner, sid = await _with_symptoms(service)
    with capture_logs() as logs:
        await service.end_session(owner, sid, True)
    assert len(await repo.list_user_records(owner)) == 1
    assert [e["log_level"] for e in logs if e["event"] == "diagnosis_completed_event_unpublished"] == ["warning"]


@pytest.mark.asyncio
async def test_mvp_128_a_stored_session_that_cannot_be_deleted_does_not_fail_an_end_that_is_saved() -> None:
    """An error would make the caller end the session, and send the event, again."""
    store = build_session_store(fakeredis.aioredis.FakeRedis(decode_responses=True))

    async def _fail(session_id, saved=None):
        raise redis.exceptions.ConnectionError(f"synthetic {MARKER}")

    publisher, repo = CapturingPublisher(), InMemoryDiagnosisRepository()
    service = _service_with_repo(repo, event_publisher=publisher.publish, session_store=store)
    owner, sid = await _with_symptoms(service)
    store.delete_session = _fail
    with capture_logs() as logs:
        assert (await service.end_session(owner, sid, True)).messages_exchanged == 2
    assert service._active_sessions == {} and len(publisher.events) == len(await repo.list_user_records(owner)) == 1
    assert [(e["log_level"], e["error_type"]) for e in logs if e["event"] == "ended_session_not_deleted"] == [
        ("error", "ConnectionError")]
    assert MARKER not in str(logs)


# --- the diagnosis.completed event --------------------------------------------------------------------------


def _kafka(**fields):
    return to_kafka_event(DiagnosisRecordedEvent(
        user_id=uuid4(), session_id=uuid4(), **{"primary_diagnosis": "Panic Disorder", "dsm5_code": "F41.0", **fields}))


@pytest.mark.parametrize(("severity", "sent"), [
    (SeverityLevel.MINIMAL, "MILD"), (SeverityLevel.MILD, "MILD"), (SeverityLevel.MODERATE, "MODERATE"),
    (SeverityLevel.MODERATELY_SEVERE, "MODERATE"), (SeverityLevel.SEVERE, "SEVERE")])
def test_mvp_253_the_event_has_the_severity_of_the_record(severity, sent) -> None:
    assert _kafka(severity=severity).primary_hypothesis.severity == sent


@pytest.mark.parametrize(("confidence", "sent"), [
    ("0", "LOW"), ("0.49", "LOW"), ("0.50", "MODERATE"), ("0.69", "MODERATE"), ("0.70", "HIGH"), ("0.84", "HIGH"),
    ("0.85", "VERY_HIGH"), ("1", "VERY_HIGH")])
def test_mvp_253_the_event_has_the_confidence_of_the_record(confidence, sent) -> None:
    assert _kafka(confidence=Decimal(confidence)).primary_hypothesis.confidence.value == sent


def test_mvp_253_the_event_says_whether_a_clinician_has_to_look_and_that_no_instrument_was_used() -> None:
    assert _kafka().requires_clinical_review is False and _kafka(requires_clinical_review=True).requires_clinical_review
    assert _kafka().stepped_care_level == 0 and _kafka().assessment_instruments_used == []
    assert _kafka().primary_hypothesis.evidence_summary == ""
    assert _kafka(primary_diagnosis="").primary_hypothesis is None


@pytest.mark.parametrize(("name", "code"), [
    ("Panic Disorder", "F41.0"), ("Generalized Anxiety Disorder", None), (f"Grief: {MARKER}", f"F43.21 {MARKER}")])
def test_mvp_253_no_diagnosis_leaves_the_service(name, code) -> None:
    """D-24: neither its name nor its code. The service sends the fixed value itself, so the filter of the outbox has
    nothing to replace, to count or to log (WS-06.12)."""
    event = _kafka(primary_diagnosis=name, dsm5_code=code)
    assert (event.primary_hypothesis.condition_name, event.primary_hypothesis.condition_code) == ("redacted", "redacted")
    assert name not in str(event.to_dict()) and MARKER not in str(event.to_dict())
    assert redact_payload(event.event_type, event.to_dict())[1] == []


@pytest.mark.asyncio
async def test_mvp_128_the_name_of_the_model_stays_in_the_record() -> None:
    publisher, repo = CapturingPublisher(), InMemoryDiagnosisRepository()
    service = _service_with_repo(repo, event_publisher=publisher.publish)
    owner, sid = await _with_symptoms(service)
    service._active_sessions[sid].differential = DifferentialDTO(
        primary=HypothesisDTO(hypothesis_id=uuid4(), name=f"Grief {MARKER}", dsm5_code="", confidence="0.6"))
    await service.end_session(owner, sid, True)
    [record], [event] = await repo.list_user_records(owner), publisher.events
    assert record.primary_diagnosis == f"Grief {MARKER}" and record.dsm5_code is None
    assert MARKER not in str(event.to_dict())


# --- the start of the service -------------------------------------------------------------------------------


def _runtime(**parts):
    return fake_runtime(redis=fakeredis.aioredis.FakeRedis(decode_responses=True), pg_pool=object(),
                        event_plane=CapturingPublisher(), **parts)


@pytest.mark.asyncio
@pytest.mark.parametrize(("service_env", "bare_env"), [("production", "test"), ("staging", "test"),
                                                       ("development", "production")])
async def test_mvp_128_a_strict_start_without_the_phi_codec_is_refused(monkeypatch, service_env, bare_env) -> None:
    monkeypatch.setenv("ENVIRONMENT", bare_env)
    with pytest.raises(StartupDependencyError, match="phi_codec"):
        await build_diagnosis_components(_runtime(environment=service_env),
                                         DiagnosisServiceAppSettings(environment=service_env))


@pytest.mark.asyncio
async def test_mvp_128_the_repository_gets_the_codec_of_the_runtime(monkeypatch) -> None:
    monkeypatch.setattr(diagnosis_main, "load_lexicon", lambda: None)
    codec = object()
    components = await build_diagnosis_components(_runtime(phi_codec=codec), DiagnosisServiceAppSettings())
    assert isinstance(components.repository, PostgresDiagnosisRepository) and components.repository._codec is codec
    assert components.service._repository is components.repository


@pytest.mark.asyncio
async def test_mvp_128_a_dev_start_without_the_phi_codec_stores_no_record_and_is_not_ready(monkeypatch) -> None:
    monkeypatch.setattr(diagnosis_main, "load_lexicon", lambda: None)
    runtime = _runtime()
    with capture_logs() as logs:
        components = await build_diagnosis_components(runtime, DiagnosisServiceAppSettings())
    check, critical = runtime.readiness_checks["diagnosis_repository"]
    assert components.repository is None and critical is True and (await check())[0] is False
    assert [e["missing"] for e in logs if e["event"] == "diagnosis_persistence_disabled"] == [["phi_codec"]]


@pytest.mark.asyncio
async def test_mvp_253_the_bridge_does_not_send_the_event_a_second_time(monkeypatch) -> None:
    """The repository captures ``diagnosis.completed`` in the transaction of the record."""
    monkeypatch.setattr(diagnosis_main, "load_lexicon", lambda: None)
    bridged = []

    class _Bridge:
        async def bridge_event(self, event) -> None:
            bridged.append(event)

        async def stop(self) -> None:
            pass

    async def _bridge(**kwargs):
        return _Bridge()

    runtime = _runtime(phi_codec=object())

    @asynccontextmanager
    async def _service_runtime(app, spec):
        yield runtime

    monkeypatch.setattr(diagnosis_main, "service_runtime", _service_runtime)
    monkeypatch.setattr("services.diagnosis_service.src.infrastructure.event_bridge.initialize_event_bridge", _bridge)
    app = diagnosis_main.create_application()
    async with diagnosis_main.lifespan(app):
        service = app.state.diagnosis_service
        service._repository = InMemoryDiagnosisRepository()
        owner, sid = await _with_symptoms(service)
        await service.end_session(owner, sid, True)
    assert bridged == [] and [e.event_type for e in runtime.event_plane.events] == ["diagnosis.completed"]
