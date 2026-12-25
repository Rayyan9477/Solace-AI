"""MVP-128 / MVP-253: end_session writes the session row, the encrypted record and its outbox row in one RLS-scoped
transaction, on the migrated schema."""
from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import fields, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from uuid import UUID, uuid4

import asyncpg
import fakeredis
import fakeredis.aioredis
import pytest
import pytest_asyncio
from sqlalchemy.dialects import postgresql

from services.diagnosis_service.src.domain.differential import (
    DifferentialGenerator,
    DifferentialSettings,
)
from services.diagnosis_service.src.domain.entities import (
    DiagnosisRecordEntity,
    DiagnosisSessionEntity,
    HypothesisEntity,
    SymptomEntity,
)
from services.diagnosis_service.src.domain.models import DiagnosisSessionNotFound
from services.diagnosis_service.src.domain.service import DiagnosisService
from services.diagnosis_service.src.domain.symptom_extractor import (
    SymptomExtractor,
    SymptomExtractorSettings,
)
from services.diagnosis_service.src.events import DiagnosisRecordedEvent, to_kafka_event
from services.diagnosis_service.src.infrastructure.postgres_repository import (
    DIAGNOSIS_PHI_FIELDS,
    PostgresDiagnosisRepository,
)
from services.diagnosis_service.src.infrastructure.redis_session_repository import (
    DiagnosisSessionStore,
)
from services.diagnosis_service.src.main import (
    DiagnosisServiceAppSettings,
    build_diagnosis_components,
)
from services.diagnosis_service.src.schemas import (
    ConfidenceLevel,
    DiagnosisPhase,
    SeverityLevel,
    SymptomType,
)
from services.diagnosis_service.tests.runtime_fakes import fake_runtime
from solace_clinical.lexicon import load_lexicon
from solace_clinical.phrases import load_phrase_set
from solace_common.enums import CrisisLevel
from solace_common.request_context import acting_as_user, get_current_user_id
from solace_events import service_plane
from solace_events.errors import EventPublishError
from solace_events.publisher import create_publisher
from solace_infrastructure.database.entities.diagnosis_entities import DiagnosisRecord
from solace_security.phi_codec import PHICodec, PHIDecryptError

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]
MESSAGE = "I feel sad and hopeless, I can't sleep and I have no energy"
CRISIS_TEXT = next(p.text for p in load_phrase_set().positive if p.min_level is CrisisLevel.CRITICAL)
MARK = "PHI-MARK"
PHI_COLUMNS = {  # every column that holds words or codes about the health of a person
    "diagnosis_sessions": {"messages", "safety_flags", "summary", "session_metadata", "recommendations"},
    "diagnosis_records": {"primary_diagnosis", "dsm5_code", "icd11_code", "symptom_summary", "supporting_evidence",
                          "differential_diagnoses", "clinician_notes", "recommendations", "assessment_scores"},
}


def _codec(key_id: str = "test-k1", *, strict: bool = True) -> PHICodec:
    return PHICodec(active_key_id=key_id, keys={"test-k1": bytes(range(32)), "test-k2": b"\x02" * 32},
                    search_salt=b"s" * 16, allow_plaintext=not strict)


@pytest.fixture(scope="module", autouse=True)
def _lexicon_is_loaded() -> None:
    """As at the start of the service: the load is slow, and must not use up the time of the first turn."""
    load_lexicon()


@pytest.fixture
def phi_codec() -> PHICodec:
    return _codec()


@pytest_asyncio.fixture(loop_scope="session")
async def publisher(pg_migrated) -> AsyncIterator:
    """The outbox publisher of this service on the real outbox, with a mock broker and no poller."""
    outbox = create_publisher(use_outbox=True, use_mock=True, postgres_pool=pg_migrated.app_pool,
                              source_service="diagnosis-service")
    await outbox.start()
    yield outbox
    await outbox.stop()


async def _insert_user(dsn_superuser: str) -> UUID:
    uid = uuid4()
    conn = await asyncpg.connect(dsn_superuser)
    try:
        await conn.execute("INSERT INTO users (id, created_at, updated_at, encryption_key_id, email, password_hash, display_name) "
                           "VALUES ($1, now(), now(), 'test-key', $2, 'x', 'Test User')", uid, f"{uid}@test.invalid")
    finally:
        await conn.close()
    return uid


async def _rows(pg, table: str, column: str, value: UUID) -> list[dict]:
    """The stored rows as the superuser sees them, with JSONB decoded: an encrypted list is one string."""
    rows = await pg.superuser_fetch(f"SELECT * FROM {table} WHERE {column} = $1", value)  # noqa: S608
    return [{k: json.loads(v) if isinstance(v, str) and v[:1] in ('"', "{", "[") else v for k, v in dict(r).items()}
            for r in rows]


async def _outbox(pg, user: UUID) -> list[dict]:
    rows = await _rows(pg, "event_outbox", "aggregate_id", user)
    return [r for r in rows if r["event_type"] == "diagnosis.completed"]


async def _svc(repo, publish, **parts) -> DiagnosisService:
    svc = DiagnosisService(symptom_extractor=SymptomExtractor(SymptomExtractorSettings()),
                           differential_generator=DifferentialGenerator(DifferentialSettings()),
                           repository=repo, event_publisher=publish, **parts)
    await svc.initialize()
    return svc


async def _session(svc, uid, *messages: str) -> UUID:
    start = await svc.start_session(uid, "assessment", {}, None)
    for message in messages or (MESSAGE,):
        await svc.assess(user_id=uid, session_id=start.session_id, message=message, conversation_history=[],
                         existing_symptoms=[], current_phase=DiagnosisPhase.RAPPORT, current_differential=None,
                         user_context={})
    return start.session_id


# --- 1. the end of a session --------------------------------------------------------------------------------


async def test_mvp_128_end_session_writes_session_record_and_outbox_atomically(pg_migrated, phi_codec, publisher) -> None:
    user_a, user_b = await _insert_user(pg_migrated.dsn_superuser), await _insert_user(pg_migrated.dsn_superuser)
    repo = PostgresDiagnosisRepository(codec=phi_codec)
    svc = await _svc(repo, publisher.publish)
    with acting_as_user(str(user_a)):
        sid = await _session(svc, user_a)
        end = await svc.end_session(user_a, sid, True)
    [srow] = await _rows(pg_migrated, "diagnosis_sessions", "id", sid)
    assert srow["summary"].startswith("enc:v1:") and srow["encryption_key_id"] == phi_codec.active_key_id
    assert srow["is_active"] is False and srow["ended_at"] >= srow["started_at"]
    assert srow["session_metadata"].startswith("enc:v1:")
    [rrow] = await _rows(pg_migrated, "diagnosis_records", "session_id", sid)
    assert rrow["primary_diagnosis"].startswith("enc:v1:") and rrow["dsm5_code"].startswith("enc:v1:")
    assert rrow["encryption_key_id"] == phi_codec.active_key_id
    [event] = await _outbox(pg_migrated, user_a)
    assert event["source_service"] == "diagnosis-service"
    payload, primary = event["event_payload"], end.final_differential.primary
    assert payload["assessment_id"] == str(rrow["id"]) and payload["session_id"] == str(sid)
    assert payload["primary_hypothesis"]["condition_name"] == "redacted" and primary.name not in str(payload)
    with acting_as_user(str(user_a)):
        [record], stored = await repo.list_user_records(user_a), await repo.get_session(sid)
    assert (record.primary_diagnosis, record.dsm5_code, record.icd11_code) == (
        primary.name, primary.dsm5_code, primary.icd11_code)
    assert (record.severity, float(record.confidence)) == (primary.severity, float(primary.confidence))
    # Nobody has decided yet whether a clinician has to look at it (WS-16.19), so the record asks for one.
    assert record.requires_clinical_review is payload["requires_clinical_review"] is True
    assert ConfidenceLevel(record.confidence_level) and record.supporting_evidence == primary.supporting_evidence
    assert record.differential_diagnoses == [h.name for h in end.final_differential.alternatives]
    assert [m["role"] for m in stored.messages] == ["user", "assistant"] and stored.messages[0]["content"] == MESSAGE
    assert stored.summary == end.summary and stored.recommendations == end.recommendations == record.recommendations
    assert record.symptom_summary == [s.name for s in stored.symptoms] != []
    assert stored.primary_hypothesis_id == primary.hypothesis_id and stored.hypotheses[0].name == primary.name
    assert {s.session_id for s in stored.symptoms} == {sid} and {s.user_id for s in stored.symptoms} == {user_a}
    with acting_as_user(str(user_b)):
        assert await repo.list_user_records(user_a) == [] and await repo.get_session(sid) is None


@pytest.mark.parametrize("captured", [False, True], ids=["not-captured", "fails-after-the-capture"])
async def test_mvp_128_outbox_failure_rolls_back_the_record(pg_migrated, phi_codec, publisher, captured) -> None:
    user = await _insert_user(pg_migrated.dsn_superuser)

    async def _failing_publish(event, *, conn=None):
        if captured:
            await publisher.publish(event, conn=conn)
        raise EventPublishError("outbox down")

    svc = await _svc(PostgresDiagnosisRepository(codec=phi_codec), _failing_publish)
    with acting_as_user(str(user)):
        sid = await _session(svc, user)
        with pytest.raises(EventPublishError):
            await svc.end_session(user, sid, True)
    assert await _rows(pg_migrated, "diagnosis_records", "session_id", sid) == []
    assert await _rows(pg_migrated, "diagnosis_sessions", "id", sid) == []
    assert await _outbox(pg_migrated, user) == []  # the event is in the transaction of the record


@pytest.mark.parametrize("messages", [("hello there",), ()], ids=["greeting", "no-turn"])
async def test_mvp_128_a_session_without_symptoms_is_saved_without_record_and_event(
        pg_migrated, phi_codec, publisher, messages) -> None:
    user = await _insert_user(pg_migrated.dsn_superuser)
    repo = PostgresDiagnosisRepository(codec=phi_codec)
    svc = await _svc(repo, publisher.publish)
    with acting_as_user(str(user)):
        start = await svc.start_session(user, "assessment", {}, None)
        sid = await _session(svc, user, *messages) if messages else start.session_id
        await svc.end_session(user, sid, True)
        stored = await repo.get_session(sid)
        assert await repo.list_user_records(user) == []
    assert stored.is_active is False and len(stored.messages) == 2 * len(messages) and stored.symptoms == []
    assert await _outbox(pg_migrated, user) == []


@pytest.mark.parametrize("caller", ["another-user", None])
async def test_mvp_128_a_clinician_ends_the_session_of_a_patient(pg_migrated, phi_codec, publisher, caller) -> None:
    """The API allows it. The rows belong to the patient, so they are written as the patient."""
    user = await _insert_user(pg_migrated.dsn_superuser)
    clinician = None if caller is None else str(await _insert_user(pg_migrated.dsn_superuser))
    svc = await _svc(PostgresDiagnosisRepository(codec=phi_codec), publisher.publish)
    with acting_as_user(clinician):
        sid = await _session(svc, user)
        await svc.end_session(user, sid, True)
        assert get_current_user_id() == clinician
    [record] = await _rows(pg_migrated, "diagnosis_records", "session_id", sid)
    assert record["user_id"] == user and len(await _outbox(pg_migrated, user)) == 1


async def test_mvp_128_an_end_that_is_repeated_keeps_one_record(pg_migrated, phi_codec, publisher) -> None:
    """The stored session outlives an end whose Redis delete fails, so the caller can end it again."""
    user = await _insert_user(pg_migrated.dsn_superuser)
    svc = await _svc(PostgresDiagnosisRepository(codec=phi_codec), publisher.publish)
    with acting_as_user(str(user)):
        sid = await _session(svc, user)
        session = svc._active_sessions[sid]
        await svc.end_session(user, sid, True)
        svc._active_sessions[sid] = session
        await svc.end_session(user, sid, True)
    assert len(await _rows(pg_migrated, "diagnosis_records", "session_id", sid)) == 1
    first, second = await _outbox(pg_migrated, user)
    # A consumer that has seen the first one drops the second.
    assert first["event_id"] == second["event_id"] and first["id"] != second["id"]
    assert first["event_payload"]["assessment_id"] == second["event_payload"]["assessment_id"]


@pytest.mark.parametrize("workers", ["one", "two"])
@pytest.mark.parametrize("ends", [False, True], ids=["a-turn", "a-turn-and-a-later-end"])
async def test_mvp_128_a_crisis_turn_during_the_end_is_in_the_stored_row(
        pg_migrated, phi_codec, publisher, workers, ends) -> None:
    """The turn is answered while the end waits for its transaction. A later end can also overtake it."""
    user, server, meanwhile = await _insert_user(pg_migrated.dsn_superuser), fakeredis.FakeServer(), []

    class _Waiting(PostgresDiagnosisRepository):
        async def save_completed_session(self, *args, **kwargs):
            if meanwhile:
                await meanwhile.pop()()
            await super().save_completed_session(*args, **kwargs)

    repo = _Waiting(codec=phi_codec)

    async def _worker():
        return await _svc(repo, publisher.publish, session_store=DiagnosisSessionStore(
            client=fakeredis.aioredis.FakeRedis(server=server, decode_responses=True), codec=phi_codec))

    here = await _worker()
    there = await _worker() if workers == "two" else here

    async def _crisis() -> None:
        turn = await there.assess(user_id=user, session_id=sid, message=CRISIS_TEXT, conversation_history=[],
                                  existing_symptoms=[], current_phase=DiagnosisPhase.RAPPORT, current_differential=None,
                                  user_context={})
        assert turn.risk_level is CrisisLevel.CRITICAL and turn.degraded == []
        if ends:
            await there.end_session(user, sid, True)

    with acting_as_user(str(user)):
        sid = await _session(here, user)
        meanwhile.append(_crisis)
        if ends:
            with pytest.raises(DiagnosisSessionNotFound):
                await here.end_session(user, sid, True)
        else:
            assert (await here.end_session(user, sid, True)).messages_exchanged == 4
        stored, [record] = await repo.get_session(sid), await repo.list_user_records(user)
    assert [m["content"] for m in stored.messages if m["role"] == "user"] == [MESSAGE, CRISIS_TEXT]
    assert stored.phase is DiagnosisPhase.CRISIS and stored.safety_flags
    assert stored.recommendations == record.recommendations and record.recommendations[0] == "Consider safety planning"
    assert await here._session_store.get_session(sid) is None
    assert len({e["event_id"] for e in await _outbox(pg_migrated, user)}) == 1


async def test_mvp_128_an_older_end_saves_nothing_over_a_later_one(pg_migrated, phi_codec, publisher) -> None:
    from services.diagnosis_service.src.domain.models import SessionEndSuperseded
    user = await _insert_user(pg_migrated.dsn_superuser)
    repo = PostgresDiagnosisRepository(codec=phi_codec)
    later = _full_session(user)
    record = _full_record(user, later.id)
    older = replace(later, ended_at=later.ended_at - timedelta(microseconds=1), messages=[], safety_flags=[])
    event = to_kafka_event(DiagnosisRecordedEvent(user_id=user, session_id=later.id, primary_diagnosis="Panic Disorder"))
    with acting_as_user(user):
        await repo.save_completed_session(later, record)
        with pytest.raises(SessionEndSuperseded):
            await repo.save_completed_session(older, replace(record, id=uuid4()), event=event, publish=publisher.publish)
        assert await repo.get_session(later.id) == later and await repo.list_user_records(user) == [record]
        assert await _outbox(pg_migrated, user) == []
        again = replace(later, messages=[])  # the same moment is not older
        await repo.save_completed_session(again, record)
        assert (await repo.get_session(later.id)).messages == []


@pytest.mark.parametrize("lost", ["*ended:*", "*"], ids=["mark-expired", "redis-is-empty"])
async def test_mvp_128_the_stored_row_refuses_an_old_copy_when_the_mark_is_lost(
        pg_migrated, phi_codec, publisher, lost) -> None:
    """Another worker has ended the session after a crisis. Redis no longer knows it, but this worker has a copy."""
    user, server = await _insert_user(pg_migrated.dsn_superuser), fakeredis.FakeServer()
    repo = PostgresDiagnosisRepository(codec=phi_codec)
    here, there = [await _svc(repo, publisher.publish, session_store=DiagnosisSessionStore(
        client=fakeredis.aioredis.FakeRedis(server=server, decode_responses=True), codec=phi_codec)) for _ in range(2)]

    async def _turn(svc, message):
        return await svc.assess(user_id=user, session_id=sid, message=message, conversation_history=[],
                                existing_symptoms=[], current_phase=DiagnosisPhase.RAPPORT, current_differential=None,
                                user_context={})

    with acting_as_user(str(user)):
        sid = await _session(here, user)
        assert (await _turn(there, CRISIS_TEXT)).degraded == []
        await there.end_session(user, sid, True)
        before = await _rows(pg_migrated, "diagnosis_sessions", "id", sid)
        redis = here._session_store._client
        await redis.delete(*await redis.keys(lost))
    with acting_as_user(uuid4()):  # the row is read as the user of the session, whoever asks
        with pytest.raises(DiagnosisSessionNotFound):
            await here.get_session_state(sid)
    with acting_as_user(str(user)):
        for call in (_turn(here, "We planted tomatoes"), here.end_session(user, sid, True)):
            with pytest.raises(DiagnosisSessionNotFound):
                await call
    assert await _rows(pg_migrated, "diagnosis_sessions", "id", sid) == before
    assert await redis.keys("*:session:*") == []


async def test_mvp_128_the_end_of_a_session_is_read_by_its_user_only(pg_migrated, phi_codec) -> None:
    user, other = await _insert_user(pg_migrated.dsn_superuser), await _insert_user(pg_migrated.dsn_superuser)
    repo = PostgresDiagnosisRepository(codec=phi_codec)
    ended, open_ = _full_session(user), DiagnosisSessionEntity(user_id=user)
    with acting_as_user(user):
        await repo.save_session(ended)
        await repo.save_session(open_)
        assert await repo.get_session_end(ended.id) == ended.ended_at is not None
        assert await repo.get_session_end(open_.id) is await repo.get_session_end(uuid4()) is None
    for caller in (other, None):
        with acting_as_user(caller):
            assert await repo.get_session_end(ended.id) is None


async def test_mvp_128_the_composed_service_stores_through_the_runtime(monkeypatch, pg_migrated, phi_codec) -> None:
    user = await _insert_user(pg_migrated.dsn_superuser)
    monkeypatch.setattr(service_plane, "_planes", {})
    plane = await service_plane.start_service_event_plane(
        "diagnosis-service", pool=pg_migrated.app_pool, strict=False, use_mock=True)
    try:
        runtime = fake_runtime(redis=fakeredis.aioredis.FakeRedis(decode_responses=True), pg_pool=pg_migrated.app_pool,
                               event_plane=plane, phi_codec=phi_codec)
        svc = (await build_diagnosis_components(runtime, DiagnosisServiceAppSettings())).service
        with acting_as_user(str(user)):
            sid = await _session(svc, user)
            await svc.end_session(user, sid, True)
            await svc.delete_user_data(uuid4())  # another user: the rows below stay
    finally:
        await plane.stop()
    [record] = await _rows(pg_migrated, "diagnosis_records", "session_id", sid)
    assert record["encryption_key_id"] == phi_codec.active_key_id and len(await _outbox(pg_migrated, user)) == 1


# --- 2. the repository --------------------------------------------------------------------------------------


def _full_session(user: UUID) -> DiagnosisSessionEntity:
    now, sid = datetime.now(UTC), uuid4()
    symptom = SymptomEntity(
        name="depressed_mood", description=f"{MARK} description", symptom_type=SymptomType.SOMATIC,
        severity=SeverityLevel.MODERATELY_SEVERE, onset="spring", duration="3 weeks", frequency="daily",
        triggers=[f"{MARK} trigger"], extracted_from=f"{MARK} quote", confidence=Decimal("0.85"), session_id=sid,
        user_id=user, is_active=False, validated=True, validation_source="clinician")
    hypothesis = HypothesisEntity(
        name=f"{MARK} hypothesis", dsm5_code="F32", icd11_code="6A70", confidence=Decimal("0.72"),
        confidence_level=ConfidenceLevel.HIGH, criteria_met=["depressed_mood"], criteria_missing=["guilt"],
        supporting_evidence=[f"{MARK} for"], contra_evidence=[f"{MARK} against"], severity=SeverityLevel.SEVERE,
        hitop_dimensions={"internalizing": Decimal("0.5")}, session_id=sid, challenged=True,
        challenge_results=[f"{MARK} challenge"], calibrated=True, original_confidence=Decimal("0.8"))
    return DiagnosisSessionEntity(
        id=sid, user_id=user, session_number=4, phase=DiagnosisPhase.CRISIS, symptoms=[symptom], hypotheses=[hypothesis],
        primary_hypothesis_id=hypothesis.id, messages=[{"role": "user", "content": f"{MARK} é message"}],
        safety_flags=[f"{MARK} flag"], started_at=now - timedelta(minutes=30), ended_at=now, is_active=False,
        summary=f"{MARK} summary", recommendations=[f"{MARK} advice"], metadata={"note": f"{MARK} note"},
        created_at=now - timedelta(minutes=30), version=6)


def _full_record(user: UUID, session_id: UUID) -> DiagnosisRecordEntity:
    return DiagnosisRecordEntity(
        user_id=user, session_id=session_id, primary_diagnosis=f"{MARK} diagnosis", dsm5_code=f"{MARK} F32",
        icd11_code=f"{MARK} 6A70", confidence=Decimal("0.72"), severity=SeverityLevel.SEVERE,
        symptom_summary=[f"{MARK} symptom"], supporting_evidence=[f"{MARK} evidence"],
        differential_diagnoses=[f"{MARK} alternative"], recommendations=[f"{MARK} advice"],
        assessment_scores={f"{MARK} item_9": 3}, clinician_notes=f"{MARK} notes", reviewed=True,
        reviewed_by="clinician-1", reviewed_at=datetime.now(UTC), requires_clinical_review=True, confidence_level="high",
        version=3)


def _unchanged(old: object, new: object) -> set[str]:
    """The fields that a second save would write with the value they already have, so that prove nothing."""
    return {f.name for f in fields(old) if getattr(old, f.name) == getattr(new, f.name)}


async def test_mvp_128_every_field_survives_and_every_phi_column_is_ciphertext(pg_migrated, phi_codec) -> None:
    user = await _insert_user(pg_migrated.dsn_superuser)
    repo = PostgresDiagnosisRepository(codec=phi_codec)
    session = _full_session(user)
    record = _full_record(user, session.id)
    with acting_as_user(user):
        await repo.save_session(session)
        await repo.save_record(record)
        assert await repo.get_session(session.id) == session and await repo.get_record(record.id) == record
        assert await repo.list_user_sessions(user) == [session] and await repo.list_user_records(user) == [record]
        assert await repo.get_symptom_history(user, "Depressed_Mood") == session.symptoms
        assert await repo.get_symptom_history(user, "fatigue") == []
        assert await repo.get_active_session(user) is None
    assert {table: set(columns) for table, columns in DIAGNOSIS_PHI_FIELDS.items()} == PHI_COLUMNS
    for table, row_id in (("diagnosis_sessions", session.id), ("diagnosis_records", record.id)):
        [row] = await _rows(pg_migrated, table, "id", row_id)
        assert MARK not in str(row) and row["encryption_key_id"] == "test-k1", table
        for column in PHI_COLUMNS[table]:
            # IF-13: the bound name is table.column and the owner is the user.
            assert MARK in phi_codec.decrypt(row[column], field=f"{table}.{column}", owner_id=user), column


async def test_mvp_128_empty_and_null_values_round_trip(pg_migrated, phi_codec) -> None:
    user = await _insert_user(pg_migrated.dsn_superuser)
    repo = PostgresDiagnosisRepository(codec=phi_codec)
    session = DiagnosisSessionEntity(user_id=user)
    record = DiagnosisRecordEntity(user_id=user, session_id=session.id)
    with acting_as_user(user):
        await repo.save_completed_session(session, record)
        assert await repo.get_session(session.id) == session and await repo.get_record(record.id) == record
        assert await repo.get_active_session(user) == session


async def test_mvp_128_a_second_save_updates_every_field(pg_migrated) -> None:
    user = await _insert_user(pg_migrated.dsn_superuser)
    before = PostgresDiagnosisRepository(codec=_codec("test-k1"))
    after = PostgresDiagnosisRepository(codec=_codec("test-k2"))
    old = DiagnosisSessionEntity(user_id=user)
    old_record = DiagnosisRecordEntity(user_id=user, session_id=old.id)
    full = _full_session(user)
    new = replace(full, id=old.id, created_at=old.created_at, started_at=old.started_at, session_number=1,
                  symptoms=[replace(full.symptoms[0], session_id=old.id)],
                  hypotheses=[replace(full.hypotheses[0], session_id=old.id)])
    new_record = replace(_full_record(user, old.id), id=old_record.id, created_at=old_record.created_at)
    # What only the first save writes. Any other field that is listed here was forgotten in the full entities.
    assert _unchanged(old, new) == {"id", "user_id", "created_at", "started_at", "session_number"}
    assert _unchanged(old_record, new_record) == {"id", "user_id", "session_id", "created_at"}
    with acting_as_user(user):
        await before.save_completed_session(old, old_record)
        await after.save_completed_session(new, new_record)
        assert await after.get_session(old.id) == new and await after.get_record(old_record.id) == new_record
        reopened = replace(new_record, requires_clinical_review=False)
        await after.save_record(reopened)
        assert (await after.get_record(old_record.id)).requires_clinical_review is False
    for table, row_id in (("diagnosis_sessions", old.id), ("diagnosis_records", old_record.id)):
        assert [r["encryption_key_id"] for r in await _rows(pg_migrated, table, "id", row_id)] == ["test-k2"]


async def test_mvp_128_nobody_writes_or_deletes_a_row_of_another_user(pg_migrated, phi_codec) -> None:
    user_a, user_b = await _insert_user(pg_migrated.dsn_superuser), await _insert_user(pg_migrated.dsn_superuser)
    repo = PostgresDiagnosisRepository(codec=phi_codec)
    session = _full_session(user_a)
    with acting_as_user(user_a):
        await repo.save_session(session)
    for caller in (user_b, None):
        with acting_as_user(caller):
            for foreign in (session, replace(session, user_id=user_b), DiagnosisSessionEntity(user_id=user_a)):
                with pytest.raises(asyncpg.exceptions.InsufficientPrivilegeError):
                    await repo.save_session(foreign)
            assert await repo.delete_session(session.id) is False and await repo.delete_user_data(user_a) == 0
    with acting_as_user(user_a):
        assert (await repo.get_session(session.id)).messages == session.messages


async def test_mvp_128_delete_user_data_counts_only_own_rows(pg_migrated, phi_codec) -> None:
    users = [await _insert_user(pg_migrated.dsn_superuser) for _ in range(2)]
    repo = PostgresDiagnosisRepository(codec=phi_codec)
    for user in users:
        with acting_as_user(user):
            for records in (0, 1, 2):
                session = DiagnosisSessionEntity(user_id=user)
                await repo.save_session(session)
                for _ in range(records):
                    await repo.save_record(DiagnosisRecordEntity(user_id=user, session_id=session.id))
    with acting_as_user(users[0]):
        assert await repo.delete_user_data(users[0]) == 6  # three sessions and three records: no cascade hides one
        assert await repo.delete_user_data(users[0]) == 0
        assert (await repo.get_statistics())["deletes"] == 6
    for table in ("diagnosis_sessions", "diagnosis_records"):
        assert await _rows(pg_migrated, table, "user_id", users[0]) == []
        assert len(await _rows(pg_migrated, table, "user_id", users[1])) == 3


async def test_mvp_128_a_failed_delete_of_the_sessions_keeps_the_records(pg_migrated, phi_codec) -> None:
    user = await _insert_user(pg_migrated.dsn_superuser)
    repo = PostgresDiagnosisRepository(codec=phi_codec)
    session = _full_session(user)
    with acting_as_user(user):
        await repo.save_completed_session(session, _full_record(user, session.id))
        repo._sessions_table = "public.no_such_table"
        with pytest.raises(asyncpg.exceptions.UndefinedTableError):
            await repo.delete_user_data(user)
        assert len(await repo.list_user_records(user)) == 1


@pytest.mark.parametrize("damage", ["foreign-key", "clear-text", "wrong-shape", "other-column"])
async def test_mvp_128_a_value_that_cannot_be_read_is_an_error_and_never_an_empty_result(
        pg_migrated, phi_codec, publisher, damage) -> None:
    user = await _insert_user(pg_migrated.dsn_superuser)
    repo = PostgresDiagnosisRepository(codec=phi_codec)
    session = _full_session(user)
    record = _full_record(user, session.id)
    with acting_as_user(user):
        await repo.save_completed_session(session, record)
    other = PHICodec(active_key_id="test-k9", keys={"test-k9": b"\x09" * 32}, search_salt=b"s" * 16, allow_plaintext=True)

    def _damaged(table: str, column: str) -> str:
        name = f"{table}.{column}"
        return {"foreign-key": other.encrypt("[]", field=name, owner_id=user), "clear-text": "[]",
                "wrong-shape": phi_codec.encrypt("7", field=name, owner_id=user),
                "other-column": phi_codec.encrypt("[]", field=f"{table}.other", owner_id=user)}[damage]

    conn = await asyncpg.connect(pg_migrated.dsn_superuser)
    try:
        for table, column in (("diagnosis_sessions", "session_metadata"), ("diagnosis_records", "symptom_summary")):
            await conn.execute(f"UPDATE {table} SET {column} = $2::jsonb WHERE user_id = $1",  # noqa: S608
                               user, json.dumps(_damaged(table, column)))
    finally:
        await conn.close()
    svc = await _svc(repo, publisher.publish)
    with acting_as_user(user):
        for call in (repo.get_session(session.id), repo.list_user_sessions(user), repo.get_symptom_history(user, "x"),
                     repo.get_record(record.id), repo.list_user_records(user), svc.get_history(user, 10, True, True)):
            with pytest.raises(PHIDecryptError) as failure:
                await call
            assert MARK not in str(failure.value)


# --- 3. the ORM class of the records ------------------------------------------------------------------------


async def test_mvp_128_the_orm_class_of_the_records_matches_the_migrated_table(pg_migrated) -> None:
    rows = await pg_migrated.superuser_fetch(
        "SELECT a.attname, format_type(a.atttypid, a.atttypmod) AS type, a.attnotnull FROM pg_attribute a "
        "WHERE a.attrelid = 'public.diagnosis_records'::regclass AND a.attnum > 0 AND NOT a.attisdropped")
    stored = {r["attname"]: (r["type"], r["attnotnull"]) for r in rows}
    names = {"primary_diagnosis", "dsm5_code", "icd11_code", "requires_clinical_review", "confidence_level"}
    declared = {c.name: (c.type.compile(postgresql.dialect()).lower().replace("varchar", "character varying"),
                         not c.nullable) for c in DiagnosisRecord.__table__.c}
    assert set(declared) == set(stored)
    assert {n: declared[n] for n in names} == {n: stored[n] for n in names}
    assert {"primary_diagnosis", "clinician_notes", "dsm5_code", "icd11_code"} <= set(DiagnosisRecord.__phi_fields__)
