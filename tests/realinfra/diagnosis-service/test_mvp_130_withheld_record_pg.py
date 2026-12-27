"""MVP-130: a session whose findings were all withheld leaves an "undetermined" record that asks for a clinician, with its
outbox row, on the migrated schema."""
from __future__ import annotations

import json
from uuid import uuid4

import asyncpg
import pytest

from services.diagnosis_service.src.domain.differential import DifferentialGenerator, DifferentialSettings
from services.diagnosis_service.src.domain.service import DiagnosisService
from services.diagnosis_service.src.domain.symptom_extractor import SymptomExtractor, SymptomExtractorSettings
from services.diagnosis_service.src.infrastructure.postgres_repository import PostgresDiagnosisRepository
from services.diagnosis_service.src.schemas import DiagnosisPhase
from solace_clinical.lexicon import load_lexicon
from solace_common.request_context import acting_as_user
from solace_events.publisher import create_publisher
from solace_security.phi_codec import PHICodec

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]


async def test_mvp_130_a_withheld_session_is_recorded_for_review(pg_migrated) -> None:
    load_lexicon()  # as at the start of the service: the load must not use up the time of the turn
    user = uuid4()
    conn = await asyncpg.connect(pg_migrated.dsn_superuser)
    try:
        await conn.execute("INSERT INTO users (id, created_at, updated_at, encryption_key_id, email, password_hash, display_name) "
                           "VALUES ($1, now(), now(), 'test-key', $2, 'x', 'Test User')", user, f"{user}@test.invalid")
    finally:
        await conn.close()
    codec = PHICodec(active_key_id="test-k1", keys={"test-k1": bytes(range(32))}, search_salt=b"s" * 16,
                     allow_plaintext=False)
    repo = PostgresDiagnosisRepository(codec=codec)
    outbox = create_publisher(use_outbox=True, use_mock=True, postgres_pool=pg_migrated.app_pool,
                              source_service="diagnosis-service")
    generator, found = DifferentialGenerator(DifferentialSettings()), []
    generate = generator.generate

    async def _seen(symptoms, context):
        result = await generate(symptoms, context)
        found.extend(result.hypotheses)
        return result

    generator.generate = _seen
    svc = DiagnosisService(symptom_extractor=SymptomExtractor(SymptomExtractorSettings()),
                           differential_generator=generator, repository=repo, event_publisher=outbox.publish)
    await svc.initialize()
    await outbox.start()
    try:
        with acting_as_user(str(user)):
            sid = (await svc.start_session(user, "assessment", {}, None)).session_id
            turn = await svc.assess(user_id=user, session_id=sid, message="I feel sad", conversation_history=[],
                                    existing_symptoms=[], current_phase=DiagnosisPhase.RAPPORT,
                                    current_differential=None, user_context={})
            await svc.end_session(user, sid, True)
            [record], stored = await repo.list_user_records(user), await repo.get_session(sid)
    finally:
        await outbox.stop()
    assert found and turn.differential.primary is None  # one symptom: a hypothesis, and none that may be shown
    assert (record.primary_diagnosis, record.dsm5_code, record.icd11_code) == ("undetermined", None, None)
    assert record.requires_clinical_review is True and record.confidence_level == "escalate"
    assert float(record.confidence) == float(turn.confidence_score) < 0.3 and record.symptom_summary == ["depressed_mood"]
    assert stored.hypotheses == [] and "undetermined" in stored.summary
    assert not any(h.name in f"{record}{stored}" for h in found)
    [row] = await pg_migrated.superuser_fetch(
        "SELECT primary_diagnosis, requires_clinical_review FROM diagnosis_records WHERE session_id = $1", sid)
    assert row["primary_diagnosis"].startswith("enc:v1:") and row["requires_clinical_review"] is True
    [event] = [r for r in await pg_migrated.superuser_fetch("SELECT * FROM event_outbox WHERE aggregate_id = $1", user)
               if r["event_type"] == "diagnosis.completed"]
    payload = event["event_payload"]
    payload = json.loads(payload) if isinstance(payload, str) else payload
    assert payload["primary_hypothesis"] is None and payload["requires_clinical_review"] is True
