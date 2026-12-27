"""MVP-254/255/256: after a restart with an empty Redis, the rows of the ended sessions give the number, the greeting and
the history, under row level security on the migrated schema."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import asyncpg
import pytest

from services.diagnosis_service.src.domain.entities import DiagnosisRecordEntity, DiagnosisSessionEntity
from services.diagnosis_service.src.domain.models import DiagnosisHistoryUnavailable, SessionState
from services.diagnosis_service.src.domain.service import DiagnosisService
from services.diagnosis_service.src.infrastructure.postgres_repository import PostgresDiagnosisRepository
from solace_common.request_context import acting_as_user, get_current_user_id
from solace_security.phi_codec import PHICodec

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]


async def _insert_user(dsn_superuser: str) -> UUID:
    user = uuid4()
    conn = await asyncpg.connect(dsn_superuser)
    try:
        await conn.execute("INSERT INTO users (id, created_at, updated_at, encryption_key_id, email, password_hash, display_name) "
                           "VALUES ($1, now(), now(), 'test-key', $2, 'x', 'Test User')", user, f"{user}@test.invalid")
    finally:
        await conn.close()
    return user


async def test_mvp_255_the_rows_give_the_number_the_greeting_and_the_history(pg_migrated) -> None:
    owner, other = [await _insert_user(pg_migrated.dsn_superuser) for _ in range(2)]
    repo = PostgresDiagnosisRepository(codec=PHICodec(
        active_key_id="test-k1", keys={"test-k1": bytes(range(32))}, search_salt=b"s" * 16, allow_plaintext=False))
    now, sessions = datetime.now(UTC), []
    for number in (1, 2, 3):
        began = now - timedelta(days=10 - number)
        session = DiagnosisSessionEntity(user_id=owner, session_number=number, started_at=began, ended_at=began,
                                         created_at=began, is_active=False)
        with acting_as_user(owner):
            await repo.save_completed_session(session, DiagnosisRecordEntity(
                user_id=owner, session_id=session.id, primary_diagnosis="Synthetic Disorder", created_at=began))
        sessions.append(str(session.id))
    svc = DiagnosisService(repository=repo)  # a new process; no caller has set the user for the rows
    await svc.initialize()
    start = await svc.start_session(owner, "assessment", {}, UUID(sessions[0]))
    assert (start.session_number, start.loaded_context) == (4, True)
    stranger = await svc.start_session(other, "assessment", {}, UUID(sessions[0]))
    assert (stranger.session_number, stranger.loaded_context) == (1, False)
    here = SessionState(user_id=owner)  # it ended in this process, and without a finding
    svc._store_session_history(owner, here)
    listed = (await svc.get_history(owner, 3, True, True)).sessions
    assert [e["session_id"] for e in listed] == [str(here.session_id), sessions[2], sessions[1]]
    assert listed[1]["primary_diagnosis"] == "Synthetic Disorder" and get_current_user_id() is None
    assert (await svc.get_history(other, 3, True, True)).sessions == []
    repo._records_table = "public.no_such_table"
    with pytest.raises(DiagnosisHistoryUnavailable):
        await svc.get_history(owner, 3, True, True)
