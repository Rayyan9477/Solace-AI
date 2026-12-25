"""REV-04 (Sprint A.4): diagnosis save_record must supply NOT-NULL encryption_key_id.

The diagnosis_records table declares encryption_key_id NOT NULL (no server
default), but the raw-SQL INSERT omitted it — so every record insert failed and
the error was swallowed as a warning. This test captures the raw INSERT via a
fake connection and asserts the column + a non-empty value are provided.
"""
from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

import pytest
from structlog.testing import capture_logs

from services.diagnosis_service.src.domain.entities import DiagnosisRecordEntity
from services.diagnosis_service.src.infrastructure import postgres_repository as pr
from services.diagnosis_service.src.infrastructure.postgres_repository import (
    PostgresDiagnosisRepository,
)
from services.diagnosis_service.src.infrastructure.repository import RepositoryFactory
from services.diagnosis_service.src.schemas import SeverityLevel
from solace_security.phi_codec import PHICodec


class _CapturingConn:
    def __init__(self) -> None:
        self.calls: list = []

    async def execute(self, query, *args):
        self.calls.append((query, args))
        return "INSERT 0 1"


class _FakeAcquire:
    def __init__(self, conn) -> None:
        self._conn = conn

    async def __aenter__(self):
        return self._conn

    async def __aexit__(self, *a):
        return False


@pytest.fixture
def phi_codec() -> PHICodec:
    return PHICodec(active_key_id="test-k1", keys={"test-k1": bytes(range(32))}, search_salt=b"s" * 16,
                    allow_plaintext=False)


@pytest.mark.asyncio
async def test_save_record_provides_encryption_key_id(monkeypatch, phi_codec) -> None:
    conn, pools = _CapturingConn(), []

    def _acquire(pool_name="default", *args, **kwargs):
        pools.append(pool_name)
        return _FakeAcquire(conn)

    monkeypatch.setattr(pr.ConnectionPoolManager, "acquire", _acquire)
    monkeypatch.setattr(pr.ConnectionPoolManager, "transaction", _acquire)
    repo = PostgresDiagnosisRepository(codec=phi_codec)

    record = DiagnosisRecordEntity(user_id=uuid4(), primary_diagnosis="GAD")
    await repo.save_record(record)

    assert conn.calls, "no INSERT executed"
    query, args = conn.calls[0]
    assert "encryption_key_id" in query, (
        "INSERT omits the NOT-NULL encryption_key_id column — every insert fails"
    )
    # The value bound for the NOT-NULL column must be non-empty.
    assert args[-1], "encryption_key_id value must be non-empty"
    columns = [name.strip() for name in query[query.index("(") + 1:query.index(")")].split(",")]
    bound = dict(zip(columns, args, strict=True))
    assert bound["encryption_key_id"] == phi_codec.active_key_id and pools == ["default"]
    assert bound["primary_diagnosis"].startswith("enc:v1:") and "GAD" not in str(args)
    # Never left to the default of the column (WS-16.2).
    assert bound["requires_clinical_review"] is False


@pytest.mark.parametrize("schema", ["public; DROP TABLE x", "", "public\n", "a.b"])
def test_a_schema_that_is_no_plain_name_is_refused(phi_codec, schema) -> None:
    with pytest.raises(ValueError, match="schema"):
        PostgresDiagnosisRepository(codec=phi_codec, schema=schema)


def test_the_factory_hands_the_codec_to_the_repository(monkeypatch, phi_codec) -> None:
    assert RepositoryFactory.create_postgres(phi_codec, schema="clinic")._codec is phi_codec
    monkeypatch.setenv("ENVIRONMENT", "development")
    RepositoryFactory.configure(codec=phi_codec, schema="clinic")
    try:
        repo = RepositoryFactory.get_default()
        assert isinstance(repo, PostgresDiagnosisRepository) and RepositoryFactory.get_default() is repo
        assert repo._codec is phi_codec and repo._records_table == "clinic.diagnosis_records"
    finally:
        RepositoryFactory.reset()
    with pytest.raises(RuntimeError, match="PHI codec"):  # nothing is stored without one
        RepositoryFactory.get_default()


@pytest.mark.parametrize("read", ["_dict_to_symptom", "_dict_to_hypothesis"])
def test_mvp_091_a_stored_severity_that_nobody_knows_is_not_quoted_in_the_log(read) -> None:
    """The text comes from an encrypted column: it can hold anything."""
    now = datetime.now(UTC).isoformat()
    repo = PostgresDiagnosisRepository.__new__(PostgresDiagnosisRepository)
    stored = {"id": str(uuid4()), "severity": "zqxmarker", "confidence": "0.5", "created_at": now, "updated_at": now}
    with capture_logs() as logs:
        assert getattr(repo, read)(stored).severity is SeverityLevel.MILD
    assert [log["event"] for log in logs] == ["unknown_severity_level"] and "zqxmarker" not in str(logs)
