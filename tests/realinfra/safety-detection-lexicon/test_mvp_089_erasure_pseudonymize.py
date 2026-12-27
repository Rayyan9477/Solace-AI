"""MVP-089 (WS-12.12) on a real Postgres: ``escalations.reason`` is ciphertext, and an erasure keeps the crisis record
under a pseudonym (D-24) while every other safety row of the user goes."""
from __future__ import annotations

import uuid
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import pytest
import pytest_asyncio
from structlog.testing import capture_logs

from services.safety_service.src.domain.crisis_detector import CrisisDetector, DetectionResult
from services.safety_service.src.domain.escalation import (
    REASON_UNAVAILABLE,
    EscalationManager,
    PostgresEscalationRepository,
)
from services.safety_service.src.domain.risk_state import RiskState
from services.safety_service.src.domain.service import SafetyService, SafetyServiceSettings
from services.safety_service.src.events import SafetyEventPublisher
from services.safety_service.src.infrastructure import PostgresRiskStateRepository
from services.safety_service.src.infrastructure.gdpr import (
    SafetyClinicalTablesEraser,
    build_user_data_erasure,
)
from solace_common.enums import CrisisLevel as L
from solace_common.request_context import acting_as_user
from solace_events.errors import RetryableEventError
from solace_events.schemas import EventMetadata, UserDeletedKafkaEvent
from solace_events.service_plane import shutdown_service_event_plane, start_service_event_plane
from solace_infrastructure.database.connection_manager import ConnectionPoolManager
from solace_infrastructure.gdpr.consumer import handle_user_deleted
from solace_security.phi_codec import (
    PHIDecryptError,
    crisis_pseudonym,
    get_phi_codec,
    reset_phi_codec,
)

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

SERVICE = "safety-service"
FIELD = "escalations.reason"
REASON = "auto:CRITICAL:suicidal_ideation"
K1, K2 = "ab" * 32, "cd" * 32
_NOW = datetime.now(UTC)


@pytest.fixture(autouse=True)
def _codec(monkeypatch):
    _use_key(monkeypatch, "test-k1", K1)
    yield
    reset_phi_codec()


def _use_key(monkeypatch, key_id: str, key: str, retired: str = "") -> None:
    """Start over with this key, as a restarted service does."""
    monkeypatch.setenv("ENCRYPTION_MASTER_KEY", key)
    monkeypatch.setenv("ENCRYPTION_KEY_ID", key_id)
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", "synthetic-search-salt-for-tests")
    monkeypatch.setenv("ENCRYPTION_RETIRED_KEYS_JSON", retired)
    reset_phi_codec()


@pytest.fixture
def manager(pg_migrated) -> EscalationManager:
    return EscalationManager(repository=PostgresEscalationRepository(pg_migrated.app_pool))


async def _decide(manager: EscalationManager, user: uuid.UUID, turn: uuid.UUID, level: str = "CRITICAL"):
    return await manager.record_decision(
        user_id=user, session_id=uuid.uuid4(), crisis_level=level, categories=["suicidal_ideation"],
        correlation_id=turn, source="auto")


async def _row(pg_migrated, turn: uuid.UUID) -> dict[str, Any]:
    [row] = await pg_migrated.superuser_fetch("SELECT * FROM escalations WHERE correlation_id = $1", turn)
    return dict(row)


async def _purge_nothing(user_id: str) -> int:
    return 0


def _erasure(manager: EscalationManager, purge=_purge_nothing):
    return build_user_data_erasure(escalation_repo=manager._repository, clinical_tables=SafetyClinicalTablesEraser(),
                                   purge_in_memory=purge)


# ------------------------------------------------------------------------------------------ ciphertext at rest


async def test_mvp_089_reason_is_ciphertext_at_rest(pg_migrated, manager) -> None:
    user, turn = uuid.uuid4(), uuid.uuid4()
    await _decide(manager, user, turn)
    row = await _row(pg_migrated, turn)
    assert row["reason"].startswith("enc:v1:") and row["encryption_key_id"] == get_phi_codec().active_key_id == "test-k1"
    [record] = await manager.get_active_escalations(user)
    assert record.reason == REASON


async def test_mvp_089_a_raised_row_and_old_rows_survive_a_key_rotation(pg_migrated, manager, monkeypatch) -> None:
    user, turn, old = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    await _decide(manager, user, turn, "HIGH")
    await _decide(manager, user, old)
    _use_key(monkeypatch, "test-k2", K2, retired=f'{{"test-k1": "{K1}"}}')
    assert {r.reason for r in await manager.get_active_escalations(user)} == {REASON, "auto:HIGH:suicidal_ideation"}
    _, changed = await _decide(manager, user, turn)
    row = await _row(pg_migrated, turn)
    assert changed and row["encryption_key_id"] == "test-k2" and row["reason"].startswith("enc:v1:test-k2:")
    assert (await _row(pg_migrated, old))["encryption_key_id"] == "test-k1"
    assert {r.reason for r in await manager.get_active_escalations(user)} == {REASON}


async def test_mvp_089_a_stored_reason_that_cannot_be_read_never_holds_up_a_page(pg_migrated, manager, monkeypatch) -> None:
    """The raise of a turn reads its row. It writes a new reason, so it does not need the old one."""
    user, turn = uuid.uuid4(), uuid.uuid4()
    await _decide(manager, user, turn, "HIGH")
    _use_key(monkeypatch, "test-k2", K2)  # the old key is lost
    with pytest.raises(PHIDecryptError):
        await manager.get_active_escalations(user)
    record, changed = await _decide(manager, user, turn, "HIGH")
    assert changed is False and record.correlation_id == turn
    record, changed = await _decide(manager, user, turn)
    assert changed is True and record.reason == REASON
    assert get_phi_codec().decrypt((await _row(pg_migrated, turn))["reason"], field=FIELD, owner_id=user) == REASON


# ------------------------------------------------------------------------------------------ the crisis path


class _Detector(CrisisDetector):
    async def detect(self, content, **kwargs):
        return DetectionResult(crisis_detected=True, crisis_level=L.CRITICAL, risk_score=Decimal("0.85"),
                               categories=["suicidal_ideation"], trigger_indicators=["suicidal_ideation"],
                               detection_layers_triggered=[1])


@pytest_asyncio.fixture(loop_scope="session")
async def plane(pg_migrated):
    yield await start_service_event_plane(SERVICE, pool=pg_migrated.app_pool, strict=False, use_mock=True)
    await shutdown_service_event_plane(SERVICE)


@pytest.fixture
def service(manager, plane) -> SafetyService:
    service = SafetyService(SafetyServiceSettings(), _Detector(), manager, SafetyEventPublisher(plane=plane))
    service._record_timeout_seconds = 20.0  # a loaded machine
    return service


async def _outbox(pg_migrated, turn: uuid.UUID) -> list[dict[str, Any]]:
    return [dict(row) for row in await pg_migrated.superuser_fetch(
        "SELECT event_type, event_payload::text AS payload FROM event_outbox "
        "WHERE event_payload->'metadata'->>'correlation_id' = $1", str(turn))]


async def test_mvp_089_the_message_is_in_no_row_and_no_log_line(pg_migrated, service) -> None:
    user, turn, text = uuid.uuid4(), uuid.uuid4(), "synthetic-marker-message"
    with capture_logs() as logs:
        await service.check_safety(user, None, text, "pre_check", turn_id=turn)
    events = await _outbox(pg_migrated, turn)
    assert len(events) == 3 and logs
    assert text not in str(await _row(pg_migrated, turn)) + str(events) + str(logs)


async def test_mvp_089_a_broken_codec_still_records_and_pages(pg_migrated, service, monkeypatch) -> None:
    user, turn = uuid.uuid4(), uuid.uuid4()
    _use_key(monkeypatch, "test-k1", "")
    with capture_logs() as logs:
        await service.check_safety(user, None, "synthetic", "pre_check", turn_id=turn)
    assert service.pending_record_retries() == 0
    row = await _row(pg_migrated, turn)
    assert (row["reason"], row["encryption_key_id"], row["crisis_level"]) == (REASON_UNAVAILABLE, None, "CRITICAL")
    assert row["categories"] == ["suicidal_ideation"]
    assert "safety.escalation.triggered" in {event["event_type"] for event in await _outbox(pg_migrated, turn)}
    assert "escalation_reason_not_encrypted" in {line["event"] for line in logs if line["log_level"] == "critical"}


# ------------------------------------------------------------------------------------------ the erasure


async def test_mvp_089_erasure_completes_and_pseudonymizes(pg_migrated, manager) -> None:
    user, other = uuid.uuid4(), uuid.uuid4()
    turns, other_turn = [uuid.uuid4(), uuid.uuid4()], uuid.uuid4()
    for turn in turns:
        await _decide(manager, user, turn)
    await _decide(manager, other, other_turn)
    await pg_migrated.superuser_fetch(  # a row from before this task can hold one
        "UPDATE escalations SET context = '{\"turn\": 1}'::jsonb WHERE correlation_id = $1", turns[0])
    before, other_before = {turn: await _row(pg_migrated, turn) for turn in turns}, await _row(pg_migrated, other_turn)

    with acting_as_user(user):
        report = await _erasure(manager).erase(str(user))
    assert report.complete is True and report.deleted["escalations"] == 2

    pseudonym = crisis_pseudonym(user)
    assert await pg_migrated.superuser_fetch("SELECT 1 FROM escalations WHERE user_id = $1", user) == []
    changed = {"user_id", "session_id", "context", "reason", "pseudonymized_at"}
    for turn in turns:
        row = await _row(pg_migrated, turn)
        assert (row["user_id"], row["session_id"]) == (pseudonym, None) and row["pseudonymized_at"] is not None
        [context] = await pg_migrated.superuser_fetch(
            "SELECT context::text AS text FROM escalations WHERE correlation_id = $1", turn)
        assert context["text"] == "{}"
        assert row["categories"] == ["suicidal_ideation"]
        assert {k: v for k, v in row.items() if k not in changed} == {
            k: v for k, v in before[turn].items() if k not in changed}
        assert get_phi_codec().decrypt(row["reason"], field=FIELD, owner_id=pseudonym) == REASON
        with pytest.raises(PHIDecryptError):
            get_phi_codec().decrypt(row["reason"], field=FIELD, owner_id=user)
    assert await _row(pg_migrated, other_turn) == other_before
    assert {r.reason for r in await manager.get_active_escalations(pseudonym)} == {REASON}

    stamped = await _row(pg_migrated, turns[0])
    assert (await _erasure(manager).erase(str(user))).deleted["escalations"] == 0
    assert await _row(pg_migrated, turns[0]) == stamped


async def test_mvp_089_a_repeated_attempt_after_the_erasure_is_the_same_turn(pg_migrated, manager) -> None:
    user, turn = uuid.uuid4(), uuid.uuid4()
    await _decide(manager, user, turn, "HIGH")
    await manager._repository.pseudonymize_user(user)
    record, changed = await _decide(manager, user, turn, "HIGH")
    assert (record.user_id, changed) == (crisis_pseudonym(user), False)
    record, changed = await _decide(manager, user, turn)
    row = await _row(pg_migrated, turn)
    assert changed is True and record.user_id == row["user_id"] == crisis_pseudonym(user)
    assert get_phi_codec().decrypt(row["reason"], field=FIELD, owner_id=row["user_id"]) == REASON
    assert await pg_migrated.superuser_fetch("SELECT 1 FROM escalations WHERE user_id = $1", user) == []


async def test_mvp_089_the_events_of_a_raised_erased_turn_do_not_name_the_user_or_the_session(
        pg_migrated, manager, service) -> None:
    user, session, turn = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    await _decide(manager, user, turn, "HIGH")
    await manager._repository.pseudonymize_user(user)
    await service.check_safety(user, session, "synthetic", "pre_check", turn_id=turn)
    row, events = await _row(pg_migrated, turn), await _outbox(pg_migrated, turn)
    assert (row["crisis_level"], row["user_id"], row["session_id"]) == ("CRITICAL", crisis_pseudonym(user), None)
    assert len(events) == 3 and all(str(crisis_pseudonym(user)) in event["payload"] for event in events)
    assert not any(str(real) in event["payload"] for event in events for real in (user, session))


async def test_mvp_089_a_record_that_comes_during_the_erasure_is_erased_by_the_next_delivery(
        pg_migrated, manager, service, plane) -> None:
    """A check stores its record after the escalations were done: the event is tried again, and nothing is reported."""
    user, turn = uuid.uuid4(), uuid.uuid4()
    erasure, late_checks = _erasure(manager, service.purge_user_count), [turn]

    async def late_check(user_id: str) -> int:
        if late_checks:
            await service.check_safety(user, uuid.uuid4(), "synthetic", "pre_check", turn_id=late_checks.pop())
        return 0

    erasure.register("late_check", late_check)

    async def deliver():
        return await handle_user_deleted(
            UserDeletedKafkaEvent(user_id=user, metadata=EventMetadata(source_service="user-service")), plane=plane,
            service_name=SERVICE, erasure=erasure, purge_caches=service.purge_user)

    with pytest.raises(RetryableEventError, match="caches$"):
        await deliver()
    assert await deliver() is not None
    assert (await _row(pg_migrated, turn))["user_id"] == crisis_pseudonym(user)
    assert await pg_migrated.superuser_fetch("SELECT 1 FROM escalations WHERE user_id = $1", user) == []


async def test_mvp_089_an_unreadable_reason_does_not_stop_the_erasure(pg_migrated, manager, monkeypatch) -> None:
    user, lost, good = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    await _decide(manager, user, lost)
    _use_key(monkeypatch, "test-k2", K2)  # the key of the first row is lost
    await _decide(manager, user, good)
    assert await manager._repository.pseudonymize_user(str(user)) == 2
    reasons = {r.correlation_id: r.reason for r in await manager.get_active_escalations(crisis_pseudonym(user))}
    assert reasons == {lost: REASON_UNAVAILABLE, good: REASON}


async def test_mvp_089_a_broken_codec_stops_the_erasure_and_changes_nothing(pg_migrated, manager, monkeypatch) -> None:
    """The key comes back; a reason that was thrown away does not. The erasure is tried again."""
    user, turn = uuid.uuid4(), uuid.uuid4()
    await _decide(manager, user, turn)
    before = await _row(pg_migrated, turn)
    _use_key(monkeypatch, "test-k1", "")
    with pytest.raises(Exception, match="ENCRYPTION_"):
        await manager._repository.pseudonymize_user(user)
    assert await _row(pg_migrated, turn) == before


_CLINICAL: dict[str, dict[str, Any]] = {
    "safety_assessments": {"encryption_key_id": "none", "assessment_type": "SYNTHETIC", "risk_level": "LOW",
                           "assessed_at": _NOW},
    "safety_plans": {"encryption_key_id": "none", "effective_from": _NOW},
    "safety_events": {"severity_level": 1, "event_type": "synthetic"},
    "contraindication_checks": {"severity_level": 1, "event_type": "synthetic", "check_type": "synthetic",
                                "subject_identifier": "synthetic", "contraindications_found": False,
                                "risk_assessment": "LOW", "recommended_action": "none", "checked_at": _NOW,
                                "checked_by_system": "test", "check_version": "1"},
    "risk_factors": {"encryption_key_id": "none", "factor_type": "synthetic", "factor_description": "synthetic",
                     "severity_level": 1, "identified_at": _NOW},
}


async def _seed_clinical(pg_migrated, user: uuid.UUID) -> None:
    await pg_migrated.superuser_fetch(
        "INSERT INTO users (id, created_at, updated_at, encryption_key_id, email, password_hash, display_name) "
        "VALUES ($1, $2, $2, 'none', $3, 'synthetic', 'Synthetic')", user, _NOW, f"{user}@test.invalid")
    await PostgresRiskStateRepository().save(RiskState(user, "HIGH", _NOW, 1, ("HIGH",)))  # it has no id and no version
    with acting_as_user(user):
        for table, columns in _CLINICAL.items():
            row = {"id": uuid.uuid4(), "user_id": user, "created_at": _NOW, "updated_at": _NOW, **columns}
            if table == "safety_assessments":
                assessment = row["id"]
            elif table == "risk_factors":
                row["assessment_id"] = assessment
            names, params = ", ".join(row), ", ".join(f"${i}" for i in range(1, len(row) + 1))
            async with ConnectionPoolManager.acquire("default") as conn:
                await conn.execute(f"INSERT INTO {table} ({names}) VALUES ({params})", *row.values())  # noqa: S608


async def _clinical_rows(pg_migrated, user: uuid.UUID) -> dict[str, int]:
    return {table: (await pg_migrated.superuser_fetch(
        f"SELECT count(*) AS n FROM {table} WHERE user_id = $1", user))[0]["n"] for table in (*_CLINICAL, "safety_user_risk_state")}  # noqa: S608


async def test_mvp_089_a_deleted_user_leaves_only_pseudonymized_records(pg_migrated, service, plane) -> None:
    """``user.deleted`` through the consumer of IF-16: every table, the memory and the event rows, and the report."""
    user, other, turn = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    for uid in (user, other):
        await _seed_clinical(pg_migrated, uid)
    await service.check_safety(user, uuid.uuid4(), "synthetic", "pre_check", turn_id=turn)
    event = UserDeletedKafkaEvent(user_id=user, metadata=EventMetadata(source_service="user-service"))

    report = await handle_user_deleted(
        event, plane=plane, service_name=SERVICE, purge_caches=service.purge_user,
        erasure=_erasure(service._escalation_manager, service.purge_user_count))

    assert report is not None and report.erasure_request_id == event.metadata.correlation_id
    stores = dict(report.stores)
    stores.pop("event_tables")
    assert stores.pop("safety_in_memory_state") > 0
    assert stores == {"safety_user_risk_state": 1, "safety_assessments": 1, "safety_plans": 1, "safety_events": 1,
                      "contraindication_checks": 1, "escalations": 1}
    assert set((await _clinical_rows(pg_migrated, user)).values()) == {0}  # risk_factors went with its assessment
    assert set((await _clinical_rows(pg_migrated, other)).values()) == {1}
    assert (await _row(pg_migrated, turn))["user_id"] == crisis_pseudonym(user)
    await pg_migrated.superuser_fetch("DELETE FROM users WHERE id = $1", user)  # no RESTRICT row is left
    # cleanup of the other user
    for table in ("safety_events", "contraindication_checks"):
        await pg_migrated.superuser_fetch(f"DELETE FROM {table} WHERE user_id = $1", other)  # noqa: S608
    await pg_migrated.superuser_fetch("DELETE FROM users WHERE id = $1", other)


@pytest.mark.parametrize("caller", ["nobody", "other_user"])
async def test_mvp_089_the_clinical_tables_are_erased_for_any_caller(pg_migrated, manager, caller) -> None:
    user = uuid.uuid4()
    await _seed_clinical(pg_migrated, user)
    with acting_as_user(uuid.uuid4() if caller == "other_user" else None):
        report = await _erasure(manager).erase(str(user))
    assert report.total_deleted == 5
    assert set((await _clinical_rows(pg_migrated, user)).values()) == {0}
    await pg_migrated.superuser_fetch("DELETE FROM users WHERE id = $1", user)
