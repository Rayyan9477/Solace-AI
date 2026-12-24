"""WS-12.9 on a real Postgres: a crisis record and its outbox rows commit together or not at all (MVP-081, MVP-088)."""
from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import time
import uuid
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio

from services.safety_service.src.domain import escalation as escalation_module
from services.safety_service.src.domain.crisis_detector import CrisisDetector, DetectionResult
from services.safety_service.src.domain.escalation import (
    EscalationManager,
    PostgresEscalationRepository,
)
from services.safety_service.src.domain.service import SafetyService, SafetyServiceSettings
from services.safety_service.src.events import SafetyEventPublisher
from solace_common.enums import CrisisLevel as L
from solace_events.errors import EventPublishError
from solace_events.service_plane import shutdown_service_event_plane, start_service_event_plane
from solace_security.phi_codec import get_phi_codec, reset_phi_codec

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

SERVICE = "safety-service"
EVENTS = Counter(["safety.crisis.detected", "safety.escalation.triggered", "safety.assessment.completed"])


@pytest.fixture(autouse=True)
def _codec(monkeypatch):
    """``reason`` is encrypted (WS-12.12). Test values only."""
    monkeypatch.setenv("ENCRYPTION_MASTER_KEY", "ab" * 32)
    monkeypatch.setenv("ENCRYPTION_KEY_ID", "test-k1")
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", "synthetic-search-salt-for-tests")
    reset_phi_codec()
    yield
    reset_phi_codec()


def _reason(row) -> str | None:
    assert row["encryption_key_id"] == "test-k1" and row["reason"].startswith("enc:v1:test-k1:")
    return get_phi_codec().decrypt(row["reason"], field="escalations.reason", owner_id=row["user_id"])


class _Detector(CrisisDetector):
    """Answers the given levels, one per call; the last one is repeated. The lexicon takes too long to load here."""

    levels: list[L]

    async def detect(self, content, **kwargs):
        level = self.levels.pop(0) if len(self.levels) > 1 else self.levels[0]
        return DetectionResult(crisis_detected=True, crisis_level=level, risk_score=Decimal("0.85"),
                               categories=["suicidal_ideation"], trigger_indicators=["suicidal_ideation"],
                               detection_layers_triggered=[1])


@pytest_asyncio.fixture(loop_scope="session")
async def plane(pg_migrated):
    yield await start_service_event_plane(SERVICE, pool=pg_migrated.app_pool, strict=False, use_mock=True)
    await shutdown_service_event_plane(SERVICE)


def _service(pg_migrated, plane, *levels) -> SafetyService:
    detector = _Detector()
    detector.levels = list(levels) or [L.CRITICAL]
    service = SafetyService(SafetyServiceSettings(), detector,
                            EscalationManager(repository=PostgresEscalationRepository(pg_migrated.app_pool)),
                            SafetyEventPublisher(plane=plane))
    service._record_timeout_seconds = 20.0  # a loaded machine; the limit has a test of its own
    return service


async def _rows(pg_migrated, turn):
    return await pg_migrated.superuser_fetch("SELECT * FROM escalations WHERE correlation_id = $1", turn)


async def _events(pg_migrated, turn) -> Counter[str]:
    rows = await pg_migrated.superuser_fetch(
        "SELECT event_type FROM event_outbox WHERE source_service = $1 "
        "AND event_payload->'metadata'->>'correlation_id' = $2", SERVICE, str(turn))
    return Counter(row["event_type"] for row in rows)


async def test_mvp_081_row_and_outbox_commit_together(pg_migrated, plane) -> None:
    service, user, turn = _service(pg_migrated, plane), uuid.uuid4(), uuid.uuid4()
    for _ in range(2):  # the second, identical call leaves everything unchanged
        result = await service.check_safety(user, None, "synthetic", "pre_check", turn_id=turn)
        assert result.crisis_level == L.CRITICAL and service.pending_record_retries() == 0
        [row] = await _rows(pg_migrated, turn)
        assert await _events(pg_migrated, turn) == EVENTS
    assert (row["user_id"], row["source"], row["status"], row["detection_layer"]) == (user, "auto", "PENDING", 1)
    assert _reason(row) == "auto:CRITICAL:suicidal_ideation" and row["categories"] == ["suicidal_ideation"]
    [types] = await pg_migrated.superuser_fetch(
        "SELECT jsonb_typeof(actions_taken) AS actions, jsonb_typeof(notifications_sent) AS sent, "
        "jsonb_typeof(context) AS context FROM escalations WHERE correlation_id = $1", turn)
    assert tuple(types) == ("array", "array", "object")  # objects, not JSON strings
    [stored] = await service._escalation_manager.get_active_escalations(user)
    assert stored.actions_taken == ["escalation_recorded", "page_requested"] and stored.correlation_id == turn


async def test_mvp_088_outbox_failure_rolls_back_the_row(pg_migrated, plane, monkeypatch) -> None:
    service, user, turn = _service(pg_migrated, plane), uuid.uuid4(), uuid.uuid4()
    publish = plane.publish

    async def fail(event, *, conn=None):
        if event.event_type == "safety.escalation.triggered":
            raise EventPublishError("synthetic")
        return await publish(event, conn=conn)

    with monkeypatch.context() as broken:
        broken.setattr(plane, "publish", fail)
        result = await service.check_safety(user, None, "synthetic", "pre_check", turn_id=turn)
        assert result.crisis_level == L.CRITICAL and service.pending_record_retries() == 1
        assert await _rows(pg_migrated, turn) == [] and not await _events(pg_migrated, turn)
    assert [await service.retry_pending_records() for _ in range(2)] == [1, 0]
    assert len(await _rows(pg_migrated, turn)) == 1 and await _events(pg_migrated, turn) == EVENTS


async def test_mvp_177_checks_of_one_turn_at_the_same_time_are_one_decision(pg_migrated, plane) -> None:
    service, user, turn = _service(pg_migrated, plane), uuid.uuid4(), uuid.uuid4()
    await asyncio.gather(*(service.check_safety(user, None, "synthetic", "pre_check", turn_id=turn) for _ in range(5)))
    assert service.pending_record_retries() == 0
    assert len(await _rows(pg_migrated, turn)) == 1 and await _events(pg_migrated, turn) == EVENTS


async def test_a_higher_level_raises_the_row_and_pages_again(pg_migrated, plane) -> None:
    service, user, turn = _service(pg_migrated, plane, L.HIGH, L.CRITICAL, L.HIGH), uuid.uuid4(), uuid.uuid4()
    for _ in range(3):
        await service.check_safety(user, None, "synthetic", "pre_check", turn_id=turn)
    [row] = await _rows(pg_migrated, turn)
    assert (row["crisis_level"], row["priority"]) == ("CRITICAL", "CRITICAL")
    assert _reason(row) == "auto:CRITICAL:suicidal_ideation"
    assert await _events(pg_migrated, turn) == EVENTS + EVENTS


async def test_raises_of_one_turn_at_the_same_time_page_once(pg_migrated, plane) -> None:
    for _ in range(6):  # it is a race: without the lock on the row about four of five rounds page too often
        service, user, turn = _service(pg_migrated, plane, L.HIGH, L.CRITICAL), uuid.uuid4(), uuid.uuid4()
        await service.check_safety(user, None, "synthetic", "pre_check", turn_id=turn)
        await asyncio.gather(*(service.check_safety(user, None, "synthetic", "pre_check", turn_id=turn) for _ in range(4)))
        assert service.pending_record_retries() == 0
        assert [row["crisis_level"] for row in await _rows(pg_migrated, turn)] == ["CRITICAL"]
        assert await _events(pg_migrated, turn) == EVENTS + EVENTS


async def test_the_turn_id_of_another_user_does_not_hide_a_crisis(pg_migrated, plane) -> None:
    service, turn, first, second = _service(pg_migrated, plane), uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    for user in (first, second, second):
        await service.check_safety(user, None, "synthetic", "pre_check", turn_id=turn)
    [own], [other] = [await service._escalation_manager.get_active_escalations(user) for user in (first, second)]
    assert own.correlation_id == turn != other.correlation_id
    assert await _events(pg_migrated, turn) == await _events(pg_migrated, other.correlation_id) == EVENTS


async def test_an_attempt_that_committed_and_seemed_to_fail_is_not_published_again(pg_migrated, plane, monkeypatch) -> None:
    service, user, turn = _service(pg_migrated, plane), uuid.uuid4(), uuid.uuid4()
    repository = service._escalation_manager._repository
    transaction = repository.transaction

    @contextlib.asynccontextmanager
    async def lost_answer():
        async with transaction() as conn:
            yield conn
        raise ConnectionError("synthetic")

    with monkeypatch.context() as broken:
        broken.setattr(repository, "transaction", lost_answer)
        await service.check_safety(user, None, "synthetic", "pre_check", turn_id=turn)
    assert service.pending_record_retries() == 1 and await service.retry_pending_records() == 1
    assert len(await _rows(pg_migrated, turn)) == 1 and await _events(pg_migrated, turn) == EVENTS


async def test_mvp_087_a_blocked_table_never_delays_the_answer_and_costs_no_connection(pg_migrated, plane) -> None:
    service, user, turn, pool = _service(pg_migrated, plane), uuid.uuid4(), uuid.uuid4(), pg_migrated.app_pool
    service._record_timeout_seconds = 0.3
    async with pool.acquire() as blocker, blocker.transaction():
        # An uncommitted row of the same turn blocks the insert.
        await blocker.execute(
            "INSERT INTO escalations (escalation_id, user_id, crisis_level, priority, status, reason, created_at, "
            "correlation_id) VALUES ($1, $2, 'HIGH', 'HIGH', 'PENDING', 'auto:HIGH', now(), $3)", uuid.uuid4(), user, turn)
        began = time.monotonic()
        result = await service.check_safety(user, None, "synthetic", "pre_check", turn_id=turn)
        assert time.monotonic() - began < 1.5
        assert result.crisis_level == L.CRITICAL and service.pending_record_retries() == 1
        await asyncio.wait(service._background, timeout=10)  # the clean-up of the attempt that was given up
        assert not service._background and pool.get_size() - pool.get_idle_size() <= 1 + 3  # the blocker and the plane
        await blocker.execute("DELETE FROM escalations WHERE correlation_id = $1", turn)
    assert await service.retry_pending_records() == 1
    assert len(await _rows(pg_migrated, turn)) == 1 and await _events(pg_migrated, turn) == EVENTS


def _silent_pool(pg_migrated) -> Any:
    """The pool behind a TCP proxy of WS-06.F1. By path: that directory is no package."""
    path = Path(__file__).parents[1] / "event-plane" / "test_ws06_f1_silent_connection_pg.py"
    spec = importlib.util.spec_from_file_location("_ws129_silent_connection", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._pool(pg_migrated, size=2)


async def test_silent_connections_do_not_use_up_the_pool(pg_migrated, monkeypatch) -> None:
    """The open connections went silent (a failover, a dropped route), and new ones work: the page must go out soon."""
    monkeypatch.setattr(escalation_module, "_CLEAN_UP_TIMEOUT_SECONDS", 0.3)
    user, turn = uuid.uuid4(), uuid.uuid4()
    async with _silent_pool(pg_migrated) as (proxy, pool):
        plane = await start_service_event_plane(SERVICE, pool=pool, strict=False, use_mock=True)
        try:
            service = SafetyService(SafetyServiceSettings(), (detector := _Detector()),
                                    EscalationManager(repository=PostgresEscalationRepository(pool)),
                                    SafetyEventPublisher(plane=plane))
            detector.levels = [L.CRITICAL]
            service._record_retry_timeout_seconds, service._record_retry_backoff_base = 3.0, 0.1
            proxy.silence_open_connections()
            began = time.monotonic()
            await service.check_safety(user, None, "synthetic", "pre_check", turn_id=turn)
            assert time.monotonic() - began < 1.5 and service.pending_record_retries() == 1
            # Two connections are silent, so at most two retries meet one, if each is closed after its attempt.
            for _ in range(3):
                await asyncio.sleep(1.0)  # the clean-up of the attempt before; also longer than the backoff
                await service.retry_pending_records()
            assert service.pending_record_retries() == 0
        finally:
            await shutdown_service_event_plane(SERVICE)
    assert len(await _rows(pg_migrated, turn)) == 1 and await _events(pg_migrated, turn) == EVENTS


@pytest.mark.parametrize("then", ["retry", "shutdown"])
async def test_a_connection_that_goes_silent_inside_the_transaction_does_not_hold_the_turn(
    pg_migrated, monkeypatch, then) -> None:
    """The server still has the uncommitted row of the turn, and every retry waits for it until the server gives up."""
    monkeypatch.setattr(escalation_module, "_CLEAN_UP_TIMEOUT_SECONDS", 0.3)
    user, turn = uuid.uuid4(), uuid.uuid4()
    async with _silent_pool(pg_migrated) as (proxy, pool):
        plane = await start_service_event_plane(SERVICE, pool=pool, strict=False, use_mock=True)
        try:
            service = SafetyService(SafetyServiceSettings(), (detector := _Detector()),
                                    EscalationManager(repository=PostgresEscalationRepository(pool)),
                                    SafetyEventPublisher(plane=plane))
            detector.levels = [L.CRITICAL]
            service._record_timeout_seconds = 1.0
            proxy.silent_after = b"INSERT 0 1"
            await service.check_safety(user, None, "synthetic", "pre_check", turn_id=turn)
            assert proxy.silent_after is None and service.pending_record_retries() == 1
            if then == "retry":
                assert await service.retry_pending_records() == 1  # one attempt, with its real limit of 10 s
            else:
                await service.shutdown()
                assert service.pending_record_retries() == 0
        finally:
            await shutdown_service_event_plane(SERVICE)
    assert len(await _rows(pg_migrated, turn)) == 1 and await _events(pg_migrated, turn) == EVENTS


async def test_b2_a_manual_escalation_is_one_transaction_too(pg_migrated, plane) -> None:
    service, user = _service(pg_migrated, plane), uuid.uuid4()
    result = await service.escalate(user, None, "HIGH", "synthetic free text", {"note": "synthetic free text"})
    [record] = await service._escalation_manager.get_active_escalations(user)
    assert (record.escalation_id, record.source, record.reason) == (result.escalation_id, "manual", "manual:HIGH")
    assert record.context == {} and record.detection_layer is None
    assert await _events(pg_migrated, record.correlation_id) == Counter(["safety.escalation.triggered"])
