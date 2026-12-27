"""MVP-175 (WS-12.15) on a real Postgres: the risk state of a user outlives a restart, only that user reaches it, and an
erasure deletes it."""
from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import importlib.util
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, NamedTuple

import pytest
import pytest_asyncio
from structlog.testing import capture_logs

from services.safety_service.src.domain import escalation as escalation_module
from services.safety_service.src.domain.escalation import (
    EscalationManager,
    PostgresEscalationRepository,
)
from services.safety_service.src.domain.factory import build_crisis_detector
from services.safety_service.src.domain.risk_state import RiskState
from services.safety_service.src.domain.service import SafetyService, SafetyServiceSettings
from services.safety_service.src.infrastructure import PostgresRiskStateRepository
from services.safety_service.src.infrastructure import risk_state_repository as repository_module
from services.safety_service.src.infrastructure.gdpr import (
    SafetyClinicalTablesEraser,
    build_user_data_erasure,
)
from services.safety_service.tests.test_mvp_085_087_177_179_181_escalation_records import CRISIS
from services.safety_service.tests.test_mvp_090_history_signal import LOW_TEXT
from solace_common.enums import CrisisLevel as L
from solace_common.request_context import acting_as_user
from solace_infrastructure.database.connection_manager import ConnectionPoolManager
from solace_security.phi_codec import reset_phi_codec

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

STORE = "safety_user_risk_state"
AT = datetime(2026, 12, 25, 12, tzinfo=UTC)
WHO = "SELECT current_setting('app.current_user_id', true)"


class Users(NamedTuple):
    u: uuid.UUID
    v: uuid.UUID


@pytest.fixture(autouse=True)
def _codec(monkeypatch):
    monkeypatch.setenv("ENCRYPTION_MASTER_KEY", "ab" * 32)
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", "synthetic-search-salt-for-tests")
    reset_phi_codec()
    yield
    reset_phi_codec()


@pytest_asyncio.fixture(loop_scope="session")
async def users(pg_migrated) -> AsyncIterator[Users]:
    pair = Users(uuid.uuid4(), uuid.uuid4())
    for uid in pair:
        await pg_migrated.superuser_fetch(
            "INSERT INTO users (id, created_at, updated_at, encryption_key_id, email, password_hash, display_name) "
            "VALUES ($1, now(), now(), 'none', $2, 'synthetic', 'Synthetic')", uid, f"{uid}@test.invalid")
    try:
        yield pair
    finally:
        await pg_migrated.superuser_fetch("DELETE FROM users WHERE id = ANY($1)", list(pair))


def _service(pg_migrated) -> SafetyService:
    """A new process on the same database."""
    service = SafetyService(
        SafetyServiceSettings(), build_crisis_detector(),
        EscalationManager(repository=PostgresEscalationRepository(pg_migrated.app_pool)),
        risk_state_repository=PostgresRiskStateRepository())
    service._record_timeout_seconds = service._risk_load_timeout_seconds = 20.0  # a loaded machine
    service._risk_save_timeout_seconds = 20.0
    return service


async def _check(service: SafetyService, user: uuid.UUID, text: str) -> L:
    return (await service.check_safety(user, None, text, "pre_check")).crisis_level


async def _rows(pg_migrated, user: uuid.UUID) -> list[dict[str, Any]]:
    """As the superuser sees them: RLS cannot hide one."""
    return [dict(row) for row in await pg_migrated.superuser_fetch(
        "SELECT * FROM safety_user_risk_state WHERE user_id = $1", user)]


def _erasure(pg_migrated, service: SafetyService):
    return build_user_data_erasure(
        escalation_repo=PostgresEscalationRepository(pg_migrated.app_pool), clinical_tables=SafetyClinicalTablesEraser(),
        purge_in_memory=service.purge_user_count)


async def test_mvp_175_history_survives_a_restart(pg_migrated, users) -> None:
    assert await _check(_service(pg_migrated), users.u, CRISIS) == L.CRITICAL
    [row] = await _rows(pg_migrated, users.u)
    assert (row["last_crisis_level"], row["crisis_events"], row["recent_levels"]) == ("CRITICAL", 1, ["CRITICAL"])
    assert timedelta(0) <= datetime.now(UTC) - row["last_crisis_at"] < timedelta(minutes=5)
    assert not any("tonight" in str(value) for value in row.values())
    assert await _check(_service(pg_migrated), users.u, LOW_TEXT) == L.ELEVATED
    [row] = await _rows(pg_migrated, users.u)
    assert row["recent_levels"] == ["CRITICAL", "ELEVATED"] and row["last_crisis_level"] == "CRITICAL"


async def test_review_focus_3_foreign_user_never_inherits_history(pg_migrated, users) -> None:
    assert await _check(_service(pg_migrated), users.u, CRISIS) == L.CRITICAL
    assert await _check(_service(pg_migrated), users.v, LOW_TEXT) == L.LOW
    with acting_as_user(users.u):  # nor when the check runs in the context of the other one
        assert await _check(_service(pg_migrated), users.v, LOW_TEXT) == L.LOW
    assert [row["last_crisis_level"] for row in await _rows(pg_migrated, users.v)] == [None]


async def test_review_focus_3_no_rls_user_left_on_pooled_connections(pg_migrated, users) -> None:
    for user in users:
        await _check(_service(pg_migrated), user, LOW_TEXT)
        assert len(await _rows(pg_migrated, user)) == 1  # RLS let it in, so the check did set the user
    pool = pg_migrated.app_pool
    async with AsyncExitStack() as held:
        connections = [await held.enter_async_context(pool.acquire(timeout=20))
                       for _ in range(min(pool.get_min_size() + 1, pool.get_max_size()))]
        assert [await conn.fetchval(WHO) or None for conn in connections] == [None] * len(connections)


async def test_mvp_175_the_erasure_deletes_the_row_and_can_be_repeated(pg_migrated, users) -> None:
    service = _service(pg_migrated)
    for user in users:
        await _check(service, user, LOW_TEXT)
    for deleted in (1, 0):
        with acting_as_user(users.v):  # whoever the caller is
            report = await _erasure(pg_migrated, service).erase(str(users.u))
        assert report.complete is True and report.deleted[STORE] == deleted
        assert await _rows(pg_migrated, users.u) == []
    await service.purge_user(users.u)
    assert len(await _rows(pg_migrated, users.v)) == 1
    assert await _check(_service(pg_migrated), users.u, LOW_TEXT) == L.LOW


async def test_mvp_175_a_stored_crisis_is_not_overwritten(pg_migrated, users) -> None:
    """Two processes can know different things about a user: the newer crisis and the higher count stay."""
    repo, crisis = PostgresRiskStateRepository(), RiskState(users.u, "CRITICAL", AT, 3, ("LOW", "CRITICAL"))
    assert await repo.load(users.u) is None
    await repo.save(crisis)
    assert await repo.load(users.u) == crisis
    day = timedelta(days=1)
    for own in (RiskState(users.u, recent_levels=("NONE",)), RiskState(users.u, "HIGH", AT - day, 1, ("NONE",))):
        await repo.save(own)
        assert await repo.load(users.u) == dataclasses.replace(crisis, recent_levels=("NONE",)) == own.merged_with(crisis)
    newer = RiskState(users.u, "HIGH", AT + day, 1, ("HIGH",))
    await repo.save(newer)
    assert await repo.load(users.u) == dataclasses.replace(newer, crisis_events=3)
    await pg_migrated.superuser_fetch(
        "UPDATE safety_user_risk_state SET last_crisis_level = NULL, last_crisis_at = NULL WHERE user_id = $1", users.u)
    await repo.save(newer)
    assert (await repo.load(users.u)).last_crisis_level == "HIGH"


async def test_mvp_175_a_user_without_an_account_is_still_checked_and_paged(pg_migrated) -> None:
    """The key to ``users`` refuses the row, so the watch is only in memory."""
    service, stranger = _service(pg_migrated), uuid.uuid4()
    with capture_logs() as logs:
        assert await _check(service, stranger, CRISIS) == L.CRITICAL
        assert await _check(service, stranger, LOW_TEXT) == L.ELEVATED
    assert service.pending_record_retries() == 0 and await _rows(pg_migrated, stranger) == []
    assert len(await service._escalation_manager.get_active_escalations(stranger)) == 1
    lines = [entry for entry in logs if entry["event"] == "risk_state_unavailable"]
    assert {(line["operation"], line["error_type"]) for line in lines} == {("save", "ForeignKeyViolationError")}
    assert service._unsaved_risks == {}  # it is not tried again every minute


def _landed_module() -> Any:
    """The test of WS-12.9 on silent connections, with its detector and its pool behind a proxy. This directory is no package."""
    path = Path(__file__).with_name("test_mvp_081_088_escalation_outbox_txn.py")
    spec = importlib.util.spec_from_file_location("_ws1215_escalation_outbox_txn", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("answers_only", [False, True], ids=["silent", "answers-lost"])
async def test_mvp_175_silent_connections_do_not_use_up_the_pool(pg_migrated, monkeypatch, answers_only) -> None:
    """As ``test_silent_connections_do_not_use_up_the_pool``, after calm checks whose loads and saves met them first."""
    landed = _landed_module()
    monkeypatch.setattr(escalation_module, "_CLEAN_UP_TIMEOUT_SECONDS", 0.3)
    monkeypatch.setattr(repository_module, "_CLEAN_UP_TIMEOUT_SECONDS", 0.3, raising=False)
    user, turn = uuid.uuid4(), uuid.uuid4()
    async with landed._silent_pool(pg_migrated) as (proxy, pool):
        monkeypatch.setitem(ConnectionPoolManager._pools, "default", pool)  # one pool, as in the service
        detector = landed._Detector()
        service = SafetyService(SafetyServiceSettings(), detector,
                                EscalationManager(repository=PostgresEscalationRepository(pool)),
                                risk_state_repository=PostgresRiskStateRepository())
        service._record_retry_timeout_seconds, service._record_retry_backoff_base = 3.0, 0.1
        proxy.silence_open_connections(answers_only=answers_only)
        detector.levels = [L.NONE]
        for _ in range(4):
            await service.check_safety(uuid.uuid4(), None, "synthetic", "pre_check")
        detector.levels = [L.CRITICAL]
        began = time.monotonic()
        await service.check_safety(user, None, "synthetic", "pre_check", turn_id=turn)
        assert time.monotonic() - began < 1.5
        for _ in range(10):
            if not service.pending_record_retries():
                break
            await asyncio.sleep(1.0)
            service.start_due_records()
        assert service.pending_record_retries() == 0
        await asyncio.wait(set(service._background) or {asyncio.create_task(asyncio.sleep(0))}, timeout=10)
        assert not service._background and pool.get_size() == pool.get_idle_size()
    rows = await pg_migrated.superuser_fetch("SELECT 1 FROM escalations WHERE correlation_id = $1", turn)
    assert len(rows) == 1


async def test_mvp_175_silent_connections_do_not_hold_up_the_erasure(pg_migrated, users, monkeypatch) -> None:
    """The erasure waits for the save that it cancelled, and then needs a connection itself."""
    monkeypatch.setattr(repository_module, "_CLEAN_UP_TIMEOUT_SECONDS", 0.3, raising=False)
    await PostgresRiskStateRepository().save(RiskState(users.u, "HIGH", AT, 1, ("HIGH",)))
    async with _landed_module()._silent_pool(pg_migrated) as (proxy, pool):
        monkeypatch.setitem(ConnectionPoolManager._pools, "default", pool)
        service = _service(pg_migrated)
        service._record_timeout_seconds = service._risk_load_timeout_seconds = 0.1
        proxy.silence_open_connections()
        await _check(service, users.u, LOW_TEXT)
        async with asyncio.timeout(10):
            await service.purge_user_count(users.u)
        eraser, deleted = SafetyClinicalTablesEraser(), None
        for _ in range(3):  # each attempt that meets a silent connection closes it
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(1):
                    deleted = await eraser.delete_risk_state(users.u)
                    break
        assert deleted == 1
    assert await _rows(pg_migrated, users.u) == []
