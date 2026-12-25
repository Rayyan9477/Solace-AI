"""MVP-193: row level security hides another user's plan row, so its id shows as taken only when the insert is refused."""
from __future__ import annotations

import asyncio
from collections.abc import Iterator
from uuid import UUID, uuid4, uuid5

import asyncpg
import fakeredis
import fakeredis.aioredis
import pytest

from services.therapy_service.src.domain.service import TherapyOrchestrator
from services.therapy_service.src.domain.session_manager import SessionManager
from services.therapy_service.src.domain.technique_selector import TechniqueSelector
from services.therapy_service.src.domain.treatment_planner import TreatmentPlanner
from services.therapy_service.src.infrastructure.gdpr import build_user_data_erasure
from services.therapy_service.src.infrastructure.redis_session_repository import (
    RedisSessionRepository,
)
from services.therapy_service.src.infrastructure.repository import create_unit_of_work
from services.therapy_service.tests.runtime_fakes import end_erasure_lock
from solace_common.request_context import acting_as_user
from solace_security.phi_codec import PHICodec, get_phi_codec, reset_phi_codec

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]


@pytest.fixture
def phi_codec(monkeypatch) -> Iterator[PHICodec]:
    monkeypatch.setenv("ENCRYPTION_MASTER_KEY", "ab" * 32)
    monkeypatch.setenv("ENCRYPTION_KEY_ID", "test-k1")
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", "cd" * 16)
    reset_phi_codec()
    yield get_phi_codec()
    reset_phi_codec()


async def _insert_user(dsn_superuser: str) -> UUID:
    uid = uuid4()
    conn = await asyncpg.connect(dsn_superuser)
    try:
        await conn.execute(
            "INSERT INTO users (id, created_at, updated_at, encryption_key_id, email, password_hash, display_name) "
            "VALUES ($1, now(), now(), 'test-key', $2, 'x', 'Test User')", uid, f"{uid}@test.invalid")
    finally:
        await conn.close()
    return uid


def _worker(uow, server, *, erasable: bool = False) -> TherapyOrchestrator:
    """A worker with nothing cached: it shares only the database and the session store with the others."""
    store = RedisSessionRepository(client=fakeredis.aioredis.FakeRedis(server=server, decode_responses=True))
    erasure = build_user_data_erasure(
        treatment_plan_repo=uow.treatment_plans, session_repo=uow.sessions, outcome_repo=uow.outcomes,
        redis_session_repo=store) if erasable else None
    return TherapyOrchestrator(technique_selector=TechniqueSelector(), session_manager=SessionManager(),
                               unit_of_work=uow, treatment_planner=TreatmentPlanner(), session_store=store,
                               user_data_erasure=erasure)


async def test_mvp_193_a_foreign_plan_row_gives_the_caller_their_own_durable_plan(pg_migrated, phi_codec) -> None:
    owner, caller = await _insert_user(pg_migrated.dsn_superuser), await _insert_user(pg_migrated.dsn_superuser)
    uow, server, plan_id = create_unit_of_work("postgres", codec=phi_codec), fakeredis.FakeServer(), uuid4()
    with acting_as_user(str(owner)):
        kept = await _worker(uow, server).start_session(owner, plan_id, {"diagnosis": "Panic disorder"})
        before = await uow.treatment_plans.get(plan_id)
    assert kept.treatment_plan_id == plan_id
    with acting_as_user(str(caller)):
        first_worker = _worker(uow, server)
        first = await first_worker.start_session(caller, plan_id, {"diagnosis": "Insomnia"})
        assert first.treatment_plan_id != plan_id
        # The same id again after a restart: the caller's plan, not one more empty one.
        second = await _worker(uow, server).start_session(caller, plan_id, {})
        assert second.treatment_plan_id == first.treatment_plan_id
        plan = await _worker(uow, server).get_treatment_plan(second.session_id)
        assert (plan.user_id, plan.primary_diagnosis) == (caller, "Insomnia")
        await first_worker.end_session(first.session_id, caller)  # its record has a foreign key to the plan
    rows = await pg_migrated.superuser_fetch(
        "SELECT id, user_id FROM treatment_plans WHERE user_id = ANY($1::uuid[])", [owner, caller])
    assert {(row["id"], row["user_id"]) for row in rows} == {(plan_id, owner), (first.treatment_plan_id, caller)}
    [record] = await pg_migrated.superuser_fetch(
        "SELECT treatment_plan_id FROM therapy_sessions WHERE id = $1", first.session_id)
    assert record["treatment_plan_id"] == first.treatment_plan_id
    with acting_as_user(str(owner)):
        assert await uow.treatment_plans.get(plan_id) == before


async def test_mvp_193_a_write_without_an_rls_user_still_fails_the_start(pg_migrated, phi_codec) -> None:
    user = await _insert_user(pg_migrated.dsn_superuser)
    orch = _worker(create_unit_of_work("postgres", codec=phi_codec), fakeredis.FakeServer())
    with acting_as_user(None), pytest.raises(asyncpg.InsufficientPrivilegeError):
        await orch.start_session(user, uuid4(), {})
    assert orch._session_manager.get_user_sessions(user) == [] and not orch._treatment_plans


@pytest.mark.parametrize("case", ["cached-occupier", "one-worker", "two-workers"])
async def test_mvp_193_simultaneous_starts_with_a_taken_id_leave_one_plan(pg_migrated, phi_codec, case) -> None:
    """The first two threads of a user, or a retry of the client, start together."""
    uow, server = create_unit_of_work("postgres", codec=phi_codec), fakeredis.FakeServer()
    owner = await _insert_user(pg_migrated.dsn_superuser)
    for _ in range(5):  # nothing forces the overlap
        caller, plan_id, worker = await _insert_user(pg_migrated.dsn_superuser), uuid4(), _worker(uow, server)
        with acting_as_user(str(owner)):
            occupier = worker if case == "cached-occupier" else _worker(uow, server)
            await occupier.start_session(owner, plan_id, {})
        other = _worker(uow, server) if case == "two-workers" else worker
        with acting_as_user(str(caller)):
            starts = await asyncio.gather(*(w.start_session(caller, plan_id, {}) for w in (worker, other)))
        rows = await pg_migrated.superuser_fetch("SELECT id FROM treatment_plans WHERE user_id = $1", caller)
        assert len(rows) == 1 and {start.treatment_plan_id for start in starts} == {rows[0]["id"]} != {plan_id}


async def test_mvp_193_a_second_taken_id_gives_the_caller_a_plan_of_their_own(pg_migrated, phi_codec) -> None:
    owner, caller = await _insert_user(pg_migrated.dsn_superuser), await _insert_user(pg_migrated.dsn_superuser)
    uow, server, plan_id = create_unit_of_work("postgres", codec=phi_codec), fakeredis.FakeServer(), uuid4()
    taken = {plan_id, uuid5(plan_id, str(caller))}
    with acting_as_user(str(owner)):
        for occupied in taken:
            await _worker(uow, server).start_session(owner, occupied, {})
    with acting_as_user(str(caller)):
        starts = [await _worker(uow, server).start_session(caller, plan_id, {}) for _ in range(2)]
    [row] = await pg_migrated.superuser_fetch("SELECT id FROM treatment_plans WHERE user_id = $1", caller)
    assert {start.treatment_plan_id for start in starts} == {row["id"]} and row["id"] not in taken


@pytest.mark.parametrize("call", ["save", "get"])
async def test_mvp_193_a_start_overtaken_by_the_erasure_leaves_no_session(pg_migrated, phi_codec, monkeypatch, call) -> None:
    """A session on the deleted plan could never be ended: its record would fail its foreign key on every try."""
    user, plan_id = await _insert_user(pg_migrated.dsn_superuser), uuid4()
    uow, server = create_unit_of_work("postgres", codec=phi_codec), fakeredis.FakeServer()
    worker = _worker(uow, server, erasable=True)
    with acting_as_user(str(user)):
        if call == "get":
            await _worker(uow, server).start_session(user, plan_id, {"diagnosis": "Insomnia"})
        real = getattr(uow.treatment_plans, call)

        async def _erased_meanwhile(arg):
            result = await real(arg)
            assert (await worker.erase_user_data(user)).complete
            return result

        with monkeypatch.context() as patch:
            patch.setattr(uow.treatment_plans, call, _erased_meanwhile)
            start = await worker.start_session(user, plan_id, {"diagnosis": "Insomnia"})
        assert (start.success, start.error_code) == (False, "TREATMENT_PLAN_NOT_FOUND")
        assert worker._session_manager.get_user_sessions(user) == [] == await worker._session_store.get_active_sessions(user)
        assert await uow.treatment_plans.get_by_user(user) == []
        await end_erasure_lock(user, worker)  # until then the user is refused (WS-15.13)
        again = await worker.start_session(user, plan_id, {})
        assert again.treatment_plan_id == plan_id
        assert (await worker.end_session(again.session_id, user)).success
    [record] = await pg_migrated.superuser_fetch("SELECT id FROM therapy_sessions WHERE user_id = $1", user)
    assert record["id"] == again.session_id
