"""MVP-318 / MVP-320: the number of a session comes from the real table under row level security, and the version of a
stored session does its work on a real Redis."""
from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from uuid import UUID, uuid4

import asyncpg
import pytest
import pytest_asyncio
import redis.asyncio

from services.therapy_service.src.domain.entities import (
    TherapySessionEntity,
    TreatmentPlanEntity,
)
from services.therapy_service.src.domain.models import SessionState
from services.therapy_service.src.domain.service import TherapyOrchestrator
from services.therapy_service.src.domain.session_manager import (
    SessionManager,
    SessionRemoved,
)
from services.therapy_service.src.domain.technique_selector import TechniqueSelector
from services.therapy_service.src.infrastructure.redis_session_repository import (
    RedisSessionRepository,
)
from services.therapy_service.src.infrastructure.repository import create_unit_of_work
from services.therapy_service.src.schemas import RiskLevel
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


@pytest_asyncio.fixture(loop_scope="session")
async def stores(redis_url) -> AsyncIterator[tuple[RedisSessionRepository, RedisSessionRepository]]:
    """The session stores of two workers, each with its own connections."""
    clients = [redis.asyncio.Redis.from_url(redis_url, decode_responses=True) for _ in range(2)]
    yield tuple(RedisSessionRepository(client=client) for client in clients)
    for client in clients:
        await client.aclose()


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


async def _records(uow, user: UUID, *numbers: int) -> UUID:
    """Records of ended sessions with these numbers, and the plan that they need."""
    plan = TreatmentPlanEntity(user_id=user, primary_diagnosis="unspecified")
    with acting_as_user(str(user)):
        await uow.treatment_plans.save(plan)
        for number in numbers:
            await uow.sessions.save(TherapySessionEntity(
                user_id=user, treatment_plan_id=plan.plan_id, session_number=number))
    return plan.plan_id


async def test_mvp_318_the_next_number_counts_the_users_own_records_only(pg_migrated, phi_codec) -> None:
    uow = create_unit_of_work("postgres", codec=phi_codec)
    user, other = [await _insert_user(pg_migrated.dsn_superuser) for _ in range(2)]
    with acting_as_user(str(user)):
        assert await uow.sessions.next_session_number(user) == 1
    await _records(uow, user, 5, 2)
    await _records(uow, other, 9)
    with acting_as_user(str(user)):
        assert await uow.sessions.next_session_number(user) == 6
        assert await uow.sessions.next_session_number(other) == 1  # row level security hides them
    with acting_as_user(str(other)):
        assert await uow.sessions.next_session_number(other) == 10


async def test_mvp_318_numbers_go_on_after_a_restart(pg_migrated, phi_codec, stores) -> None:
    """Each start and each end on a worker that has nothing in memory."""
    uow, user = create_unit_of_work("postgres", codec=phi_codec), await _insert_user(pg_migrated.dsn_superuser)
    plan_id = await _records(uow, user, 1, 2, 3)

    def _worker(store) -> TherapyOrchestrator:
        return TherapyOrchestrator(technique_selector=TechniqueSelector(), session_manager=SessionManager(),
                                   unit_of_work=uow, session_store=store)
    here, there = stores
    with acting_as_user(str(user)):
        for number in (4, 5):
            start = await _worker(here).start_session(user, plan_id, {})
            assert start.session_number == number and "first" not in start.initial_message.lower()
            assert (await _worker(there).end_session(start.session_id, user)).session_number == number
        live = await _worker(here).start_session(user, plan_id, {})
        assert (live.session_number, await uow.sessions.next_session_number(user)) == (6, 6)
        assert (await _worker(there).start_session(user, plan_id, {})).session_number == 7
    rows = await pg_migrated.superuser_fetch(
        "SELECT session_number FROM therapy_sessions WHERE user_id = $1 ORDER BY 1", user)
    assert [row["session_number"] for row in rows] == [1, 2, 3, 4, 5]


@pytest.mark.parametrize("counter", ["kept", "lost"])
async def test_mvp_318_a_risk_that_is_handed_on_does_not_repeat_a_recorded_number(
        pg_migrated, phi_codec, stores, counter) -> None:
    """Another worker has started and ended a session while the one at risk was open."""
    uow, user = create_unit_of_work("postgres", codec=phi_codec), await _insert_user(pg_migrated.dsn_superuser)
    plan_id = await _records(uow, user, 5)
    here, there = (TherapyOrchestrator(technique_selector=TechniqueSelector(), session_manager=SessionManager(),
                                       unit_of_work=uow, session_store=store) for store in stores)
    with acting_as_user(str(user)):
        first = await here.start_session(user, plan_id, {})
        assert (first.session_number, await stores[1].get_session_count(user)) == (6, 6)
        second = await there.start_session(user, plan_id, {})
        await there.end_session(second.session_id, user)
        if counter == "lost":
            await stores[1]._client.delete(stores[1]._user_count_key(user))
        session = here._session_manager.get_session(first.session_id)
        session.current_risk = RiskLevel.ELEVATED
        await here._hand_on_risk(session)
        await here.end_session(first.session_id, user)
        third = await here.start_session(user, plan_id, {})
        assert (await stores[1].get_session(third.session_id)).current_risk == RiskLevel.ELEVATED
        assert await stores[1].get_session_count(user) == 8
        await here.end_session(third.session_id, user)
    rows = await pg_migrated.superuser_fetch(
        "SELECT session_number FROM therapy_sessions WHERE user_id = $1 ORDER BY 1", user)
    assert [row["session_number"] for row in rows] == [5, 6, 7, 8]


async def test_mvp_320_a_version_tells_whose_write_was_the_last_on_a_real_redis(stores) -> None:
    store, other = stores
    session = SessionState(user_id=uuid4(), treatment_plan_id=uuid4())
    await store.save_session_cas_merge(session)
    keys = store._session_key(session.session_id), store._version_key(session.session_id)
    assert await store.is_current(session) is True and await other.get_session_version(session.session_id) == 1
    assert abs(await store._client.pttl(keys[0]) - await store._client.pttl(keys[1])) < 1000

    turn = await other.get_session(session.session_id)
    assert await other.is_current(turn) is True
    turn.current_risk = RiskLevel.CRITICAL
    await other.save_session_cas_merge(turn)
    assert (await store.is_current(session), await other.is_current(turn)) == (False, True)

    await other._client.delete(*keys)  # Redis loses it, and a worker writes it again with the version of the other copy
    turn.version = 0
    await other.save_session_cas_merge(turn)
    assert await store.get_session_version(session.session_id) == session.version == 1
    assert await store.is_current(session) is False
    await store.save_session_cas_merge(session)
    assert session.current_risk == RiskLevel.CRITICAL and await store.is_current(session) is True

    await other.remove_session(session.session_id)
    assert await store._client.exists(*keys) == 0 and await store.is_current(session) is False
    with pytest.raises(SessionRemoved):
        await store.save_session_cas_merge(session)
