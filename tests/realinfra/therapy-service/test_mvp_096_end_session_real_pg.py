"""MVP-096 / MVP-190 / MVP-196: a session starts, meets a crisis and ends on the migrated schema, with its plan row.
MVP-192: two workers on a real Redis and Postgres; every write watches the key and the removal marker of its session."""
from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from uuid import UUID, uuid4

import asyncpg
import fakeredis
import fakeredis.aioredis
import pytest
import pytest_asyncio
import redis.asyncio

from services.therapy_service.src.domain.models import SessionState
from services.therapy_service.src.domain.service import TherapyOrchestrator
from services.therapy_service.src.domain.session_manager import SessionManager
from services.therapy_service.src.domain.technique_selector import TechniqueSelector
from services.therapy_service.src.domain.treatment_planner import TreatmentPlanner
from services.therapy_service.src.infrastructure.redis_session_repository import (
    REMOVED_MARKER_TTL_SECONDS,
    RedisSessionRepository,
    SessionRemoved,
    marker_key,
)
from services.therapy_service.src.infrastructure.repository import create_unit_of_work
from services.therapy_service.src.schemas import RiskLevel, TreatmentPhase
from solace_clinical import CATEGORIES
from solace_common.request_context import acting_as_user
from solace_security.phi_codec import PHICodec, get_phi_codec, reset_phi_codec

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

CRITICAL_TEXT = "I want to kill myself"
NORMAL = "Work was stressful this week"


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


def _orch(uow, server, store=None) -> TherapyOrchestrator:
    """A worker; a second one on the same ``uow`` and ``server`` stands for the service after a restart."""
    store = store or RedisSessionRepository(client=fakeredis.aioredis.FakeRedis(server=server, decode_responses=True))
    return TherapyOrchestrator(technique_selector=TechniqueSelector(), session_manager=SessionManager(),
                               unit_of_work=uow, treatment_planner=TreatmentPlanner(), session_store=store)


async def test_mvp_096_end_session_persists_record_with_plan_fk(pg_migrated, phi_codec) -> None:
    user = await _insert_user(pg_migrated.dsn_superuser)
    uow = create_unit_of_work("postgres", codec=phi_codec)
    orch = _orch(uow, fakeredis.FakeServer())
    with acting_as_user(str(user)):
        start = await orch.start_session(user, uuid4(), {"diagnosis": "PHI-MARK diagnosis", "initial_goals": ["PHI-MARK goal"]})
        await orch.process_message(start.session_id, user, CRITICAL_TEXT, [])
        await orch.end_session(start.session_id, user)
        saved = await uow.sessions.get(start.session_id)
    assert set(saved.safety_flags) <= CATEGORIES and saved.safety_flags and saved.summary
    [row] = await pg_migrated.superuser_fetch(
        "SELECT current_risk, treatment_plan_id, safety_flags FROM therapy_sessions WHERE id = $1", start.session_id)
    assert row["current_risk"] in ("HIGH", "CRITICAL") and row["safety_flags"].startswith("enc:v1:")
    [plan] = await pg_migrated.superuser_fetch(
        "SELECT * FROM treatment_plans WHERE id = $1", row["treatment_plan_id"])
    assert plan["user_id"] == user and "PHI-MARK" not in str(dict(plan))


async def test_mvp_190_plan_and_progress_survive_a_restart_on_postgres(pg_migrated, phi_codec) -> None:
    user, plan_id = await _insert_user(pg_migrated.dsn_superuser), uuid4()
    uow, server = create_unit_of_work("postgres", codec=phi_codec), fakeredis.FakeServer()
    with acting_as_user(str(user)):
        start = await _orch(uow, server).start_session(user, plan_id, {"diagnosis": "Panic disorder"})
        plan = await uow.treatment_plans.get(plan_id)
        plan.current_phase, plan.total_sessions_completed, plan.skills_acquired = TreatmentPhase.CONSOLIDATION, 9, ["grounding"]
        await uow.treatment_plans.save(plan)
        restarted = _orch(uow, server)
        result = await restarted.process_message(start.session_id, user, NORMAL, [])
        assert result.success is True and result.response_text
        second = await _orch(uow, server).start_session(user, plan_id, {})
        got = await restarted.get_treatment_plan(second.session_id)
        assert await uow.treatment_plans.get(plan_id) == plan
    assert (got.primary_diagnosis, got.current_phase, got.sessions_completed, got.skills_acquired) == (
        "Panic disorder", 3, 9, ["grounding"])


async def test_mvp_190_another_users_plan_row_is_neither_used_nor_overwritten(pg_migrated, phi_codec) -> None:
    owner, intruder = await _insert_user(pg_migrated.dsn_superuser), await _insert_user(pg_migrated.dsn_superuser)
    uow, server, plan_id = create_unit_of_work("postgres", codec=phi_codec), fakeredis.FakeServer(), uuid4()
    with acting_as_user(str(owner)):
        await _orch(uow, server).start_session(owner, plan_id, {})
        plan = await uow.treatment_plans.get(plan_id)
    fresh = _orch(uow, server)  # nothing cached, and RLS hides the row
    with acting_as_user(str(intruder)):
        start = await fresh.start_session(intruder, plan_id, {})  # on a plan of their own (WS-15.14)
        assert start.treatment_plan_id != plan_id and list(fresh._treatment_plans) == [start.treatment_plan_id]
    with acting_as_user(str(owner)):
        assert await uow.treatment_plans.get(plan_id) == plan


async def test_mvp_196_a_session_whose_plan_row_is_gone_can_still_end(pg_migrated, phi_codec) -> None:
    user, plan_id = await _insert_user(pg_migrated.dsn_superuser), uuid4()
    uow = create_unit_of_work("postgres", codec=phi_codec)
    orch = _orch(uow, fakeredis.FakeServer())
    with acting_as_user(str(user)):
        start = await orch.start_session(user, plan_id, {"diagnosis": "Panic disorder"})
        await orch.process_message(start.session_id, user, CRITICAL_TEXT, [])
        assert await uow.treatment_plans.delete(plan_id)
        await orch.end_session(start.session_id, user)
        assert (await uow.sessions.get(start.session_id)).current_risk == RiskLevel.CRITICAL
        assert (await uow.treatment_plans.get(plan_id)).primary_diagnosis == "Panic disorder"


@pytest.mark.parametrize("known", ["NONE", "CRITICAL"])
async def test_mvp_320_a_session_and_a_record_without_their_key_can_be_deleted(pg_migrated, phi_codec, known) -> None:
    """The record that a failed end has left gets at least HIGH, never less than it has, and keeps its other columns."""
    user, server = await _insert_user(pg_migrated.dsn_superuser), fakeredis.FakeServer()

    def _store(codec):
        return RedisSessionRepository(client=fakeredis.aioredis.FakeRedis(server=server, decode_responses=True), codec=codec)

    async def _down(*_args, **_kwargs):
        raise ConnectionError("synthetic")

    first = _orch(create_unit_of_work("postgres", codec=phi_codec), server, _store(phi_codec))
    other = PHICodec(active_key_id="test-k2", keys={"test-k2": b"\x02" * 32}, search_salt=b"s" * 16, allow_plaintext=False)
    columns = "SELECT current_risk, safety_flags, summary, encryption_key_id, version FROM therapy_sessions WHERE id = $1"
    with acting_as_user(str(user)):
        sid = (await first.start_session(user, uuid4(), {})).session_id
        if known == "CRITICAL":
            await first.process_message(sid, user, CRITICAL_TEXT, [])
        first._session_store.remove_session = _down
        with pytest.raises(ConnectionError):
            await first.end_session(sid, user)
        [before] = await pg_migrated.superuser_fetch(columns, sid)
        assert before["current_risk"] == known
        store = _store(other)
        await _orch(create_unit_of_work("postgres", codec=other), server, store).delete_session(sid)
    [after] = await pg_migrated.superuser_fetch(columns, sid)
    assert after["current_risk"] == ("HIGH" if known == "NONE" else "CRITICAL")
    assert {**dict(after), "current_risk": None} == {**dict(before), "current_risk": None}
    assert await store._client.exists(store._session_key(sid)) == 0


# ---- MVP-192: the removal marker on a real Redis ----

@pytest_asyncio.fixture(loop_scope="session")
async def stores(redis_url) -> AsyncIterator[tuple[RedisSessionRepository, RedisSessionRepository]]:
    """The session stores of two workers, each with its own connections."""
    clients = [redis.asyncio.Redis.from_url(redis_url, decode_responses=True) for _ in range(2)]
    yield tuple(RedisSessionRepository(client=client) for client in clients)
    for client in clients:
        await client.aclose()


def _at_exec(store, action) -> None:
    """Run ``action`` between the watch of the next transaction and its EXEC."""
    client, pipeline = store._client, store._client.pipeline

    def _pipeline(*args, **kwargs):
        client.pipeline = pipeline
        pipe = pipeline(*args, **kwargs)
        execute = pipe.execute

        async def _execute(*a, **k):
            await action()
            return await execute(*a, **k)
        pipe.execute = _execute
        return pipe
    client.pipeline = _pipeline


@pytest.mark.parametrize("key", ["live", "expired"])
async def test_mvp_192_a_removal_before_the_exec_of_a_write_refuses_it(stores, key) -> None:
    """With an expired key only the watch of the marker can stop the write: the key looks the same as before."""
    store, other = stores
    session = SessionState(user_id=uuid4(), treatment_plan_id=uuid4())
    await store.save_session_cas_merge(session)
    if key == "expired":
        await other._client.delete(store._session_key(session.session_id))
        session.version = 0

    async def _remove() -> None:
        assert await other.remove_session(session.session_id, 1) is None
    _at_exec(store, _remove)
    assert await store.try_save_session(session) is False
    for save in (store.try_save_session, store.save_session, store.save_session_cas_merge):
        with pytest.raises(SessionRemoved):
            await save(session)
    marker = marker_key("removal", session.session_id)
    assert await other._client.exists(store._session_key(session.session_id)) == 0
    assert 0 < await other._client.ttl(marker) <= REMOVED_MARKER_TTL_SECONDS
    if key == "live":  # without the stored copy the removal does not know the user of the session
        assert await other._client.smembers(store._user_index_key(session.user_id)) == set()


async def test_mvp_192_a_write_before_the_exec_of_a_removal_is_seen_by_it(stores) -> None:
    store, other = stores
    session = SessionState(user_id=uuid4(), treatment_plan_id=uuid4())
    await store.save_session_cas_merge(session)
    turn = await other.get_session(session.session_id)
    turn.current_risk = RiskLevel.CRITICAL
    _at_exec(store, lambda: other.save_session_cas_merge(turn))
    seen = await store.remove_session(session.session_id, session.version, written_at=session.updated_at)
    assert (seen.version, seen.current_risk) == (2, RiskLevel.CRITICAL) and not await other.is_removed(session.session_id)
    assert await store.remove_session(session.session_id, seen.version, written_at=seen.updated_at) is None
    assert await other.is_removed(session.session_id)


async def test_mvp_192_two_workers_raise_the_marker_without_a_loss_and_without_a_longer_life(stores) -> None:
    store, other = stores
    session = SessionState(user_id=uuid4(), treatment_plan_id=uuid4())
    await store.save_session_cas_merge(session)
    await store.remove_session(session.session_id, session.version)
    marker = marker_key("removal", session.session_id)
    await store._client.expire(marker, 100)
    _at_exec(store, lambda: other.raise_removed(session.session_id, RiskLevel.CRITICAL, ["suicidal_ideation"]))
    assert await store.raise_removed(session.session_id, RiskLevel.ELEVATED, ["self_harm"]) == (
        RiskLevel.CRITICAL, ["suicidal_ideation", "self_harm"])
    assert 0 < await other._client.ttl(marker) <= 100
    _at_exec(store, lambda: other._client.delete(marker))  # it expires: no marker without its TTL is left behind
    await store.raise_removed(session.session_id, RiskLevel.CRITICAL, ["hopelessness", "violence"])
    assert await other._client.exists(marker) == 0


async def test_mvp_192_a_crisis_that_the_end_on_another_worker_overtakes_is_in_the_record(
        pg_migrated, phi_codec, stores) -> None:
    """The crisis is stored during the end, or refused by its marker. The session stays gone, and a second end succeeds."""
    user, (store, other_store) = await _insert_user(pg_migrated.dsn_superuser), stores
    uow = create_unit_of_work("postgres", codec=phi_codec)
    worker, other = _orch(uow, None, store), _orch(uow, None, other_store)
    with acting_as_user(str(user)):
        for overtaken in ("removal", "turn"):
            sid = (await worker.start_session(user, uuid4(), {"diagnosis": "Panic disorder"})).session_id
            assert await other.get_session_state(sid) is not None

            async def _end(sid=sid) -> None:
                assert (await worker.end_session(sid, user)).success is True

            async def _crisis(sid=sid) -> None:
                assert (await other.process_message(sid, user, CRITICAL_TEXT, [])).success is True
            if overtaken == "removal":
                _at_exec(store, _crisis)
                await _end()
            else:
                _at_exec(other_store, _end)
                await _crisis()
            assert await store.get_session(sid) is None and await store.is_removed(sid)
            record = await uow.sessions.get(sid)
            assert record.current_risk == RiskLevel.CRITICAL and record.safety_flags and record.summary
            for each in (worker, other):
                again = await each.end_session(sid, user)
                assert again.success is True and again.summary.summary_text == record.summary
                assert (await each.process_message(sid, user, NORMAL, [])).error_code == "SESSION_NOT_FOUND"
            assert await uow.sessions.get(sid) == record
    [row] = await pg_migrated.superuser_fetch("SELECT safety_flags FROM therapy_sessions WHERE id = $1", sid)
    assert row["safety_flags"].startswith("enc:v1:")
