"""MVP-172 on the migrated schema: erasure deletes, tombstones and blocks re-creation (WS-18.12)."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest

from services.personality_service.src import main as personality_main
from services.personality_service.src.domain.entities import PersonalityProfile as EntityProfile
from services.personality_service.src.domain.errors import (
    ProfileErasedError,
    ProfileVersionConflictError,
)
from services.personality_service.src.domain.value_objects import OceanScores
from services.personality_service.src.infrastructure.postgres_repository import (
    PostgresPersonalityRepository,
)
from services.personality_service.src.schemas import DetectPersonalityRequest
from solace_common.request_context import acting_as_user
from solace_infrastructure.database import ConnectionPoolManager

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]
LONG_TEXT = ("I keep a careful plan for every week and I like to finish my work early so that I can "
             "relax with friends and talk about the new ideas we discovered together")
COUNT = "SELECT count(*) FROM {table} WHERE user_id = $1"
ERASED_AT = "SELECT erased_at FROM personality_erasure_tombstones WHERE user_id = $1"


def _orchestrator(phi_codec):
    runtime = SimpleNamespace(pg_pool=object(), phi_codec=phi_codec, redis=None, event_plane=None)
    return personality_main.build_personality_orchestrator(runtime, personality_main.SETTINGS, llm_client=None)


def _entity(user_id: UUID, version: int) -> EntityProfile:
    return EntityProfile(user_id=user_id, ocean_scores=OceanScores.neutral(), assessment_count=version, version=version)


async def test_mvp_172_erasure_is_final_across_a_restart(cpm_default, seed_users, phi_codec, superuser_conn) -> None:
    target, other = await seed_users(2)
    orchestrator = _orchestrator(phi_codec)
    await orchestrator.initialize()
    for user_id in (target, other):
        with acting_as_user(str(user_id)):
            await orchestrator.detect_personality(DetectPersonalityRequest(user_id=user_id, text=LONG_TEXT))
    with acting_as_user(str(target)):
        report = await orchestrator.build_erasure().erase(str(target))
    assert report.complete is True and report.total_deleted == 1
    assert await superuser_conn.fetchval(COUNT.format(table="personality_profiles"), target) == 0
    assert await superuser_conn.fetchval(COUNT.format(table="personality_erasure_tombstones"), target) == 1
    assert await superuser_conn.fetchval(COUNT.format(table="personality_profiles"), other) == 1
    restarted = _orchestrator(phi_codec)
    await restarted.initialize()
    with acting_as_user(str(target)):
        with pytest.raises(ProfileErasedError):
            await restarted.detect_personality(DetectPersonalityRequest(user_id=target, text=LONG_TEXT))
    assert await superuser_conn.fetchval(COUNT.format(table="personality_profiles"), target) == 0


async def test_mvp_172_a_save_and_an_erase_at_the_same_time_never_leave_a_profile(
        cpm_default, seed_users, phi_codec, superuser_conn) -> None:
    """Two connections, as two processes would have. Every other round erases a user who already has a profile."""
    repo = PostgresPersonalityRepository(codec=phi_codec)
    user_ids = await seed_users(40)
    outcomes = []
    for number, user_id in enumerate(user_ids):
        with acting_as_user(user_id):
            if number % 2:
                await repo.save_profile(_entity(user_id, 1))
            calls = [repo.save_profile(_entity(user_id, 1 + number % 2)), repo.delete_user_data(user_id)]
            if number % 4 > 1:
                calls.reverse()
            outcomes += await asyncio.gather(*calls, return_exceptions=True)
    unexpected = [o for o in outcomes if isinstance(o, BaseException) and not isinstance(o, ProfileErasedError)]
    assert unexpected == []
    assert await superuser_conn.fetchval(
        "SELECT count(*) FROM personality_profiles WHERE user_id = ANY($1::uuid[])", user_ids) == 0
    assert await superuser_conn.fetchval(
        "SELECT count(*) FROM personality_erasure_tombstones WHERE user_id = ANY($1::uuid[])", user_ids) == 40


async def test_mvp_172_an_erase_waits_for_a_save_that_is_not_committed(
        cpm_default, seed_users, phi_codec, superuser_conn, monkeypatch) -> None:
    """The erase cannot see that row yet; without a common lock both commit and the profile is back."""
    (user_id,) = await seed_users(1)
    repo = PostgresPersonalityRepository(codec=phi_codec)
    stored, commit = asyncio.Event(), asyncio.Event()
    transaction = ConnectionPoolManager.transaction

    @asynccontextmanager
    async def _commits_later(*args, **kwargs):
        async with transaction(*args, **kwargs) as conn:
            yield conn
            stored.set()
            await commit.wait()

    with acting_as_user(user_id):
        with monkeypatch.context() as held:
            held.setattr(ConnectionPoolManager, "transaction", _commits_later)
            saving = asyncio.create_task(repo.save_profile(_entity(user_id, 1)))
            await asyncio.wait_for(stored.wait(), timeout=10)
        erasing = asyncio.create_task(repo.delete_user_data(user_id))
        await asyncio.wait({erasing}, timeout=0.5)
        waited = not erasing.done()
        commit.set()
        await saving
        assert await erasing == 1
    assert waited
    assert await superuser_conn.fetchval(COUNT.format(table="personality_profiles"), user_id) == 0


async def test_mvp_172_a_user_without_a_profile_is_tombstoned_and_a_repeat_keeps_the_first_time(
        cpm_default, seed_users, phi_codec, superuser_conn) -> None:
    (user_id,) = await seed_users(1)
    repo = PostgresPersonalityRepository(codec=phi_codec)
    with acting_as_user(user_id):
        assert await repo.delete_user_data(user_id) == 0
        first = await superuser_conn.fetchval(ERASED_AT, user_id)
        assert await repo.delete_user_data(user_id) == 0
        with pytest.raises(ProfileErasedError):
            await repo.save_profile(_entity(user_id, 1))
    assert first is not None and await superuser_conn.fetchval(ERASED_AT, user_id) == first


async def test_mvp_172_a_failed_erase_leaves_no_tombstone(cpm_default, seed_users, phi_codec, superuser_conn) -> None:
    """The tombstone commits with the deletes or not at all."""
    (user_id,) = await seed_users(1)
    repo = PostgresPersonalityRepository(codec=phi_codec)
    repo._tombstones_table = "public.no_such_table"
    with acting_as_user(user_id):
        await PostgresPersonalityRepository(codec=phi_codec).save_profile(_entity(user_id, 1))
        with pytest.raises(Exception, match="no_such_table"):
            await repo.delete_user_data(user_id)
    assert await superuser_conn.fetchval(COUNT.format(table="personality_profiles"), user_id) == 1
    assert await superuser_conn.fetchval(ERASED_AT, user_id) is None


async def test_mvp_172_every_table_of_the_user_is_emptied(cpm_default, seed_users, phi_codec, superuser_conn) -> None:
    (user_id,) = await seed_users(1)
    repo = PostgresPersonalityRepository(codec=phi_codec)
    profile = _entity(user_id, 1)
    with acting_as_user(user_id):
        await repo.save_profile(profile)
    await superuser_conn.execute(
        "INSERT INTO profile_snapshots (id, user_id, created_at, updated_at, encryption_key_id, profile_id, "
        "captured_at, reason) VALUES ($1, $2, now(), now(), 'test-k1', $3, now(), 'synthetic')",
        uuid4(), user_id, profile.profile_id)
    await superuser_conn.execute(
        "INSERT INTO trait_assessments (id, user_id, created_at, updated_at, encryption_key_id, profile_id, source) "
        "VALUES ($1, $2, now(), now(), 'test-k1', $3, 'text_analysis')", uuid4(), user_id, profile.profile_id)
    with acting_as_user(user_id):
        assert await repo.delete_user_data(user_id) == 3
    for table in ("profile_snapshots", "trait_assessments", "personality_profiles"):
        assert await superuser_conn.fetchval(COUNT.format(table=table), user_id) == 0, table


async def test_mvp_172_a_save_that_is_behind_the_stored_version_changes_nothing(
        cpm_default, seed_users, phi_codec, superuser_conn) -> None:
    (user_id,) = await seed_users(1)
    repo = PostgresPersonalityRepository(codec=phi_codec)
    with acting_as_user(user_id):
        for version in (2, 3):
            await repo.save_profile(_entity(user_id, version))
        for stale in (2, 3, 5):
            with pytest.raises(ProfileVersionConflictError):
                await repo.save_profile(_entity(user_id, stale))
    assert await superuser_conn.fetchval(
        "SELECT assessment_count FROM personality_profiles WHERE user_id = $1", user_id) == 3


async def test_mvp_172_parallel_detects_in_two_processes_all_count(
        cpm_default, seed_users, phi_codec, superuser_conn) -> None:
    user_ids = await seed_users(20)
    processes = [_orchestrator(phi_codec) for _ in range(2)]
    for process in processes:
        await process.initialize()

    async def _detect(process, user_id: UUID) -> None:
        with acting_as_user(user_id):
            await process.detect_personality(DetectPersonalityRequest(user_id=user_id, text=LONG_TEXT))

    for user_id in user_ids:
        await asyncio.gather(*(_detect(process, user_id) for process in processes))
    rows = await superuser_conn.fetch(
        "SELECT assessment_count FROM personality_profiles WHERE user_id = ANY($1::uuid[])", user_ids)
    assert [row["assessment_count"] for row in rows] == [2] * 20
