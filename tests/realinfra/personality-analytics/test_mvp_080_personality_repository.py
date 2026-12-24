"""MVP-080 on the migrated schema as solace_app under RLS (WS-18.4)."""
from __future__ import annotations

import asyncio
from dataclasses import replace
from decimal import Decimal
from types import SimpleNamespace
from uuid import UUID, uuid4

import asyncpg
import pytest

from services.personality_service.src import main as personality_main
from services.personality_service.src.domain.entities import PersonalityProfile as EntityProfile
from services.personality_service.src.domain.entities import TraitAssessment
from services.personality_service.src.domain.errors import ProfileVersionConflictError
from services.personality_service.src.domain.value_objects import CommunicationStyle, OceanScores
from services.personality_service.src.infrastructure.postgres_repository import (
    PostgresPersonalityRepository,
)
from services.personality_service.src.schemas import DetectPersonalityRequest
from solace_common.request_context import acting_as_user
from solace_security.phi_codec import PHIDecryptError

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]
LONG_TEXT = ("I keep a careful plan for every week and I like to finish my work early so that I can "
             "relax with friends and talk about the new ideas we discovered together")
COUNT = "SELECT count(*) FROM personality_profiles WHERE user_id = $1"


def _scores(openness: str) -> OceanScores:
    return OceanScores(openness=Decimal(openness), conscientiousness=Decimal("0.6"), extraversion=Decimal("0.5"),
                       agreeableness=Decimal("0.8"), neuroticism=Decimal("0.4"))


def _history(user_id: UUID) -> list[TraitAssessment]:
    """Three different assessments, in no order of score, so that a lost, moved or repeated one shows."""
    return [TraitAssessment(user_id=user_id, ocean_scores=_scores(openness), evidence=[marker])
            for openness, marker in (("0.45", "synthetic-1"), ("0.9", "synthetic-2"), ("0.7125", "synthetic-3"))]


def _full_profile(user_id: UUID) -> EntityProfile:
    scores = _scores("0.7125")
    return EntityProfile(
        user_id=user_id, ocean_scores=scores, communication_style=CommunicationStyle.from_ocean(scores),
        assessment_count=3, stability_score=Decimal("0.3"), version=2,
        assessment_history=_history(user_id))


async def test_mvp_080_profile_round_trips_as_ciphertext(cpm_default, seed_users, phi_codec, superuser_conn) -> None:
    (user_id,) = await seed_users(1)
    repo = PostgresPersonalityRepository(codec=phi_codec)
    with acting_as_user(str(user_id)):
        await repo.save_profile(EntityProfile(user_id=user_id, ocean_scores=OceanScores.neutral(), assessment_count=1))
        await repo.save_profile(EntityProfile(user_id=user_id, ocean_scores=OceanScores.neutral(), assessment_count=2,
                                              version=2))
        loaded = await repo.get_profile_by_user(user_id)
    assert loaded is not None and loaded.assessment_count == 2
    assert loaded.ocean_scores.openness == OceanScores.neutral().openness
    rows = await superuser_conn.fetch(
        "SELECT ocean_scores::text AS o, assessment_history::text AS h, encryption_key_id "
        "FROM personality_profiles WHERE user_id = $1", user_id)
    assert len(rows) == 1
    assert rows[0]["o"].startswith('"enc:v1:') and rows[0]["h"].startswith('"enc:v1:')
    assert rows[0]["encryption_key_id"] == phi_codec.active_key_id


async def test_mvp_080_every_field_survives_the_database_and_the_first_id_stays(
        cpm_default, seed_users, phi_codec) -> None:
    (user_id,) = await seed_users(1)
    repo = PostgresPersonalityRepository(codec=phi_codec)
    first = _full_profile(user_id)
    second = replace(_full_profile(user_id), version=first.version + 1)
    with acting_as_user(user_id):
        await repo.save_profile(first)
        assert await repo.get_profile_by_user(user_id) == first
        await repo.save_profile(second)
        loaded = await repo.get_profile_by_user(user_id)
        assert await repo.get_profile(first.profile_id) == loaded
        assert await repo.get_profile(second.profile_id) is None
    assert (loaded.profile_id, loaded.created_at) == (first.profile_id, first.created_at)
    assert loaded.updated_at == second.updated_at
    assert loaded.assessment_history == second.assessment_history


async def test_mvp_080_parallel_first_saves_of_one_profile_all_succeed(
        cpm_default, seed_users, phi_codec, superuser_conn) -> None:
    """They share the profile id, so the primary key conflicts too, not only the user."""
    user_ids = await seed_users(300)
    repo = PostgresPersonalityRepository(codec=phi_codec)

    async def _save(profile: EntityProfile) -> None:
        """As the service does: a save that comes second starts again from the stored version (MVP-172)."""
        for _ in range(4):
            try:
                return await repo.save_profile(profile)
            except ProfileVersionConflictError:
                stored = await repo.get_profile_by_user(profile.user_id)
                profile = replace(profile, version=stored.version + 1)
        return await repo.save_profile(profile)  # the fifth and last attempt: its refusal is the outcome

    async def _save_in_parallel(user_id: UUID) -> list[BaseException | None]:
        profile = EntityProfile(user_id=user_id, ocean_scores=OceanScores.neutral(), assessment_count=1)
        with acting_as_user(user_id):
            return await asyncio.gather(*(_save(profile) for _ in range(4)), return_exceptions=True)

    outcomes = [outcome for user_id in user_ids for outcome in await _save_in_parallel(user_id)]
    assert len(outcomes) == 1200
    assert [f"{type(o).__name__}: {o}" for o in outcomes if o is not None] == []
    assert await superuser_conn.fetchval(
        "SELECT count(*) FROM personality_profiles WHERE user_id = ANY($1::uuid[])", user_ids) == 300


async def test_mvp_080_rls_hides_another_users_profile(cpm_default, seed_users, phi_codec) -> None:
    owner, intruder = await seed_users(2)
    repo = PostgresPersonalityRepository(codec=phi_codec)
    with acting_as_user(str(owner)):
        await repo.save_profile(EntityProfile(user_id=owner, ocean_scores=OceanScores.neutral()))
    with acting_as_user(str(intruder)):
        assert await repo.get_profile_by_user(owner) is None


@pytest.mark.parametrize("acting", ["intruder", "nobody"])
async def test_mvp_080_only_the_owner_can_write_a_profile(
        cpm_default, seed_users, phi_codec, superuser_conn, acting) -> None:
    owner, intruder = await seed_users(2)
    repo = PostgresPersonalityRepository(codec=phi_codec)
    with acting_as_user(owner):
        await repo.save_profile(_full_profile(owner))
    with acting_as_user(intruder if acting == "intruder" else None):
        with pytest.raises(asyncpg.InsufficientPrivilegeError):
            await repo.save_profile(EntityProfile(user_id=owner, assessment_count=99))
    assert await superuser_conn.fetchval(
        "SELECT assessment_count FROM personality_profiles WHERE user_id = $1", owner) == 3


async def test_mvp_080_ciphertext_moved_from_another_user_is_refused(
        cpm_default, seed_users, phi_codec, superuser_conn) -> None:
    source, target = await seed_users(2)
    repo = PostgresPersonalityRepository(codec=phi_codec)
    for user_id in (source, target):
        with acting_as_user(user_id):
            await repo.save_profile(_full_profile(user_id))
    await superuser_conn.execute(
        "UPDATE personality_profiles SET ocean_scores = (SELECT ocean_scores FROM personality_profiles "
        "WHERE user_id = $1) WHERE user_id = $2", source, target)
    with acting_as_user(target), pytest.raises(PHIDecryptError):
        await repo.get_profile_by_user(target)


async def test_mvp_080_erase_removes_the_profile_and_leaves_the_other_user(
        cpm_default, seed_users, phi_codec, superuser_conn) -> None:
    erased, other = await seed_users(2)
    repo = PostgresPersonalityRepository(codec=phi_codec)
    for user_id in (erased, other):
        with acting_as_user(user_id):
            await repo.save_profile(_full_profile(user_id))
    kept = await superuser_conn.fetchrow("SELECT * FROM personality_profiles WHERE user_id = $1", other)
    with acting_as_user(erased):
        assert await repo.delete_user_data(erased) == 1
        assert await repo.get_profile_by_user(erased) is None
        with pytest.raises(PermissionError):  # "0 deleted" would look like a finished erasure (MVP-172)
            await repo.delete_user_data(other)
    assert await superuser_conn.fetchval(COUNT, erased) == 0
    assert await superuser_conn.fetchrow("SELECT * FROM personality_profiles WHERE user_id = $1", other) == kept


async def test_mvp_080_a_failed_erase_deletes_nothing(cpm_default, seed_users, phi_codec, superuser_conn) -> None:
    """The three deletes are one transaction: the snapshot goes only if the profile goes."""
    (user_id,) = await seed_users(1)
    repo = PostgresPersonalityRepository(codec=phi_codec)
    profile = _full_profile(user_id)
    with acting_as_user(user_id):
        await repo.save_profile(profile)
    await superuser_conn.execute(
        "INSERT INTO profile_snapshots (id, user_id, created_at, updated_at, encryption_key_id, profile_id, "
        "captured_at, reason) VALUES ($1, $2, now(), now(), 'test-k1', $3, now(), 'synthetic')",
        uuid4(), user_id, profile.profile_id)
    repo._assessments_table = "public.no_such_table"
    with acting_as_user(user_id), pytest.raises(asyncpg.UndefinedTableError):
        await repo.delete_user_data(user_id)
    assert await superuser_conn.fetchval("SELECT count(*) FROM profile_snapshots WHERE user_id = $1", user_id) == 1
    assert await superuser_conn.fetchval(COUNT, user_id) == 1


async def test_mvp_080_detect_persists_through_the_composition_seam(cpm_default, seed_users, phi_codec,
                                                                    superuser_conn) -> None:
    (user_id,) = await seed_users(1)
    runtime = SimpleNamespace(pg_pool=object(), phi_codec=phi_codec, redis=None, event_plane=None)
    orchestrator = personality_main.build_personality_orchestrator(runtime, personality_main.SETTINGS, llm_client=None)
    await orchestrator.initialize()
    with acting_as_user(str(user_id)):
        await orchestrator.detect_personality(DetectPersonalityRequest(user_id=user_id, text=LONG_TEXT))
    assert await superuser_conn.fetchval("SELECT count(*) FROM personality_profiles WHERE user_id = $1", user_id) == 1


async def test_mvp_080_a_second_process_reads_back_what_detect_stored(cpm_default, seed_users, phi_codec) -> None:
    """MVP-080 in one line: the profile outlives the process that detected it."""
    (user_id,) = await seed_users(1)
    runtime = SimpleNamespace(pg_pool=object(), phi_codec=phi_codec, redis=None, event_plane=None)

    async def _process():
        built = personality_main.build_personality_orchestrator(runtime, personality_main.SETTINGS, llm_client=None)
        await built.initialize()
        return built

    with acting_as_user(user_id):
        first = await _process()
        await first.detect_personality(DetectPersonalityRequest(user_id=user_id, text=LONG_TEXT))
        before = await first.get_profile(user_id)
        after = await (await _process()).get_profile(user_id)
    assert after is not None and after.assessment_count == 1
    assert after.ocean_scores.model_dump(exclude={"trait_scores"}) == before.ocean_scores.model_dump(exclude={"trait_scores"})
