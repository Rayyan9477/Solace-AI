"""MVP-301 / MVP-307: bounded, expiring cache and honest aggregates (WS-18.16)."""
from __future__ import annotations

import gc
import json
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pytest
import yaml
from pydantic import ValidationError

from deploy.env.registry import load_registry
from services.personality_service.src.domain.entities import PersonalityProfile as EntityProfile
from services.personality_service.src.domain.service import (
    PersonalityOrchestrator,
    PersonalityProfile,
    PersonalityServiceSettings,
    ProfileStore,
)
from services.personality_service.src.domain.value_objects import OceanScores
from services.personality_service.src.schemas import (
    AssessmentSource,
    DetectPersonalityRequest,
    OceanScoresDTO,
    PersonalityTrait,
    TraitScoreDTO,
)
from services.personality_service.tests.fixtures import InMemoryPersonalityRepository

REPO = Path(__file__).resolve().parents[3]
BOUND_VARIABLE = "PERSONALITY_SERVICE_MAX_CACHED_PROFILES"
LONG_TEXT = ("I keep a careful plan for every week and I like to finish my work early so that I can "
             "relax with friends and talk about the new ideas we discovered together")


def _orch(repository=None, **settings) -> PersonalityOrchestrator:
    return PersonalityOrchestrator(
        settings=PersonalityServiceSettings(enable_llm_detection=False, **settings),
        llm_client=None, repository=repository)


def _scores(confidence: float = 0.5, markers: list[str] | None = None, **values) -> OceanScoresDTO:
    base = dict.fromkeys(("openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"), 0.5)
    base.update(values)
    trait_scores = [] if markers is None else [TraitScoreDTO(
        trait=PersonalityTrait.OPENNESS, value=base["openness"], confidence_lower=0.0, confidence_upper=1.0,
        evidence_markers=markers)]
    return OceanScoresDTO(**base, overall_confidence=confidence, trait_scores=trait_scores)


async def _save(store: ProfileStore):
    user_id = uuid4()
    async with store.user_lock(user_id):
        await store.save(PersonalityProfile(user_id=user_id))
    return user_id


# ------------------------------------------------------------------ MVP-301


async def test_mvp_301_cache_is_bounded_and_keeps_no_lock() -> None:
    store = ProfileStore(max_profiles=3)
    for _ in range(5):
        await _save(store)
    assert (store.count(), len(store._cache_timestamps), len(store._locks)) == (3, 3, 0)


async def test_mvp_301_the_least_recently_used_profile_goes_first() -> None:
    store = ProfileStore(max_profiles=3)
    first, second, third = [await _save(store) for _ in range(3)]
    assert store.get(first) is not None  # now the second is the longest unused
    fourth = await _save(store)
    assert [store.exists(u) for u in (first, second, third, fourth)] == [True, False, True, True]
    assert set(store._cache_timestamps) == {first, third, fourth}


async def test_mvp_301_saving_again_counts_as_use() -> None:
    store = ProfileStore(max_profiles=2)
    first, second = await _save(store), await _save(store)
    await store.save(PersonalityProfile(user_id=first))
    await _save(store)
    assert store.exists(first) and not store.exists(second)


async def test_mvp_301_reading_does_not_keep_an_old_copy_past_its_ttl() -> None:
    """The LRU order must not reorder the expiry order: an erasure elsewhere relies on the TTL."""
    now = [1000.0]
    store = ProfileStore(max_profiles=10, ttl_seconds=60, clock=lambda: now[0])
    old = await _save(store)
    now[0] += 30
    young = await _save(store)
    assert store.get(old) is not None
    now[0] += 31
    assert store.get(young) is not None and not store.exists(old)


async def test_mvp_301_an_expired_profile_goes_before_a_live_one_is_evicted() -> None:
    now = [1000.0]
    store = ProfileStore(max_profiles=2, ttl_seconds=60, clock=lambda: now[0])
    expired = await _save(store)
    now[0] += 30
    live = await _save(store)
    assert store.get(expired) is not None  # the live one is now the longest unused
    now[0] += 31
    newest = await _save(store)
    assert [store.exists(u) for u in (expired, live, newest)] == [False, True, True]


async def test_mvp_301_entries_expire_after_the_ttl() -> None:
    now = [1000.0]
    store = ProfileStore(max_profiles=10, ttl_seconds=60, clock=lambda: now[0])
    profile = PersonalityProfile(user_id=uuid4())
    await store.save(profile)
    now[0] += 61
    assert store.get(profile.user_id) is None


def test_mvp_301_settings_drive_the_cache() -> None:
    orch = _orch(InMemoryPersonalityRepository(), max_cached_profiles=50, profile_cache_ttl_seconds=120)
    assert (orch._profile_store._max_profiles, orch._profile_store._ttl_seconds) == (50, 120)


def test_mvp_301_without_a_repository_the_only_copy_is_bounded_but_does_not_expire() -> None:
    orch = _orch(None, max_cached_profiles=7)
    assert (orch._profile_store._max_profiles, orch._profile_store._ttl_seconds) == (7, None)


def test_mvp_301_the_environment_sets_the_bound(monkeypatch) -> None:
    monkeypatch.delenv("PERSONALITY_SERVICE_MAX_CACHED_PROFILES", raising=False)
    assert PersonalityServiceSettings().max_cached_profiles == 300
    monkeypatch.setenv("PERSONALITY_SERVICE_MAX_CACHED_PROFILES", "25")
    assert PersonalityServiceSettings().max_cached_profiles == 25
    monkeypatch.setenv("PERSONALITY_SERVICE_MAX_CACHED_PROFILES", "0")
    with pytest.raises(ValidationError):
        PersonalityServiceSettings()


class _ComposeLoader(yaml.SafeLoader):
    """SafeLoader that reads compose's own tags (!reset, !override) as plain nodes."""


def _tagged(loader, suffix, node):
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node, deep=True)
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    return loader.construct_scalar(node)


_ComposeLoader.add_multi_constructor("!", _tagged)


def _compose_service(file_name: str) -> dict:
    text = (REPO / file_name).read_text(encoding="utf-8")
    return yaml.load(text, Loader=_ComposeLoader)["services"]["personality-service"]  # noqa: S506  a SafeLoader


def _bytes_per_full_profile(profiles: int = 5) -> float:
    """The Python memory of one cached profile with a full history, read from its stored JSON."""
    orch = _orch()
    profile = PersonalityProfile(user_id=uuid4())
    for number in range(orch._settings.max_profile_history):
        value = 0.4 + number / 1000
        orch._update_profile_with_assessment(profile, OceanScoresDTO(
            **{trait.value: value for trait in PersonalityTrait}, trait_scores=[
                TraitScoreDTO(trait=trait, value=value, confidence_lower=value - 0.1, confidence_upper=value + 0.1,
                              evidence_markers=[f"a {trait.value} marker, assessment {number}, {n}" for n in range(3)])
                for trait in PersonalityTrait]))
    stored = json.dumps(orch._profile_to_entity(profile).to_dict(), default=str)
    gc.collect()
    tracemalloc.start()
    try:
        cached = [orch._entity_to_profile(EntityProfile.from_dict(json.loads(stored))) for _ in range(profiles)]
        gc.collect()
        used = tracemalloc.get_traced_memory()[0]
    finally:
        tracemalloc.stop()
    assert all(len(p.assessment_history) == orch._settings.max_profile_history for p in cached)
    return used / profiles


def test_mvp_301_a_full_cache_fits_in_a_quarter_of_the_container(monkeypatch) -> None:
    """The bound counts profiles, so it protects the process only if that many of the largest ones fit.

    The rest of the container's limit is for the RoBERTa model and the process itself.
    """
    monkeypatch.delenv(BOUND_VARIABLE, raising=False)
    limit = _compose_service("docker-compose.prod.yml")["deploy"]["resources"]["limits"]["memory"]
    assert limit.endswith("G")
    budget = float(limit.removesuffix("G")) * 1024**3 / 4
    per_profile = _bytes_per_full_profile()
    assert per_profile > 100_000  # the measurement saw the history
    row = next(v for v in load_registry() if v.name == BOUND_VARIABLE)
    bounds = {"settings": PersonalityServiceSettings().max_cached_profiles, "strict": int(row.strict_default)}
    assert {name: bound for name, bound in bounds.items() if bound * per_profile > budget} == {}


def test_mvp_301_every_default_of_the_bound_is_the_same(monkeypatch) -> None:
    monkeypatch.delenv(BOUND_VARIABLE, raising=False)
    bound = PersonalityServiceSettings().max_cached_profiles
    row = next(v for v in load_registry() if v.name == BOUND_VARIABLE)
    assert ProfileStore()._max_profiles == bound
    assert (row.dev_default, row.strict_default) == (str(bound), str(bound))
    assert _compose_service("docker-compose.yml")["environment"][BOUND_VARIABLE] == f"${{{BOUND_VARIABLE}:-{bound}}}"
    assert f"{BOUND_VARIABLE}={bound}" in (REPO / ".env.example").read_text(encoding="utf-8").splitlines()


async def test_mvp_301_an_evicted_profile_is_loaded_from_the_repository_again() -> None:
    orch = _orch(InMemoryPersonalityRepository(), max_cached_profiles=1)
    first, second = uuid4(), uuid4()
    for user_id in (first, second):
        await orch.update_profile_from_scores(user_id, _scores(), AssessmentSource.LIWC_FEATURES)
    assert not orch._profile_store.exists(first)
    assert (await orch.get_profile(first)).assessment_count == 1
    assert orch._profile_store.count() == 1


# ------------------------------------------------------------------ MVP-307


async def test_mvp_307_aggregate_keeps_per_trait_scores() -> None:
    orch = _orch()
    user_id = uuid4()
    for _ in range(2):
        await orch.detect_personality(DetectPersonalityRequest(user_id=user_id, text=LONG_TEXT))
    trait_scores = orch._profile_store.get(user_id).ocean_scores.trait_scores
    assert len(trait_scores) == 5 and {t.sample_count for t in trait_scores} == {2}


def test_mvp_307_trait_scores_carry_the_aggregate_values_bounds_and_markers() -> None:
    new = _scores(confidence=0.8, markers=["new-a", "new-b"], openness=1.0, neuroticism=0.0)
    current = _scores(confidence=0.4, markers=["new-a", "old-a", "old-b"], openness=1.0, neuroticism=0.0)
    result = _orch()._aggregate_scores(current, new, sample_count=4)
    by_trait = {t.trait: t for t in result.trait_scores}
    assert set(by_trait) == set(PersonalityTrait) and len(result.trait_scores) == 5
    margin = 0.15 * (1 - result.overall_confidence)
    for trait, score in by_trait.items():
        assert score.value == result.get_trait(trait) and score.sample_count == 4
        assert score.confidence_lower == pytest.approx(max(0.0, score.value - margin))
        assert score.confidence_upper == pytest.approx(min(1.0, score.value + margin))
    assert by_trait[PersonalityTrait.OPENNESS].evidence_markers == ["new-a", "new-b", "old-a"]
    assert by_trait[PersonalityTrait.NEUROTICISM].evidence_markers == []
    assert result.assessed_at == new.assessed_at


def test_mvp_307_scores_without_trait_scores_still_give_all_five() -> None:
    result = _orch()._aggregate_scores(_scores(), _scores(openness=0.9), sample_count=2)
    assert [t.trait for t in result.trait_scores] == list(PersonalityTrait)


async def test_mvp_307_the_per_trait_scores_survive_the_repository() -> None:
    orch = _orch(InMemoryPersonalityRepository())
    user_id = uuid4()
    for marker in ("first", "second"):
        await orch.update_profile_from_scores(user_id, _scores(markers=[marker]), AssessmentSource.LIWC_FEATURES)
    await orch._profile_store.delete(user_id)
    scores = (await orch.get_profile(user_id)).ocean_scores
    assert len(scores.trait_scores) == 5 and {t.sample_count for t in scores.trait_scores} == {2}
    openness = next(t for t in scores.trait_scores if t.trait == PersonalityTrait.OPENNESS)
    assert openness.evidence_markers == ["second", "first"]


async def test_mvp_307_loading_from_the_store_keeps_updated_at() -> None:
    repo = InMemoryPersonalityRepository()
    user_id = uuid4()
    await repo.save_profile(EntityProfile(user_id=user_id, ocean_scores=OceanScores.neutral(), assessment_count=1))
    stored = await repo.get_profile_by_user(user_id)
    stored.updated_at = datetime(2026, 1, 1, tzinfo=timezone.utc)
    assert (await _orch(repo).get_profile(user_id)).last_updated == datetime(2026, 1, 1, tzinfo=timezone.utc)
