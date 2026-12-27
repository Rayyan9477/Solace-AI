"""MVP-304: the cache never runs ahead of the database (WS-18.5)."""
from __future__ import annotations

import asyncio
from uuid import UUID, uuid4

import pytest
import structlog
from fastapi import FastAPI
from fastapi.testclient import TestClient

from services.personality_service.src.api import router
from services.personality_service.src.domain.errors import (
    ProfileErasedError,
    ProfilePersistenceError,
)
from services.personality_service.src.domain.service import (
    PersonalityOrchestrator,
    PersonalityServiceSettings,
)
from services.personality_service.src.domain.trait_detector import (
    DetectionOutcome,
    TraitDetector,
    TraitDetectorSettings,
)
from services.personality_service.src.domain.value_objects import TraitScore
from services.personality_service.src.infrastructure.postgres_repository import (
    PostgresPersonalityRepository,
)
from services.personality_service.src.schemas import (
    AdaptResponseRequest,
    AssessmentSource,
    DetectPersonalityRequest,
    GetStyleRequest,
    OceanScoresDTO,
    PersonalityTrait,
    TraitScoreDTO,
)
from services.personality_service.tests.fixtures import InMemoryPersonalityRepository
from solace_security import TokenType
from solace_security.middleware import (
    AuthenticatedService,
    AuthenticatedUser,
    get_current_service,
    get_current_user,
)

LONG_TEXT = ("I keep a careful plan for every week and I like to finish my work early so that I can "
             "relax with friends and talk about the new ideas we discovered together")
DB_ERROR = "DB connection lost"
SCORES = OceanScoresDTO(openness=0.9, conscientiousness=0.6, extraversion=0.5, agreeableness=0.8, neuroticism=0.4)
# Valid for the request schema; the test that uses it makes the domain's TraitScore refuse its marker.
REFUSED_MARKER = "refused-by-the-domain"
REFUSED_SCORES = SCORES.model_copy(update={"trait_scores": [TraitScoreDTO(
    trait=PersonalityTrait.OPENNESS, value=0.9, confidence_lower=0.8, confidence_upper=1.0,
    evidence_markers=[REFUSED_MARKER])]})


class _FlakyRepo(InMemoryPersonalityRepository):
    def __init__(self, failures: int) -> None:
        super().__init__()
        self.failures = failures

    async def save_profile(self, profile) -> None:
        if self.failures:
            self.failures -= 1
            raise RuntimeError(DB_ERROR)
        await super().save_profile(profile)


class _UnreadableRepo(InMemoryPersonalityRepository):
    async def get_profile_by_user(self, user_id):
        raise RuntimeError(DB_ERROR)


class _StoresThenFailsRepo(InMemoryPersonalityRepository):
    """The write commits, but its caller never hears so: the answer is lost, or never comes."""

    failure: str | None = None

    async def save_profile(self, profile) -> None:
        await super().save_profile(profile)
        if self.failure == "lost answer":
            raise ConnectionError(DB_ERROR)
        if self.failure == "cancelled":
            await asyncio.Event().wait()


class _SlowRepo(InMemoryPersonalityRepository):
    """Every call gives the other tasks time to run, as a real database does."""

    rounds = 50

    async def save_profile(self, profile) -> None:
        await _let_others_run(self.rounds)
        await super().save_profile(profile)

    async def get_profile_by_user(self, user_id):
        profile = await super().get_profile_by_user(user_id)
        await _let_others_run(self.rounds)
        return profile


async def _let_others_run(rounds: int) -> None:
    for _ in range(rounds):
        await asyncio.sleep(0)


def _orch(repo, detector: TraitDetector | None = None) -> PersonalityOrchestrator:
    return PersonalityOrchestrator(settings=PersonalityServiceSettings(enable_llm_detection=False),
                                   trait_detector=detector, llm_client=None, repository=repo)


async def _detect(orch: PersonalityOrchestrator, user_id: UUID):
    return await orch.detect_personality(DetectPersonalityRequest(user_id=user_id, text=LONG_TEXT))


async def _update(orch: PersonalityOrchestrator, user_id: UUID):
    return await orch.update_profile_from_scores(user_id, SCORES, AssessmentSource.SELF_REPORT)


async def _stored_count(repo, user_id: UUID) -> int | None:
    stored = await repo.get_profile_by_user(user_id)
    return None if stored is None else stored.assessment_count


async def test_mvp_304_failed_persist_leaves_the_cache_untouched() -> None:
    orch = _orch(_FlakyRepo(failures=3))
    user_id = uuid4()
    for _ in range(3):
        with pytest.raises(ProfilePersistenceError):
            await _detect(orch, user_id)
    assert orch._profile_store.get(user_id) is None


@pytest.mark.parametrize("write", [_detect, _update])
async def test_mvp_304_failed_persist_keeps_the_previous_profile(write) -> None:
    repo = _FlakyRepo(failures=0)
    orch = _orch(repo)
    user_id = uuid4()
    await _update(orch, user_id)
    before = await orch.get_profile(user_id)
    repo.failures = 1
    with pytest.raises(ProfilePersistenceError):
        await write(orch, user_id)
    assert await orch.get_profile(user_id) == before
    assert len(orch._profile_store.get(user_id).assessment_history) == 1


@pytest.mark.parametrize("failure", ["lost answer", "cancelled"])
async def test_mvp_304_a_write_with_an_unknown_outcome_is_read_back_from_the_store(failure) -> None:
    """The write may have been stored, so the old cache entry must not be served any more."""
    repo = _StoresThenFailsRepo()
    orch = _orch(repo)
    user_id = uuid4()
    await _update(orch, user_id)
    repo.failure = failure
    write = asyncio.create_task(_update(orch, user_id))
    if failure == "cancelled":
        await _let_others_run(5)
        assert await _stored_count(repo, user_id) == 2
        write.cancel()
    with pytest.raises(asyncio.CancelledError if failure == "cancelled" else ProfilePersistenceError):
        await write
    assert (await orch.get_profile(user_id)).assessment_count == 2
    assert not orch._profile_store.user_lock(user_id).locked()


async def test_mvp_304_a_loaded_profile_keeps_the_time_of_its_last_update() -> None:
    repo = InMemoryPersonalityRepository()
    one, two = _orch(repo), _orch(repo)
    user_id = uuid4()
    await _update(one, user_id)
    stored_at = (await repo.get_profile_by_user(user_id)).updated_at
    assert (await one.get_profile(user_id)).last_updated == stored_at
    assert (await two.get_profile(user_id)).last_updated == stored_at


async def test_mvp_304_a_retry_applies_the_assessment_once() -> None:
    repo = _FlakyRepo(failures=1)
    orch = _orch(repo)
    user_id = uuid4()
    with pytest.raises(ProfilePersistenceError):
        await _detect(orch, user_id)
    await _detect(orch, user_id)
    assert orch._profile_store.get(user_id).assessment_count == 1
    assert (await repo.get_profile_by_user(user_id)).assessment_count == 1


async def test_mvp_304_memory_only_writes_never_change_the_cached_object() -> None:
    orch = _orch(None)
    user_id = uuid4()
    await _update(orch, user_id)
    first = orch._profile_store.get(user_id)
    await _update(orch, user_id)
    assert (first.assessment_count, len(first.assessment_history)) == (1, 1)
    assert orch._profile_store.get(user_id).assessment_count == 2
    assert orch._profile_store.get(user_id).updated_at > first.updated_at


@pytest.mark.parametrize("write", [_detect, _update])
async def test_mvp_304_unreadable_store_never_overwrites_with_a_fresh_profile(write) -> None:
    repo = _UnreadableRepo()
    with pytest.raises(ProfilePersistenceError):
        await write(_orch(repo), uuid4())
    assert repo._stats["profiles_saved"] == 0


async def test_mvp_304_a_profile_that_cannot_be_decrypted_is_not_overwritten(recording_cpm, fake_codec) -> None:
    repo = PostgresPersonalityRepository(codec=fake_codec)
    user_id = uuid4()
    recording_cpm.connection.rows = [{
        "id": uuid4(), "user_id": user_id, "ocean_scores": "enc:v1:other:x", "communication_style": "enc:v1:other:x",
        "assessment_history": "enc:v1:other:x", "assessment_count": 7}]
    with pytest.raises(ProfilePersistenceError):
        await _detect(_orch(repo), user_id)
    assert recording_cpm.connection.executed == []


async def test_mvp_304_store_failures_log_the_error_class_only() -> None:
    user_id = uuid4()
    with structlog.testing.capture_logs() as logs:
        for repo in (_UnreadableRepo(), _FlakyRepo(failures=1)):
            with pytest.raises(ProfilePersistenceError) as excinfo:
                await _detect(_orch(repo), user_id)
            assert DB_ERROR not in str(excinfo.value)
            assert isinstance(excinfo.value.__cause__, RuntimeError)
    failures = [entry for entry in logs if entry["event"].endswith("_failed")]
    fields = {"log_level": "error", "user_id": str(user_id), "error_type": "RuntimeError"}
    assert failures == [{"event": "profile_repo_load_failed"} | fields, {"event": "profile_persist_failed"} | fields]


@pytest.mark.parametrize("already_stored", [0, 1])
@pytest.mark.parametrize("writes", [(_detect, _detect), (_detect, _update), (_update, _update)])
async def test_mvp_304_parallel_assessments_all_count(writes, already_stored) -> None:
    repo = _SlowRepo()
    orch = _orch(repo)
    user_id = uuid4()
    for _ in range(already_stored):
        await _update(orch, user_id)
    await asyncio.gather(*(write(orch, user_id) for write in writes))
    assert await _stored_count(repo, user_id) == already_stored + 2
    assert orch._profile_store.get(user_id).assessment_count == already_stored + 2
    assert len((await repo.get_profile_by_user(user_id)).assessment_history) == already_stored + 2


async def test_mvp_304_a_slow_detector_does_not_hold_up_the_users_other_writes() -> None:
    started, finish = asyncio.Event(), asyncio.Event()

    class _WaitingDetector(TraitDetector):
        async def assess(self, *args, **kwargs):
            started.set()
            await finish.wait()
            return DetectionOutcome(SCORES, (AssessmentSource.LLM_ZERO_SHOT,))  # evidence, so it is stored

    repo = InMemoryPersonalityRepository()
    orch = _orch(repo, _WaitingDetector(TraitDetectorSettings(enable_llm_detection=False)))
    user_id = uuid4()
    detection = asyncio.create_task(_detect(orch, user_id))
    await started.wait()
    await asyncio.wait_for(_update(orch, user_id), timeout=5)
    finish.set()
    await detection
    assert await _stored_count(repo, user_id) == 2


async def test_mvp_304_a_slow_read_does_not_put_an_old_profile_back_in_the_cache() -> None:
    repo = _SlowRepo()
    user_id = uuid4()
    await _update(_orch(repo), user_id)
    orch = _orch(repo)
    reading = asyncio.create_task(orch.get_style(GetStyleRequest(user_id=user_id)))
    await asyncio.sleep(0)
    repo.rounds = 1  # the write is much faster than the read that started before it
    await _update(orch, user_id)
    await reading
    assert orch._profile_store.get(user_id).assessment_count == 2


async def test_mvp_304_parallel_reads_of_an_uncached_profile_load_it_once() -> None:
    repo = _SlowRepo()
    user_id = uuid4()
    await _update(_orch(repo), user_id)
    orch = _orch(repo)
    before = repo._stats["queries"]
    await asyncio.gather(*(orch.get_profile(user_id) for _ in range(3)))
    assert repo._stats["queries"] == before + 1


async def test_mvp_304_one_users_running_write_does_not_hold_up_another_user() -> None:
    orch = _orch(InMemoryPersonalityRepository())
    async with orch._profile_store.user_lock(uuid4()):
        await asyncio.wait_for(_update(orch, uuid4()), timeout=5)


async def test_mvp_304_no_lock_stays_behind_when_no_call_uses_it() -> None:
    repo = _FlakyRepo(failures=0)
    orch = _orch(repo)
    for _ in range(3):
        user_id = uuid4()
        await orch.get_style(GetStyleRequest(user_id=user_id))
        await orch.adapt_response(AdaptResponseRequest(user_id=user_id, base_response="Take one small step today."))
        assert await orch.get_profile(user_id) is None
    assert len(orch._profile_store._locks) == 0
    await _update(orch, user_id)
    await orch.delete_user_data(user_id)
    repo.failures = 1
    with pytest.raises(ProfilePersistenceError):
        await _update(orch, uuid4())
    assert len(orch._profile_store._locks) == 0


async def test_mvp_304_calls_that_start_while_others_wait_share_the_users_lock() -> None:
    repo = _SlowRepo()
    orch = _orch(repo)
    user_id = uuid4()
    writes = []
    for _ in range(5):
        writes.append(asyncio.create_task(_update(orch, user_id)))
        await _let_others_run(repo.rounds)
    await asyncio.gather(*writes)
    assert await _stored_count(repo, user_id) == 5


@pytest.mark.parametrize("call", ["read", "write"])
async def test_mvp_304_an_erase_waits_for_the_users_running_call(call) -> None:
    """Otherwise the running call stores or caches the profile again after the erase."""
    repo = _SlowRepo()
    user_id = uuid4()
    await _update(_orch(repo), user_id)
    orch = _orch(repo)
    running = asyncio.create_task(_update(orch, user_id) if call == "write" else orch.get_profile(user_id))
    await asyncio.sleep(0)
    await orch.delete_user_data(user_id)
    await running
    assert orch._profile_store.get(user_id) is None
    assert await _stored_count(repo, user_id) is None


async def test_mvp_304_a_write_builds_on_what_another_process_stored() -> None:
    """Each process has its own cache, so a write starts from the stored profile."""
    repo = InMemoryPersonalityRepository()
    one, two = _orch(repo), _orch(repo)
    user_id = uuid4()
    for orch in (one, two, one, two):
        await _update(orch, user_id)
    assert await _stored_count(repo, user_id) == 4
    assert len((await repo.get_profile_by_user(user_id)).assessment_history) == 4


async def test_mvp_304_a_write_does_not_bring_back_history_that_another_process_erased() -> None:
    repo = InMemoryPersonalityRepository()
    one, two = _orch(repo), _orch(repo)
    user_id = uuid4()
    await _update(one, user_id)
    await _update(one, user_id)
    await two.delete_user_data(user_id)
    with pytest.raises(ProfileErasedError):  # not even a fresh profile (MVP-172)
        await _update(one, user_id)
    assert await _stored_count(repo, user_id) is None


async def test_mvp_304_style_completes_a_copy_of_the_cached_profile() -> None:
    orch = _orch(None)
    user_id = uuid4()
    await _update(orch, user_id)
    cached = orch._profile_store.get(user_id)
    cached.style_parameters = None
    await orch.get_style(GetStyleRequest(user_id=user_id))
    assert cached.style_parameters is None
    assert orch._profile_store.get(user_id).style_parameters is not None
    assert orch._profile_store.get(user_id).assessment_count == 1


async def test_mvp_304_style_does_not_replace_a_newer_profile() -> None:
    orch = _orch(None)
    user_id = uuid4()
    await _update(orch, user_id)
    orch._profile_store.get(user_id).style_parameters = None
    async with orch._profile_store.user_lock(user_id):
        style = asyncio.create_task(orch.get_style(GetStyleRequest(user_id=user_id)))
        await asyncio.sleep(0)
        newer = orch._update_profile_with_assessment(await orch._get_or_create_profile(user_id), SCORES)
        await orch._profile_store.save(newer)
    await style
    assert orch._profile_store.get(user_id) is newer


def _client(orch: PersonalityOrchestrator, user_id: UUID) -> TestClient:
    app = FastAPI()
    app.include_router(router, prefix="/api/v1/personality")
    app.state.personality_orchestrator = orch
    app.dependency_overrides[get_current_service] = lambda: AuthenticatedService(
        service_name="orchestrator-service", permissions=["service:write:personality", "service:read:personality"])
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=str(user_id), token_type=TokenType.ACCESS, roles=["user"])
    return TestClient(app, raise_server_exceptions=False)


def _call(client: TestClient, route: str, user_id: UUID, scores: OceanScoresDTO = SCORES):
    bodies = {
        "/detect": {"text": LONG_TEXT},
        "/style": {},
        "/adapt": {"base_response": "Take one small step today."},
        "/profile/update": {"ocean_scores": scores.model_dump(mode="json"), "source": "self_report"},
    }
    if route == "/profile":
        return client.get(f"/api/v1/personality/profile/{user_id}")
    return client.post(f"/api/v1/personality{route}", json={"user_id": str(user_id)} | bodies[route])


@pytest.mark.parametrize("route", ["/detect", "/profile/update"])
def test_mvp_304_api_maps_a_failed_persist_to_503_without_detail(route) -> None:
    user_id = uuid4()
    client = _client(_orch(_FlakyRepo(failures=1)), user_id)
    response = _call(client, route, user_id)
    assert (response.status_code, response.json()) == (503, {"detail": "Personality store unavailable"})
    assert _call(client, route, user_id).status_code == 200


@pytest.mark.parametrize("already_stored", [0, 1])
@pytest.mark.parametrize("route", ["/detect", "/profile/update"])
def test_mvp_304_scores_that_the_domain_refuses_are_not_a_store_failure(
    monkeypatch, route, already_stored
) -> None:
    check = TraitScore.__post_init__

    def _refuse_the_marker(score) -> None:
        if REFUSED_MARKER in score.evidence_markers:
            raise ValueError("Sample count must be at least 1")
        check(score)

    monkeypatch.setattr(TraitScore, "__post_init__", _refuse_the_marker)

    class _RefusedDetector(TraitDetector):
        async def assess(self, *args, **kwargs):
            return DetectionOutcome(REFUSED_SCORES, (AssessmentSource.LLM_ZERO_SHOT,))

    repo = InMemoryPersonalityRepository()
    orch = _orch(repo, _RefusedDetector(TraitDetectorSettings(enable_llm_detection=False)))
    user_id = uuid4()
    client = _client(orch, user_id)
    for _ in range(already_stored):
        assert _call(client, "/profile/update", user_id).status_code == 200
    cached = orch._profile_store.get(user_id)
    with structlog.testing.capture_logs() as logs:
        response = _call(client, route, user_id, REFUSED_SCORES)
    assert (response.status_code, response.json()) == (400, {"detail": "Invalid request"})
    assert [entry["event"] for entry in logs if entry["log_level"] == "error"] == []
    assert "ValueError" in [entry.get("error_type") for entry in logs]
    assert "Sample count" not in str(logs)
    assert repo._stats["profiles_saved"] == already_stored
    assert orch._profile_store.get(user_id) is cached


@pytest.mark.parametrize("route", ["/detect", "/style", "/adapt", "/profile", "/profile/update"])
def test_mvp_304_api_answers_503_when_the_store_cannot_be_read(route) -> None:
    user_id = uuid4()
    with structlog.testing.capture_logs() as logs:
        response = _call(_client(_orch(_UnreadableRepo()), user_id), route, user_id)
    assert (response.status_code, response.json()) == (503, {"detail": "Personality store unavailable"})
    assert DB_ERROR not in str(logs)


@pytest.mark.parametrize(("error", "status_code"), [(ValueError, 400), (RuntimeError, 500)])
@pytest.mark.parametrize(("route", "method"), [
    ("/detect", "detect_personality"), ("/style", "get_style"), ("/adapt", "adapt_response")])
def test_mvp_304_no_response_or_log_quotes_an_exception(monkeypatch, route, method, error, status_code) -> None:
    async def _fail(request):
        raise error("openness must be between 0 and 1, got 1.7")

    user_id = uuid4()
    orch = _orch(None)
    monkeypatch.setattr(orch, method, _fail)
    with structlog.testing.capture_logs() as logs:
        response = _call(_client(orch, user_id), route, user_id)
    assert response.status_code == (500 if route == "/style" else status_code)
    assert "1.7" not in response.text
    assert "1.7" not in str(logs)
    assert error.__name__ in [entry.get("error_type") for entry in logs]
