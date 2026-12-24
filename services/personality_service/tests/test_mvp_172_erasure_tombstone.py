"""MVP-172: an erased personality profile cannot come back (WS-18.12)."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
import structlog
from fastapi import FastAPI
from fastapi.testclient import TestClient

from services.personality_service.src import main as personality_main
from services.personality_service.src.api import router
from services.personality_service.src.domain.entities import PersonalityProfile as EntityProfile
from services.personality_service.src.domain.errors import (
    ProfileErasedError,
    ProfilePersistenceError,
    ProfileVersionConflictError,
)
from services.personality_service.src.domain.service import (
    PersonalityOrchestrator,
    PersonalityProfile,
    PersonalityServiceSettings,
    ProfileStore,
)
from services.personality_service.src.domain.trait_detector import (
    TraitDetector,
    TraitDetectorSettings,
)
from services.personality_service.src.domain.value_objects import OceanScores
from services.personality_service.src.infrastructure.postgres_repository import (
    PostgresPersonalityRepository,
)
from services.personality_service.src.schemas import (
    AdaptResponseRequest,
    AssessmentSource,
    DetectPersonalityRequest,
    GetStyleRequest,
    OceanScoresDTO,
    StyleParametersDTO,
)
from services.personality_service.tests.fixtures import InMemoryPersonalityRepository
from solace_common.request_context import acting_as_user, get_current_user_id
from solace_events.errors import RetryableEventError
from solace_events.schemas import EventMetadata, UserDeletedKafkaEvent
from solace_infrastructure.gdpr import ErasureIncomplete
from solace_infrastructure.runtime import StartupDependencyError
from solace_security import TokenType
from solace_security.middleware import (
    AuthenticatedService,
    AuthenticatedUser,
    get_current_service,
    get_current_user,
)
from solace_testing.contracts import load_event_contracts, verify_event_producer

LONG_TEXT = ("I keep a careful plan for every week and I like to finish my work early so that I can "
             "relax with friends and talk about the new ideas we discovered together")
SCORES = OceanScoresDTO(openness=0.9, conscientiousness=0.6, extraversion=0.5, agreeableness=0.8, neuroticism=0.4)
ERASED = (410, {"detail": "User data has been erased"})

EVENTS = Path(__file__).resolve().parents[3] / "tests" / "contracts" / "events"


class _SlowDetector(TraitDetector):
    async def assess(self, text, sources=None):
        await asyncio.sleep(0.2)
        return await super().assess(text, sources)


class _SlowRepo(InMemoryPersonalityRepository):
    """Every call gives the other tasks time to run, as a real database does."""

    async def save_profile(self, profile) -> None:
        await _let_others_run()
        await super().save_profile(profile)

    async def get_profile_by_user(self, user_id):
        profile = await super().get_profile_by_user(user_id)
        await _let_others_run()
        return profile


class _EraseFailsOnceRepo(InMemoryPersonalityRepository):
    failures = 1

    async def delete_user_data(self, user_id) -> int:
        if self.failures:
            self.failures -= 1
            raise RuntimeError("synthetic store failure")
        return await super().delete_user_data(user_id)


async def _let_others_run() -> None:
    for _ in range(20):
        await asyncio.sleep(0)


def _orch(repo, detector=None, **settings) -> PersonalityOrchestrator:
    return PersonalityOrchestrator(settings=PersonalityServiceSettings(enable_llm_detection=False, **settings),
                                   trait_detector=detector, llm_client=None, repository=repo)


async def _detect(orch: PersonalityOrchestrator, user_id: UUID):
    return await orch.detect_personality(DetectPersonalityRequest(user_id=user_id, text=LONG_TEXT))


async def _update(orch: PersonalityOrchestrator, user_id: UUID):
    return await orch.update_profile_from_scores(user_id, SCORES, AssessmentSource.SELF_REPORT)


# ------------------------------------------------------------------ an erased user's profile stays away


async def test_mvp_172_in_flight_and_later_detects_cannot_recreate_the_profile() -> None:
    repo = InMemoryPersonalityRepository()
    orch = _orch(repo, _SlowDetector(TraitDetectorSettings(enable_llm_detection=False)))
    user_id = uuid4()
    await _detect(orch, user_id)
    in_flight = asyncio.create_task(_detect(orch, user_id))
    await asyncio.sleep(0.05)
    await orch.delete_user_data(user_id)
    with pytest.raises(ProfileErasedError):
        await in_flight
    with pytest.raises(ProfileErasedError):
        await _detect(orch, user_id)
    assert orch._profile_store.get(user_id) is None
    assert await repo.get_profile_by_user(user_id) is None


@pytest.mark.parametrize("write", [_detect, _update])
async def test_mvp_172_tombstone_survives_a_restart(write) -> None:
    repo = InMemoryPersonalityRepository()
    user_id = uuid4()
    await _update(_orch(repo), user_id)
    await _orch(repo).delete_user_data(user_id)
    restarted = _orch(repo)
    with pytest.raises(ProfileErasedError):
        await write(restarted, user_id)
    assert await repo.get_profile_by_user(user_id) is None
    assert restarted._profile_store.get(user_id) is None


async def test_mvp_172_an_erased_users_text_does_not_reach_the_detector_again() -> None:
    texts: list[str] = []

    class _Recording(TraitDetector):
        async def assess(self, text, sources=None):
            texts.append(text)
            return await super().assess(text, sources)

    orch = _orch(InMemoryPersonalityRepository(), _Recording(TraitDetectorSettings(enable_llm_detection=False)))
    user_id = uuid4()
    for _ in range(3):  # the first is after a restart, when only the store knows
        await orch._repository.delete_user_data(user_id)
        with pytest.raises(ProfileErasedError):
            await _detect(orch, user_id)
    assert texts == [LONG_TEXT]


async def test_mvp_172_without_a_store_the_erased_user_stays_erased_too() -> None:
    orch = _orch(None)
    user_id = uuid4()
    await _update(orch, user_id)
    assert await orch.delete_user_data(user_id) is None
    with pytest.raises(ProfileErasedError):
        await _update(orch, user_id)
    assert orch._profile_store.count() == 0


async def test_mvp_172_another_user_is_not_touched() -> None:
    repo = InMemoryPersonalityRepository()
    orch = _orch(repo)
    erased, other = uuid4(), uuid4()
    for user_id in (erased, other):
        await _update(orch, user_id)
    await orch.delete_user_data(erased)
    assert (await _update(orch, other)).assessment_count == 2


async def test_mvp_172_an_erase_by_another_process_wins_over_a_running_write() -> None:
    """The write read the profile before the erase and stores after it."""
    repo = _SlowRepo()
    one, two = _orch(repo), _orch(repo)
    user_id = uuid4()
    await _update(one, user_id)
    writing = asyncio.create_task(_update(one, user_id))
    await asyncio.sleep(0)
    await two.delete_user_data(user_id)
    with pytest.raises(ProfileErasedError):
        await writing
    assert await repo.get_profile_by_user(user_id) is None
    assert one._profile_store.get(user_id) is None
    assert await one.get_profile(user_id) is None


async def test_mvp_172_a_load_that_runs_during_the_erase_does_not_cache_the_profile() -> None:
    repo = _SlowRepo()
    user_id = uuid4()
    await _update(_orch(repo), user_id)
    orch = _orch(repo)
    calls = [asyncio.create_task(call) for call in (
        orch.get_style(GetStyleRequest(user_id=user_id)),
        orch.adapt_response(AdaptResponseRequest(user_id=user_id, base_response="Take one small step today.")),
        orch.get_profile(user_id))]
    await asyncio.sleep(0)
    await orch.purge_user_state(user_id)
    style, adapted, profile = await asyncio.gather(*calls)
    assert orch._profile_store.count() == 0
    assert (style.style_parameters, adapted.applied_style, profile) == (
        StyleParametersDTO(custom_params={"confidence": 0.0}), StyleParametersDTO(), None)


async def test_mvp_172_purge_does_not_wait_for_a_running_write_and_keeps_its_result_out_of_the_cache() -> None:
    orch = _orch(_SlowRepo())
    user_id = uuid4()
    await _update(orch, user_id)
    writing = asyncio.create_task(_update(orch, user_id))
    await asyncio.sleep(0)
    lock = orch._profile_store.user_lock(user_id)
    assert lock.locked()
    for _ in range(2):  # safe to repeat
        await orch.purge_user_state(user_id)
    assert lock.locked()
    assert orch._profile_store.count() == 0
    await writing
    assert orch._profile_store.count() == 0


# ------------------------------------------------------------------ the erasure


async def test_mvp_172_an_erasure_deletes_as_the_user_and_can_be_repeated() -> None:
    class _Repo(_SlowRepo):
        async def delete_user_data(self, user_id) -> int:
            assert get_current_user_id() == str(user_id)
            return await super().delete_user_data(user_id)

    orch = _orch(_Repo())
    user_id = uuid4()
    await _update(orch, user_id)
    erasure = orch.build_erasure()
    assert erasure.store_names == ("personality_postgres",)
    with acting_as_user(user_id):
        reports = await asyncio.gather(*(erasure.erase(str(user_id)) for _ in range(2)))
    assert sorted(report.total_deleted for report in reports) == [0, 1]
    assert orch._profile_store.get(user_id) is None


async def test_mvp_172_after_a_failed_erase_nothing_new_is_written_and_a_retry_completes() -> None:
    repo = _EraseFailsOnceRepo()
    orch = _orch(repo)
    user_id = uuid4()
    await _update(orch, user_id)
    with pytest.raises(ErasureIncomplete):
        await orch.delete_user_data(user_id)
    assert orch._profile_store.get(user_id) is None
    with pytest.raises(ProfileErasedError):
        await _update(orch, user_id)
    assert (await repo.get_profile_by_user(user_id)).assessment_count == 1
    assert (await orch.delete_user_data(user_id)).total_deleted == 1


async def test_mvp_172_without_a_store_an_erasure_is_never_reported_complete() -> None:
    """Development without the PHI codec: rows of an earlier start can still be in the database."""
    orch = _orch(None)
    user_id = uuid4()
    await _update(orch, user_id)
    with pytest.raises(ErasureIncomplete):
        await orch.build_erasure().erase(str(user_id))
    assert orch._profile_store.count() == 0


# ------------------------------------------------------------------ several processes


async def test_mvp_172_parallel_assessments_in_two_processes_all_count() -> None:
    repo = _SlowRepo()
    orchestrators = [_orch(repo) for _ in range(3)]
    user_id = uuid4()
    await asyncio.gather(*(_update(orch, user_id) for orch in orchestrators))
    stored = await repo.get_profile_by_user(user_id)
    assert (stored.assessment_count, len(stored.assessment_history), stored.version) == (3, 3, 4)


async def test_mvp_172_a_write_that_always_loses_ends_as_a_store_failure() -> None:
    class _AlwaysNewer(InMemoryPersonalityRepository):
        saves = 0

        async def save_profile(self, profile) -> None:
            self.saves += 1
            raise ProfileVersionConflictError("synthetic")

    repo = _AlwaysNewer()
    orch = _orch(repo)
    with pytest.raises(ProfilePersistenceError):
        await asyncio.wait_for(_update(orch, uuid4()), timeout=5)
    assert 1 < repo.saves <= 10
    assert orch._profile_store.count() == 0


async def test_mvp_172_a_process_that_missed_the_erase_drops_its_copy_after_the_ttl() -> None:
    now = [1000.0]
    repo = InMemoryPersonalityRepository()
    one, two = _orch(repo, profile_cache_ttl_seconds=60), _orch(repo)
    one._profile_store._clock = lambda: now[0]
    user_id = uuid4()
    await _update(one, user_id)
    await two.delete_user_data(user_id)
    now[0] += 59
    assert await one.get_profile(user_id) is not None
    now[0] += 1
    assert await one.get_profile(user_id) is None
    assert one._profile_store.count() == 0


@pytest.mark.parametrize("call", [PersonalityOrchestrator.get_profile, _detect])
async def test_mvp_172_a_call_for_another_user_drops_every_expired_copy(call) -> None:
    """After an account deletion nobody asks for that user again."""
    now = [1000.0]
    repo = InMemoryPersonalityRepository()
    one, two = _orch(repo, profile_cache_ttl_seconds=60), _orch(repo)
    one._profile_store._clock = lambda: now[0]
    erased = [uuid4(), uuid4()]
    for user_id in erased:
        await _update(one, user_id)
        await two.delete_user_data(user_id)
    now[0] += 60
    await call(one, uuid4())
    assert [one._profile_store.exists(user_id) for user_id in erased] == [False, False]


async def test_mvp_172_an_expired_copy_goes_without_any_call() -> None:
    store = ProfileStore(ttl_seconds=0.05)
    await store.save(PersonalityProfile(user_id=uuid4()))
    assert store.count() == 1
    for _ in range(50):
        await asyncio.sleep(0.1)
        if store.count() == 0:
            break
    assert (store.count(), store._cache_timestamps) == (0, {})


async def test_mvp_172_a_profile_saved_again_does_not_hide_an_older_one() -> None:
    now = [1000.0]
    store = ProfileStore(ttl_seconds=60, clock=lambda: now[0])
    again, older = uuid4(), uuid4()
    for user_id in (again, older, again):
        await store.save(PersonalityProfile(user_id=user_id))
        now[0] += 10
    now[0] += 45  # 65 seconds after the save of the older one, 55 after the last
    assert store.get(again) is not None
    assert not store.exists(older)


async def test_mvp_172_the_only_copy_of_a_profile_does_not_expire() -> None:
    now = [1000.0]
    orch = _orch(None, profile_cache_ttl_seconds=60)
    orch._profile_store._clock = lambda: now[0]
    user_id = uuid4()
    await _update(orch, user_id)
    now[0] += 10_000
    assert (await _update(orch, user_id)).assessment_count == 2


# ------------------------------------------------------------------ the SQL


def _entity() -> EntityProfile:
    return EntityProfile(user_id=uuid4(), ocean_scores=OceanScores.neutral(), version=5)


async def test_mvp_172_guarded_upsert_reports_a_tombstoned_user(recording_cpm, fake_codec) -> None:
    recording_cpm.connection.status = "INSERT 0 0"
    repo = PostgresPersonalityRepository(codec=fake_codec)
    with pytest.raises(ProfileErasedError):
        await repo.save_profile(_entity())
    assert "personality_erasure_tombstones" in recording_cpm.connection.executed[0][0]
    assert repo._stats["profiles_saved"] == 0


async def test_mvp_172_guarded_upsert_reports_a_newer_stored_version(recording_cpm, fake_codec, monkeypatch) -> None:
    async def _stored_version(sql, *args):
        return 5 if "personality_profiles" in sql and "version" in sql else None

    recording_cpm.connection.status = "INSERT 0 0"
    monkeypatch.setattr(recording_cpm.connection, "fetchval", _stored_version)
    with pytest.raises(ProfileVersionConflictError):
        await PostgresPersonalityRepository(codec=fake_codec).save_profile(_entity())


async def test_mvp_172_the_erase_locks_first_and_writes_the_tombstone_in_the_same_transaction(
        recording_cpm, fake_codec) -> None:
    repo = PostgresPersonalityRepository(codec=fake_codec)
    profile = _entity()
    await repo.save_profile(profile)
    save_lock = recording_cpm.connection.statements[0]
    recording_cpm.connection.statements.clear()
    recording_cpm.modes.clear()
    recording_cpm.connection.status = "DELETE 1"
    with acting_as_user(profile.user_id):
        assert await repo.delete_user_data(profile.user_id) == 3  # the tombstone is not a deleted row
    lock, *deletes, tombstone = recording_cpm.connection.statements
    assert lock == save_lock and "pg_advisory_xact_lock(" in lock[0]
    assert [sql.split()[:3] for sql, _ in deletes] == [
        ["DELETE", "FROM", f"public.{table}"] for table in ("profile_snapshots", "trait_assessments", "personality_profiles")]
    assert "INSERT INTO public.personality_erasure_tombstones" in tombstone[0]
    assert "ON CONFLICT DO NOTHING" in tombstone[0]
    assert {args for _, args in [*deletes, tombstone]} == {(profile.user_id,)}
    assert recording_cpm.modes == ["transaction"]


@pytest.mark.parametrize("acting", [None, uuid4()])
async def test_mvp_172_an_erase_as_somebody_else_is_refused(recording_cpm, fake_codec, acting) -> None:
    """RLS would hide the rows: nothing is deleted, and that must not look like success."""
    with acting_as_user(acting), pytest.raises(PermissionError):
        await PostgresPersonalityRepository(codec=fake_codec).delete_user_data(uuid4())
    assert recording_cpm.connection.statements == []


# ------------------------------------------------------------------ the API


def _client(orch: PersonalityOrchestrator, user_id: UUID) -> TestClient:
    app = FastAPI()
    app.include_router(router, prefix="/api/v1/personality")
    app.state.personality_orchestrator = orch
    app.dependency_overrides[get_current_service] = lambda: AuthenticatedService(
        service_name="orchestrator-service", permissions=["service:write:personality", "service:read:personality"])
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=str(user_id), token_type=TokenType.ACCESS, roles=["user"])
    return TestClient(app, raise_server_exceptions=False)


@pytest.mark.parametrize("restarted", [False, True])
def test_mvp_172_api_answers_410_to_writes_and_the_default_style_to_reads(restarted) -> None:
    repo = InMemoryPersonalityRepository()
    orch = _orch(repo)
    user_id = uuid4()
    client = _client(orch, user_id)
    root = "/api/v1/personality"
    user = {"user_id": str(user_id)}
    update = user | {"ocean_scores": SCORES.model_dump(mode="json"), "source": "self_report"}
    assert client.post(f"{root}/profile/update", json=update).status_code == 200
    assert client.delete(f"{root}/user/{user_id}").status_code == 204
    if restarted:
        client = _client(_orch(repo), user_id)
    style = client.post(f"{root}/style", json=user)
    assert (style.status_code, style.json()["profile_confidence"]) == (200, 0.0)
    for path, body in (("/detect", user | {"text": LONG_TEXT}), ("/profile/update", update)):
        response = client.post(f"{root}{path}", json=body)
        assert (response.status_code, response.json()) == ERASED, path
    adapted = client.post(f"{root}/adapt", json=user | {"base_response": "Take one small step today."})
    assert adapted.status_code == 200
    assert adapted.json()["applied_style"] == StyleParametersDTO().model_dump(mode="json")
    assert client.get(f"{root}/profile/{user_id}").status_code == 404


# ------------------------------------------------------------------ the user.deleted consumer


def test_mvp_172_lifespan_wiring_registers_the_erasure_consumer(monkeypatch) -> None:
    captured = {}

    def _capture(plane, *, service_name, erasure, purge_caches=None):
        captured.update(plane=plane, service_name=service_name, stores=erasure.store_names, purge=purge_caches)

    monkeypatch.setattr("solace_infrastructure.gdpr.consumer.register_user_erasure_consumer", _capture)
    orch = _orch(InMemoryPersonalityRepository())
    plane = object()
    personality_main.register_personality_erasure(plane, orch)
    assert captured == {"plane": plane, "service_name": "personality-service",
                        "stores": ("personality_postgres",), "purge": orch.purge_user_state}


class _Plane:
    def __init__(self) -> None:
        self.handlers: dict = {}
        self.published: list = []

    def subscribe(self, topic, event_types, handler, *, group_id, max_attempts=5) -> None:
        self.handlers[(topic, tuple(event_types), group_id)] = handler

    async def publish(self, event, *, conn=None):
        self.published.append(event)
        return event.metadata.event_id


async def test_mvp_172_user_deleted_erases_the_profile_and_reports_it(monkeypatch) -> None:
    async def _no_event_rows(user_id) -> int:
        return 0

    async def _audit(event_type, **kwargs) -> None:
        return None

    monkeypatch.setattr("solace_infrastructure.gdpr.consumer.erase_user_events", _no_event_rows)
    monkeypatch.setattr("solace_security.audit_runtime.audit", _audit)
    repo, plane = _EraseFailsOnceRepo(), _Plane()
    orch = _orch(repo)
    user_id = uuid4()
    await _update(orch, user_id)
    personality_main.register_personality_erasure(plane, orch)
    [(subscription, handler)] = plane.handlers.items()
    assert subscription == ("solace.users", ("user.deleted",), "solace-group-erasure-personality-service")
    event = UserDeletedKafkaEvent(user_id=user_id, reason="user_request",
                                  metadata=EventMetadata(source_service="user-service"))
    with structlog.testing.capture_logs() as logs:
        with pytest.raises(RetryableEventError, match="personality_postgres"):
            await handler(event)
        assert plane.published == []
        for _ in range(2):  # the retry, and a repeated delivery
            await handler(event)
    assert "synthetic store failure" not in str(logs)
    assert await repo.get_profile_by_user(user_id) is None
    assert orch._profile_store.count() == 0
    with pytest.raises(ProfileErasedError):
        await _update(orch, user_id)
    assert [(done.service_name, done.user_id, done.stores["personality_postgres"]) for done in plane.published] == [
        ("personality-service", user_id, 1), ("personality-service", user_id, 0)]
    [contract] = load_event_contracts(EVENTS / "personality__user")  # MVP-357: what user-service is promised
    assert verify_event_producer(contract, plane.published[0]) == []
    assert set(plane.published[0].stores) == set(contract.example["stores"])


def test_mvp_172_lifespan_subscribes_and_watches_the_consumer(monkeypatch, tmp_path) -> None:
    calls: list = []
    monkeypatch.chdir(tmp_path)  # no .env file
    monkeypatch.setattr("solace_infrastructure.gdpr.consumer.register_user_erasure_consumer",
                        lambda plane, **kwargs: calls.append(("register", plane, kwargs["service_name"])))
    monkeypatch.setattr("solace_infrastructure.gdpr.consumer.watch_late_consumer",
                        lambda runtime, group_id: calls.append(("watch", runtime, group_id)))
    monkeypatch.setattr(personality_main, "SETTINGS",
                        personality_main.SETTINGS.model_copy(update={"events_enabled": False}))
    monkeypatch.setenv("EVENTS_ENABLED", "false")
    with TestClient(personality_main.app):
        runtime = personality_main.app.state.runtime
        plane = runtime.event_plane
    assert plane is not None
    assert calls == [("register", plane, "personality-service"),
                     ("watch", runtime, "solace-group-erasure-personality-service")]


@pytest.mark.parametrize(("service_env", "bare_env", "refused"), [
    ("staging", "test", True), ("development", "production", True), ("development", "test", False)])
async def test_mvp_172_strict_refuses_to_start_without_the_event_plane(
        monkeypatch, fake_codec, service_env, bare_env, refused) -> None:
    """Without it no deleted user would ever be erased here."""
    async def _nothing(*args) -> None:
        return None

    @asynccontextmanager
    async def _runtime(app, spec):
        yield SimpleNamespace(pg_pool=object(), phi_codec=fake_codec, redis=None, event_plane=None,
                              register_shutdown=lambda *a: None, register_readiness_check=lambda *a, **k: None)

    monkeypatch.setattr(personality_main, "service_runtime", _runtime)
    monkeypatch.setattr(personality_main, "LLMClientSettings", lambda **kwargs: None)
    monkeypatch.setattr(personality_main, "UnifiedLLMClient", lambda settings: SimpleNamespace(
        initialize=_nothing, shutdown=_nothing, readiness=_nothing))
    monkeypatch.setattr("services.personality_service.src.infrastructure.event_bridge.initialize_event_bridge",
                        lambda **kwargs: _nothing())
    monkeypatch.setattr(personality_main, "SETTINGS",
                        personality_main.SETTINGS.model_copy(update={"environment": service_env}))
    monkeypatch.setenv("ENVIRONMENT", bare_env)
    if not refused:
        async with personality_main.lifespan(FastAPI()):
            return
    with pytest.raises(StartupDependencyError) as excinfo:
        async with personality_main.lifespan(FastAPI()):
            pass
    assert excinfo.value.component == "event_plane"
