"""MVP-302: profile updates reach the bus, with ids and counts only (WS-18.17)."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from uuid import uuid4

import pytest
import solace_events.schemas as canonical
from fastapi.testclient import TestClient

from services.personality_service.src import main as personality_main
from services.personality_service.src.domain.errors import (
    ProfileErasedError,
    ProfilePersistenceError,
    ProfileVersionConflictError,
)
from services.personality_service.src.domain.service import PersonalityOrchestrator, PersonalityServiceSettings
from services.personality_service.src.events import (
    DomainEvent,
    EventBus,
    EventType,
    ProfileUpdatedEvent,
    to_kafka_event,
)
from services.personality_service.src.infrastructure import event_bridge
from services.personality_service.src.schemas import AssessmentSource, DetectPersonalityRequest, OceanScoresDTO
from services.personality_service.tests.fixtures import InMemoryPersonalityRepository
from solace_common.request_context import get_current_user_id
from solace_events import service_plane
from solace_events.publisher import InMemoryOutboxStore
from solace_infrastructure.gdpr import ErasureIncomplete

LONG_TEXT = ("I keep a careful plan for every week and I like to finish my work early so that I can "
             "relax with friends and talk about the new ideas we discovered together")
SCORES = OceanScoresDTO(openness=0.9, conscientiousness=0.6, extraversion=0.5, agreeableness=0.8, neuroticism=0.4,
                        overall_confidence=0.7)
TRAITS = ("openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism")


class _FailingRepo(InMemoryPersonalityRepository):
    async def save_profile(self, profile) -> None:
        raise RuntimeError("DB connection lost")


class _ConflictingOnceRepo(InMemoryPersonalityRepository):
    conflicts = 1

    async def save_profile(self, profile) -> None:
        if self.conflicts:
            self.conflicts -= 1
            raise ProfileVersionConflictError("synthetic conflict")
        await super().save_profile(profile)


def _orch(bus, repo=None, erase_events=None) -> PersonalityOrchestrator:
    more = {} if erase_events is None else {"erase_events": erase_events}
    return PersonalityOrchestrator(settings=PersonalityServiceSettings(enable_llm_detection=False),
                                   llm_client=None, repository=repo, event_bus=bus, **more)


def _detect(user_id, text=LONG_TEXT) -> DetectPersonalityRequest:
    return DetectPersonalityRequest(user_id=user_id, text=text)


async def test_mvp_302_detect_publishes_profile_updated_without_scores() -> None:
    bus = EventBus()
    user_id = uuid4()
    await _orch(bus).detect_personality(_detect(user_id))
    events = bus.get_events_by_type(EventType.PROFILE_UPDATED)
    assert len(events) == 1 and events[0].user_id == user_id
    assert set(events[0].payload) == {"assessment_count", "version"}
    kafka = to_kafka_event(events[0])
    assert isinstance(kafka, canonical.PersonalityProfileUpdatedEvent) and kafka.assessment_count == 1
    assert not set(TRAITS) & set(kafka.model_dump())
    assert [event.event_type for event in bus.get_published_events()] == [EventType.PROFILE_UPDATED]


async def test_mvp_302_submitted_scores_publish_the_stored_counts() -> None:
    bus, repo, user_id = EventBus(), InMemoryPersonalityRepository(), uuid4()
    orch = _orch(bus, repo)
    for _ in range(2):
        await orch.update_profile_from_scores(user_id, SCORES, AssessmentSource.LLM_ZERO_SHOT)
    stored = await repo.get_profile_by_user(user_id)
    first, second = bus.get_published_events()
    assert first.payload["assessment_count"] == 1
    assert second.payload == {"assessment_count": 2, "version": stored.version}
    assert second.aggregate_id == stored.profile_id and second.user_id == user_id


async def test_mvp_302_a_write_conflict_publishes_once() -> None:
    bus = EventBus()
    await _orch(bus, _ConflictingOnceRepo()).detect_personality(_detect(uuid4()))
    assert len(bus.get_published_events()) == 1


async def test_mvp_302_failed_persist_publishes_nothing() -> None:
    bus = EventBus()
    with pytest.raises(ProfilePersistenceError):
        await _orch(bus, _FailingRepo()).detect_personality(_detect(uuid4()))
    assert bus.get_published_events() == []


async def test_mvp_302_a_detection_without_evidence_publishes_nothing() -> None:
    bus = EventBus()
    await _orch(bus).detect_personality(_detect(uuid4(), "the weather is fine"))
    assert bus.get_published_events() == []


async def test_mvp_302_an_erased_user_publishes_nothing() -> None:
    bus, user_id = EventBus(), uuid4()
    orch = _orch(bus)
    await orch.purge_user_state(user_id)
    with pytest.raises(ProfileErasedError):
        await orch.detect_personality(_detect(user_id))
    assert bus.get_published_events() == []


async def test_mvp_302_an_erasure_during_the_write_publishes_nothing() -> None:
    class _ErasedWhileSavingRepo(InMemoryPersonalityRepository):
        async def save_profile(self, profile) -> None:
            await super().save_profile(profile)
            await orch.purge_user_state(profile.user_id)

    bus = EventBus()
    orch = _orch(bus, _ErasedWhileSavingRepo())
    await orch.update_profile_from_scores(uuid4(), SCORES, AssessmentSource.LLM_ZERO_SHOT)
    assert bus.get_published_events() == []


async def test_mvp_302_purge_forgets_the_events_of_that_user_only() -> None:
    bus, erased, kept = EventBus(), uuid4(), uuid4()
    orch = _orch(bus)
    await orch.detect_personality(_detect(erased))
    await orch.detect_personality(_detect(kept))
    await orch.purge_user_state(erased)
    await orch.purge_user_state(erased)  # safe to repeat
    assert [event.user_id for event in bus.get_published_events()] == [kept]


async def test_mvp_302_the_bus_history_is_bounded() -> None:
    bus = EventBus()
    events = [DomainEvent(user_id=uuid4()) for _ in range(1001)]
    await bus.publish_batch(events)
    history = bus.get_published_events()
    assert isinstance(history, list) and history == events[1:]
    bus.forget_user(events[-1].user_id)
    await bus.publish_batch(events)
    assert bus.get_published_events() == events[1:]  # an erasure does not lift the bound


async def test_mvp_302_a_failing_subscriber_does_not_fail_the_stored_assessment() -> None:
    async def fail(event) -> None:
        raise RuntimeError("synthetic subscriber failure")

    bus, repo, user_id = EventBus(), InMemoryPersonalityRepository(), uuid4()
    bus.subscribe_all(fail)
    await _orch(bus, repo).detect_personality(_detect(user_id))
    assert (await repo.get_profile_by_user(user_id)).assessment_count == 1


async def test_mvp_302_an_erasure_beside_the_publish_removes_the_captured_event(monkeypatch) -> None:
    """The event is captured under the user's lock, so the erasure of the event rows comes after it."""
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.delenv("EVENTS_ENABLED", raising=False)
    monkeypatch.setattr(service_plane, "_planes", {})
    monkeypatch.setattr(event_bridge, "_bridge", None)
    capturing, release = asyncio.Event(), asyncio.Event()
    captured = []
    save = InMemoryOutboxStore.save

    async def slow_save(self, record, *, conn=None):
        capturing.set()
        await release.wait()
        captured.append(record)
        return await save(self, record, conn=conn)

    monkeypatch.setattr(InMemoryOutboxStore, "save", slow_save)
    bus, user_id = EventBus(), uuid4()
    orch = _orch(bus, InMemoryPersonalityRepository())
    await event_bridge.initialize_event_bridge(event_bus=bus, use_mock=True, postgres_pool=None)
    try:
        detection = asyncio.create_task(orch.detect_personality(_detect(user_id)))
        await asyncio.wait_for(capturing.wait(), 2)

        async def erase() -> int:
            await orch.build_erasure().erase(str(user_id))
            return await service_plane.erase_user_events(user_id)

        erasure = asyncio.create_task(erase())
        done, _ = await asyncio.wait({erasure}, timeout=0.2)
        assert not done
        release.set()
        await detection
        assert await erasure == 1
    finally:
        release.set()
        await event_bridge.shutdown_event_bridge()
    [record] = captured
    assert (record.event_type, record.aggregate_id) == ("personality.profile.updated", user_id)
    assert bus.get_published_events() == []


def test_mvp_302_composition_hands_the_bus_to_the_orchestrator() -> None:
    bus = EventBus()
    runtime = SimpleNamespace(pg_pool=None, phi_codec=None, redis=None, event_plane=None)
    orch = personality_main.build_personality_orchestrator(runtime, personality_main.SETTINGS, llm_client=None,
                                                           event_bus=bus)
    assert orch._event_bus is bus


@pytest.mark.parametrize(("runtime_plane", "events_enabled", "erases"), [
    (True, True, True), (True, False, True),
    (False, True, True),  # the bridge then makes the plane itself (development only)
    (False, False, False)])
def test_mvp_302_composition_erases_the_event_rows_wherever_a_plane_runs(runtime_plane, events_enabled, erases) -> None:
    runtime = SimpleNamespace(pg_pool=None, phi_codec=None, redis=None,
                              event_plane=object() if runtime_plane else None)
    settings = personality_main.SETTINGS.model_copy(update={"events_enabled": events_enabled})
    orch = personality_main.build_personality_orchestrator(runtime, settings, llm_client=None)
    assert orch._erase_events is (service_plane.erase_user_events if erases else None)


def test_mvp_302_the_lifespan_publishes_on_the_bus_that_is_bridged(monkeypatch, tmp_path) -> None:
    """From the running app to the outbox row, and away again with the user's own erasure."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EVENTS_ENABLED", "false")  # the runtime's plane then needs no broker
    monkeypatch.setattr(service_plane, "_planes", {})
    monkeypatch.setattr(event_bridge, "_bridge", None)
    monkeypatch.setattr(personality_main, "SETTINGS",
                        personality_main.SETTINGS.model_copy(update={"events_enabled": True}))
    user_id = uuid4()
    with TestClient(personality_main.app) as client:
        state = personality_main.app.state
        orch = state.personality_orchestrator
        assert orch._event_bus is state.event_bus
        records = state.runtime.event_plane._outbox_store._records
        client.portal.call(orch.update_profile_from_scores, user_id, SCORES, AssessmentSource.LLM_ZERO_SHOT)
        assert [(row.event_type, row.aggregate_id) for row in records.values()] == [
            ("personality.profile.updated", user_id)]
        client.portal.call(orch.delete_user_data, user_id)
        assert records == {}


async def test_mvp_302_forget_user_leaves_events_without_that_user() -> None:
    bus, user_id = EventBus(), uuid4()
    other = DomainEvent()
    await bus.publish_batch([ProfileUpdatedEvent.create(uuid4(), user_id, assessment_count=1, version=2), other])
    bus.forget_user(user_id)
    assert bus.get_published_events() == [other]


# ------------------------------------------------------------------ the service's own erasure (DELETE /user/{user_id})


@pytest.fixture
async def bridged_bus(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.delenv("EVENTS_ENABLED", raising=False)
    monkeypatch.setattr(service_plane, "_planes", {})
    monkeypatch.setattr(event_bridge, "_bridge", None)
    bus = EventBus()
    await event_bridge.initialize_event_bridge(event_bus=bus, use_mock=True, postgres_pool=None)
    yield bus
    await event_bridge.shutdown_event_bridge()


def _users_with_rows() -> list:
    records = service_plane.get_service_event_plane("personality-service")._outbox_store._records
    return [row.aggregate_id for row in records.values()]


@pytest.mark.parametrize("repo", [InMemoryPersonalityRepository, None])
async def test_mvp_302_the_direct_erasure_removes_the_event_rows_of_that_user_only(bridged_bus, repo) -> None:
    acting = []

    async def erase_events(user_id) -> int:
        acting.append(get_current_user_id())
        return await service_plane.erase_user_events(user_id)

    orch = _orch(bridged_bus, repo and repo(), erase_events)
    erased, kept = uuid4(), uuid4()
    for user_id in (erased, kept):
        await orch.detect_personality(_detect(user_id))
    assert _users_with_rows() == [erased, kept]
    report = await orch.delete_user_data(erased)
    assert _users_with_rows() == [kept]
    assert report.deleted == ({"personality_postgres": 1} if repo else {}) | {"event_tables": 1}
    assert acting == [str(erased)]


@pytest.mark.parametrize("repo", [InMemoryPersonalityRepository, None])
async def test_mvp_302_the_direct_erasure_waits_for_an_event_that_is_being_captured(
        monkeypatch, bridged_bus, repo) -> None:
    capturing, release = asyncio.Event(), asyncio.Event()
    save = InMemoryOutboxStore.save

    async def slow_save(self, record, *, conn=None):
        capturing.set()
        await release.wait()
        return await save(self, record, conn=conn)

    monkeypatch.setattr(InMemoryOutboxStore, "save", slow_save)
    orch, user_id = _orch(bridged_bus, repo and repo(), service_plane.erase_user_events), uuid4()
    detection = asyncio.create_task(orch.detect_personality(_detect(user_id)))
    await asyncio.wait_for(capturing.wait(), 2)
    erasure = asyncio.create_task(orch.delete_user_data(user_id))
    done, _ = await asyncio.wait({erasure}, timeout=0.2)
    release.set()
    await detection
    assert not done and (await erasure).deleted["event_tables"] == 1
    assert _users_with_rows() == [] and bridged_bus.get_published_events() == []


@pytest.mark.parametrize("repo", [InMemoryPersonalityRepository, None])
async def test_mvp_302_event_rows_that_stay_make_the_direct_erasure_incomplete(repo) -> None:
    async def fail(user_id) -> int:
        raise RuntimeError("synthetic event store failure")

    store, user_id = repo and repo(), uuid4()
    orch = _orch(EventBus(), store, fail)
    await orch.detect_personality(_detect(user_id))
    with pytest.raises(ErasureIncomplete) as failure:
        await orch.delete_user_data(user_id)
    assert set(failure.value.failed) == {"event_tables"}
    assert store is None or await store.get_profile_by_user(user_id) is None


async def test_mvp_302_a_failed_profile_erase_still_removes_the_event_rows(bridged_bus) -> None:
    class _EraseFailsRepo(InMemoryPersonalityRepository):
        async def delete_user_data(self, user_id) -> int:
            raise RuntimeError("synthetic store failure")

    orch, user_id = _orch(bridged_bus, _EraseFailsRepo(), service_plane.erase_user_events), uuid4()
    await orch.detect_personality(_detect(user_id))
    with pytest.raises(ErasureIncomplete) as failure:
        await orch.delete_user_data(user_id)
    assert set(failure.value.failed) == {"personality_postgres"} and _users_with_rows() == []


async def test_mvp_302_the_account_deletion_keeps_its_own_event_erasure() -> None:
    """The ``user.deleted`` consumer erases the event rows itself, under the same store name."""
    orch = _orch(EventBus(), InMemoryPersonalityRepository(), service_plane.erase_user_events)
    assert orch.build_erasure().store_names == ("personality_postgres",)


async def test_mvp_302_a_tombstone_of_another_process_forgets_the_users_events() -> None:
    bus, repo = EventBus(), InMemoryPersonalityRepository()
    here, elsewhere = _orch(bus, repo), _orch(EventBus(), repo)
    erased, kept = uuid4(), uuid4()
    for user_id in (erased, kept):
        await here.detect_personality(_detect(user_id))
    await elsewhere.delete_user_data(erased)
    with pytest.raises(ProfileErasedError):
        await here.detect_personality(_detect(erased))
    assert [event.user_id for event in bus.get_published_events()] == [kept]
