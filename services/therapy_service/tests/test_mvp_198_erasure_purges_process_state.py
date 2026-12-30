"""MVP-198 / MVP-097: erasure purges in-process therapy state, the erased session can never be used or re-created, and
the service erases on ``user.deleted``."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import fakeredis.aioredis
import httpx
import pytest
from structlog.testing import capture_logs

from services.therapy_service.src import main as therapy_main
from services.therapy_service.src.domain import service as service_module
from services.therapy_service.src.domain.homework import HomeworkManager
from services.therapy_service.src.domain.progress import (
    InstrumentType,
    MeasureType,
    ProgressTracker,
)
from services.therapy_service.src.domain.service import TherapyOrchestrator
from services.therapy_service.src.domain.session_manager import SessionManager
from services.therapy_service.src.domain.technique_selector import TechniqueSelector
from services.therapy_service.src.domain.treatment_planner import TreatmentPlanner
from services.therapy_service.src.events import EventBus, SessionStartedEvent
from services.therapy_service.src.infrastructure import repository as repository_module
from services.therapy_service.src.infrastructure.context_assembler import (
    ContextAssembler,
    ContextAssemblerSettings,
    MemoryContext,
)
from services.therapy_service.src.infrastructure.gdpr import build_user_data_erasure
from services.therapy_service.src.infrastructure.redis_session_repository import (
    RedisSessionRepository,
)
from services.therapy_service.src.infrastructure.repository import create_unit_of_work
from services.therapy_service.src.schemas import SessionPhase
from services.therapy_service.tests.runtime_fakes import (
    CapturingPublisher,
    end_erasure_lock,
    fake_runtime,
)
from solace_clinical import screen_text
from solace_events.schemas import EventMetadata, UserDeletedKafkaEvent
from solace_events.service_plane import (
    erase_user_events,
    shutdown_service_event_plane,
    start_service_event_plane,
)
from solace_infrastructure.gdpr.consumer import erasure_group_id
from solace_infrastructure.runtime.bootstrap import (
    ServiceRuntime,
    stop_service_runtime,
)
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user
from solace_testing.contracts import load_event_contracts, verify_event_producer

SERVICE = "therapy-service"
GROUP = erasure_group_id(SERVICE)
EVENTS = Path(__file__).resolve().parents[3] / "tests" / "contracts" / "events"
WORRY = "I worry about everything at work"
STORES = ("therapy_redis", "therapy_sessions", "treatment_plans", "outcome_measures")


@pytest.fixture(scope="module", autouse=True)
def _warm_lexicon() -> None:
    screen_text("warm up")


class _ZeroRepo:
    async def delete_user_data(self, user_id) -> int:
        return 0


def _redis():
    return fakeredis.aioredis.FakeRedis(decode_responses=True)


def _service(client, **parts) -> TherapyOrchestrator:
    """A service with every store that the composition gives it."""
    store = RedisSessionRepository(client=client)
    rows = _ZeroRepo()
    return TherapyOrchestrator(
        technique_selector=TechniqueSelector(), session_manager=SessionManager(), treatment_planner=TreatmentPlanner(),
        homework_manager=HomeworkManager(), progress_tracker=ProgressTracker(), event_bus=EventBus(),
        session_store=store, user_data_erasure=build_user_data_erasure(
            treatment_plan_repo=rows, session_repo=rows, outcome_repo=rows, redis_session_repo=store), **parts)


async def _live_session(orch, uid: UUID) -> UUID:
    """A session with a turn in the phase in which techniques and homework are given, and a score."""
    sid = (await orch.start_session(uid, uuid4(), {"diagnosis": "Anxiety"})).session_id
    orch._session_manager.get_session(sid).current_phase = SessionPhase.WORKING
    assert (await orch.process_message(sid, uid, WORRY, [])).success is True
    orch._progress_tracker.record_score(uid, InstrumentType.PHQ9, 12)
    return sid


def _held(orch, uid: UUID) -> dict[str, int]:
    """How much each part of the process holds of the user."""
    return {
        "sessions": len(orch._session_manager.get_user_sessions(uid)),
        "count": orch._session_manager.get_user_session_count(uid),
        "plans": len([p for p in orch._treatment_plans.values() if p.user_id == uid]),
        "planner": len(orch._treatment_planner.get_plans_for_user(uid)),
        "homework": len(orch._homework_manager.get_user_assignments(uid)),
        "techniques": len(orch._technique_selector._technique_usage_history.get(uid, [])),
        "scores": len(orch._progress_tracker.get_user_scores(uid)),
        "metrics": len(orch._progress_tracker.get_all_metrics(uid)),
        "events": len([e for e in orch._event_bus.get_published_events() if e.user_id == uid]),
    }


# ---- What the process holds ----

@pytest.mark.asyncio
async def test_mvp_198_erase_purges_every_in_process_store() -> None:
    client = _redis()
    orch, uid = _service(client), uuid4()
    await orch.initialize()
    manager, planner, homework = orch._session_manager, orch._treatment_planner, orch._homework_manager
    selector, tracker, bus = orch._technique_selector, orch._progress_tracker, orch._event_bus
    sid = await _live_session(orch, uid)
    assert all(_held(orch, uid).values())
    await orch.erase_user_data(uid)
    assert manager.get_session(sid) is None and manager.get_user_session_count(uid) == 0
    assert not [p for p in orch._treatment_plans.values() if p.user_id == uid]
    assert planner.get_plans_for_user(uid) == [] and homework.get_user_assignments(uid) == []
    assert uid not in selector._technique_usage_history and tracker.get_user_scores(uid) == []
    assert not [e for e in bus.get_published_events() if e.user_id == uid]
    result = await orch.process_message(sid, uid, "hello again", [])
    assert result.success is False and result.error_code == "SESSION_NOT_FOUND"
    assert [k async for k in client.scan_iter(match="solace:therapy:*")] == []


@pytest.mark.asyncio
async def test_mvp_198_the_purge_of_the_consumer_forgets_one_user_and_leaves_the_others() -> None:
    orch, gone, other = _service(_redis()), uuid4(), uuid4()
    await _live_session(orch, gone)
    kept = await _live_session(orch, other)
    before = _held(orch, other)
    for _ in range(2):  # safe to repeat
        await orch.purge_user_caches(gone)
        assert not any(_held(orch, gone).values())
    assert _held(orch, other) == before and all(before.values())
    refused = await orch.start_session(gone, uuid4(), {})
    assert (refused.success, refused.error_code) == (False, "SESSION_NOT_FOUND")
    assert not any(_held(orch, gone).values())
    assert (await orch.process_message(kept, other, WORRY, [])).success is True


@pytest.mark.asyncio
async def test_mvp_198_the_purge_forgets_the_memory_context_of_the_user() -> None:
    assembler, gone, other = ContextAssembler(ContextAssemblerSettings(memory_service_url="http://memory")), uuid4(), uuid4()
    for uid in (gone, other):
        assembler._cache[f"{uid}:{uuid4()}:0"] = (MemoryContext(assembled_context="synthetic"), 0.0)
    await _service(_redis(), context_assembler=assembler).purge_user_caches(gone)
    assert [key.partition(":")[0] for key in assembler._cache] == [str(other)]


@pytest.mark.asyncio
async def test_mvp_198_a_service_with_few_parts_can_be_purged() -> None:
    await TherapyOrchestrator().purge_user_caches(uuid4())


@pytest.mark.parametrize("part", ["planner", "homework", "selector", "tracker", "bus"])
@pytest.mark.asyncio
async def test_mvp_198_each_part_counts_what_it_purges(part) -> None:
    orch, gone, other = _service(_redis()), uuid4(), uuid4()
    for uid in (gone, other):
        await _live_session(orch, uid)
        await orch._event_bus.publish(SessionStartedEvent.create(uuid4(), uid, uuid4(), 2))
    parts = {"planner": orch._treatment_planner, "homework": orch._homework_manager, "bus": orch._event_bus,
             "selector": orch._technique_selector, "tracker": orch._progress_tracker}
    await asyncio.sleep(0.05)  # the event of the intervention goes out behind the reply (WS-11.F7)
    expected = {"planner": 1, "homework": 1, "selector": 1, "tracker": 1, "bus": 3}
    before = _held(orch, other)
    assert parts[part].purge_user(gone) == expected[part] and parts[part].purge_user(gone) == 0
    assert _held(orch, other) == before


def test_mvp_198_the_tracker_purges_a_user_who_has_only_a_baseline() -> None:
    tracker, uid = ProgressTracker(), uuid4()
    tracker.set_baseline(uid, MeasureType.SYMPTOM_SEVERITY, 12)
    tracker.purge_user(uid)
    assert tracker.get_all_metrics(uid) == []


def test_mvp_198_event_bus_history_is_bounded() -> None:
    assert EventBus()._published_events.maxlen == 1000


@pytest.mark.asyncio
async def test_mvp_198_the_bounded_history_still_purges_one_user() -> None:
    bus, gone, other = EventBus(), uuid4(), uuid4()
    for uid in (gone, None, other):
        await bus.publish(SessionStartedEvent(user_id=uid))
    assert bus.purge_user(gone) == 1
    assert [e.user_id for e in bus.get_published_events()] == [None, other] and bus._published_events.maxlen == 1000


@pytest.mark.asyncio
async def test_mvp_198_the_marks_in_the_process_are_bounded(monkeypatch) -> None:
    assert service_module.MAX_ERASED_USERS == 10_000
    monkeypatch.setattr(service_module, "MAX_ERASED_USERS", 2)
    orch, users = _service(_redis()), [uuid4() for _ in range(3)]
    for uid in (users[0], users[1], users[0], users[2]):
        await orch.purge_user_caches(uid)
    assert list(orch._erased_users) == [users[0], users[2]]  # the oldest goes first, and a repeat is a new mark


@pytest.mark.asyncio
async def test_mvp_198_a_living_account_can_start_again_when_the_lock_is_over() -> None:
    """The direct delete route erases this service only and leaves the account alive (ruling)."""
    client = _redis()
    orch, uid = _service(client), uuid4()
    old = await _live_session(orch, uid)
    await orch.erase_user_data(uid)
    assert (await orch.start_session(uid, uuid4(), {})).error_code == "SESSION_NOT_FOUND"
    await end_erasure_lock(uid, orch)
    start = await orch.start_session(uid, uuid4(), {"diagnosis": "Insomnia"})
    assert start.success is True and start.session_number == 1
    assert (await orch.process_message(start.session_id, uid, WORRY, [])).success is True
    held = _held(orch, uid)
    assert (held["sessions"], held["count"], held["events"], held["plans"]) == (1, 1, 1, 1)
    assert (await orch.process_message(old, uid, WORRY, [])).error_code == "SESSION_NOT_FOUND"
    assert _held(orch, uid) == held


# ---- The routes ----

@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["start", "message", "end"])
async def test_mvp_198_the_routes_answer_404_for_an_erased_user(path) -> None:
    orch, uid = _service(_redis()), uuid4()
    sid = await _live_session(orch, uid)
    app = therapy_main.create_application()
    app.state.therapy_orchestrator = orch
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=str(uid), token_type=TokenType.ACCESS, roles=["user"])
    route = "sessions/start" if path == "start" else f"sessions/{sid}/{path}"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        deleted = await client.delete(f"/api/v1/therapy/users/{uid}")
        assert deleted.status_code == 200 and tuple(deleted.json()["deleted"]) == STORES
        answer = await client.post(f"/api/v1/therapy/{route}", json={
            "user_id": str(uid), "session_id": str(sid), "treatment_plan_id": str(uuid4()), "message": WORRY})
    assert answer.status_code == 404 and "SESSION_NOT_FOUND" in answer.text and str(uid) not in answer.text


# ---- The consumer ----

class _Rows:
    """An in-memory repository that can erase a user, as the Postgres one does."""

    def __init__(self, repo) -> None:
        self._repo = repo

    def __getattr__(self, name: str):
        return getattr(self._repo, name)

    async def delete_user_data(self, user_id) -> int:
        rows = await self._repo.get_by_user(user_id) if hasattr(self._repo, "get_by_user") else []
        for row in rows:
            await self._repo.delete(getattr(row, "session_id", None) or row.plan_id)
        return len(rows)


@pytest.fixture
def rows(monkeypatch):
    """The unit of work of the composition: in memory, but it can erase."""
    uow = create_unit_of_work("memory")
    for name in ("treatment_plans", "sessions", "outcomes"):
        setattr(uow, name, _Rows(getattr(uow, name)))
    seen = {}

    def _create(*args, **kwargs):
        seen.update(kwargs)
        return uow

    monkeypatch.setattr(repository_module, "create_unit_of_work", _create)
    return SimpleNamespace(uow=uow, kwargs=seen)


@pytest.mark.asyncio
async def test_mvp_198_erasure_consumer_is_registered(monkeypatch, rows) -> None:
    calls = []
    monkeypatch.setattr(therapy_main, "register_user_erasure_consumer", lambda plane, **kw: calls.append((plane, kw)))
    consumer = asyncio.create_task(asyncio.Event().wait())

    async def _stop() -> None: ...

    plane = SimpleNamespace(publish=CapturingPublisher().publish, stop=_stop,
                            long_running_tasks=lambda: {f"consumer:{GROUP}": consumer})
    runtime = fake_runtime(redis=_redis(), event_plane=plane)
    components = await therapy_main.build_therapy_components(runtime, therapy_main.TherapyServiceAppSettings())
    assert calls and calls[0][0] is plane and calls[0][1]["service_name"] == SERVICE
    assert calls[0][1]["purge_caches"] == components.orchestrator.purge_user_caches
    assert calls[0][1]["erasure"] is components.user_data_erasure
    assert calls[0][1]["erasure"].store_names == STORES
    assert runtime.background_tasks == {f"consumer:{GROUP}": consumer}
    # Closers run in reverse: the drain stops the whole plane, so whatever can still page comes after it here.
    closers = list(runtime.shutdowns)
    assert closers.index("event_plane_drain") < closers.index("therapy_orchestrator")
    # Every row of a user is written only after a look at the marker of the same store.
    assert rows.kwargs["erased_until"] == components.session_store.erased_until
    assert components.orchestrator._erase_events is erase_user_events
    consumer.cancel()


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", ["event_plane", "rows"])
async def test_mvp_198_a_dev_start_that_cannot_erase_registers_nothing_and_says_so(monkeypatch, request, missing) -> None:
    calls = []
    monkeypatch.setattr(therapy_main, "register_user_erasure_consumer", lambda *a, **kw: calls.append(kw), raising=False)
    if missing != "rows":
        request.getfixturevalue("rows")
    plane = None if missing == "event_plane" else CapturingPublisher()
    with capture_logs() as logs:
        await therapy_main.build_therapy_components(
            fake_runtime(redis=_redis(), event_plane=plane), therapy_main.TherapyServiceAppSettings())
    assert calls == [] and [e["log_level"] for e in logs if e["event"] == "user_erasure_unavailable"] == ["warning"]


@pytest.fixture
async def plane(monkeypatch):
    async def audit(event_type, **kwargs) -> None: ...

    monkeypatch.setenv("EVENTS_ENABLED", "true")
    monkeypatch.setattr("solace_security.audit_runtime.audit", audit)
    plane = await start_service_event_plane(SERVICE, pool=None, strict=False, use_mock=True)
    yield plane
    await shutdown_service_event_plane()


@pytest.mark.asyncio
async def test_mvp_198_user_deleted_erases_the_user_in_the_running_service(plane, rows) -> None:
    redis, runtime = _redis(), ServiceRuntime(therapy_main.SPEC)
    runtime.redis, runtime.event_plane = redis, plane
    parts = await therapy_main.build_therapy_components(runtime, therapy_main.TherapyServiceAppSettings())
    orch, gone, other = parts.orchestrator, uuid4(), uuid4()
    for uid in (gone, other):
        ended = (await orch.start_session(uid, uuid4(), {})).session_id
        assert (await orch.end_session(ended, uid)).success is True
        await _live_session(orch, uid)
    event = UserDeletedKafkaEvent(user_id=gone, metadata=EventMetadata(source_service="user-service"))
    await plane._groups[GROUP].consumer._process_message("solace.users", 0, 0, json.dumps(event.to_dict()).encode())
    assert plane._dlq_store._records == {}
    assert not any(_held(orch, gone).values()) and all(_held(orch, other).values())
    assert await rows.uow.sessions.get_by_user(gone) == [] == await rows.uow.treatment_plans.get_by_user(gone)
    assert len(await rows.uow.sessions.get_by_user(other)) == 1
    assert len(await redis.keys("solace:therapy:session:*")) == 1 and await redis.keys(f"*{gone}*") == []
    assert (await orch.start_session(gone, uuid4(), {})).success is False

    [report] = [r.event_payload for r in plane._outbox_store._records.values() if r.event_type == "user.erasure.completed"]
    assert report["erasure_request_id"] == str(event.metadata.correlation_id) and report["user_id"] == str(gone)
    assert [report["stores"][name] for name in STORES] == [1, 1, 2, 0]
    [contract] = load_event_contracts(EVENTS / "therapy__user")  # MVP-357: what user-service is promised
    assert verify_event_producer(contract, report) == []
    assert set(report["stores"]) == set(contract.example["stores"])

    assert runtime.dead_background_task() is None
    task = plane.long_running_tasks()[f"consumer:{GROUP}"]
    task.cancel()
    await asyncio.wait({task})
    assert runtime.dead_background_task() == f"consumer:{GROUP}"
    await stop_service_runtime(runtime)
