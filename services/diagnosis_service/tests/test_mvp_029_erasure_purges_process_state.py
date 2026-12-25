"""MVP-121 / MVP-029 (diagnosis part): erasure removes the user's in-process copies, and the consumer is registered."""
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

from services.diagnosis_service.src import main as diagnosis_main
from services.diagnosis_service.src.domain import service as service_module
from services.diagnosis_service.src.domain.models import DiagnosisSessionNotFound
from services.diagnosis_service.src.domain.service import DiagnosisService
from services.diagnosis_service.src.domain.symptom_extractor import SymptomExtractor, SymptomExtractorSettings
from services.diagnosis_service.src.events import (
    EventDispatcher,
    HypothesisGeneratedEvent,
    SymptomExtractedEvent,
)
from services.diagnosis_service.src.infrastructure import postgres_repository
from services.diagnosis_service.src.schemas import DiagnosisPhase
from services.diagnosis_service.tests.fixtures import InMemoryDiagnosisRepository
from services.diagnosis_service.tests.runtime_fakes import CapturingPublisher, fake_runtime
from solace_clinical.phrases import load_phrase_set
from solace_common.enums import CrisisLevel
from solace_common.request_context import get_current_user_id
from solace_events.schemas import EventMetadata, UserDeletedKafkaEvent
from solace_events.service_plane import shutdown_service_event_plane, start_service_event_plane
from solace_infrastructure.gdpr.consumer import erasure_group_id
from solace_infrastructure.runtime.bootstrap import ServiceRuntime, stop_service_runtime
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user
from solace_security.phi_codec import PHICodec
from solace_testing.contracts import load_event_contracts, verify_event_producer

SERVICE = "diagnosis-service"
GROUP = erasure_group_id(SERVICE)
EVENTS = Path(__file__).resolve().parents[3] / "tests" / "contracts" / "events"
SAD = "I feel sad and tired"
CRISIS_TEXT = next(p.text for p in load_phrase_set().positive if p.min_level is CrisisLevel.CRITICAL)


def _codec() -> PHICodec:
    return PHICodec(active_key_id="test-k1", keys={"test-k1": bytes(range(32))}, search_salt=b"s" * 16,
                    allow_plaintext=False)


def _redis():
    return fakeredis.aioredis.FakeRedis(decode_responses=True)


async def _svc(**parts) -> DiagnosisService:
    svc = DiagnosisService(**{"symptom_extractor": SymptomExtractor(SymptomExtractorSettings()),
                              "repository": InMemoryDiagnosisRepository(), **parts})
    await svc.initialize()
    return svc


async def _assess(svc, uid, sid, message=SAD):
    return await asyncio.wait_for(
        svc.assess(user_id=uid, session_id=sid, message=message, conversation_history=[], existing_symptoms=[],
                   current_phase=DiagnosisPhase.RAPPORT, current_differential=None, user_context={}), 10)


# --- 1. what the process holds ------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mvp_029_erase_purges_every_in_process_copy() -> None:
    dispatcher = EventDispatcher()
    svc = await _svc(event_dispatcher=dispatcher)
    uid = uuid4()
    start = await svc.start_session(uid, "assessment", {}, None)
    await _assess(svc, uid, start.session_id)
    assert [e for e in dispatcher.get_event_log() if e.user_id == uid]
    await svc.delete_user_data(uid)
    assert start.session_id not in svc._active_sessions and uid not in svc._user_history
    assert uid not in svc._user_session_counts and not [e for e in dispatcher.get_event_log() if e.user_id == uid]
    with pytest.raises(DiagnosisSessionNotFound):
        await svc.start_session(uid, "assessment", {}, None)


@pytest.mark.asyncio
async def test_mvp_029_the_purge_of_the_consumer_marks_the_user_and_leaves_the_others_alone() -> None:
    dispatcher = EventDispatcher()
    svc = await _svc(event_dispatcher=dispatcher)
    gone, other = uuid4(), uuid4()
    sids = {}
    for uid in (gone, other):
        ended = (await svc.start_session(uid, "assessment", {}, None)).session_id
        await svc.end_session(uid, ended, False)
        sids[uid] = (await svc.start_session(uid, "assessment", {}, None)).session_id
        await _assess(svc, uid, sids[uid])
    before = [e for e in dispatcher.get_event_log() if e.user_id == other]
    await svc.purge_user_caches(gone)
    await svc.purge_user_caches(gone)  # safe to repeat
    assert list(svc._active_sessions) == [sids[other]] and list(svc._user_history) == [other]
    assert svc._user_session_counts == {other: 2} and dispatcher.get_event_log() == before != []
    for call in (svc.start_session(gone, "assessment", {}, None), _assess(svc, gone, sids[gone]),
                 svc.extract_symptoms(gone, sids[gone], SAD, [], []), svc.end_session(gone, sids[gone], False),
                 svc.get_session_state(sids[gone], gone)):
        with pytest.raises(DiagnosisSessionNotFound):
            await call
    assert (await svc.get_history(gone, 10, True, True)).sessions == []
    assert (await _assess(svc, other, sids[other])).degraded == []
    assert list(svc._active_sessions) == [sids[other]] and svc._user_session_counts == {other: 2}


def test_mvp_121_dispatcher_log_is_bounded() -> None:
    assert EventDispatcher()._event_log.maxlen == 1000


@pytest.mark.asyncio
async def test_mvp_121_the_dispatcher_purges_one_user_and_stays_bounded() -> None:
    dispatcher, gone, other = EventDispatcher(), uuid4(), uuid4()
    for uid in (gone, other, None, gone):
        await dispatcher.dispatch(HypothesisGeneratedEvent(user_id=uid, hypothesis_name="synthetic"))
    assert dispatcher.purge_user(gone) == 2 and dispatcher.purge_user(gone) == 0
    assert [e.user_id for e in dispatcher.get_event_log()] == [other, None]
    for _ in range(1100):
        await dispatcher.dispatch(SymptomExtractedEvent(user_id=other))
    assert len(dispatcher.get_event_log(limit=5000)) == dispatcher._event_log.maxlen == 1000


class _SlowExtractor(SymptomExtractor):
    """Holds the extraction of a turn until ``go``."""

    def __init__(self) -> None:
        super().__init__(SymptomExtractorSettings())
        self.reached, self.go = asyncio.Event(), asyncio.Event()

    async def extract(self, *args, **kwargs):
        self.reached.set()
        await self.go.wait()
        return await super().extract(*args, **kwargs)


@pytest.mark.asyncio
async def test_mvp_029_a_turn_that_ends_after_the_erasure_leaves_nothing_in_the_process() -> None:
    dispatcher, extractor = EventDispatcher(), _SlowExtractor()
    svc = await _svc(event_dispatcher=dispatcher, symptom_extractor=extractor)
    uid = uuid4()
    sid = (await svc.start_session(uid, "assessment", {}, None)).session_id
    turn = asyncio.create_task(_assess(svc, uid, sid))
    await asyncio.wait_for(extractor.reached.wait(), 10)
    await svc.delete_user_data(uid)
    extractor.go.set()
    with pytest.raises(DiagnosisSessionNotFound):
        await turn
    assert dispatcher.get_event_log() == [] and svc._active_sessions == {} and svc._user_history == {}


@pytest.mark.asyncio
async def test_mvp_029_an_erasure_without_any_store_is_an_error_and_still_purges_the_process() -> None:
    """Nobody may report an erasure that no store has done."""
    svc = await _svc(repository=None)
    uid = uuid4()
    await svc.start_session(uid, "assessment", {}, None)
    with pytest.raises(RuntimeError, match="no registered store"):
        await svc.delete_user_data(uid)
    assert svc._active_sessions == {} and svc._user_session_counts == {}


@pytest.mark.asyncio
async def test_mvp_029_the_marks_in_the_process_are_bounded_and_expire(monkeypatch) -> None:
    monkeypatch.setattr(service_module, "MAX_ERASED_USERS", 2, raising=False)
    monkeypatch.setattr(service_module, "ERASED_MARKER_TTL_SECONDS", 0.2, raising=False)
    svc = await _svc()
    first, second, third = uuid4(), uuid4(), uuid4()
    for uid in (first, second, first, third):
        await svc.purge_user_caches(uid)
    assert list(svc._erased_users) == [first, third]  # the oldest mark goes first, and a repeat is a new mark
    with pytest.raises(DiagnosisSessionNotFound):
        await svc.start_session(third, "assessment", {}, None)
    await asyncio.sleep(0.25)  # the direct delete route leaves the account alive (ruling)
    assert (await svc.start_session(third, "assessment", {}, None)).session_number == 1


@pytest.mark.asyncio
async def test_mvp_029_the_erasure_acts_as_the_erased_user() -> None:
    """The tables are under RLS: as an admin, or as nobody, the delete would find no row and look complete."""
    seen = []

    class _Repository(InMemoryDiagnosisRepository):
        async def delete_user_data(self, user_id):
            seen.append(get_current_user_id())
            return await super().delete_user_data(user_id)

    svc, uid = await _svc(repository=_Repository()), uuid4()
    await svc.delete_user_data(uid)
    assert seen == [str(uid)] and get_current_user_id() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("by", ["route", "consumer"])
async def test_mvp_029_without_redis_the_process_itself_refuses_the_user_from_the_first_delete_on(by) -> None:
    """The consumer purges the process last. An end or a start in between would bring rows back."""
    refused = []

    class _Repository(InMemoryDiagnosisRepository):
        async def delete_user_data(self, user_id):
            await _started_is_refused()
            return await super().delete_user_data(user_id)

    async def _started_is_refused() -> None:
        with pytest.raises(DiagnosisSessionNotFound):
            await svc.start_session(uid, "assessment", {}, None)
        refused.append(svc._active_sessions)

    svc, uid = await _svc(repository=_Repository()), uuid4()
    await svc.start_session(uid, "assessment", {}, None)
    await (svc.delete_user_data(uid) if by == "route" else svc.build_erasure().erase(str(uid)))
    await _started_is_refused()
    assert refused == [{}, {}]


# --- 2. a crisis of an erased user --------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("extract_only", [False, True], ids=["assess", "extract"])
@pytest.mark.parametrize("fails", [False, True], ids=["page-sent", "page-lost"])
async def test_mvp_029_a_crisis_message_of_an_erased_user_still_pages_once(extract_only, fails) -> None:
    """The user can still write until the token ends. Safety comes before the clean-up."""
    publisher = CapturingPublisher(RuntimeError("synthetic") if fails else None)
    dispatcher = EventDispatcher()
    svc = await _svc(event_publisher=publisher.publish, event_dispatcher=dispatcher)
    uid = uuid4()
    sid = (await svc.start_session(uid, "assessment", {}, None)).session_id
    await svc.delete_user_data(uid)
    with pytest.raises(DiagnosisSessionNotFound) as refused:
        await (svc.extract_symptoms(uid, sid, CRISIS_TEXT, [], []) if extract_only
               else _assess(svc, uid, sid, CRISIS_TEXT))
    assert [e.user_id for e in publisher.events] == ([] if fails else [uid])
    assert refused.value.degraded == (["crisis_event_publish_failed"] if fails else [])
    assert dispatcher.get_event_log() == [] and not svc._unread_crises


# --- 3. the routes ------------------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("session", ["unknown", "of-another-user"])
@pytest.mark.parametrize("message", [SAD, CRISIS_TEXT], ids=["ordinary", "crisis"])
@pytest.mark.parametrize("path", ["session/start", "extract-symptoms", "assess", "session/end"])
async def test_mvp_029_the_routes_answer_404_for_an_erased_user(path, message, session) -> None:
    """A 500 would make the orchestrator send the message, and page, again. And an erased user learns nothing of the
    session of somebody else."""
    publisher = CapturingPublisher()
    svc, uid, sid = await _svc(event_publisher=publisher.publish), uuid4(), uuid4()
    if session == "of-another-user":
        sid = (await svc.start_session(uuid4(), "assessment", {}, None)).session_id
    app = diagnosis_main.create_application()
    app.state.diagnosis_service = svc
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=str(uid), token_type=TokenType.ACCESS, roles=["user"])
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        deleted = await client.delete(f"/api/v1/diagnosis/user/{uid}")
        assert (deleted.status_code, deleted.content) == (204, b"")
        answer = await client.post(f"/api/v1/diagnosis/{path}", json={
            "user_id": str(uid), "session_id": str(sid), "session_type": "assessment", "message": message})
    assert answer.status_code == 404 and "SESSION_NOT_FOUND" in answer.text and str(uid) not in answer.text
    assert len(publisher.events) == (message == CRISIS_TEXT and path in ("extract-symptoms", "assess"))


# --- 4. the consumer ----------------------------------------------------------------------------------------


def _pool_and_repository(monkeypatch) -> InMemoryDiagnosisRepository:
    repo = InMemoryDiagnosisRepository()
    monkeypatch.setattr(postgres_repository, "PostgresDiagnosisRepository", lambda codec: repo)
    return repo


@pytest.mark.asyncio
async def test_mvp_029_erasure_consumer_is_registered(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(diagnosis_main, "register_user_erasure_consumer", lambda plane, **kw: calls.append((plane, kw)))
    consumer = asyncio.create_task(asyncio.Event().wait())

    async def stop() -> None: ...

    # the composition reads plane.publish, and watch_late_consumer the tasks and stop
    plane = SimpleNamespace(publish=CapturingPublisher().publish, stop=stop,
                            long_running_tasks=lambda: {f"consumer:{GROUP}": consumer})
    runtime = fake_runtime(redis=_redis(), pg_pool=object(), event_plane=plane, phi_codec=_codec())
    components = await diagnosis_main.build_diagnosis_components(runtime, diagnosis_main.DiagnosisServiceAppSettings())
    assert calls and calls[0][0] is plane and calls[0][1]["service_name"] == SERVICE
    assert calls[0][1]["purge_caches"] == components.service.purge_user_caches
    # Redis first: its deleter sets the marker, which must be there before a row is deleted.
    assert calls[0][1]["erasure"].store_names == ("diagnosis_redis_session", "diagnosis_postgres")
    assert runtime.background_tasks == {f"consumer:{GROUP}": consumer}
    # The drain stops the whole plane, and closers run in reverse: what still pages at shutdown is registered after it.
    assert list(runtime.shutdowns)[0] == "event_plane_drain" and "diagnosis_service" in runtime.shutdowns
    consumer.cancel()


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", ["event_plane", "pg_pool", "phi_codec"])
async def test_mvp_029_a_dev_start_that_cannot_erase_says_so_and_reports_no_erasure(monkeypatch, missing) -> None:
    calls = []
    monkeypatch.setattr(diagnosis_main, "register_user_erasure_consumer", lambda *a, **kw: calls.append(kw))
    parts = {"pg_pool": object(), "phi_codec": _codec(),
             "event_plane": SimpleNamespace(publish=CapturingPublisher().publish, long_running_tasks=dict)}
    del parts[missing]
    with capture_logs() as logs:
        await diagnosis_main.build_diagnosis_components(
            fake_runtime(redis=_redis(), **parts), diagnosis_main.DiagnosisServiceAppSettings())
    assert calls == [] and [e["log_level"] for e in logs if e["event"] == "user_erasure_unavailable"] == ["warning"]


@pytest.fixture
async def plane(monkeypatch):
    async def audit(event_type, **kwargs) -> None: ...

    monkeypatch.setenv("EVENTS_ENABLED", "true")
    monkeypatch.setattr("solace_security.audit_runtime.audit", audit)
    plane = await start_service_event_plane(SERVICE, pool=None, strict=False, use_mock=True)
    yield plane
    await shutdown_service_event_plane()


async def _deliver(plane, user_id: UUID):
    event = UserDeletedKafkaEvent(user_id=user_id, metadata=EventMetadata(source_service="user-service"))
    consumer = plane._groups[GROUP].consumer
    await consumer._process_message("solace.users", 0, 0, json.dumps(event.to_dict()).encode())
    return event


def _sent(plane, event_type: str) -> list[dict]:
    return [r.event_payload for r in plane._outbox_store._records.values() if r.event_type == event_type]


@pytest.mark.asyncio
async def test_mvp_029_user_deleted_erases_the_user_in_the_running_service(monkeypatch, plane) -> None:
    repo, redis = _pool_and_repository(monkeypatch), _redis()
    runtime = ServiceRuntime(diagnosis_main.SPEC)
    runtime.redis, runtime.pg_pool, runtime.event_plane, runtime.phi_codec = redis, object(), plane, _codec()
    parts = await diagnosis_main.build_diagnosis_components(runtime, diagnosis_main.DiagnosisServiceAppSettings())
    svc, gone, other = parts.service, uuid4(), uuid4()
    for uid in (gone, other):
        await svc.end_session(uid, (await svc.start_session(uid, "assessment", {}, None)).session_id, False)
        await svc.start_session(uid, "assessment", {}, None)
    event = await _deliver(plane, gone)
    assert plane._dlq_store._records == {}
    assert await repo.list_user_sessions(gone) == [] and len(await repo.list_user_sessions(other)) == 1
    assert {s.user_id for s in svc._active_sessions.values()} == {other} == set(svc._user_history)
    assert len(await redis.keys("solace:diagnosis:session:*")) == 1 and await redis.keys(f"*{gone}*") == []
    with pytest.raises(DiagnosisSessionNotFound):
        await svc.start_session(gone, "assessment", {}, None)

    [report] = _sent(plane, "user.erasure.completed")
    assert report["erasure_request_id"] == str(event.metadata.correlation_id) and report["user_id"] == str(gone)
    assert (report["stores"]["diagnosis_postgres"], report["stores"]["diagnosis_redis_session"]) == (1, 1)
    [contract] = load_event_contracts(EVENTS / "diagnosis__user")  # MVP-357: what user-service is promised
    assert verify_event_producer(contract, report) == []
    assert set(report["stores"]) == set(contract.example["stores"])

    assert runtime.dead_background_task() is None
    task = plane.long_running_tasks()[f"consumer:{GROUP}"]
    task.cancel()
    await asyncio.wait({task})
    assert runtime.dead_background_task() == f"consumer:{GROUP}"
    await stop_service_runtime(runtime)
