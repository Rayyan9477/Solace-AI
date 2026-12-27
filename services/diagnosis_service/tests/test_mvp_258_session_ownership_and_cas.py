"""MVP-258 / MVP-192 (diagnosis half): foreign and unknown sessions are errors, Redis is read through, and persistence
never fails a crisis turn. The crisis message is one of the shared phrase set and is never written here.
"""
from __future__ import annotations

import asyncio
import functools
import json
import time
from types import SimpleNamespace
from uuid import uuid4

import fakeredis
import fakeredis.aioredis
import httpx
import pytest
import redis.exceptions
from structlog.testing import capture_logs

from services.diagnosis_service.src import api as diagnosis_api
from services.diagnosis_service.src.domain import service as service_module
from services.diagnosis_service.src.domain.models import (
    DiagnosisSessionForbidden,
    DiagnosisSessionNotFound,
    SessionState,
)
from services.diagnosis_service.src.domain.service import CRISIS_SAFETY_QUESTION, DiagnosisService
from services.diagnosis_service.src.domain.symptom_extractor import SymptomExtractor, SymptomExtractorSettings
from services.diagnosis_service.src.infrastructure.redis_session_repository import (
    DiagnosisSessionRedisSettings,
    DiagnosisSessionStore,
    SessionPersistConflict,
    adopt_stored_copy,
    build_session_store,
)
from services.diagnosis_service.src.main import create_application
from services.diagnosis_service.src.schemas import (
    DiagnosisPhase,
    DifferentialDTO,
    HypothesisDTO,
    ReasoningStep,
    ReasoningStepResultDTO,
    SymptomDTO,
    SymptomType,
)
from services.diagnosis_service.tests.runtime_fakes import CapturingPublisher
from solace_clinical.phrases import load_phrase_set
from solace_common.enums import CrisisLevel
from solace_events.errors import EventPublishError
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, authorize_subject, get_current_user

MARKER = "zqxmarker"
CRISIS_TEXT = f"{next(p.text for p in load_phrase_set().positive if p.min_level is CrisisLevel.CRITICAL)}. {MARKER}"
CALM = f"We planted tomatoes and watched a film on Saturday {MARKER}"
UNAVAILABLE, NOT_STORED = "session_store_unavailable", "session_persist_failed"
CRISIS = DiagnosisPhase.CRISIS
pytestmark = pytest.mark.asyncio


class _Store(DiagnosisSessionStore):
    """A store whose calls fail or hang on demand. ``before_save`` runs once, just before the next write."""

    def __init__(self, server: fakeredis.FakeServer | None = None) -> None:
        # The merge tests count the steps of more turns than the store keeps by default (WS-16.9).
        super().__init__(DiagnosisSessionRedisSettings(max_reasoning_steps=100),
                         client=fakeredis.aioredis.FakeRedis(server=server or fakeredis.FakeServer(),
                                                             decode_responses=True))
        self.read = self.write = self.before_save = None
        self.saves = 0

    @staticmethod
    async def _fault(fault) -> None:
        if fault == "hangs":
            await asyncio.sleep(30)
        elif fault is not None:
            raise fault

    async def get_session(self, session_id):
        await self._fault(self.read)
        return await super().get_session(session_id)

    async def try_save_session(self, session):
        await self._fault(self.write)
        hook, self.before_save = self.before_save, None
        if hook is not None:
            await hook()
        self.saves += 1
        return await super().try_save_session(session)

    async def spoil(self, session_id, blob: str) -> None:
        await self._client.set(self._session_key(session_id), blob)


class _AlwaysConflictStore(DiagnosisSessionStore):
    async def save_session_cas_merge(self, session, max_retries: int = 5, **_):
        raise SessionPersistConflict(session.session_id)


class _Repository:
    async def save_completed_session(self, session, record, *, event=None, publish=None, is_erased=None):
        return None

    async def delete_user_data(self, user_id):
        return 0

    async def list_user_sessions(self, user_id, limit=10):
        return []


class _Extractor:
    """Reports the named symptoms and no risk, after ``seconds``."""

    def __init__(self, *names: str, seconds: float = 0) -> None:
        self._names, self._seconds = names, seconds

    async def extract(self, message, history, existing):
        await asyncio.sleep(self._seconds)
        return SimpleNamespace(symptoms=[_symptom(name) for name in self._names], temporal_info={},
                               contextual_factors=[], risk_indicators=[], risk_level=CrisisLevel.NONE)


def _symptom(name: str, **fields) -> SymptomDTO:
    return SymptomDTO(symptom_id=uuid4(), name=name, description="synthetic", symptom_type=SymptomType.EMOTIONAL,
                      **fields)


def _differential(name: str) -> DifferentialDTO:
    return DifferentialDTO(primary=HypothesisDTO(hypothesis_id=uuid4(), name=name, confidence="0.6"))


def _chain(text: str) -> list[ReasoningStepResultDTO]:
    """The steps of one turn. As in a real turn, the details hold objects that JSON gives back as plain values."""
    return [ReasoningStepResultDTO(step=step, input_summary=text, output_summary=text,
                                   details={"symptoms": [_symptom("low_mood")], "id": uuid4()})
            for step in ReasoningStep]


def _turn_messages(text: str, reply: str = "reply") -> list[dict[str, str]]:
    return [{"role": "user", "content": text}, {"role": "assistant", "content": f"{reply} to {text}"}]


def _svc(store=None, publisher=None, extractor=None, repository=None) -> DiagnosisService:
    return DiagnosisService(symptom_extractor=extractor or SymptomExtractor(SymptomExtractorSettings()),
                            session_store=store, repository=repository,
                            event_publisher=(publisher or CapturingPublisher()).publish)


async def _started(svc):
    await svc.initialize()
    uid = uuid4()
    return uid, (await svc.start_session(uid, "assessment", {}, None)).session_id


async def _assess(svc, uid, sid, message=CALM):
    return await asyncio.wait_for(
        svc.assess(user_id=uid, session_id=sid, message=message, conversation_history=[], existing_symptoms=[],
                   current_phase=DiagnosisPhase.RAPPORT, current_differential=None, user_context={}), 10)


def _asks_for_safety(result) -> bool:
    return result.phase is CRISIS and result.response_text.endswith(CRISIS_SAFETY_QUESTION)


each_message = pytest.mark.parametrize("message", [CALM, CRISIS_TEXT], ids=["ordinary", "crisis"])


# --- 1. a session of another user, and a session that does not exist ----------------------------------------


async def test_mvp_258_foreign_session_is_forbidden() -> None:
    svc = _svc()
    owner, sid = await _started(svc)
    with pytest.raises(DiagnosisSessionForbidden):
        await _assess(svc, uuid4(), sid)
    with pytest.raises(DiagnosisSessionForbidden):
        await svc.end_session(uuid4(), sid, False)
    with pytest.raises(DiagnosisSessionForbidden):
        await svc.challenge_hypothesis(sid, uuid4(), user_id=str(uuid4()))
    with pytest.raises(DiagnosisSessionForbidden):
        await svc.get_session_state(sid, uuid4())
    session = svc._active_sessions[sid]
    assert session.user_id == owner and session.messages == []


async def test_mvp_258_unknown_session_is_not_found() -> None:
    extractor = _Extractor()
    extractor.extract = None  # an unknown session is refused before the chain, which would fail here
    svc = _svc(extractor=extractor)
    for call in (_assess(svc, uuid4(), uuid4()), svc.end_session(uuid4(), uuid4(), True),
                 svc.get_session_state(uuid4(), uuid4()), svc.get_session_state(uuid4()),
                 svc.challenge_hypothesis(uuid4(), uuid4(), user_id=str(uuid4()))):
        with pytest.raises(DiagnosisSessionNotFound):
            await call


@pytest.mark.parametrize("known", [True, False], ids=["foreign", "unknown"])
async def test_mvp_258_a_refused_crisis_still_publishes_and_leaves_no_trace_of_its_text(known) -> None:
    publisher = CapturingPublisher()
    svc = _svc(publisher=publisher)
    _, sid = await _started(svc)
    caller, sid = uuid4(), sid if known else uuid4()
    with capture_logs() as logs, pytest.raises(
            DiagnosisSessionForbidden if known else DiagnosisSessionNotFound) as refused:
        await _assess(svc, caller, sid, CRISIS_TEXT)
    assert [(e.user_id, e.session_id) for e in publisher.events] == [(caller, sid)]
    assert refused.value.degraded == []
    assert MARKER not in json.dumps([logs, str(refused.value)], default=str)


@pytest.mark.parametrize("known", [True, False], ids=["foreign", "unknown"])
async def test_mvp_258_a_refusal_says_that_the_page_was_lost(known) -> None:
    svc = _svc(publisher=CapturingPublisher(fail=EventPublishError("synthetic")))
    _, sid = await _started(svc)
    with pytest.raises((DiagnosisSessionForbidden, DiagnosisSessionNotFound)) as refused:
        await _assess(svc, uuid4(), sid if known else uuid4(), CRISIS_TEXT)
    assert refused.value.degraded == ["crisis_event_publish_failed"]


async def test_mvp_258_state_reads_through_redis_after_a_restart() -> None:
    server = fakeredis.FakeServer()
    first, second = _svc(store=_Store(server)), _svc(store=_Store(server))
    owner, sid = await _started(first)
    state = await second.get_session_state(sid, owner)
    assert (state["session_id"], state["user_id"], state["degraded"]) == (str(sid), str(owner), [])
    with pytest.raises(DiagnosisSessionForbidden):
        await _svc(store=_Store(server)).get_session_state(sid, uuid4())


async def test_mvp_258_state_shows_the_newer_turn_of_another_worker() -> None:
    server = fakeredis.FakeServer()
    first, second = _svc(store=_Store(server)), _svc(store=_Store(server))
    owner, sid = await _started(first)
    await _assess(second, owner, sid, CRISIS_TEXT)
    assert (await first.get_session_state(sid, owner))["phase"] == CRISIS.value


async def test_mvp_258_challenge_reads_through_redis_after_a_restart() -> None:
    store = _Store()
    session = SessionState(user_id=uuid4(), differential=_differential("synthetic disorder"))
    await store.save_session_cas_merge(session)
    target = session.differential.primary.hypothesis_id
    result = await _svc(store=store).challenge_hypothesis(session.session_id, target, user_id=str(session.user_id))
    assert result.challenges and result.degraded == []


# --- 2. the HTTP contract -----------------------------------------------------------------------------------

NOT_FOUND = (404, {"detail": {"code": "SESSION_NOT_FOUND", "message": "Diagnosis session not found"}})
FORBIDDEN = (403, {"detail": {"code": "USER_ID_MISMATCH", "message": "Session belongs to another user"}})


async def _call(svc, caller, method: str, path: str, role: str = "user", **request) -> httpx.Response:
    app = create_application()
    app.state.diagnosis_service = svc
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=str(caller), token_type=TokenType.ACCESS, roles=[role], mfa=role != "user")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        return await client.request(method, f"/api/v1/diagnosis/{path}", **request)


def _requests(caller, sid) -> dict[str, tuple]:
    body = {"user_id": str(caller), "session_id": str(sid)}
    return {"assess": ("POST", "assess", {"json": {**body, "message": CRISIS_TEXT}}),
            "end": ("POST", "session/end", {"json": body}),
            "state": ("GET", f"session/{sid}/state", {}),
            "challenge": ("POST", f"challenge/{sid}", {"params": {"hypothesis_id": str(uuid4())}})}


@pytest.mark.parametrize("known", [True, False], ids=["foreign", "unknown"])
@pytest.mark.parametrize("route", ["assess", "end", "state", "challenge"])
async def test_mvp_258_api_maps_ownership_to_status(route, known) -> None:
    svc, caller = _svc(), uuid4()
    _, sid = await _started(svc)
    method, path, request = _requests(caller, sid if known else uuid4())[route]
    response = await _call(svc, caller, method, path, **request)
    assert (response.status_code, response.json()) == (FORBIDDEN if known else NOT_FOUND)


class _NobodyIsAssigned:
    async def is_assigned(self, clinician_id, subject_user_id):
        return False

    async def acknowledged_recent_episode(self, clinician_id, subject_user_id, *, within_hours=72):
        return False


@pytest.mark.parametrize("role", ["clinician", "admin"])
@pytest.mark.parametrize("route", ["state", "challenge"])
async def test_mvp_258_a_role_alone_opens_no_foreign_session(monkeypatch, route, role) -> None:
    """D-21 (WS-16.14): a clinician needs an assignment, and an admin has no path to the data."""
    monkeypatch.setattr(diagnosis_api, "authorize_subject",
                        functools.partial(authorize_subject, checker=_NobodyIsAssigned()), raising=False)
    svc, caller = _svc(), uuid4()
    _, sid = await _started(svc)
    method, path, request = _requests(caller, sid)[route]
    response = await _call(svc, caller, method, path, role, **request)
    assert (response.status_code, response.json()) == FORBIDDEN


@pytest.mark.parametrize("known", [True, False], ids=["foreign", "unknown"])
async def test_mvp_258_the_body_of_a_refusal_reports_a_lost_page(known) -> None:
    svc, caller = _svc(publisher=CapturingPublisher(fail=EventPublishError("synthetic"))), uuid4()
    _, sid = await _started(svc)
    method, path, request = _requests(caller, sid if known else uuid4())["assess"]
    response = await _call(svc, caller, method, path, **request)
    status, body = FORBIDDEN if known else NOT_FOUND
    assert response.status_code == status
    assert response.json()["detail"] == {**body["detail"], "degraded": ["crisis_event_publish_failed"]}


# --- 3. a store that cannot be read is not an unknown session -----------------------------------------------

FAULTS = [pytest.param(redis.exceptions.ConnectionError(MARKER), id="down"),
          pytest.param(OSError(MARKER), id="network"), pytest.param("hangs", id="stalled")]


@pytest.fixture
def _short_store_wait(monkeypatch) -> None:
    monkeypatch.setattr(service_module, "STORE_WAIT_SECONDS", 0.5)


@pytest.mark.parametrize("fault", FAULTS)
async def test_mvp_258_an_ordinary_turn_goes_on_with_the_copy_in_memory(_short_store_wait, fault) -> None:
    store = _Store()
    svc = _svc(store=store)
    uid, sid = await _started(svc)
    store.read = fault
    with capture_logs() as logs:
        result = await _assess(svc, uid, sid)
    assert result.response_text and result.degraded == [UNAVAILABLE, NOT_STORED]
    assert len(svc._active_sessions[sid].messages) == 2 and MARKER not in json.dumps(logs, default=str)
    store.read = None
    assert (await _assess(svc, uid, sid)).degraded == []
    assert len((await store.get_session(sid)).messages) == 4  # the next turn stores both


@each_message
async def test_mvp_258_a_foreign_turn_is_refused_before_the_chain_also_without_the_store(message) -> None:
    store, extractor = _Store(), _Extractor()
    svc = _svc(store=store, extractor=extractor)
    _, sid = await _started(svc)
    store.read, calls = redis.exceptions.ConnectionError("synthetic"), []
    extractor.extract = lambda *args: calls.append(args)
    with pytest.raises(DiagnosisSessionForbidden):
        await _assess(svc, uuid4(), sid, message)
    assert calls == [] and svc._active_sessions[sid].messages == [] and not svc._unread_crises


@pytest.mark.parametrize("fault", FAULTS)
async def test_mvp_258_the_session_calls_go_on_with_the_copy_in_memory(_short_store_wait, fault) -> None:
    store = _Store()
    svc = _svc(store=store)
    uid, sid = await _started(svc)
    target = _differential("synthetic disorder")
    svc._active_sessions[sid].differential = target
    store.read = fault
    state = await svc.get_session_state(sid, uid)
    assert state["user_id"] == str(uid) and state["degraded"] == [UNAVAILABLE]
    challenged = await svc.challenge_hypothesis(sid, target.primary.hypothesis_id, user_id=str(uid))
    assert challenged.challenges and challenged.degraded == [UNAVAILABLE]
    with pytest.raises(DiagnosisSessionForbidden):
        await svc.get_session_state(sid, uuid4())


@pytest.mark.parametrize("fault", FAULTS)
async def test_mvp_258_a_session_that_cannot_be_read_is_never_called_unknown(_short_store_wait, fault) -> None:
    """Only the store can say that a session does not exist: the caller would start a new one, without its watch."""
    store = _Store()
    svc = _svc(store=store)
    uid, sid = await _started(svc)
    svc._active_sessions.clear()
    store.read = fault
    for call in (_assess(svc, uid, sid), svc.get_session_state(sid, uid),
                 svc.challenge_hypothesis(sid, uuid4(), user_id=str(uid))):
        with pytest.raises((redis.exceptions.ConnectionError, OSError)):
            await call


@pytest.mark.parametrize("blob", ["no json", "{}", '{"session_id": 1}'], ids=["no-json", "empty", "wrong-type"])
@pytest.mark.parametrize("cached", [True, False])
async def test_mvp_192_a_stored_session_that_cannot_be_understood_does_not_fail_a_crisis(blob, cached) -> None:
    store, publisher = _Store(), CapturingPublisher()
    svc = _svc(store=store, publisher=publisher)
    uid, sid = await _started(svc)
    if not cached:
        svc._active_sessions.clear()
    await store.spoil(sid, blob)
    result = await _assess(svc, uid, sid, CRISIS_TEXT)
    assert _asks_for_safety(result) and result.degraded == [UNAVAILABLE, NOT_STORED] and len(publisher.events) == 1


# --- 4. a write that fails never fails the turn -------------------------------------------------------------


@each_message
async def test_mvp_192_a_turn_never_fails_on_persistence(message) -> None:
    publisher = CapturingPublisher()
    svc = _svc(store=_AlwaysConflictStore(client=fakeredis.aioredis.FakeRedis(decode_responses=True)),
               publisher=publisher)
    uid, sid = await _started(svc)
    with capture_logs() as logs:
        result = await _assess(svc, uid, sid, message)
    crisis = message == CRISIS_TEXT
    assert result.degraded == [NOT_STORED] and _asks_for_safety(result) is crisis
    assert len(publisher.events) == int(crisis)
    assert (svc._active_sessions[sid].phase is CRISIS) is crisis
    (failed,) = [e for e in logs if e["event"] == "diagnosis_session_persist_failed"]
    assert (failed["log_level"], failed["crisis"], failed["error_type"]) == (
        "error", crisis, "SessionPersistConflict")


@pytest.mark.parametrize("fault", [*FAULTS, pytest.param(ValueError(MARKER), id="unreadable")])
async def test_mvp_192_persist_reports_failure_instead_of_raising(_short_store_wait, fault) -> None:
    store = _Store()
    svc, session = _svc(store=store), SessionState(user_id=uuid4())
    assert await svc._persist_session(session) is True
    store.write = fault
    with capture_logs() as logs:
        assert await svc._persist_session(session) is False
    assert [(e["event"], e["session_id"]) for e in logs] == [
        ("diagnosis_session_persist_failed", str(session.session_id))]
    assert MARKER not in json.dumps(logs, default=str)


@pytest.mark.parametrize("fault", FAULTS)
async def test_mvp_192_a_session_starts_without_the_store(_short_store_wait, fault) -> None:
    store = _Store()
    svc = _svc(store=store)
    store.write = fault
    uid, sid = await asyncio.wait_for(_started(svc), 5)
    store.write = None
    assert (await _assess(svc, uid, sid)).degraded == []
    assert len((await store.get_session(sid)).messages) == 2


# --- 5. the stored session is gone --------------------------------------------------------------------------


async def test_mvp_192_cas_rebases_when_the_durable_key_is_gone() -> None:
    store = build_session_store(fakeredis.aioredis.FakeRedis(decode_responses=True))
    session = SessionState(user_id=uuid4(), version=2)
    await store.save_session_cas_merge(session)
    stored = await store.get_session(session.session_id)
    assert stored is not None and stored.version == session.version == 1


@each_message
async def test_mvp_192_an_expired_session_is_stored_again_by_its_next_turn(message) -> None:
    store = _Store()
    svc = _svc(store=store)
    uid, sid = await _started(svc)
    await store.delete_session(sid)  # it expired, or Redis lost it: this worker did not end it
    assert (await _assess(svc, uid, sid, message)).degraded == []
    assert len((await store.get_session(sid)).messages) == 2


@each_message
@pytest.mark.parametrize("erased", [True, False], ids=["erased", "ended"])
async def test_mvp_192_a_session_that_goes_while_its_turn_is_stored_does_not_come_back(erased, message) -> None:
    store, publisher = _Store(), CapturingPublisher()
    svc = _svc(store=store, publisher=publisher, repository=_Repository())
    uid, sid = await _started(svc)

    async def _remove() -> None:
        await (svc.delete_user_data(uid) if erased else svc.end_session(uid, sid, False))

    store.before_save = _remove
    result = await _assess(svc, uid, sid, message)
    assert result.response_text and result.degraded == [NOT_STORED]
    assert _asks_for_safety(result) is (message == CRISIS_TEXT) and len(publisher.events) <= 1
    assert svc._active_sessions == {} and await store.get_session(sid) is None
    assert await store._client.keys("*session:*") == []


@each_message
@pytest.mark.parametrize("erased", [True, False], ids=["erased", "ended"])
async def test_mvp_192_a_session_that_goes_after_a_turn_of_another_worker_does_not_come_back(erased, message) -> None:
    """The end, or a read before the erasure, takes over the newer stored copy while the turn still holds the session."""
    server = fakeredis.FakeServer()
    store, there = _Store(server), _Store(server)
    svc, other = _svc(store=store, repository=_Repository()), _svc(store=there)
    uid, sid = await _started(svc)

    async def _remove() -> None:
        await _assess(other, uid, sid, f"{CALM} there")
        if erased:
            await svc.get_session_state(sid, uid)
            await svc.delete_user_data(uid)
        else:
            await svc.end_session(uid, sid, False)

    store.before_save = _remove
    result = await _assess(svc, uid, sid, message)
    assert result.response_text and result.degraded == [NOT_STORED]
    assert _asks_for_safety(result) is (message == CRISIS_TEXT) and svc._active_sessions == {}
    assert await store._client.keys("*session:*") == await store._client.keys("*user_sessions:*") == []


async def _stored_again(turns: int):
    """The key was lost and one worker has stored the session again: its versions start again. The last of its
    ``turns`` is a crisis. The other worker still has version 2 of the old key."""
    server = fakeredis.FakeServer()
    store = _Store(server)
    here, there = _svc(store=store), _svc(store=_Store(server))
    uid, sid = await _started(here)
    await _assess(there, uid, sid, f"{CALM} one")
    await _assess(here, uid, sid, f"{CALM} two")
    await store.delete_session(sid)  # Redis lost it
    texts = [f"{CALM} again {n}" for n in range(turns - 1)] + [CRISIS_TEXT]
    crisis = [await _assess(here, uid, sid, text) for text in texts][-1]
    assert there._active_sessions[sid].version == 2 and (await store.get_session(sid)).version == turns
    return there, uid, sid, store, crisis, [f"{CALM} one", f"{CALM} two", *texts]


each_version = pytest.mark.parametrize("turns", [1, 2, 3], ids=["lower", "same", "higher"])


@each_version
async def test_mvp_192_a_session_stored_again_is_new_to_a_turn_with_an_old_copy(turns) -> None:
    svc, uid, sid, store, crisis, texts = await _stored_again(turns)
    result = await _assess(svc, uid, sid)
    assert _asks_for_safety(result) and result.degraded == []
    stored = await store.get_session(sid)
    assert stored.phase is CRISIS and set(crisis.safety_flags) <= set(stored.safety_flags)
    assert [m["content"] for m in stored.messages if m["role"] == "user"] == [*texts, CALM]


@each_version
async def test_mvp_192_a_session_stored_again_is_new_to_a_read_with_an_old_copy(turns) -> None:
    svc, uid, sid, store, crisis, _ = await _stored_again(turns)
    assert (await svc.get_session_state(sid, uid))["phase"] == CRISIS.value
    assert svc._active_sessions[sid] == await store.get_session(sid)


async def test_mvp_192_two_workers_that_store_a_lost_session_again_keep_both_turns() -> None:
    server = fakeredis.FakeServer()
    store, there = _Store(server), _Store(server)
    svc, other = _svc(store=store), _svc(store=there)
    uid, sid = await _started(svc)
    await other.get_session_state(sid, uid)

    async def _lost_and_stored_there() -> None:
        await store.delete_session(sid)
        await _assess(other, uid, sid, CRISIS_TEXT)

    store.before_save = _lost_and_stored_there
    result = await _assess(svc, uid, sid)
    assert _asks_for_safety(result) and result.degraded == []
    stored = await there.get_session(sid)
    assert [m["content"] for m in stored.messages if m["role"] == "user"] == [CRISIS_TEXT, CALM]
    assert stored.phase is CRISIS and stored.safety_flags


async def _users(store, sid) -> list[str]:
    return [m["content"] for m in (await store.get_session(sid)).messages if m["role"] == "user"]


@pytest.mark.parametrize("then", ["turn", "read", "write"])
async def test_mvp_192_a_crisis_that_took_the_version_of_a_lost_write_is_seen(then) -> None:
    """Redis came back with an older copy of the key. The crisis of one worker then has the version that the other
    knows from its lost write: only the write itself can tell the two apart."""
    server = fakeredis.FakeServer()
    store, there = _Store(server), _Store(server)
    svc, other = _svc(store=store), _svc(store=there)
    uid, sid = await _started(svc)
    await _assess(svc, uid, sid, f"{CALM} one")
    before = await store._client.get(store._session_key(sid))
    await _assess(other, uid, sid, f"{CALM} lost")

    async def _lost_and_crisis_here() -> None:
        await store.spoil(sid, before)
        await _assess(svc, uid, sid, CRISIS_TEXT)
        assert (await store.get_session(sid)).version == other._active_sessions[sid].version == 3

    if then == "write":
        there.before_save = _lost_and_crisis_here
    else:
        await _lost_and_crisis_here()
    if then == "read":
        assert (await other.get_session_state(sid, uid))["phase"] == CRISIS.value
    result = await _assess(other, uid, sid)
    assert _asks_for_safety(result) and result.degraded == []
    stored = await store.get_session(sid)
    assert stored.phase is CRISIS and stored.safety_flags and stored.crisis_watch_until is not None
    assert await _users(store, sid) == [f"{CALM} one", CRISIS_TEXT, f"{CALM} lost", CALM]


async def test_mvp_192_blobs_without_a_write_id_are_told_apart_by_their_version() -> None:
    store = _Store()
    svc = _svc(store=store)
    uid, sid = await _started(svc)
    old = json.loads(await store._client.get(store._session_key(sid)))
    del old["write_id"]
    await store.spoil(sid, json.dumps(old))
    svc._active_sessions.clear()
    assert (await svc.get_session_state(sid, uid))["phase"] == DiagnosisPhase.RAPPORT.value
    await store.spoil(sid, json.dumps({**old, "version": 2, "phase": DiagnosisPhase.ASSESSMENT.value}))
    assert (await svc.get_session_state(sid, uid))["phase"] == DiagnosisPhase.ASSESSMENT.value
    assert (await _assess(svc, uid, sid)).degraded == [] and (await store.get_session(sid)).version == 3


async def test_mvp_192_an_older_stored_copy_does_not_throw_the_session_back() -> None:
    """Redis came back with an older copy, and no other worker has written since: this worker knows more."""
    store = _Store()
    svc = _svc(store=store)
    uid, sid = await _started(svc)
    before = await store._client.get(store._session_key(sid))
    session = svc._active_sessions[sid]
    session.phase, session.differential = DiagnosisPhase.ASSESSMENT, _differential("later")
    session.messages += _turn_messages("lost")
    old = _differential("earlier").model_dump(mode="json")
    await store.save_session_cas_merge(session)
    await store.spoil(sid, json.dumps({**json.loads(before), "differential": old, "safety_flags": ["stored"]}))
    assert (await svc.get_session_state(sid, uid))["phase"] == DiagnosisPhase.ASSESSMENT.value
    assert session.differential.primary.name == "later" and session.safety_flags == ["stored"]
    assert (await _assess(svc, uid, sid)).degraded == []
    assert await _users(store, sid) == ["lost", CALM]


async def test_mvp_192_a_read_that_is_older_than_an_own_write_changes_nothing() -> None:
    store = _Store()
    svc = _svc(store=store)
    uid, sid = await _started(svc)
    await _assess(svc, uid, sid)
    session, read = svc._active_sessions[sid], store.get_session

    async def _overtaken(session_id):
        store.get_session, answer = read, await read(session_id)
        session.messages[-1]["content"] = "corrected"
        await store.save_session_cas_merge(session)
        return answer

    store.get_session = _overtaken
    assert await svc._load_session(sid) is session
    assert [m["content"] for m in session.messages] == [CALM, "corrected"]
    stored = await store.get_session(sid)
    assert (stored.version, stored.messages) == (session.version, session.messages)


@pytest.mark.parametrize("read_first", [False, True])
async def test_mvp_192_three_workers_that_store_a_lost_session_again_keep_each_turn_once(read_first) -> None:
    """The first two put turns between older ones, so what the third knows is stored further down."""
    server = fakeredis.FakeServer()
    a, b, c = (_svc(store=_Store(server)) for _ in range(3))
    store = a._session_store
    uid, sid = await _started(a)
    texts = {name: f"{CALM} {name}" for name in ("1", "2", "3", "4", "5", "b", "c")}
    for name in ("1", "2"):
        await _assess(a, uid, sid, texts[name])
    await b.get_session_state(sid, uid)
    await _assess(a, uid, sid, texts["3"])
    await c.get_session_state(sid, uid)
    await _assess(a, uid, sid, texts["4"])
    await store.delete_session(sid)  # Redis lost it
    await _assess(b, uid, sid, texts["b"])
    await _assess(a, uid, sid, texts["5"])
    if read_first:
        await c.get_session_state(sid, uid)
        assert c._active_sessions[sid].messages == (await store.get_session(sid)).messages
    await _assess(c, uid, sid, texts["c"])
    assert await _users(store, sid) == [texts[name] for name in ("1", "2", "b", "3", "4", "5", "c")]
    stored = await store.get_session(sid)
    assert len(stored.messages) == 14 and [r.step for r in stored.reasoning_history] == list(ReasoningStep) * 7


async def test_mvp_192_a_turn_that_is_stored_further_down_can_still_correct_its_reply() -> None:
    session = SessionState(user_id=uuid4(), messages=[*_turn_messages("one"), *_turn_messages("two")])
    reply = session.messages[-1]
    adopt_stored_copy(session, SessionState(
        session_id=session.session_id, user_id=session.user_id, version=3,
        messages=[*_turn_messages("one"), *_turn_messages("between"), *_turn_messages("two")]))
    assert [m["content"] for m in session.messages if m["role"] == "user"] == ["one", "between", "two"]
    assert session.messages[-1] is reply


async def test_mvp_192_two_turns_with_the_same_words_and_reply_keep_the_steps_and_symptoms_of_both() -> None:
    session = SessionState(user_id=uuid4(), messages=_turn_messages("yes"), reasoning_history=_chain("ours"),
                           symptoms=[_symptom("fatigue")])
    adopt_stored_copy(session, SessionState(
        session_id=session.session_id, user_id=session.user_id, version=2, messages=_turn_messages("yes"),
        reasoning_history=_chain("theirs"), symptoms=[_symptom("insomnia")]))
    assert [r.input_summary for r in session.reasoning_history] == ["theirs"] * 4 + ["ours"] * 4
    assert [s.name for s in session.symptoms] == ["insomnia", "fatigue"] and len(session.messages) == 2


async def test_mvp_192_a_turn_with_the_words_and_the_reply_of_an_earlier_one_is_kept() -> None:
    stored = await _conflict({"messages": _turn_messages("yes")}, {"messages": _turn_messages("yes")},
                             {"messages": _turn_messages("theirs")})
    assert stored.messages == [*_turn_messages("yes"), *_turn_messages("theirs"), *_turn_messages("yes")]


async def test_mvp_192_a_write_under_way_does_not_hide_the_turn_of_another_worker(monkeypatch) -> None:
    """The session takes the version of a write only when Redis has it: until then the version may be another's."""
    from redis.asyncio.client import Pipeline
    server = fakeredis.FakeServer()
    svc, other = _svc(store=_Store(server)), _svc(store=_Store(server))
    uid, sid = await _started(svc)
    execute, seen = Pipeline.execute, []

    async def _execute(pipe, *args, **kwargs):
        if not seen:
            seen.append(None)
            await _assess(other, uid, sid, CRISIS_TEXT)
            seen.append((await svc.get_session_state(sid, uid))["phase"])
        return await execute(pipe, *args, **kwargs)

    monkeypatch.setattr(Pipeline, "execute", _execute)
    assert _asks_for_safety(await _assess(svc, uid, sid)) and seen[1] == CRISIS.value
    assert len((await svc._session_store.get_session(sid)).messages) == 4


async def test_mvp_192_a_session_that_ends_during_the_chain_does_not_take_the_reply() -> None:
    class _Ending(_Extractor):
        async def extract(self, message, history, existing):
            await svc.end_session(uid, sid, False)
            return await super().extract(message, history, existing)

    store = _Store()
    svc = _svc(store=store, extractor=_Ending())
    uid, sid = await _started(svc)
    result = await _assess(svc, uid, sid)
    assert result.response_text and result.degraded == [NOT_STORED]
    assert svc._active_sessions == {} and await store.get_session(sid) is None


# --- 6. two workers write one session -----------------------------------------------------------------------


async def _conflict(base: dict, ours: dict, theirs: dict) -> SessionState:
    """What is stored when two workers change one session at once and ours is the second to write. The lists of
    ``ours`` and ``theirs`` are added to those of ``base``; anything else replaces the value."""
    server = fakeredis.FakeServer()
    here, there = _Store(server), _Store(server)
    session = SessionState(user_id=uuid4(), **base)
    await here.save_session_cas_merge(session)
    other = await there.get_session(session.session_id)
    for copy, changes in ((other, theirs), (session, ours)):
        for name, value in changes.items():
            setattr(copy, name, [*getattr(copy, name), *value] if isinstance(value, list) else value)
    await there.save_session_cas_merge(other)
    await here.save_session_cas_merge(session)
    stored = await there.get_session(session.session_id)
    assert stored.version == session.version == 3 and stored.messages == session.messages
    return stored


async def test_mvp_192_a_conflict_keeps_the_turns_of_both_workers() -> None:
    base, ours, theirs = (_chain(name) for name in ("base", "ours", "theirs"))
    stored = await _conflict(
        {"messages": _turn_messages("base"), "symptoms": [_symptom("low_mood")], "reasoning_history": base},
        {"messages": _turn_messages("ours"), "symptoms": [_symptom("fatigue")], "reasoning_history": ours},
        {"messages": _turn_messages("theirs"), "symptoms": [_symptom("insomnia")], "reasoning_history": theirs})
    assert stored.messages == [*_turn_messages("base"), *_turn_messages("theirs"), *_turn_messages("ours")]
    assert [s.name for s in stored.symptoms] == ["low_mood", "insomnia", "fatigue"]
    assert [r.input_summary for r in stored.reasoning_history] == ["base"] * 4 + ["theirs"] * 4 + ["ours"] * 4


async def test_mvp_192_a_conflict_keeps_both_turns_with_the_same_words_and_different_replies() -> None:
    stored = await _conflict({"messages": _turn_messages("base")}, {"messages": _turn_messages("again", "one")},
                             {"messages": _turn_messages("again", "two")})
    assert stored.messages == [
        *_turn_messages("base"), *_turn_messages("again", "two"), *_turn_messages("again", "one")]


async def test_mvp_192_a_write_that_arrived_unseen_is_not_stored_twice() -> None:
    """The reply of Redis was lost, so our copy still has the old version when it is written again."""
    (store, session) = _Store(), SessionState(user_id=uuid4(), messages=_turn_messages("base"))
    await store.save_session_cas_merge(session)
    session.messages += _turn_messages("unseen")
    session.reasoning_history += _chain("unseen")
    await store.save_session_cas_merge(session)
    session.version = 1
    session.messages += _turn_messages("next")
    await store.save_session_cas_merge(session)
    stored = await store.get_session(session.session_id)
    assert stored.messages == [*_turn_messages("base"), *_turn_messages("unseen"), *_turn_messages("next")]
    assert len(stored.reasoning_history) == 4


@pytest.mark.parametrize(("here", "there"), [("Insomnia", "insomnia"), ("insomnia", "Insomnia")])
async def test_mvp_192_one_symptom_of_two_workers_is_stored_once_with_the_timing_of_both(here, there) -> None:
    stored = await _conflict({}, {"symptoms": [_symptom(here, onset="May", duration="a week")]},
                             {"symptoms": [_symptom(there, duration="a month")]})
    (symptom,) = stored.symptoms
    assert (symptom.name, symptom.onset, symptom.duration) == (there, "May", "a month")


NOTHING, OURS, THEIRS = DifferentialDTO(), _differential("ours"), _differential("theirs")


@pytest.mark.parametrize(("ours", "new_symptoms", "theirs", "expected"), [
    (OURS, [_symptom("fatigue")], THEIRS, OURS),
    (OURS, [], THEIRS, THEIRS),
    (OURS, [], NOTHING, OURS),
    (NOTHING, [_symptom("fatigue")], THEIRS, THEIRS),
    (None, [], THEIRS, THEIRS),
], ids=["ours-knows-more", "theirs-knows-as-much", "theirs-is-empty", "ours-is-empty", "ours-is-missing"])
async def test_mvp_192_a_conflict_keeps_the_better_informed_differential(ours, new_symptoms, theirs, expected) -> None:
    stored = await _conflict({"symptoms": [_symptom("low_mood")]}, {"differential": ours, "symptoms": new_symptoms},
                             {"differential": theirs})
    assert stored.differential == expected


async def test_mvp_192_a_turn_of_another_worker_during_the_chain_is_kept() -> None:
    server = fakeredis.FakeServer()
    ours, theirs = _Store(server), _Store(server)
    svc, other = _svc(store=ours), _svc(store=theirs)
    uid, sid = await _started(svc)
    await _assess(svc, uid, sid, "I feel sad and tired")  # the steps of a real turn, with symptoms

    async def _turn_there() -> None:
        await _assess(other, uid, sid, f"{CALM} there")

    ours.before_save = _turn_there
    assert (await _assess(svc, uid, sid, f"{CALM} here")).degraded == []
    stored = await theirs.get_session(sid)
    assert [m["content"] for m in stored.messages if m["role"] == "user"] == [
        "I feel sad and tired", f"{CALM} there", f"{CALM} here"]
    assert [r.step for r in stored.reasoning_history] == list(ReasoningStep) * 3
    assert stored.symptoms and len({s.name for s in stored.symptoms}) == len(stored.symptoms)


async def _turn_not_stored(fault, repository=None):
    """A turn here names a new symptom and is not stored; then, or just before, another worker stores a turn."""
    server = fakeredis.FakeServer()
    store, there = _Store(server), _Store(server)
    svc = _svc(store=store, extractor=_Extractor("fatigue"), repository=repository)
    other = _svc(store=there, extractor=_Extractor("insomnia"))
    uid, sid = await _started(svc)

    async def _turn_there() -> None:
        await _assess(other, uid, sid, f"{CALM} there")
        store.write = redis.exceptions.ConnectionError("synthetic")

    if fault == "after-a-conflict":
        store.before_save = _turn_there
    elif fault == "unread":
        store.read = redis.exceptions.ConnectionError("synthetic")
    else:
        store.write = fault
    assert NOT_STORED in (await _assess(svc, uid, sid, f"{CALM} here")).degraded
    if fault != "after-a-conflict":
        await _turn_there()
    store.read = store.write = None
    return svc, uid, sid, there


NOT_STORED_FAULTS = [*FAULTS, "after-a-conflict", "unread"]


@pytest.mark.parametrize("fault", NOT_STORED_FAULTS)
async def test_mvp_192_a_turn_that_was_not_stored_joins_the_newer_stored_session(_short_store_wait, fault) -> None:
    svc, uid, sid, store = await _turn_not_stored(fault)
    svc._symptom_extractor = _Extractor()
    assert (await _assess(svc, uid, sid, f"{CALM} next")).degraded == []
    stored = await store.get_session(sid)
    assert [m["content"] for m in stored.messages if m["role"] == "user"] == [
        f"{CALM} there", f"{CALM} here", f"{CALM} next"]
    assert len(stored.messages) == 6 and [s.name for s in stored.symptoms] == ["insomnia", "fatigue"]
    assert [r.step for r in stored.reasoning_history] == list(ReasoningStep) * 3


@pytest.mark.parametrize("fault", NOT_STORED_FAULTS)
async def test_mvp_192_the_clinical_record_has_the_symptoms_of_a_turn_that_was_not_stored(
        _short_store_wait, fault) -> None:
    records = []

    class _Records(_Repository):
        async def save_completed_session(self, session, record, *, event=None, publish=None, is_erased=None):
            records.append(record)

    svc, uid, sid, _ = await _turn_not_stored(fault, _Records())
    svc._active_sessions[sid].differential = _differential("synthetic")  # only a finding has a record
    assert (await svc.end_session(uid, sid, False)).messages_exchanged == 4
    assert [r.symptom_summary for r in records] == [["insomnia", "fatigue"]]


@pytest.mark.parametrize("lost", [False, True], ids=["same-key", "new-key"])
@pytest.mark.parametrize("unstored", [False, True], ids=["all-stored", "a-turn-not-stored"])
async def test_mvp_192_the_newer_stored_copy_sets_the_phase_and_what_all_turns_have_changed(unstored, lost) -> None:
    store = _Store()
    svc = _svc(store=store)
    uid, sid = await _started(svc)
    mine = svc._active_sessions[sid]
    mine.symptoms = [_symptom("low_mood")]
    await store.save_session_cas_merge(mine)
    mine.safety_flags.append("ours")  # as after a crisis that came while the session could not be read
    if unstored:
        mine.messages += _turn_messages("ours")
    newer = await store.get_session(sid)
    newer.phase, newer.symptoms, newer.differential = DiagnosisPhase.ASSESSMENT, [_symptom("insomnia")], THEIRS
    newer.messages += _turn_messages("theirs")
    newer.safety_flags.append("theirs")
    if lost:
        await store.delete_session(sid)
    await store.save_session_cas_merge(newer)
    session = await svc._load_session(sid)
    assert (session.version, session.write_id) == (1 if lost else 3, newer.write_id)
    assert (session.phase, session.differential) == (DiagnosisPhase.ASSESSMENT, THEIRS)
    assert set(session.safety_flags) == {"ours", "theirs"}
    assert session.messages == [*_turn_messages("theirs"), *(_turn_messages("ours") if unstored else [])]
    assert [s.name for s in session.symptoms] == (["insomnia", "low_mood"] if unstored else ["insomnia"])


async def _calm_turn_meets_a_crisis(extra=None):
    """Another worker stores a crisis just before a calm turn is written here."""
    server = fakeredis.FakeServer()
    ours, theirs = _Store(server), _Store(server)
    svc, other = _svc(store=ours), _svc(store=theirs)
    uid, sid = await _started(svc)

    async def _crisis_there() -> None:
        await _assess(other, uid, sid, CRISIS_TEXT)
        if extra is not None:
            extra(svc, uid, sid)

    ours.before_save = _crisis_there
    return svc, uid, sid, await _assess(svc, uid, sid), theirs


async def test_mvp_192_the_stored_history_has_the_reply_that_the_caller_got() -> None:
    svc, uid, sid, result, store = await _calm_turn_meets_a_crisis()
    assert _asks_for_safety(result) and result.degraded == []
    stored = await store.get_session(sid)
    assert stored.messages[-1] == {"role": "assistant", "content": result.response_text}
    assert [m["content"] for m in stored.messages if m["role"] == "user"] == [CRISIS_TEXT, CALM]
    assert stored.phase is CRISIS and stored.crisis_watch_turns_left == 3
    await _assess(svc, uid, sid)
    assert len((await store.get_session(sid)).messages) == 6  # no turn is stored twice


async def test_mvp_192_a_read_between_the_merge_and_the_correction_does_not_take_the_reply(monkeypatch) -> None:
    from redis.asyncio.client import Pipeline
    execute, phases = Pipeline.execute, []

    def _read_after_each_commit(svc, uid, sid) -> None:
        async def _execute(pipe, *args, **kwargs):
            done = await execute(pipe, *args, **kwargs)
            phases.append((await svc.get_session_state(sid, uid))["phase"])
            return done

        monkeypatch.setattr(Pipeline, "execute", _execute)

    svc, uid, sid, result, store = await _calm_turn_meets_a_crisis(_read_after_each_commit)
    assert _asks_for_safety(result) and result.degraded == [] and phases == [CRISIS.value] * 2
    stored = await store.get_session(sid)
    assert len(stored.messages) == 4 and stored.messages[-1]["content"] == result.response_text
    assert svc._active_sessions[sid].messages == stored.messages


async def test_mvp_192_a_failed_correction_of_the_history_is_reported_and_made_up_for() -> None:
    def _next_write_but_one_fails(svc, uid, sid) -> None:
        store = svc._session_store
        good = type(store).try_save_session.__get__(store)

        async def _save(session):
            if store.saves >= 3:  # the start, the conflict and the merged turn
                raise redis.exceptions.ConnectionError("synthetic")
            return await good(session)

        store.try_save_session = _save

    svc, uid, sid, result, store = await _calm_turn_meets_a_crisis(_next_write_but_one_fails)
    assert _asks_for_safety(result) and result.degraded == [NOT_STORED]
    del svc._session_store.try_save_session
    await _assess(svc, uid, sid)
    stored = await store.get_session(sid)
    assert len(stored.messages) == 6 and stored.messages[3]["content"] == result.response_text


# --- 7. the time limit of an extraction ---------------------------------------------------------------------


@each_message
async def test_an_extraction_ends_at_the_limit_of_the_turn(monkeypatch, message) -> None:
    monkeypatch.setattr(service_module, "TURN_LIMIT_SECONDS", 0.3)
    publisher, known = CapturingPublisher(), [_symptom("low_mood")]
    svc = _svc(publisher=publisher, extractor=_Extractor("fatigue", seconds=30))
    began = time.monotonic()
    with capture_logs() as logs:
        result = await asyncio.wait_for(svc.extract_symptoms(uuid4(), uuid4(), message, [], known), 10)
    assert time.monotonic() - began < 3
    assert result.degraded == ["reasoning_timeout"]
    assert result.extracted_symptoms == [] and result.updated_symptoms == known
    crisis = message == CRISIS_TEXT
    assert (result.risk_level is CrisisLevel.CRITICAL) is crisis and len(publisher.events) == int(crisis)
    assert [e["log_level"] for e in logs if e["event"] == "symptom_extraction_timeout"] == ["warning"]
    assert MARKER not in json.dumps(logs, default=str)
