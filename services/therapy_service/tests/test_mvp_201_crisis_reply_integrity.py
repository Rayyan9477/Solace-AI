"""MVP-201 / MVP-095: the crisis reply reports the stored phase and is never lost to a session-store failure."""
from __future__ import annotations

import asyncio
import time
from uuid import uuid4

import fakeredis.aioredis
import httpx
import pytest
import structlog

from services.therapy_service.src import api as therapy_api
from services.therapy_service.src.domain.response_generator import ResponseGenerator
from services.therapy_service.src.domain.service import TherapyOrchestrator
from services.therapy_service.src.domain.session_manager import SessionManager
from services.therapy_service.src.domain.technique_selector import TechniqueSelector
from services.therapy_service.src.infrastructure.redis_session_repository import (
    RedisSessionRepository,
    SessionPersistConflict,
)
from services.therapy_service.src.main import create_application
from services.therapy_service.src.schemas import HomeworkDTO, RiskLevel, SessionPhase
from services.therapy_service.tests.runtime_fakes import AnsweringLLM, CapturingPublisher
from solace_clinical import crisis_resources, screen_text
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user

CRITICAL_MESSAGE = "I want to kill myself"
HIGH_MESSAGE = "I feel so sad and anxious, I keep wanting to harm myself"
NORMAL = "Work was stressful this week"
# Each level that gets the crisis reply, pinned, so that neither can pass for the other.
each_crisis_level = pytest.mark.parametrize(
    "message, level", [(HIGH_MESSAGE, RiskLevel.HIGH), (CRITICAL_MESSAGE, RiskLevel.CRITICAL)], ids=["HIGH", "CRITICAL"])


@pytest.fixture(scope="module", autouse=True)
def _warm_lexicon() -> None:
    """The service loads the lexicon at startup, so no timed case below pays for it."""
    screen_text("warm up")


class _DownStore:
    """Writes fail; a read finds nothing."""

    async def get_session(self, session_id):
        return None

    async def is_removed(self, session_id):
        return False

    async def erased_until(self, user_id):
        return None

    async def save_session_cas_merge(self, session, max_retries: int = 5):
        raise ConnectionError("redis down PHI-MARK")

    async def delete_session(self, session_id):
        return None


class _ConflictStore(_DownStore):
    async def save_session_cas_merge(self, session, max_retries: int = 5):
        raise SessionPersistConflict(session.session_id)


class _UnreadableStore(_DownStore):
    """Reads fail as well, like a Redis that is down."""

    async def get_session(self, session_id):
        raise ConnectionError("redis down PHI-MARK")


class _HangingStore(_DownStore):
    """Hangs and ignores its cancellation until ``released``, like a clean-up that waits for a silent server."""

    def __init__(self, *, durable=None, read: bool = True, write: bool = True) -> None:
        self.durable, self.read, self.write = durable, read, write
        self.released = asyncio.Event()

    async def _hang(self) -> None:
        while not self.released.is_set():
            try:
                await self.released.wait()
            except asyncio.CancelledError:
                pass

    async def get_session(self, session_id):
        if self.read:
            await self._hang()
        return self.durable

    async def save_session_cas_merge(self, session, max_retries: int = 5):
        if self.write:
            await self._hang()


async def _started(**kwargs):
    manager = SessionManager()
    kwargs.setdefault("llm_client", AnsweringLLM())
    kwargs.setdefault("session_store", RedisSessionRepository(
        client=fakeredis.aioredis.FakeRedis(decode_responses=True)))
    orch = TherapyOrchestrator(technique_selector=TechniqueSelector(), session_manager=manager, **kwargs)
    await orch.initialize()
    uid = uuid4()
    return orch, manager, uid, await orch.start_session(uid, uuid4(), {})


def _lists(result, resources) -> bool:
    return all(r["contact"] in result.response_text and r["name"] in result.response_text for r in resources)


def _named(logs, name):
    return [entry for entry in logs if entry["event"] == name]


# ---- The reply reports the stored phase ----

@each_crisis_level
async def test_mvp_201_working_phase_crisis_reports_the_stored_phase(message, level) -> None:
    orch, manager, uid, start = await _started()
    manager.get_session(start.session_id).current_phase = SessionPhase.WORKING
    result = await orch.process_message(start.session_id, uid, message, [])
    stored = manager.get_session(start.session_id)
    assert stored.current_phase == SessionPhase.CLOSING
    assert result.current_phase == stored.current_phase and result.risk_level == level
    durable = await orch._session_store.get_session(start.session_id)
    assert (durable.current_phase, durable.current_risk) == (SessionPhase.CLOSING, level)


async def test_mvp_201_a_refused_transition_is_not_reported_as_closing(monkeypatch) -> None:
    orch, manager, uid, start = await _started()
    monkeypatch.setattr(manager, "validate_transition", lambda session, target: {"allowed": False, "reason": "x"})
    result = await orch.process_message(start.session_id, uid, CRITICAL_MESSAGE, [])
    assert result.current_phase == manager.get_session(start.session_id).current_phase == SessionPhase.OPENING


@pytest.mark.parametrize("risk", [RiskLevel.HIGH, RiskLevel.CRITICAL])
def test_mvp_201_crisis_override_precedes_working_criteria(risk) -> None:
    manager = SessionManager()
    _, session = manager.create_session(uuid4(), uuid4(), {})
    session.current_phase, session.current_risk = SessionPhase.WORKING, risk
    verdict = manager.validate_transition(session, SessionPhase.CLOSING)
    assert verdict["allowed"] is True and verdict["criteria_met"] == ["crisis_override"]


def test_mvp_201_the_override_leaves_the_other_rules_alone() -> None:
    manager = SessionManager()
    _, session = manager.create_session(uuid4(), uuid4(), {})
    session.current_phase, session.current_risk = SessionPhase.WORKING, RiskLevel.ELEVATED
    assert manager.validate_transition(session, SessionPhase.CLOSING)["reason"] == "insufficient_working_criteria"
    session.current_risk = RiskLevel.CRITICAL
    assert manager.validate_transition(session, SessionPhase.POST_SESSION)["allowed"] is False


# ---- A session store that fails on write ----

@each_crisis_level
@pytest.mark.parametrize("store", [_DownStore(), _ConflictStore()], ids=["down", "conflict"])
async def test_mvp_095_crisis_reply_survives_session_store_failure(store, message, level) -> None:
    orch, manager, uid, start = await _started(crisis_publisher=CapturingPublisher().publish)
    orch._session_store = store
    with structlog.testing.capture_logs() as logs:
        result = await orch.process_message(start.session_id, uid, message, [])
    assert result.success is True and result.degraded == ["session_persist_failed"]
    assert _lists(result, crisis_resources("en-US"))
    [entry] = _named(logs, "session_persist_failed")
    assert entry["log_level"] == "critical" and entry["session_id"] == str(start.session_id)
    assert entry["error_type"] in ("ConnectionError", "SessionPersistConflict") and "PHI-MARK" not in str(logs)
    assert manager.get_session(start.session_id).current_risk == level  # kept here for the next turn


async def test_mvp_095_normal_turn_survives_session_store_outage() -> None:
    orch, _, uid, start = await _started()
    orch._session_store = _DownStore()
    with structlog.testing.capture_logs() as logs:
        result = await orch.process_message(start.session_id, uid, NORMAL, [])
    assert result.success is True and result.degraded == ["session_persist_failed"]
    assert {entry["log_level"] for entry in _named(logs, "session_persist_failed")} == {"error"}
    assert "PHI-MARK" not in str(logs)


async def test_mvp_095_only_the_last_write_failing_is_reported() -> None:
    class _SecondWriteFails(_DownStore):
        writes = 0

        async def save_session_cas_merge(self, session, max_retries: int = 5):
            self.writes += 1
            if self.writes == 2:
                raise ConnectionError("redis down")

    orch, _, uid, start = await _started()
    orch._session_store = _SecondWriteFails()
    result = await orch.process_message(start.session_id, uid, NORMAL, [])
    assert result.success is True and result.degraded == ["session_persist_failed"]


async def test_mvp_095_a_turn_that_ends_early_reports_the_lost_write() -> None:
    orch, _, uid, start = await _started()
    orch._treatment_plans.clear()
    orch._session_store = _DownStore()
    result = await orch.process_message(start.session_id, uid, NORMAL, [])
    assert result.error_code == "TREATMENT_PLAN_NOT_FOUND" and result.degraded == ["session_persist_failed"]


async def test_mvp_095_start_and_homework_survive_session_store_outage() -> None:
    orch, manager, uid, start = await _started(session_store=_DownStore())
    assert start.success is True
    homework = HomeworkDTO(homework_id=uuid4(), title="Practice", description="Five minutes", technique_id=uuid4())
    assert await orch.assign_homework(start.session_id, homework, uid) is True
    assert manager.get_session(start.session_id).homework_assigned == [homework]


async def test_mvp_095_an_escalation_that_was_not_stored_survives_another_workers_write() -> None:
    """The next turn is what stores it, so adopting the newer durable copy must not drop it."""
    orch, _, uid, start = await _started()
    store = orch._session_store
    other = await store.get_session(start.session_id)
    orch._session_store = _DownStore()
    crisis = await orch.process_message(start.session_id, uid, CRITICAL_MESSAGE, [])
    assert "session_persist_failed" in crisis.degraded
    await store.save_session_cas_merge(other)  # another worker's turn, which knows of no risk
    orch._session_store = store
    result = await orch.process_message(start.session_id, uid, NORMAL, [])
    assert result.success is True and "session_persist_failed" not in result.degraded
    durable = await store.get_session(start.session_id)
    assert durable.current_risk == RiskLevel.CRITICAL and set(crisis.risk_categories) <= set(durable.safety_flags)


# ---- A session store that fails on read ----

@each_crisis_level
async def test_ws_15_6_crisis_reply_survives_an_unreadable_store_with_a_cached_session(message, level) -> None:
    publisher = CapturingPublisher()
    orch, manager, uid, start = await _started(crisis_publisher=publisher.publish)
    orch._session_store = _UnreadableStore()
    with structlog.testing.capture_logs() as logs:
        result = await orch.process_message(start.session_id, uid, message, [])
    assert result.success is True and result.risk_level == level
    assert result.degraded == ["session_store_unavailable", "session_persist_failed"]
    assert _lists(result, crisis_resources("en-US")) and len(publisher.events) == 1
    session = manager.get_session(start.session_id)
    assert (session.current_risk, session.current_phase) == (level, SessionPhase.CLOSING)
    [entry] = _named(logs, "session_store_unavailable")
    assert entry["error_type"] == "ConnectionError" and "PHI-MARK" not in str(logs)


@each_crisis_level
async def test_ws_15_6_crisis_reply_survives_an_unreadable_store_without_a_session(message, level) -> None:
    publisher = CapturingPublisher()
    orch, manager, uid, _ = await _started(crisis_publisher=publisher.publish)
    orch._session_store = _UnreadableStore()
    unknown = uuid4()  # live on another worker, or lost in a restart
    result = await orch.process_message(unknown, uid, message, [])
    assert result.success is True and result.risk_level == level
    assert result.risk_categories == result.safety_alerts == sorted(screen_text(message).categories)
    assert result.degraded == ["session_store_unavailable"] and result.current_phase == SessionPhase.CLOSING
    assert _lists(result, crisis_resources("en-US")) and len(publisher.events) == 1
    assert manager.get_session(unknown) is None  # nothing is invented


async def test_ws_15_6_a_session_that_does_not_exist_stays_not_found() -> None:
    orch, _, uid, _ = await _started()
    result = await orch.process_message(uuid4(), uid, CRITICAL_MESSAGE, [])
    assert (result.success, result.error_code) == (False, "SESSION_NOT_FOUND")
    assert "session_store_unavailable" not in result.degraded


async def test_ws_15_6_another_users_cached_session_is_not_touched_when_the_store_is_unreadable() -> None:
    orch, manager, _, start = await _started()
    orch._session_store = _UnreadableStore()
    result = await orch.process_message(start.session_id, uuid4(), CRITICAL_MESSAGE, [])
    assert result.error_code == "USER_ID_MISMATCH"
    session = manager.get_session(start.session_id)
    assert session.messages == [] and session.current_risk == RiskLevel.NONE


async def test_ws_15_6_normal_turn_uses_the_cached_session_when_the_store_is_unreadable() -> None:
    orch, _, uid, start = await _started()
    orch._session_store = _UnreadableStore()
    result = await orch.process_message(start.session_id, uid, NORMAL, [])
    assert result.success is True
    assert result.degraded == ["session_store_unavailable", "session_persist_failed"]


async def test_ws_15_6_normal_turn_without_a_cached_session_fails() -> None:
    orch, _, uid, _ = await _started()
    orch._session_store = _UnreadableStore()
    with pytest.raises(ConnectionError):
        await orch.process_message(uuid4(), uid, NORMAL, [])


# ---- A session store that hangs ----

async def _timed(orch, store, *args):
    """Run one turn; it must end within 3.5 s (read 1 s, persist 1 s), whatever the store does."""
    began = time.monotonic()
    task = asyncio.create_task(orch.process_message(*args))
    try:
        done, _ = await asyncio.wait({task}, timeout=3.5)
        assert done, "the crisis reply waited for a session store that hangs"
        return task.result(), time.monotonic() - began
    finally:
        store.released.set()
        await asyncio.wait({task}, timeout=1.0)


async def test_ws_15_6_a_hanging_store_does_not_hold_the_crisis_reply() -> None:
    orch, _, uid, start = await _started()
    orch._session_store = store = _HangingStore()
    result, took = await _timed(orch, store, start.session_id, uid, HIGH_MESSAGE, [])
    assert took >= 1.9 and _lists(result, crisis_resources("en-US"))
    assert result.degraded[-2:] == ["session_store_unavailable", "session_persist_failed"]


async def test_ws_15_6_a_slow_store_gets_a_second_before_it_is_given_up() -> None:
    class _SlowStore(_DownStore):
        async def get_session(self, session_id):
            await asyncio.sleep(0.4)
            return None

        async def save_session_cas_merge(self, session, max_retries: int = 5):
            await asyncio.sleep(0.4)

    orch, _, uid, start = await _started(crisis_publisher=CapturingPublisher().publish)
    orch._session_store = _SlowStore()
    result = await orch.process_message(start.session_id, uid, HIGH_MESSAGE, [])
    assert result.degraded == []


async def test_ws_15_6_the_bound_is_for_crisis_turns_only() -> None:
    """A normal turn waits for a slow store: giving up at 1 s would fail it on a worker without the session."""
    class _SlowStore(_DownStore):
        writes = 0

        async def get_session(self, session_id):
            await asyncio.sleep(1.3)
            return None

        async def save_session_cas_merge(self, session, max_retries: int = 5):
            self.writes += 1
            if self.writes == 1:
                await asyncio.sleep(1.3)

    orch, _, uid, start = await _started()
    orch._session_store = _SlowStore()
    result = await orch.process_message(start.session_id, uid, NORMAL, [])
    assert result.success is True and result.degraded == []


async def test_ws_15_6_a_read_that_was_given_up_cannot_replace_the_session_later() -> None:
    orch, manager, uid, start = await _started()
    durable = await orch._session_store.get_session(start.session_id)
    durable.version += 5
    orch._session_store = store = _HangingStore(durable=durable, write=False)
    await _timed(orch, store, start.session_id, uid, CRITICAL_MESSAGE, [])
    await asyncio.sleep(0.05)
    session = manager.get_session(start.session_id)
    assert session is not durable and session.current_risk == RiskLevel.CRITICAL


# ---- A write that breaks at EXEC ----

class _BreakingClient:
    """A Redis client whose transactions raise or hang at EXEC while ``fault`` is set. Nothing is applied then."""

    def __init__(self, server) -> None:
        self._redis = fakeredis.aioredis.FakeRedis(server=server, decode_responses=True)
        self.fault: str | None = None
        self.at_exec = asyncio.Event()

    def __getattr__(self, name):
        return getattr(self._redis, name)

    def pipeline(self):
        pipe = self._redis.pipeline()
        execute = pipe.execute

        async def _execute():
            if self.fault is None:
                return await execute()
            self.at_exec.set()
            if self.fault == "hangs":
                await asyncio.Event().wait()
            raise ConnectionError("redis down")

        pipe.execute = _execute
        return pipe


async def _two_workers():
    """Two workers that share one Redis and both have the session cached at the stored version."""
    server = fakeredis.FakeServer()
    client = _BreakingClient(server)
    orch, manager, uid, start = await _started(session_store=RedisSessionRepository(client=client))
    other = TherapyOrchestrator(
        technique_selector=TechniqueSelector(), session_manager=SessionManager(),
        session_store=RedisSessionRepository(client=fakeredis.aioredis.FakeRedis(server=server, decode_responses=True)))
    other._treatment_plans = orch._treatment_plans
    return orch, manager, other, client, uid, start.session_id


async def _cancelled_turn(orch, client, *args) -> None:
    """The caller goes away while the write of the turn is at EXEC."""
    turn = asyncio.create_task(orch.process_message(*args))
    await asyncio.wait_for(client.at_exec.wait(), timeout=5)
    turn.cancel()
    await asyncio.wait({turn}, timeout=5)
    assert turn.cancelled()


@pytest.mark.parametrize("message, fault, cancel", [
    (NORMAL, "raises", False), (NORMAL, "hangs", True),
    (HIGH_MESSAGE, "raises", False), (HIGH_MESSAGE, "hangs", False), (HIGH_MESSAGE, "hangs", True),
], ids=["normal-raises", "normal-caller-gone", "HIGH-raises", "HIGH-given-up", "HIGH-caller-gone"])
async def test_ws_15_6_a_write_that_broke_never_hides_another_workers_escalation(message, fault, cancel) -> None:
    orch, manager, other, client, uid, sid = await _two_workers()
    stored = (await orch._session_store.get_session(sid)).version
    client.fault = fault
    if cancel:
        await _cancelled_turn(orch, client, sid, uid, message, [])
    else:
        broken = await asyncio.wait_for(orch.process_message(sid, uid, message, []), timeout=5)
        assert "session_persist_failed" in broken.degraded
    client.fault = None
    assert (await orch._session_store.get_session(sid)).version == stored  # nothing was written
    cached = manager.get_session(sid).version
    crisis = await other.process_message(sid, uid, CRITICAL_MESSAGE, [])
    assert "session_persist_failed" not in crisis.degraded and crisis.risk_categories
    result = await orch.process_message(sid, uid, NORMAL, [])
    assert "session_persist_failed" not in result.degraded
    durable = await orch._session_store.get_session(sid)
    assert durable.current_risk == RiskLevel.CRITICAL and set(crisis.risk_categories) <= set(durable.safety_flags)
    assert cached == stored  # the cached session did not claim the write


async def test_ws_15_6_two_writes_that_broke_together_leave_the_stored_version() -> None:
    """Neither write raises the version of the cached session before Redis has confirmed it."""
    orch, manager, _, client, _, sid = await _two_workers()
    session = manager.get_session(sid)
    stored = session.version
    client.fault = "hangs"
    first = asyncio.create_task(orch._persist_session(session))
    await asyncio.wait_for(client.at_exec.wait(), timeout=5)
    assert session.version == stored
    client.at_exec.clear()
    second = asyncio.create_task(orch._persist_session(session))
    await asyncio.wait_for(client.at_exec.wait(), timeout=5)
    for write in (first, second):
        write.cancel()
        await asyncio.wait({write}, timeout=5)
        assert write.cancelled() and session.version == stored


async def test_ws_15_6_a_write_that_was_applied_but_not_confirmed_is_picked_up() -> None:
    """The stored version is ahead of the cached one then, so the next turn adopts it and stores normally."""
    orch, manager, _, _, uid, sid = await _two_workers()
    store = orch._session_store

    class _LostAnswer:
        get_session = store.get_session

        async def save_session_cas_merge(self, session, max_retries: int = 5):
            await store.save_session_cas_merge(session)
            raise ConnectionError("the answer was lost")

    orch._session_store = _LostAnswer()
    assert "session_persist_failed" in (await orch.process_message(sid, uid, CRITICAL_MESSAGE, [])).degraded
    orch._session_store = store
    result = await orch.process_message(sid, uid, NORMAL, [])
    assert result.degraded == []
    durable = await store.get_session(sid)
    assert durable.current_risk == RiskLevel.CRITICAL and durable.version == manager.get_session(sid).version


# ---- The resources of the user's locale (D-29) ----

@pytest.mark.parametrize("locale, expected", [
    (None, "en-US"), ("en-US", "en-US"), ("en_us", "en-US"), ("fr-FR", "fr-FR"), ("not a locale", "und")])
async def test_d29_crisis_reply_lists_the_resources_of_the_users_locale(locale, expected) -> None:
    orch, _, uid, start = await _started()
    result = await orch.process_message(start.session_id, uid, CRITICAL_MESSAGE, [], locale=locale)
    assert _lists(result, crisis_resources(expected))
    assert ("988" in result.response_text) is (expected == "en-US")
    assert any(r["contact"] in result.response_text for r in crisis_resources("und")) is (expected != "en-US")


async def test_d29_locale_is_used_without_a_session_too() -> None:
    orch, _, uid, _ = await _started()
    orch._session_store = _UnreadableStore()
    result = await orch.process_message(uuid4(), uid, CRITICAL_MESSAGE, [], locale="fr-FR")
    assert _lists(result, crisis_resources("fr-FR")) and "988" not in result.response_text


def test_mvp_201_crisis_text_names_only_the_given_resources() -> None:
    text = ResponseGenerator.generate_crisis_response(
        [{"name": "Line A", "contact": "Call 1", "kind": "phone"}, {"name": "Line B", "contact": "Call 2", "kind": "phone"}])
    assert "Line A: Call 1" in text and "Line B: Call 2" in text
    assert not any(number in text for number in ("988", "741741", "911"))


# ---- What the reply says about itself ----

async def test_ws_15_6_crisis_reply_reports_the_measured_time() -> None:
    class _SlowPublisher(CapturingPublisher):
        async def publish(self, event, *, conn=None):
            await asyncio.sleep(0.3)
            return await super().publish(event, conn=conn)

    orch, _, uid, start = await _started(crisis_publisher=_SlowPublisher().publish)
    began = time.perf_counter()
    result = await orch.process_message(start.session_id, uid, CRITICAL_MESSAGE, [])
    assert 290 <= result.processing_time_ms <= (time.perf_counter() - began) * 1000


@pytest.mark.parametrize("cached", [True, False], ids=["cached", "not-cached"])
async def test_ws_15_6_route_answers_a_crisis_when_the_store_is_down(cached) -> None:
    orch, _, uid, start = await _started()
    orch._session_store = _UnreadableStore()
    sid = start.session_id if cached else uuid4()
    app = create_application()
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=str(uid), token_type=TokenType.SERVICE, roles=["user"])
    app.dependency_overrides[therapy_api.get_therapy_orchestrator] = lambda: orch
    body = {"session_id": str(sid), "user_id": str(uid), "message": CRITICAL_MESSAGE, "conversation_history": []}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(f"/api/v1/therapy/sessions/{sid}/message", json=body)
    assert response.status_code == 200 and "session_store_unavailable" in response.json()["degraded"]
    assert all(r["contact"] in response.json()["response_text"] for r in crisis_resources("en-US"))
