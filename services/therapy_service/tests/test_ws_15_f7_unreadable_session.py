"""WS-15.F7: a stored session that no longer parses is given up like one whose key is lost.

That is what an older release finds after a rollback, when the newer one has stored a value that it does not know. With an
error every message of that chat would fail for up to 14 days, and five of them would open the circuit breaker that all
users share. The real app of this service and the real agent of the orchestrator; synthetic data.
"""
from __future__ import annotations

import json
from datetime import timedelta
from uuid import UUID, uuid4

import fakeredis
import httpx
import pytest

from services.orchestrator_service.src.agents import configure_agent_runtime
from services.orchestrator_service.src.agents.therapy_agent import TherapyAgent
from services.orchestrator_service.src.infrastructure import clients
from services.orchestrator_service.src.infrastructure.clients import ServiceClientFactory
from services.orchestrator_service.src.infrastructure.thread_registry import InMemoryThreadRegistry
from services.orchestrator_service.src.langgraph.state_schema import create_initial_state
from services.therapy_service.src.domain import service as service_module
from services.therapy_service.src.domain.models import SessionState
from services.therapy_service.src.domain.service import risk_changes_therapy
from services.therapy_service.src.infrastructure.redis_session_repository import (
    BLOB_FIELD,
    RISK_FIELD,
    RedisSessionRepository,
    marker_key,
)
from services.therapy_service.src.infrastructure.repository import create_unit_of_work
from services.therapy_service.src.main import create_application
from services.therapy_service.src.schemas import RiskLevel
from services.therapy_service.tests.runtime_fakes import AnsweringLLM, synthetic_codec
from services.therapy_service.tests.test_mvp_190_durable_plans_and_risk import (
    CRITICAL_TEXT,
    ELEVATED_TEXT,
    NORMAL,
    _orch,
    _store,
)
from services.therapy_service.tests.test_ws_15_f3_session_ends_and_begins import _shift
from solace_clinical import crisis_resources, screen_text
from solace_common.request_context import acting_as_user
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user

NO_ZONE = "2026-12-29T10:00:00"
TECHNIQUE = {"technique_id": str(uuid4()), "name": "n", "modality": "a_new_modality", "category": "c", "description": "d"}
NEWER = {"modality": {"techniques_used": [TECHNIQUE]}, "phase": {"current_phase": "a_new_phase"},
         "no chats": {"risk_chats": None}, "list of chats": {"risk_chats": []}, "number as id": {"chat_session_id": 7},
         "no plan": {"treatment_plan_id": None}, "no messages": {"messages": None}, "no flags": {"safety_flags": None},
         "flags with details": {"safety_flags": [{"code": "synthetic"}]}, "no version": {"version": None},
         "no turns": {"checkin_turns_left": None}, "end of a watch": {"crisis_watch_until": 7},
         # A list, but not of what the code reads in it
         "sealed messages": {"messages": ["synthetic"]}, "sealed content": {"messages": [{"role": "user", "content": None}]},
         "content in parts": {"messages": [{"role": "user", "content": [{"text": "synthetic"}]}]},
         "nobody's message": {"messages": [{"content": "synthetic"}]}, "role as number": {"messages": [{"role": 1, "content": "s"}]},
         "steps by name": {"phase_history": ["working"]}, "step without a time": {"phase_history": [{"trigger": "user_goes_on"}]},
         "step at a number": {"phase_history": [{"trigger": "user_goes_on", "timestamp": 7}]},
         "insights with details": {"insights_gained": [{"text": "synthetic"}]},
         "skills with details": {"skills_practiced": [{"name": "synthetic"}]},
         "agenda with details": {"agenda_items": [{"text": "synthetic"}]}, "topics with details": {"topics_covered": [["s"]]},
         "mood in words": {"mood_rating": "good"}, "rating in words": {"session_rating": "good"},
         # A time that cannot be compared with the clock
         "start without a zone": {"started_at": NO_ZONE}, "write without a zone": {"updated_at": NO_ZONE},
         "watch without a zone": {"crisis_watch_until": NO_ZONE}, "check-in without a zone": {"checkin_until": NO_ZONE},
         "chat without a zone": {"risk_chats": {str(uuid4()): NO_ZONE}},
         "step without a zone": {"phase_history": [{"trigger": "user_goes_on", "timestamp": NO_ZONE}]}}
each_change = pytest.mark.parametrize("change", NEWER.values(), ids=NEWER)


@pytest.fixture(scope="module", autouse=True)
def _warm_lexicon() -> None:
    screen_text("warm up")


async def _change(store, sid: UUID, change: dict) -> None:
    """Another release has written the session, and its version key as well."""
    key = store._session_key(sid)
    await store._client.set(key, json.dumps({**json.loads(await store._client.get(key)), **change}))
    await store._client.set(store._version_key(sid), "9:another")


class _Chats:
    """Chats of several users, from the agent of the orchestrator to one worker of this service."""

    def __init__(self, monkeypatch) -> None:
        self.server, self.uow = fakeredis.FakeServer(), create_unit_of_work("memory")
        self.look, self.threads, self.calls = _store(self.server), InMemoryThreadRegistry(), []
        self.caller = ""

        async def headers(target, *, on_behalf_of=None):
            self.caller = str(on_behalf_of)
            return {"Authorization": "Bearer synthetic"}
        monkeypatch.setattr(clients, "service_auth_headers", headers)
        app = create_application()
        app.state.therapy_orchestrator = _orch(self.uow, self.server, llm_client=AnsweringLLM())
        app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
            user_id=self.caller, token_type=TokenType.ACCESS, roles=["user"])
        transport, calls = httpx.ASGITransport(app=app), self.calls

        class _Noting(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request):
                response = await transport.handle_async_request(request)
                calls.append((request.url.path.rsplit("/", 1)[1], response.status_code))
                return response
        configure_agent_runtime(clients=ServiceClientFactory(transport=_Noting()), threads=self.threads)

    async def begin(self, change: dict | None = None, text: str | None = None) -> tuple[UUID, str]:
        """A user with a running chat, whose stored session has ``change``. Returns the user and their thread."""
        user, thread = uuid4(), str(uuid4())
        first = _orch(self.uow, self.server, llm_client=AnsweringLLM())
        sid = (await first.start_session(user, uuid4(), {})).session_id
        if text is not None:
            await first.process_message(sid, user, text, [])
        if change is not None:
            await _change(self.look, sid, change)
        with acting_as_user(str(user)):
            await self.threads.bind_or_verify(thread_id=thread, user_id=str(user), session_id="s1", channel="rest")
            await self.threads.set_provider_session(thread, str(user), "therapy", sid)
        return user, thread

    async def session_of(self, user: UUID, thread: str) -> UUID:
        return (await self.threads.get_binding(thread, str(user))).therapy_session_id

    async def says(self, user: UUID, thread: str, text: str = NORMAL) -> dict:
        self.calls.clear()
        state = create_initial_state(str(user), "s1", text, thread_id=thread, turn_id=str(uuid4()))
        state["intent"] = "coping_strategy"
        with acting_as_user(str(user)):
            return await TherapyAgent().process(state)


@pytest.fixture
def chats(monkeypatch) -> _Chats:
    return _Chats(monkeypatch)


@each_change
async def test_the_chat_goes_on_in_a_new_session(chats, change) -> None:
    user, thread = await chats.begin(change)
    # The answer of the new session, which says that the store had to be left aside once.
    assert (await chats.says(user, thread)).get("degraded") == ["session_store_unavailable"]
    assert chats.calls == [("message", 404), ("start", 201), ("message", 200)]
    for _ in range(2):
        assert not (await chats.says(user, thread)).get("degraded")
        assert chats.calls == [("message", 200)]


async def test_such_sessions_do_not_take_the_therapy_from_anybody_else(chats) -> None:
    for _ in range(6):  # five failures in a row open the breaker
        await chats.says(*await chats.begin(NEWER["modality"]))
    assert not (await chats.says(*await chats.begin())).get("degraded")
    assert chats.calls == [("message", 200)]


@each_change
async def test_the_new_session_knows_the_risk_of_the_person(chats, change) -> None:
    """Nobody can read it in the session that is given up; the record of the person has it."""
    user, thread = await chats.begin(change, text=ELEVATED_TEXT)
    lost = await chats.session_of(user, thread)
    await chats.says(user, thread)
    sid = await chats.session_of(user, thread)
    assert sid != lost and (await chats.look.get_session(sid)).current_risk == RiskLevel.ELEVATED


@each_change
async def test_a_crisis_in_such_a_session_is_answered_at_once(chats, change) -> None:
    worker = _orch(chats.uow, chats.server, llm_client=AnsweringLLM())
    user, thread = await chats.begin(change)
    result = await worker.process_message(await chats.session_of(user, thread), user, CRITICAL_TEXT, [])
    assert result.success and all(r["contact"] in result.response_text for r in crisis_resources("en-US"))


@each_change
async def test_the_user_can_delete_such_a_session(chats, change) -> None:
    user, thread = await chats.begin(change)
    sid, worker = await chats.session_of(user, thread), _orch(chats.uow, chats.server)
    assert await worker.get_session_owner(sid) == user
    await worker.delete_session(sid)
    assert await chats.look._client.get(chats.look._session_key(sid)) is None


@each_change
async def test_such_a_session_holds_no_other_one_in_the_memory(chats, change) -> None:
    """The sweep asks for the least recently used one first."""
    worker = _orch(chats.uow, chats.server)
    first, second = [(await worker.start_session(uuid4(), uuid4(), {})).session_id for _ in range(2)]
    await _change(chats.look, first, change)
    for back, session_id in enumerate((second, first), start=1):
        worker._session_manager._last_used[session_id] -= back * 5500
    assert await worker.drop_unused_sessions() == 1
    assert set(worker._session_manager._active_sessions) == {first}  # nobody else can read what it has


async def test_the_limit_leaves_the_only_copy_that_can_be_read(chats, monkeypatch) -> None:
    worker = _orch(chats.uow, chats.server)
    first, second = [(await worker.start_session(uuid4(), uuid4(), {})).session_id for _ in range(2)]
    await _change(chats.look, first, NEWER["phase"])
    before = await chats.look._client.get(chats.look._session_key(first))
    for back, session_id in enumerate((second, first), start=1):
        worker._session_manager._last_used[session_id] -= back * 61
    monkeypatch.setattr(service_module, "MAX_CACHED_SESSIONS", 1)
    assert await worker.drop_unused_sessions() == 1
    assert set(worker._session_manager._active_sessions) == {first}
    assert await chats.look._client.get(chats.look._session_key(first)) == before


# ---- A risk whose window is over ----

def _over(risk: SessionState) -> SessionState:
    """The turns of the windows are used up, and their time has passed."""
    _shift(risk, timedelta(days=3))
    risk.crisis_watch_turns_left = risk.checkin_turns_left = 0
    return risk


async def _window_is_over(chats: _Chats, user: UUID) -> None:
    risk = _over(await chats.look.share_risk(SessionState(user_id=user)))
    await chats.look._client.set(chats.look._risk_key(user), chats.look._seal_risk(risk), keepttl=True)


@each_change
async def test_the_new_session_knows_a_risk_whose_window_is_over(chats, change) -> None:
    """A normal end after a pause hands it on. The therapy is a normal one again, but no advice may forget the risk."""
    user, thread = await chats.begin(change, text=ELEVATED_TEXT)
    known = await chats.look.share_risk(SessionState(user_id=user))
    await _window_is_over(chats, user)
    assert not (set((await chats.says(user, thread)).get("degraded", [])) - {"session_store_unavailable"})
    fresh = await chats.look.get_session(await chats.session_of(user, thread))
    assert (fresh.current_risk, fresh.safety_flags) == (known.current_risk, known.safety_flags)
    assert fresh.current_risk == RiskLevel.ELEVATED and not risk_changes_therapy(fresh)
    assert fresh.session_number == 2


async def test_a_session_without_any_risk_hands_on_nothing(chats) -> None:
    user, thread = await chats.begin(NEWER["phase"])
    worker = _orch(chats.uow, chats.server)
    result = await worker.process_message(await chats.session_of(user, thread), user, NORMAL, [])
    assert result.error_code == "SESSION_NOT_FOUND" and worker._session_manager.get_active_session_count() == 0


async def test_the_answer_comes_also_when_the_risk_cannot_be_handed_on(chats) -> None:
    user, thread = await chats.begin(NEWER["phase"], text=ELEVATED_TEXT)
    await _window_is_over(chats, user)
    worker = _orch(chats.uow, chats.server)

    async def _down(*args, **kwargs):
        raise ConnectionError("synthetic")
    worker._session_store.share_risk = worker._session_store.save_session_cas_merge = _down
    result = await worker.process_message(await chats.session_of(user, thread), user, NORMAL, [])
    assert result.error_code == "SESSION_NOT_FOUND"


@each_change
async def test_one_such_session_hides_no_risk_that_another_one_has_handed_on(chats, change) -> None:
    """Its key stays for days, and every start and the progress of the person read all their sessions."""
    user, _ = await chats.begin(change)
    first = _orch(chats.uow, chats.server)
    sid = (await first.start_session(user, uuid4(), {})).session_id
    await first.process_message(sid, user, ELEVATED_TEXT, [])
    await first._hand_on_risk(await chats.look.get_session(sid))
    await first.end_session(sid, user)
    await _window_is_over(chats, user)
    [waiting] = await chats.look.get_active_sessions(user)
    await chats.look._client.set(chats.look._session_key(waiting.session_id), chats.look._seal(_over(waiting)))
    other = _orch(chats.uow, chats.server)
    started = await other.start_session(user, uuid4(), {})
    assert started.session_id == waiting.session_id
    assert (await chats.look.get_session(started.session_id)).current_risk == RiskLevel.ELEVATED


async def test_a_store_that_does_not_answer_is_no_unreadable_session(chats) -> None:
    user, _ = await chats.begin()

    async def _down(*args, **kwargs):
        raise ConnectionError("synthetic")
    chats.look._client.get = _down
    with pytest.raises(ConnectionError):
        await chats.look.get_active_sessions(user)


async def test_a_risk_of_the_person_with_a_time_without_a_zone_counts_as_high(chats) -> None:
    """No turn could compare that time with the clock, so it would break every one of them."""
    user, thread = await chats.begin(text=ELEVATED_TEXT)
    key = chats.look._risk_key(user)
    stored = json.loads(await chats.look._client.get(key))
    await chats.look._client.set(key, json.dumps({**stored, "checkin_until": NO_ZONE}))
    risk = await chats.look.share_risk(SessionState(user_id=user))
    assert risk.current_risk == RiskLevel.HIGH and risk_changes_therapy(risk)
    assert (await chats.says(user, thread)) and chats.calls[-1] == ("message", 200)


# ---- What can still be read of such a risk stays: its level and its codes ----

FLAGS = ["suicide_plan", "means_access"]
UNREADABLE_PARTS = {
    "watch": {"crisis_watch_until": NO_ZONE}, "check-in": {"checkin_until": NO_ZONE},
    "one chat": {"risk_chats": {str(uuid4()): NO_ZONE}}, "chats": {"risk_chats": []}, "no turns": {"checkin_turns_left": None},
    "turns in words": {"crisis_watch_turns_left": "three"}, "end of a watch": {"crisis_watch_until": 7},
}
SPOILED_FLAGS = {"a flag with details": {"safety_flags": [*FLAGS, {"code": "synthetic"}]},
                 "a flag in words": {"safety_flags": [*FLAGS, "synthetic words"], "checkin_until": NO_ZONE}}
each_codec = pytest.mark.parametrize("codec", [None, synthetic_codec()], ids=["clear", "encrypted"])


def _store_with(codec) -> RedisSessionRepository:
    return RedisSessionRepository(client=fakeredis.aioredis.FakeRedis(decode_responses=True), codec=codec)


async def _another_release_keeps(store, user: UUID, level: RiskLevel, change: dict) -> None:
    """The risk of the person as another release has written it, with ``change``."""
    risk = SessionState(user_id=user, current_risk=level, safety_flags=list(FLAGS), risk_chats={uuid4(): service_module._now()})
    service_module.open_windows(risk, service_module.CRISIS_WINDOWS)
    codec, value = store._codec, store._seal_risk(risk)
    clear = value if codec is None else codec.decrypt(value, field=RISK_FIELD, owner_id=user)
    text = json.dumps({**json.loads(clear), **change})
    await store._client.set(store._risk_key(user), text if codec is None else codec.encrypt(
        text, field=RISK_FIELD, owner_id=user))


@each_codec
@pytest.mark.parametrize("change", [*UNREADABLE_PARTS.values(), *SPOILED_FLAGS.values()],
                         ids=[*UNREADABLE_PARTS, *SPOILED_FLAGS])
@pytest.mark.parametrize(("level", "counts_as"), [
    (RiskLevel.CRITICAL, RiskLevel.CRITICAL), (RiskLevel.HIGH, RiskLevel.HIGH), (RiskLevel.ELEVATED, RiskLevel.HIGH)])
async def test_the_level_and_the_codes_of_the_person_outlive_a_part_that_nobody_can_read(
        codec, change, level, counts_as) -> None:
    store, user = _store_with(codec), uuid4()
    await _another_release_keeps(store, user, level, change)
    for _ in range(2):  # the second one reads what the first one has written
        risk = await store.share_risk(SessionState(user_id=user))
        assert (risk.current_risk, risk.safety_flags) == (counts_as, FLAGS)
        assert risk_changes_therapy(risk) and service_module.watch_has_time(risk)


@pytest.mark.parametrize("change", UNREADABLE_PARTS.values(), ids=UNREADABLE_PARTS)
async def test_a_calm_message_in_another_chat_lowers_no_risk_of_the_person(chats, change) -> None:
    user, thread = await chats.begin()
    await _another_release_keeps(chats.look, user, RiskLevel.CRITICAL, change)
    await chats.says(user, thread)
    session = await chats.look.get_session(await chats.session_of(user, thread))
    person = await chats.look.share_risk(SessionState(user_id=user))
    assert chats.calls == [("message", 200)]
    assert [(s.current_risk, s.safety_flags) for s in (session, person)] == [(RiskLevel.CRITICAL, FLAGS)] * 2


@each_codec
@pytest.mark.parametrize("change", [
    {"crisis_watch_until": NO_ZONE}, {"checkin_until": NO_ZONE}, {"crisis_watch_until": 7}, *SPOILED_FLAGS.values()],
    ids=["watch", "check-in", "end of a watch", *SPOILED_FLAGS])
@pytest.mark.parametrize(("level", "counts_as"), [
    (RiskLevel.CRITICAL, RiskLevel.CRITICAL), (RiskLevel.ELEVATED, RiskLevel.HIGH)])
async def test_a_removed_session_keeps_the_level_and_the_codes_that_can_be_read(codec, change, level, counts_as) -> None:
    store = _store_with(codec)
    session = SessionState(user_id=uuid4(), current_risk=level, safety_flags=list(FLAGS))
    service_module.open_windows(session, service_module.CRISIS_WINDOWS)
    await store.save_session_cas_merge(session)
    key = store._session_key(session.session_id)
    stored = json.loads(await store._client.get(key))
    if codec is None:
        stored.update(change)
    else:
        text = codec.decrypt(stored["enc"], field=BLOB_FIELD, owner_id=session.user_id)
        stored["enc"] = codec.encrypt(
            json.dumps({**json.loads(text), **change}), field=BLOB_FIELD, owner_id=session.user_id)
    await store._client.set(key, json.dumps(stored))
    assert await store.remove_session(session.session_id) is None and await store._client.get(key) is None
    assert await store.raise_removed(session.session_id, RiskLevel.NONE, []) == (counts_as, FLAGS)
    assert await store.is_owner(session.session_id, session.user_id) is True
    assert await store.removed_watch_runs(session.session_id, session.user_id)  # one that nobody can read runs from now on


async def test_a_deleted_session_with_a_time_without_a_zone_gives_its_record_the_level_and_the_codes(chats) -> None:
    """An end that failed has left the record."""
    user, thread = await chats.begin()
    sid, worker = await chats.session_of(user, thread), _orch(chats.uow, chats.server)

    async def _down(*args, **kwargs):
        raise ConnectionError("synthetic")
    worker._session_store.remove_session = _down
    with pytest.raises(ConnectionError):
        await worker.end_session(sid, user)
    await _change(chats.look, sid, {"current_risk": "CRITICAL", "safety_flags": FLAGS, "crisis_watch_until": NO_ZONE})
    fresh = _orch(chats.uow, chats.server)
    await fresh.delete_session(sid)
    record = await chats.uow.sessions.get(sid)
    assert (record.current_risk, record.safety_flags) == (RiskLevel.CRITICAL, FLAGS)


async def test_a_removal_marker_with_a_time_without_a_zone_still_gives_its_risk(chats) -> None:
    store, session = chats.look, SessionState(user_id=uuid4(), current_risk=RiskLevel.CRITICAL, safety_flags=list(FLAGS))
    await store.save_session_cas_merge(session)
    await store.remove_session(session.session_id)
    key = marker_key("removal", session.session_id)
    marker = json.dumps({**json.loads(await store._client.get(key)), "crisis_watch_until": NO_ZONE})
    await store._client.set(key, marker, ex=100)
    assert await store.raise_removed(session.session_id, RiskLevel.NONE, []) == (RiskLevel.CRITICAL, FLAGS)
    assert await store.removed_watch_runs(session.session_id, session.user_id)  # strict, and it ends
