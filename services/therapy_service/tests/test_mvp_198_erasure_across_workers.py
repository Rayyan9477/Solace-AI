"""MVP-198 / MVP-097: ``user.deleted`` reaches one worker, while others hold the user's sessions and are in the middle
of a turn. A marker of the user in Redis, which every write watches, keeps all of them from bringing anything back."""
from __future__ import annotations

import asyncio
import itertools
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from types import SimpleNamespace
from uuid import uuid4

import fakeredis
import pytest
from redis.exceptions import ConnectionError as RedisConnectionError
from structlog.testing import capture_logs

from services.therapy_service.src.domain import service as service_module
from services.therapy_service.src.domain.models import SessionState
from services.therapy_service.src.domain.progress import InstrumentType
from services.therapy_service.src.domain.session_manager import (
    ERASURE_LOCK_SECONDS,
    SessionErased,
    SessionRemoved,
)
from services.therapy_service.src.events import SessionStartedEvent
from services.therapy_service.src.infrastructure.redis_session_repository import (
    ERASURE_MARKER_TTL_SECONDS,
    REMOVED_MARKER_TTL_SECONDS,
    marker_key,
)
from services.therapy_service.src.infrastructure.repository import create_unit_of_work
from services.therapy_service.src.schemas import (
    HomeworkDTO,
    RiskLevel,
    SessionPhase,
    SeverityLevel,
    TherapyModality,
)
from services.therapy_service.tests.runtime_fakes import (
    AnsweringLLM,
    CapturingPublisher,
    end_erasure_lock,
)
from services.therapy_service.tests.test_mvp_190_durable_plans_and_risk import (
    CRITICAL_TEXT,
    ELEVATED_TEXT,
    NORMAL,
    _store,
)
from services.therapy_service.tests.test_mvp_192_removed_sessions import _at_exec, _once
from services.therapy_service.tests.test_mvp_198_erasure_purges_process_state import (
    WORRY,
    _held,
    _Rows,
    _service,
)
from solace_clinical import crisis_resources, screen_text
from solace_common.request_context import get_current_user_id

WRITES = pytest.mark.parametrize("write", ["try_save_session", "save_session_cas_merge", "save_session"])
CONTACTS = pytest.mark.parametrize("contact", ["message", "end", "state", "plan", "homework", "progress", "start"])


@pytest.fixture(scope="module", autouse=True)
def _warm_lexicon() -> None:
    screen_text("warm up")


class _MarkedRows(_Rows):
    """Refuses a row of an erased user, as the Postgres repositories do under the lock of the erasure."""

    def __init__(self, repo, store) -> None:
        super().__init__(repo)
        self._store = store

    async def save(self, row):
        until = await self._store.erased_until(row.user_id)
        if until is not None and getattr(row, "started_at", datetime.now(UTC)) < until:
            raise SessionErased(uuid4(), until)
        return await self._repo.save(row)


class _World:
    """The workers of one service on one Redis and one Postgres, and one user."""

    def __init__(self) -> None:
        self.server, self.uid, self.look = fakeredis.FakeServer(), uuid4(), None
        self.look = _store(self.server)
        self.uow = create_unit_of_work("memory")
        for name in ("treatment_plans", "sessions"):
            setattr(self.uow, name, _MarkedRows(getattr(self.uow, name), self.look))
        self.pages = CapturingPublisher()

    def worker(self, **parts):
        parts.setdefault("llm_client", AnsweringLLM())
        orch = _service(self.look._client, unit_of_work=self.uow, crisis_publisher=self.pages.publish, **parts)
        orch._session_store = _store(self.server)
        for name, repo in (("therapy_sessions", self.uow.sessions), ("treatment_plans", self.uow.treatment_plans)):
            orch._user_data_erasure._deleters[name] = lambda uid, _repo=repo: _repo.delete_user_data(self.uid)
        return orch

    async def session(self, orch):
        """A live session of the user in the phase in which techniques and homework are given."""
        sid = (await orch.start_session(self.uid, uuid4(), {"diagnosis": "Anxiety"})).session_id
        session = orch._session_manager.get_session(sid)
        session.current_phase = SessionPhase.WORKING
        await orch._persist_session(session)
        return sid

    async def erase(self, orch) -> None:
        assert (await orch.erase_user_data(self.uid)).complete

    async def left(self) -> list:
        """What the stores hold of the user."""
        keys = await self.look._client.keys("*")
        assert not [key for key in keys if str(self.uid) in key]
        return ([key for key in keys if key.startswith("solace:therapy:")] + await self.uow.sessions.get_by_user(self.uid)
                + await self.uow.treatment_plans.get_by_user(self.uid))


async def _contact(orch, how: str, uid, sid):
    """One request of the user; whether it was refused, or found nothing."""
    if how == "message":
        return (await orch.process_message(sid, uid, NORMAL, [])).error_code == "SESSION_NOT_FOUND"
    if how == "end":
        return (await orch.end_session(sid, uid)).error_code == "SESSION_NOT_FOUND"
    if how == "state":
        return await orch.get_session_state(sid) is None
    if how == "plan":
        return await orch.get_treatment_plan(sid) is None
    if how == "homework":
        return not await orch.assign_homework(sid, HomeworkDTO(homework_id=uuid4(), technique_id=uuid4(), title="x", description="y"), uid)
    if how == "progress":
        progress = await orch.get_user_progress(uid)
        return (progress["total_sessions"], progress["last_session"]) == (0, None)
    return (await orch.start_session(uid, uuid4(), {})).error_code == "SESSION_NOT_FOUND"


# ---- The marker in Redis ----

async def test_mvp_198_the_erasure_leaves_a_marker_that_names_nobody() -> None:
    store, session = _store(fakeredis.FakeServer()), SessionState(user_id=uuid4())
    assert await store.erased_until(session.user_id) is None
    await store.save_session_cas_merge(session)
    before = datetime.now(UTC)
    assert await store.delete_user_data(session.user_id) == 1
    marker = f"solace:erasure-marker:therapy:{sha256(str(session.user_id).encode()).hexdigest()}"
    assert marker == marker_key("erasure", session.user_id)
    assert set(await store._client.keys("*")) == {marker, marker_key("removal", session.session_id)}
    until = await store.erased_until(session.user_id)
    lock = timedelta(seconds=ERASURE_LOCK_SECONDS)
    assert before + lock <= until <= datetime.now(UTC) + lock and ERASURE_LOCK_SECONDS == 7200
    assert await store._client.get(marker) == until.isoformat()
    # It outlives the lock: another worker may hold a copy of a session that it has not used since the erasure.
    assert ERASURE_LOCK_SECONDS < await store._client.ttl(marker) <= ERASURE_MARKER_TTL_SECONDS == 30 * 86400


async def test_mvp_198_the_marker_is_there_before_anything_is_deleted() -> None:
    store, session = _store(fakeredis.FakeServer()), SessionState(user_id=uuid4())
    await store.save_session_cas_merge(session)
    seen = []

    async def _look() -> None:
        seen.append((await store.erased_until(session.user_id), await store.get_session(session.session_id)))
    _once(store._client, "smembers", before=_look)
    await store.delete_user_data(session.user_id)
    assert seen[0][0] is not None and seen[0][1] is not None


@WRITES
async def test_mvp_198_every_write_of_an_erased_user_is_refused(write) -> None:
    """Also of a session that the erasure did not know, because Redis had it no more or never had it."""
    server = fakeredis.FakeServer()
    store, other, session = _store(server), _store(server), SessionState(user_id=uuid4())
    await other.delete_user_data(session.user_id)
    before = sorted(await other._client.keys("*"))
    for start in (session.started_at, datetime.now(UTC)):  # before the erasure, and right after it
        session.started_at = start
        with pytest.raises(SessionErased) as error:
            await getattr(store, write)(session)
        assert error.value.until == await other.erased_until(session.user_id) and isinstance(error.value, SessionRemoved)
    assert sorted(await other._client.keys("*")) == before and session.version == 0
    await getattr(store, write)(SessionState())  # another user


@WRITES
async def test_mvp_198_an_erasure_at_the_exec_of_a_write_wins(write) -> None:
    server = fakeredis.FakeServer()
    store, other, session = _store(server), _store(server), SessionState(user_id=uuid4())
    _at_exec(store, lambda: other.delete_user_data(session.user_id))
    if write == "try_save_session":  # a conflict first; the next try is refused
        assert await store.try_save_session(session) is False
    with pytest.raises(SessionErased):
        await getattr(store, write)(session)
    assert await other._client.keys("solace:therapy:*") == []


async def test_mvp_198_after_the_lock_only_what_is_older_is_refused() -> None:
    store, old = _store(fakeredis.FakeServer()), SessionState(user_id=uuid4())
    await store.delete_user_data(old.user_id)
    await end_erasure_lock(old.user_id, store=store)
    with pytest.raises(SessionErased):
        await store.save_session_cas_merge(old)
    new = SessionState(user_id=old.user_id)
    await store.save_session_cas_merge(new)
    assert [s.session_id for s in await store.get_active_sessions(old.user_id)] == [new.session_id]


async def test_mvp_198_an_erasure_that_is_repeated_never_ends_the_lock_earlier() -> None:
    store, uid = _store(fakeredis.FakeServer()), uuid4()
    await store.delete_user_data(uid)
    first = await store.erased_until(uid)
    assert await store.delete_user_data(uid) == 0
    assert await store.erased_until(uid) >= first


# ---- A worker that did not get the event ----

@CONTACTS
@pytest.mark.parametrize("stored", [True, False], ids=["stored", "never-stored"])
async def test_mvp_198_another_worker_with_the_session_in_memory_refuses_it_and_forgets_the_user(stored, contact) -> None:
    world = _World()
    here, there = world.worker(), world.worker()
    if not stored:  # Redis was down: the erasure cannot know of this session
        here._session_store.save_session_cas_merge = _down
    sid = await world.session(here)
    if not stored:
        here._session_store = _store(world.server)
    assert (await here.process_message(sid, world.uid, WORRY, [])).success is True or not stored
    here._progress_tracker.record_score(world.uid, InstrumentType.PHQ9, 12)
    if not stored:
        await world.look._client.flushall()
    await world.erase(there)
    assert await _contact(here, contact, world.uid, sid) is True
    assert not any(_held(here, world.uid).values()) and await world.left() == []
    assert await _contact(here, "message", world.uid, sid) is True


async def _down(*args, **kwargs):
    raise RedisConnectionError("down")


@pytest.mark.parametrize("contact", ["message", "end", "start", "progress"])
async def test_mvp_198_a_request_that_names_no_known_session_also_makes_a_worker_forget_the_user(contact) -> None:
    """The user is known from the token, so nothing of them waits here for a request with the right session."""
    world = _World()
    here = world.worker()
    await world.session(here)
    await world.erase(world.worker())
    assert any(_held(here, world.uid).values())
    assert await _contact(here, contact, world.uid, uuid4()) is True
    assert not any(_held(here, world.uid).values())


async def test_mvp_198_an_old_copy_on_another_worker_outlives_neither_the_lock_nor_the_marks_of_the_sessions() -> None:
    world = _World()
    here, there = world.worker(), world.worker()
    sid = await world.session(here)
    await world.erase(there)
    await end_erasure_lock(world.uid, store=world.look)
    await world.look._client.delete(marker_key("removal", sid))
    assert await _contact(here, "message", world.uid, sid) is True
    assert not any(_held(here, world.uid).values()) and await world.left() == []
    start = await here.start_session(world.uid, uuid4(), {})  # the account is alive: the direct route was used
    assert start.success is True and start.session_number == 1
    assert (await here.process_message(start.session_id, world.uid, NORMAL, [])).success is True


async def test_mvp_198_a_worker_forgets_a_user_once_and_not_again_with_every_request() -> None:
    world = _World()
    here = world.worker()
    await world.erase(world.worker())
    await end_erasure_lock(world.uid, store=world.look)
    sid = await world.session(here)
    assert (await here.process_message(sid, world.uid, WORRY, [])).success is True
    held = _held(here, world.uid)
    assert await here.get_session_state(sid) is not None
    assert _held(here, world.uid) == held and held["homework"] == held["count"] == 1


async def test_mvp_198_a_worker_that_learns_late_of_an_old_erasure_keeps_the_new_session() -> None:
    """The user has started again after the lock, while Redis could not tell this worker of the erasure."""
    world = _World()
    here = world.worker()
    await world.erase(world.worker())
    await end_erasure_lock(world.uid, store=world.look)
    _once(here._session_store, "erased_until", before=_down)
    sid = (await here.start_session(world.uid, uuid4(), {})).session_id
    here._erased_users.clear()
    here._session_manager.put_session(old := SessionState(
        user_id=world.uid, started_at=datetime.now(UTC) - timedelta(days=1)))
    here._session_manager._user_session_counts[world.uid] = 5
    assert (await here.process_message(sid, world.uid, NORMAL, [])).success is True
    [kept] = here._session_manager.get_user_sessions(world.uid)
    assert (kept.session_id, kept.messages[-2]["content"]) == (sid, NORMAL) and old.session_id != sid
    assert here._session_manager.get_user_session_count(world.uid) == 1


async def test_mvp_198_a_start_whose_session_is_refused_fails_and_publishes_nothing() -> None:
    world = _World()
    here = world.worker()
    _at_exec(here._session_store, lambda: world.erase(world.worker()))
    start = await here.start_session(world.uid, uuid4(), {})
    assert (start.success, start.error_code) == (False, "TREATMENT_PLAN_NOT_FOUND")
    assert not any(_held(here, world.uid).values()) and await world.left() == []


# ---- A turn that is running ----

class _Waiting:
    """Holds a call of the turn until ``go``."""

    def __init__(self) -> None:
        self.reached, self.go = asyncio.Event(), asyncio.Event()

    async def wait(self) -> None:
        self.reached.set()
        await self.go.wait()


class _WaitingAssembler(_Waiting):
    async def assemble(self, **kwargs):
        await self.wait()
        return SimpleNamespace(unavailable=False)

    def pinned_context(self, context, history=None) -> list:
        return []

    def clear_cache(self, user_id=None) -> None:
        pass


class _WaitingLLM(_Waiting):
    is_available = True

    async def generate(self, **kwargs) -> str:
        await self.wait()
        return "a reply"


@pytest.mark.parametrize("text", [NORMAL, ELEVATED_TEXT], ids=["calm", "elevated"])
@pytest.mark.parametrize("where", ["here", "there"])
@pytest.mark.parametrize("part", ["assembler", "llm"])
async def test_mvp_198_a_turn_that_ends_after_the_erasure_leaves_nothing(part, where, text) -> None:
    waiting = _WaitingAssembler() if part == "assembler" else _WaitingLLM()
    world = _World()
    here = world.worker(**{"context_assembler" if part == "assembler" else "llm_client": waiting})
    here._settings.context_assembly_timeout_ms = 5000
    sid = await world.session(here)
    turn = asyncio.create_task(here.process_message(sid, world.uid, text, []))
    await asyncio.wait_for(waiting.reached.wait(), 10)
    await world.erase(here if where == "here" else world.worker())
    waiting.go.set()
    result = await asyncio.wait_for(turn, 10)
    if text == NORMAL:  # as for a session that ends meanwhile: a reply that is ready is given
        assert (result.success, result.error_code) == (
            (False, "TREATMENT_PLAN_NOT_FOUND") if (part, where) == ("assembler", "here") else (True, None))
    else:
        assert result.success is True and result.risk_level == RiskLevel.ELEVATED
        assert all(r["contact"] in result.response_text for r in crisis_resources("en-US"))
    assert not any(_held(here, world.uid).values()) and await world.left() == []
    assert not here._homework_manager._assignments and not here._technique_selector._technique_usage_history


async def test_mvp_198_a_turn_that_is_cancelled_after_the_erasure_leaves_nothing() -> None:
    world, llm = _World(), _WaitingLLM()
    here = world.worker(llm_client=llm)
    sid = await world.session(here)
    turn = asyncio.create_task(here.process_message(sid, world.uid, NORMAL, []))
    await asyncio.wait_for(llm.reached.wait(), 10)
    await here.purge_user_caches(world.uid)
    # What the turn does between the purge and its own end.
    await here._technique_selector.select_technique(
        user_id=world.uid, diagnosis="x", severity=SeverityLevel.MODERATE, modality=TherapyModality.CBT,
        session_phase=SessionPhase.WORKING,
        user_context={}, treatment_plan={})
    turn.cancel()
    await asyncio.gather(turn, return_exceptions=True)
    assert not any(_held(here, world.uid).values())


@pytest.mark.parametrize("where", ["here", "there"])
@pytest.mark.parametrize("text", [NORMAL, CRITICAL_TEXT], ids=["calm", "crisis"])
async def test_mvp_198_a_crisis_message_of_an_erased_user_still_pages_once(text, where) -> None:
    """The user can write until the token ends. Safety comes before the clean-up."""
    world = _World()
    here, there = world.worker(), world.worker()
    sid = await world.session(here)
    await world.erase(there)
    writer = here if where == "here" else there
    result = await writer.process_message(sid, world.uid, text, [])
    if text == NORMAL:
        assert (result.error_code, world.pages.events) == ("SESSION_NOT_FOUND", [])
        return
    assert result.success is True and result.degraded == []
    assert all(r["contact"] in result.response_text for r in crisis_resources("en-US"))
    assert [(e.user_id, e.crisis_level) for e in world.pages.events] == [(world.uid, screen_text(text).level)]
    assert not any(_held(writer, world.uid).values()) and await world.left() == []


@pytest.mark.parametrize("where", ["here", "there"])
async def test_mvp_198_a_crisis_after_the_erasure_leaves_no_trace_in_the_marker_of_an_ended_session(where) -> None:
    """That marker has no id and ends within 2 h, so it may stay; but nothing new of an erased user goes into it."""
    world = _World()
    here, there = world.worker(), world.worker()
    sid = await world.session(here)
    assert (await here.end_session(sid, world.uid)).success is True
    before = await world.look._client.get(marker_key("removal", sid))
    await world.erase(there)
    result = await (here if where == "here" else there).process_message(sid, world.uid, CRITICAL_TEXT, [])
    assert result.success is True and len(world.pages.events) == 1
    assert await world.look._client.get(marker_key("removal", sid)) == before and await world.left() == []


async def test_mvp_198_a_late_risk_meets_an_erasure_that_has_not_reached_the_records_yet() -> None:
    """The marker is there, the record too: it may not be raised, and that is no failure to report."""
    world = _World()
    here, there = world.worker(), world.worker()
    sid = await world.session(here)
    assert await there.get_session_state(sid) is not None and (await here.end_session(sid, world.uid)).success is True
    _once(there._unit_of_work.sessions, "get", after=lambda: world.look.delete_user_data(world.uid))
    result = await there.process_message(sid, world.uid, CRITICAL_TEXT, [])
    assert result.success is True and result.degraded == []
    assert (await world.uow.sessions.get(sid)).current_risk == RiskLevel.NONE
    assert not any(_held(there, world.uid).values())


# ---- An outage ----

async def test_mvp_198_a_start_goes_on_when_nobody_can_say_whether_the_user_is_erased() -> None:
    """An erasure needs Redis as well, so it cannot be complete; and the user must not lose the service."""
    world = _World()
    here = world.worker()
    for name in ("erased_until", "save_session_cas_merge"):
        setattr(here._session_store, name, _down)
    assert (await here.start_session(world.uid, uuid4(), {})).success is True


async def test_mvp_198_an_end_whose_marker_cannot_be_read_saves_no_record_and_can_be_repeated() -> None:
    world = _World()
    here = world.worker()
    sid = await world.session(here)
    _once(world.look, "erased_until", before=_down)
    with pytest.raises(RedisConnectionError):
        await here.end_session(sid, world.uid)
    assert await world.uow.sessions.get_by_user(world.uid) == []
    assert (await here.end_session(sid, world.uid)).success is True


# ---- Every order ----

OPERATIONS = {"message": WORRY, "elevated": ELEVATED_TEXT, "crisis": CRITICAL_TEXT}


def _stopping(world, orch, pause: int, action: Callable[[], Awaitable[None]]) -> dict[str, int]:
    """Run ``action`` before the call of ``orch`` to Redis, Postgres, the LLM or the event bus with this number."""
    calls = {"made": 0}

    def _counted(owner, name: str) -> None:
        real = getattr(owner, name)

        async def _call(*args, **kwargs):
            number = calls["made"]
            calls["made"] += 1
            if number == pause:
                await action()
            return await real(*args, **kwargs)
        setattr(owner, name, _call)
    client = orch._session_store._client
    pipeline = client.pipeline

    def _pipeline(*args, **kwargs):
        pipe = pipeline(*args, **kwargs)
        _counted(pipe, "immediate_execute_command")
        _counted(pipe, "execute")
        return pipe
    for name in ("get", "mget", "exists"):
        _counted(client, name)
    client.pipeline = _pipeline
    orch._unit_of_work = SimpleNamespace(
        sessions=_Rows(world.uow.sessions), treatment_plans=_Rows(world.uow.treatment_plans))
    for repo, names in ((orch._unit_of_work.sessions, ("get", "save")),
                        (orch._unit_of_work.treatment_plans, ("get", "save", "get_active_by_user"))):
        for name in names:
            _counted(repo, name)
    _counted(orch._llm_client, "generate")
    _counted(orch._event_bus, "publish")
    _counted(world.pages, "publish")
    return calls


@pytest.mark.parametrize("cached", [True, False], ids=["cached", "restarted"])
@pytest.mark.parametrize("where", ["here", "there"])
@pytest.mark.parametrize("operation", ["start", *OPERATIONS, "end", "delete", "homework", "state", "plan"])
async def test_mvp_198_nothing_comes_back_wherever_the_erasure_meets_a_request(operation, where, cached) -> None:
    """The erasure runs to its end before each call that the request makes."""
    for pause in itertools.count():
        world = _World()
        first, here = world.worker(), world.worker()
        sid = await world.session(here if cached else first)
        calls = _stopping(world, here, pause, lambda: world.erase(here if where == "here" else first))  # noqa: B023
        if operation in OPERATIONS:
            text = OPERATIONS[operation]
            result = await here.process_message(sid, world.uid, text, [])
            assert result.risk_level == screen_text(text).level, pause
            if operation == "crisis":
                assert result.success and all(r["contact"] in result.response_text for r in crisis_resources("en-US"))
                assert len(world.pages.events) == 1
            elif operation == "elevated" and result.success:
                assert all(r["contact"] in result.response_text for r in crisis_resources("en-US"))
        elif operation == "start":
            await here.start_session(world.uid, uuid4(), {"diagnosis": "Anxiety"})
        elif operation == "delete":
            await here.delete_session(sid)
        else:
            refused = await _contact(here, operation, world.uid, sid)
            # The last two calls of an end look at the marker of its removal: the session has ended by then.
            assert refused or operation != "end" or pause >= calls["made"] - 2, pause
        if calls["made"] <= pause:
            break
        assert await world.left() == [], pause
        if where == "here":
            assert not any(_held(here, world.uid).values()), (pause, _held(here, world.uid))
        assert await _contact(here, "message", world.uid, sid) is True, pause
        assert not any(_held(here, world.uid).values()), (pause, _held(here, world.uid))
        assert await world.left() == [], pause
    assert pause >= 2


# ---- A copy that is older than the marker of its removal (order 5 of WS-15.9) ----

async def test_mvp_192_a_copy_that_outlives_the_marker_of_the_removal_never_brings_the_session_back() -> None:
    """Hours after the end on another worker Redis holds nothing of the session: it looks as if the key had expired."""
    world = _World()
    here, there = world.worker(), world.worker()
    sid = await world.session(here)
    assert (await there.end_session(sid, world.uid)).success is True
    await world.look._client.delete(marker_key("removal", sid))
    copy = here._session_manager.get_session(sid)
    copy.updated_at -= timedelta(seconds=REMOVED_MARKER_TTL_SECONDS)
    record = await world.uow.sessions.get(sid)
    result = await here.process_message(sid, world.uid, CRITICAL_TEXT, [])
    assert result.success is True and len(world.pages.events) == 1  # a crisis is answered all the same
    assert (await world.uow.sessions.get(sid)).current_risk == RiskLevel.CRITICAL and record.current_risk == RiskLevel.NONE
    assert await _contact(here, "message", world.uid, sid) is True
    assert await world.look.get_session(sid) is None and here._session_manager.get_session(sid) is None


@pytest.mark.parametrize("case", ["recent", "never-stored", "still-stored"])
async def test_mvp_192_other_copies_go_on(case) -> None:
    world = _World()
    here = world.worker()
    sid = await world.session(here)
    copy = here._session_manager.get_session(sid)
    if case != "still-stored":
        await world.look._client.flushall()
    if case != "recent":
        copy.updated_at -= timedelta(seconds=REMOVED_MARKER_TTL_SECONDS)
    if case == "never-stored":
        copy.version = 0
    if case == "still-stored":  # by a worker without version keys: only the blob tells its time
        await world.look._client.delete(world.look._version_key(sid))
    assert (await here.process_message(sid, world.uid, NORMAL, [])).success is True
    assert await world.look.get_session(sid) is not None


def test_mvp_192_a_copy_loses_its_say_before_the_marker_does() -> None:
    """Two clocks and a slow turn lie between the two."""
    assert 3600 <= service_module.MAX_UNCONFIRMED_COPY_SECONDS <= REMOVED_MARKER_TTL_SECONDS - 300


# ---- What stays in the process ----

async def test_mvp_198_an_event_that_is_published_during_the_erasure_does_not_stay_in_the_bus() -> None:
    world = _World()
    here = world.worker()

    async def _erase(event) -> None:
        await world.erase(here)
        await here._event_bus.publish(SessionStartedEvent.create(uuid4(), world.uid, uuid4(), 1))
    _once(here._event_bus, "publish", before=lambda: _erase(None))
    await here.start_session(world.uid, uuid4(), {})
    assert not any(_held(here, world.uid).values())


# ---- The event of a start or an end that is under way ----

def _event_rows(world, orch) -> list:
    """The outbox of ``orch``: a row for each event, and what the service deletes from it."""
    rows = []

    async def _capture(event) -> None:
        rows.append(event)

    async def _erase_events(user_id) -> int:
        assert get_current_user_id() == str(user_id)  # the rows are deleted as the user, as in the consumer
        before = len(rows)
        rows[:] = [event for event in rows if event.user_id != user_id]
        return before - len(rows)
    orch._event_bus.subscribe_all(_capture)
    orch._erase_events = _erase_events
    return rows


@pytest.mark.parametrize("operation", ["start", "end"])
async def test_mvp_198_an_event_that_is_stored_after_the_erasure_is_deleted_again(operation) -> None:
    """The consumer has deleted the event rows, and has reported, when the insert of this event commits."""
    world = _World()
    here = world.worker()
    sid = await world.session(here) if operation == "end" else None
    rows = _event_rows(world, here)
    rows.append(other := SessionStartedEvent.create(uuid4(), uuid4(), uuid4(), 1))
    _once(here._event_bus, "publish", before=lambda: world.erase(world.worker()))
    result = await (here.end_session(sid, world.uid) if operation == "end" else here.start_session(world.uid, uuid4(), {}))
    assert (result.success, result.error_code) == (
        False, "SESSION_NOT_FOUND" if operation == "end" else "TREATMENT_PLAN_NOT_FOUND")
    assert rows == [other] and not any(_held(here, world.uid).values()) and await world.left() == []


@pytest.mark.parametrize("fails", [True, False], ids=["delete-fails", "no-event-plane"])
async def test_mvp_198_such_a_request_also_fails_when_its_event_cannot_be_deleted(fails) -> None:
    world = _World()
    here = world.worker()
    here._erase_events = _down if fails else None
    _once(here._event_bus, "publish", before=lambda: world.erase(world.worker()))
    with capture_logs() as logs:
        assert (await here.start_session(world.uid, uuid4(), {})).success is False
    [entry] = [e for e in logs if e["event"] == "therapy_event_rows_not_erased"] if fails else [None]
    assert entry is None or (entry["log_level"], entry["error_type"]) == ("error", "ConnectionError")
    assert str(world.uid) not in str(entry) and not any(_held(here, world.uid).values())


async def test_mvp_198_the_events_of_a_living_user_are_never_deleted() -> None:
    world = _World()
    here = world.worker()
    rows = _event_rows(world, here)
    sid = (await here.start_session(world.uid, uuid4(), {})).session_id
    assert (await here.end_session(sid, world.uid)).success is True
    assert [event.event_type.value for event in rows] == ["session.started", "session.ended"]
