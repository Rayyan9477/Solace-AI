"""MVP-318 / MVP-320: session numbers survive restarts, and cache-hit turns do not re-read the full blob.

Synthetic data; the texts at risk are the constants of older tests.
"""
from __future__ import annotations

import asyncio
import gc
import re
import weakref
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import UUID, uuid4

import fakeredis
import fakeredis.aioredis
import pytest

from services.therapy_service.src.domain import service as service_module
from services.therapy_service.src.domain.entities import TherapySessionEntity
from services.therapy_service.src.domain.models import SessionState
from services.therapy_service.src.domain.service import (
    MAX_UNCONFIRMED_COPY_SECONDS,
    TherapyOrchestrator,
)
from services.therapy_service.src.domain.session_manager import SessionManager
from services.therapy_service.src.domain.technique_selector import TechniqueSelector
from services.therapy_service.src.infrastructure.redis_session_repository import (
    RedisSessionRepository,
)
from services.therapy_service.src.infrastructure.repository import create_unit_of_work
from services.therapy_service.src.schemas import RiskLevel, SessionPhase
from services.therapy_service.tests.runtime_fakes import AnsweringLLM, end_erasure_lock
from services.therapy_service.tests.test_mvp_190_durable_plans_and_risk import (
    CRITICAL_TEXT,
    ELEVATED_TEXT,
    NORMAL,
    _failing,
    _orch,
    _store,
)
from services.therapy_service.tests.test_mvp_192_removed_sessions import (
    _at_exec,
    _once,
)
from services.therapy_service.tests.test_ws_15_f3_session_ends_and_begins import _World
from solace_clinical import screen_text
from solace_security.phi_codec import PHIDecryptError


class _CountingRedis(fakeredis.aioredis.FakeRedis):
    """Counts how often a session blob is read outside the transaction of a write, whatever the command."""
    blob_reads = 0

    async def execute_command(self, *args, **options):
        if args[0] in ("GET", "MGET", "GETEX") and any(":session:" in str(key) for key in args[1:]):
            type(self).blob_reads += 1
        return await super().execute_command(*args, **options)


@pytest.fixture(scope="module", autouse=True)
def _warm_lexicon() -> None:
    screen_text("warm up")


@pytest.fixture
def world() -> _World:
    return _World()


@pytest.fixture
def counting(monkeypatch) -> type[_CountingRedis]:
    monkeypatch.setattr(_CountingRedis, "blob_reads", 0)
    return _CountingRedis


def _session_key(session_id: UUID) -> str:
    return f"solace:therapy:session:{session_id}"


def _version_key(session_id: UUID) -> str:
    return f"solace:therapy:session_version:{session_id}"


async def _start(worker, uid: UUID, plan_id: UUID | None = None):
    started = await worker.start_session(uid, plan_id or uuid4(), {})
    assert started.success is True
    return started


# ---- MVP-318: the number of a session ----

@pytest.mark.asyncio
async def test_mvp_318_session_number_survives_restart() -> None:
    uow, uid = create_unit_of_work("memory"), uuid4()
    for n in (1, 2, 3):
        await uow.sessions.save(TherapySessionEntity(user_id=uid, session_number=n))
    orch = TherapyOrchestrator(technique_selector=TechniqueSelector(), session_manager=SessionManager(), unit_of_work=uow)
    start = await orch.start_session(uid, uuid4(), {})
    assert start.session_number == 4 and "first" not in start.initial_message.lower()


async def test_mvp_318_the_next_number_follows_the_highest_one_of_the_user() -> None:
    sessions, uid = create_unit_of_work("memory").sessions, uuid4()
    assert await sessions.next_session_number(uid) == 1
    for user, number in ((uid, 5), (uid, 2), (uuid4(), 9)):
        await sessions.save(TherapySessionEntity(user_id=user, session_number=number))
    assert await sessions.next_session_number(uid) == 6


def test_mvp_318_a_session_takes_the_given_number_unless_the_process_is_ahead() -> None:
    manager, uid = SessionManager(), uuid4()

    def _number(**kwargs) -> int:
        return manager.create_session(uid, uuid4(), {}, **kwargs)[1].session_number
    assert [_number(), _number(session_number=7), _number(), _number(session_number=3)] == [1, 7, 8, 9]
    manager.note_session_number(uid, 2)
    assert manager.get_user_session_count(uid) == 9


async def test_mvp_318_live_sessions_that_have_no_row_yet_count_on_another_worker(world) -> None:
    first = world.worker()
    numbers = [(await _start(first, world.uid)).session_number for _ in range(2)]
    assert await world.uow.sessions.next_session_number(world.uid) == 1
    assert [*numbers, (await _start(world.worker(), world.uid)).session_number] == [1, 2, 3]


async def test_mvp_318_two_starts_at_once_on_one_worker_get_two_numbers(world) -> None:
    worker = world.worker()
    starts = await asyncio.gather(*(_start(worker, world.uid) for _ in range(3)))
    assert sorted(start.session_number for start in starts) == [1, 2, 3]


async def test_mvp_318_a_live_session_counts_when_the_counter_in_redis_is_lost(world) -> None:
    """After a long pause the rows know the number, and Redis begins to count at 1 again."""
    for n in (1, 5):
        await world.uow.sessions.save(TherapySessionEntity(user_id=world.uid, session_number=n))
    assert (await _start(world.worker(), world.uid)).session_number == 6
    assert (await _start(world.worker(), world.uid)).session_number == 7


async def test_mvp_318_every_turn_keeps_the_counter_as_long_as_the_session(world) -> None:
    worker = await world.started()
    client, count = world.look._client, world.look._user_count_key(world.uid)
    await client.expire(count, 100)
    await world.turn(worker)
    assert await client.ttl(count) == await client.ttl(_session_key(world.sid)) > 100


@pytest.mark.parametrize("who", ["same", "restarted"])
@pytest.mark.parametrize("text", [NORMAL, ELEVATED_TEXT], ids=["calm", "at-risk"])
async def test_mvp_318_the_session_after_an_idle_end_has_the_next_number(world, text, who) -> None:
    """At risk the next session is made while the old one ends, before there is a row of it."""
    for n in (1, 2, 3):
        await world.uow.sessions.save(TherapySessionEntity(user_id=world.uid, session_number=n))
    worker = await world.started()
    for number in (4, 5, 6):
        assert (await world.stored()).session_number == number
        await world.turn(worker, text)
        await world.pause(61)
        old, worker = world.sid, worker if who == "same" else world.worker()
        await world.returns(worker, NORMAL)
        assert (await world.uow.sessions.get(old)).session_number == number


async def test_mvp_318_a_waiting_session_keeps_its_number_when_a_later_one_was_given(world) -> None:
    """Redis did not answer the start in between, so that one could not take the waiting session."""
    worker = await world.started()
    await world.turn(worker, ELEVATED_TEXT)
    await world.pause(61)
    await world.turn(worker)
    [waiting] = await world.look.get_active_sessions(world.uid)
    assert (waiting.session_number, waiting.current_phase) == (2, SessionPhase.PRE_SESSION)
    other = world.worker()
    _failing(other._session_store, "get_active_sessions", ConnectionError("down"))
    assert (await _start(other, world.uid)).session_number == 3
    taken = await _start(worker, world.uid)
    assert (taken.session_id, taken.session_number) == (waiting.session_id, 2)
    assert (await _start(worker, world.uid)).session_number == 4


async def test_mvp_318_a_waiting_session_is_numbered_although_the_store_shows_no_sessions(world) -> None:
    worker = await world.started()
    await world.turn(worker, ELEVATED_TEXT)
    await world.pause(61)
    restarted = world.worker()

    async def _down() -> None:
        raise ConnectionError("down")
    _once(restarted._session_store, "get_active_sessions", before=_down)
    await world.turn(restarted)
    [waiting] = await world.look.get_active_sessions(world.uid)
    assert (waiting.session_number, waiting.current_risk) == (2, RiskLevel.ELEVATED)


async def test_mvp_318_two_starts_at_once_do_not_share_the_waiting_session(world) -> None:
    worker = await world.started()
    await world.turn(worker, ELEVATED_TEXT)
    await world.pause(61)
    await world.turn(worker)
    starts = await asyncio.gather(*(_start(worker, world.uid) for _ in range(2)))
    assert len({start.session_id for start in starts}) == 2
    assert sorted(start.session_number for start in starts) == [2, 3]
    for start in starts:  # and both know of the risk
        assert (await world.stored(start.session_id)).current_risk == RiskLevel.ELEVATED


async def test_mvp_318_the_numbers_of_an_erased_user_start_again(world) -> None:
    worker = world.worker()
    for _ in (1, 2):
        await _start(worker, world.uid)
    await world.look.delete_user_data(world.uid)
    await worker.purge_user_caches(world.uid)
    await end_erasure_lock(world.uid, worker, store=world.look)
    assert (await _start(worker, world.uid)).session_number == 1


async def test_mvp_318_a_number_that_cannot_be_read_fails_the_start_and_leaves_no_session(world) -> None:
    worker, plan_id = world.worker(), uuid4()
    await _start(worker, world.uid, plan_id)
    before = await world.look.get_active_sessions(world.uid)
    _failing(world.uow.sessions, "next_session_number", ConnectionError("down"))
    with pytest.raises(ConnectionError):
        await worker.start_session(world.uid, plan_id, {})
    assert await world.look.get_active_sessions(world.uid) == before
    assert len(worker._session_manager.get_user_sessions(world.uid)) == 1


async def test_mvp_318_a_start_does_not_wait_long_for_its_number(world, monkeypatch) -> None:
    monkeypatch.setattr(service_module, "NUMBER_READ_SECONDS", 0.05)
    worker = world.worker()

    async def _hang(user_id):
        await asyncio.Event().wait()
    monkeypatch.setattr(world.uow.sessions, "next_session_number", _hang)
    async with asyncio.timeout(5):
        with pytest.raises(TimeoutError):
            await worker.start_session(world.uid, uuid4(), {})


async def test_mvp_318_a_start_goes_on_without_the_counter_in_redis(world) -> None:
    await world.uow.sessions.save(TherapySessionEntity(user_id=world.uid, session_number=3))
    worker = world.worker()
    _failing(worker._session_store, "get_session_count", ConnectionError("down"))
    assert (await _start(worker, world.uid)).session_number == 4


async def _idle_at_risk(world, worker) -> None:
    """The user's session has a risk, and its last turn is an hour ago."""
    assert (await world.turn(worker, ELEVATED_TEXT)).success is True
    await world.pause(61)


async def _lose_the_counter(world) -> None:
    assert await world.look._client.delete(world.look._user_count_key(world.uid)) == 1


async def _waiting(world) -> SessionState:
    [waiting] = [s for s in await world.look.get_active_sessions(world.uid)
                 if s.current_phase == SessionPhase.PRE_SESSION]
    return waiting


@pytest.mark.parametrize("counter", ["kept", "lost"])
@pytest.mark.parametrize("who", ["same", "restarted"])
@pytest.mark.parametrize("ends", ["by-its-user", "idle"])
async def test_mvp_318_a_session_that_ended_elsewhere_keeps_its_number_from_the_waiting_one(
        world, ends, who, counter) -> None:
    """Two chat threads: the later one has come and gone on another worker when the one at risk ends as idle."""
    worker, there = await world.started(), world.worker()
    first, second = world.sid, await _start(there, world.uid)
    assert second.session_number == 2
    await _idle_at_risk(world, worker)
    if ends == "idle":
        assert await there._end_idle_session(second.session_id, world.uid, timeout=5) is True
    else:
        assert (await there.end_session(second.session_id, world.uid)).session_number == 2
    if counter == "lost":
        await _lose_the_counter(world)
    worker = worker if who == "same" else world.worker()
    assert (await world.turn(worker)).error_code == "SESSION_NOT_FOUND"
    third = await _start(worker, world.uid)
    assert (third.session_number, (await world.stored(third.session_id)).current_risk) == (3, RiskLevel.ELEVATED)
    assert (await worker.end_session(third.session_id, world.uid)).session_number == 3
    rows = [await world.uow.sessions.get(sid) for sid in (first, second.session_id, third.session_id)]
    assert [row.session_number for row in rows] == [1, 2, 3]


async def test_mvp_318_a_renumbered_session_counts_for_a_worker_that_sees_no_sessions(world) -> None:
    worker, there = await world.started(), world.worker()
    second = await _start(there, world.uid)
    await _idle_at_risk(world, worker)
    await there.end_session(second.session_id, world.uid)
    await _lose_the_counter(world)
    await world.turn(world.worker())
    assert (await _start(world.worker(), world.uid)).session_number == 3
    other = world.worker()
    _failing(other._session_store, "get_active_sessions", ConnectionError("down"))
    assert (await _start(other, world.uid)).session_number == 4


async def test_mvp_318_a_waiting_session_does_not_repeat_a_live_number_when_the_sessions_cannot_be_read(world) -> None:
    worker = await world.started()
    await _idle_at_risk(world, worker)
    assert (await _start(world.worker(), world.uid)).session_number == 2

    async def _down() -> None:
        raise ConnectionError("down")
    _once(worker._session_store, "get_active_sessions", before=_down)
    assert (await world.turn(worker)).error_code == "SESSION_NOT_FOUND"
    assert (await _waiting(world)).session_number == 3


async def test_mvp_318_a_waiting_session_that_was_not_stored_takes_no_number_that_was_given_since(world) -> None:
    """The risk could not be handed on, so the session goes on, and only this worker knows of the next one."""
    worker = await world.started()
    await _idle_at_risk(world, worker)

    async def _down() -> None:
        raise ConnectionError("down")
    _once(worker._session_store, "save_session_cas_merge", before=_down)
    assert (await world.turn(worker)).success is True
    assert (await _start(world.worker(), world.uid)).session_number == 2
    taken = await _start(worker, world.uid)
    assert (taken.session_number, (await world.stored(taken.session_id)).current_risk) == (3, RiskLevel.ELEVATED)


async def _hand_over_that_fails(world) -> TherapyOrchestrator:
    """A worker with a waiting session (number 2) that the store never got; the session at risk goes on."""
    worker = await world.started()
    await _idle_at_risk(world, worker)

    async def _down() -> None:
        raise ConnectionError("down")
    _once(worker._session_store, "save_session_cas_merge", before=_down)
    assert (await world.turn(worker)).success is True
    [waiting] = [s for s in worker._session_manager.get_user_sessions(world.uid) if s.session_id != world.sid]
    assert (waiting.session_number, waiting.version) == (2, 0)
    return worker


@pytest.mark.parametrize("counter", ["kept", "lost"])
@pytest.mark.parametrize("then", ["next-pause", "start"])
async def test_mvp_318_a_later_hand_over_stores_no_waiting_session_under_a_number_that_was_given_since(
        world, then, counter) -> None:
    """The store has the waiting session only since the second pause, and a live session has got its number."""
    worker, first, there = await _hand_over_that_fails(world), world.sid, world.worker()
    second = await _start(there, world.uid)
    assert second.session_number == 2
    if counter == "lost":
        await _lose_the_counter(world)
    if then == "next-pause":
        await world.pause(61)
        assert (await world.turn(worker)).error_code == "SESSION_NOT_FOUND"
        waiting = await _waiting(world)
        assert (waiting.session_number, waiting.current_risk) == (3, RiskLevel.ELEVATED)
    third = await _start(worker, world.uid)
    assert (third.session_number, (await world.stored(third.session_id)).current_risk) == (3, RiskLevel.ELEVATED)
    if then == "start":
        await worker.end_session(first, world.uid)
    await there.end_session(second.session_id, world.uid)
    await worker.end_session(third.session_id, world.uid)
    rows = [await world.uow.sessions.get(sid) for sid in (first, second.session_id, third.session_id)]
    assert [row.session_number for row in rows] == [1, 2, 3]


async def test_mvp_318_a_later_hand_over_leaves_no_gap_when_nobody_got_the_number(world) -> None:
    worker = await _hand_over_that_fails(world)
    await world.pause(61)
    assert (await world.turn(worker)).error_code == "SESSION_NOT_FOUND"
    assert (await _waiting(world)).session_number == 2
    assert (await _start(worker, world.uid)).session_number == 2


async def test_mvp_318_a_start_sees_to_a_waiting_session_that_was_stored_under_a_live_number(world) -> None:
    """The hand-over could read neither the sessions nor the counter, but its write went through."""
    worker = await world.started()
    await _idle_at_risk(world, worker)
    assert (await _start(world.worker(), world.uid)).session_number == 2
    for read in ("get_active_sessions", "get_session_count"):
        _failing(worker._session_store, read, ConnectionError("down"))
    await worker._hand_on_risk(worker._session_manager.get_session(world.sid))
    assert (await _waiting(world)).session_number == 2
    taken = await _start(world.worker(), world.uid)
    assert (taken.session_number, (await world.stored(taken.session_id)).current_risk) == (3, RiskLevel.ELEVATED)


async def test_mvp_318_a_started_session_keeps_the_number_that_its_user_was_told(world) -> None:
    """Its start could neither read nor write the store, so the number is there twice; the greeting has named it."""
    worker = await _hand_over_that_fails(world)
    assert (await _start(world.worker(), world.uid)).session_number == 2
    [started] = [s for s in worker._session_manager.get_user_sessions(world.uid) if s.session_id != world.sid]
    started.current_phase = SessionPhase.OPENING
    assert (await _start(worker, world.uid)).session_number == 3
    assert started.session_number == 2


@pytest.mark.parametrize("counter", ["kept", "lost"])
async def test_mvp_318_a_later_hand_over_and_a_session_that_has_ended_since(world, counter) -> None:
    """No list of live sessions shows the one that had the number: its record does, and the counter."""
    worker, there = await _hand_over_that_fails(world), world.worker()
    second = await _start(there, world.uid)
    assert (await there.end_session(second.session_id, world.uid)).session_number == 2
    if counter == "lost":
        await _lose_the_counter(world)
    await world.pause(61)
    assert (await world.turn(worker)).error_code == "SESSION_NOT_FOUND"
    assert (await _waiting(world)).session_number == (3 if counter == "kept" else 2)
    assert (await _start(worker, world.uid)).session_number == 3


async def test_mvp_318_a_hand_over_does_not_renumber_a_session_that_a_start_has_just_taken(world, monkeypatch) -> None:
    """The start comes while the hand-over waits for the counter."""
    worker = await _hand_over_that_fails(world)
    looked, look, count = asyncio.Event(), worker._handed_on_sessions, worker._number_after_counter
    starts = []

    async def _look(user_id):
        found = await look(user_id)
        looked.set()
        return found

    async def _down() -> None:
        raise ConnectionError("down")

    async def _slow_count(user_id, timeout):
        monkeypatch.setattr(worker, "_number_after_counter", count)
        await looked.wait()
        _once(worker._session_store, "save_session_cas_merge", before=_down)
        starts.append(await _start(worker, user_id))
        return 9
    monkeypatch.setattr(worker, "_handed_on_sessions", _look)
    monkeypatch.setattr(worker, "_number_after_counter", _slow_count)
    async with asyncio.timeout(10):
        await worker._hand_on_risk(worker._session_manager.get_session(world.sid))
    [taken] = starts
    assert taken.session_number == 2 and (await world.stored(taken.session_id)).session_number == 2


@pytest.mark.parametrize("fault", ["down", "silent"])
async def test_mvp_318_the_risk_is_handed_on_without_the_counter(world, fault) -> None:
    worker = await world.started()
    await _idle_at_risk(world, worker)

    async def _hang(user_id):
        await asyncio.Event().wait()
    if fault == "down":
        _failing(worker._session_store, "get_session_count", ConnectionError("down"))
    else:
        worker._session_store.get_session_count = _hang
    assert (await world.turn(worker)).error_code == "SESSION_NOT_FOUND"
    waiting = await _waiting(world)
    assert (waiting.session_number, waiting.current_risk) == (2, RiskLevel.ELEVATED)


async def test_mvp_318_a_silent_counter_leaves_time_for_a_short_hand_over(world) -> None:
    """Half a second for all of it, as for a copy that nobody can confirm."""
    worker = await world.started()
    await _idle_at_risk(world, worker)

    async def _hang(user_id):
        await asyncio.Event().wait()
    worker._session_store.get_session_count = _hang
    await worker._hand_on_risk(worker._session_manager.get_session(world.sid), timeout=0.5)
    waiting = await _waiting(world)
    assert (waiting.session_number, waiting.current_risk) == (2, RiskLevel.ELEVATED)


async def test_mvp_318_a_risk_that_nobody_could_store_waits_under_the_number_after_its_session(world) -> None:
    """There was no time to look at anything; the worker has only the copy that it has read."""
    for n in (1, 2, 3):
        await world.uow.sessions.save(TherapySessionEntity(user_id=world.uid, session_number=n))
    await _idle_at_risk(world, await world.started())
    worker = world.worker()
    assert await worker.get_session_state(world.sid) is not None
    with pytest.raises(RuntimeError):
        await worker._hand_on_risk(worker._session_manager.get_session(world.sid), timeout=0)
    cached = worker._session_manager.get_user_sessions(world.uid)
    assert sorted(session.session_number for session in cached) == [4, 5]


async def test_mvp_318_a_stored_live_session_counts_while_the_counter_is_gone(world) -> None:
    await world.uow.sessions.save(TherapySessionEntity(user_id=world.uid, session_number=5))
    await world.started()
    await _lose_the_counter(world)
    assert (await _start(world.worker(), world.uid)).session_number == 7


@pytest.mark.parametrize("error", [ConnectionError("down"), PHIDecryptError("synthetic")], ids=["down", "unreadable"])
async def test_mvp_318_a_cached_live_session_counts_when_the_store_shows_no_sessions(world, error) -> None:
    for n in (1, 5):
        await world.uow.sessions.save(TherapySessionEntity(user_id=world.uid, session_number=n))
    await world.started()
    there = world.worker()
    assert (await world.turn(there)).success is True
    await _lose_the_counter(world)
    _failing(there._session_store, "get_active_sessions", error)
    assert (await _start(there, world.uid)).session_number == 7


async def test_mvp_318_the_counter_alone_knows_a_live_session_after_it_was_lost(world) -> None:
    """After a long pause the counter begins again; it follows the numbers, not how many sessions it has seen."""
    for n in (1, 5):
        await world.uow.sessions.save(TherapySessionEntity(user_id=world.uid, session_number=n))
    worker, blind = await world.started(), world.worker()
    _failing(blind._session_store, "get_active_sessions", ConnectionError("down"))
    assert await world.look.get_session_count(world.uid) == 6
    await _lose_the_counter(world)
    await world.turn(worker)
    assert await world.look.get_session_count(world.uid) == 6
    assert (await _start(blind, world.uid)).session_number == 7


@pytest.mark.parametrize(("counted", "after"), [(None, 6), (2, 6), (6, 7), (9, 10)])
@pytest.mark.parametrize("write", ["try_save_session", "save_session_cas_merge", "save_session"])
async def test_mvp_318_a_write_brings_the_counter_to_the_number_of_its_session(write, counted, after) -> None:
    """A new session counts as one more at least; a later write of it only when the counter was lost."""
    store, session = _store(fakeredis.FakeServer()), SessionState(user_id=uuid4(), session_number=6)
    key = store._user_count_key(session.user_id)
    if counted is not None:
        await store._client.set(key, counted)
    for _ in range(2):
        await getattr(store, write)(session)
        assert await store.get_session_count(session.user_id) == after
    await store._client.delete(key)
    await getattr(store, write)(session)
    assert await store.get_session_count(session.user_id) == 6
    assert await store._client.ttl(key) == await store._client.ttl(_session_key(session.session_id)) > 0


# ---- MVP-320: a cache hit does not read the blob ----

@pytest.mark.asyncio
async def test_mvp_320_cache_hit_turns_do_not_reread_the_blob(counting) -> None:
    client = counting(decode_responses=True)
    orch = TherapyOrchestrator(technique_selector=TechniqueSelector(), session_manager=SessionManager(),
                               session_store=RedisSessionRepository(client=client))
    uid = uuid4()
    start = await orch.start_session(uid, uuid4(), {})
    counting.blob_reads = 0
    for _ in range(3):
        await orch.process_message(start.session_id, uid, "Work was stressful this week", [])
    assert counting.blob_reads == 0
    assert await orch.get_session_state(start.session_id) is not None and counting.blob_reads == 0


async def test_mvp_320_a_restarted_worker_reads_the_blob_once(counting) -> None:
    server, uow, uid = fakeredis.FakeServer(), create_unit_of_work("memory"), uuid4()
    sid = (await _start(_orch(uow, server), uid)).session_id
    worker = _orch(uow, server, llm_client=AnsweringLLM(), session_store=RedisSessionRepository(
        client=counting(server=server, decode_responses=True)))
    for _ in range(3):
        assert (await worker.process_message(sid, uid, NORMAL, [])).success is True
    assert counting.blob_reads == 1


@pytest.mark.parametrize("write", ["try_save_session", "save_session_cas_merge", "save_session"])
async def test_mvp_320_every_write_leaves_a_version_and_a_new_stamp(write) -> None:
    server = fakeredis.FakeServer()
    store, client, session = _store(server), _store(server)._client, SessionState(user_id=uuid4())
    assert await store.get_session_version(session.session_id) == 0
    seen = []
    for _ in range(2):
        await getattr(store, write)(session)
        seen.append(await client.get(_version_key(session.session_id)))
        assert re.fullmatch(rf"{session.version}:[0-9a-f]{{32}}", seen[-1])  # nothing of the user
        assert await store.get_session_version(session.session_id) == session.version
        assert await client.ttl(_version_key(session.session_id)) == await client.ttl(_session_key(session.session_id))
    assert seen[0] != seen[1]


@pytest.mark.parametrize("stored", ["", "x", "7", "x:y", ":"])
async def test_mvp_320_an_unknown_version_is_none_and_the_blob_is_read(world, stored) -> None:
    worker = await world.started()
    await world.look._client.set(_version_key(world.sid), stored)
    assert await world.look.get_session_version(world.sid) == (7 if stored == "7" else 0)
    assert await worker._session_store.is_current(worker._session_manager.get_session(world.sid)) is False


async def test_mvp_320_a_key_without_a_stamp_confirms_nothing(world) -> None:
    await world.started()
    await world.look._client.set(_version_key(world.sid), "1")
    reader = _store(world.server)
    assert (copy := await reader.get_session(world.sid)).version == 1 and await reader.is_current(copy) is False


async def test_mvp_320_a_copy_whose_write_was_given_up_is_read_again() -> None:
    """The write landed, but too late for the turn, which has set the version back."""
    store, session = _store(fakeredis.FakeServer()), SessionState(user_id=uuid4())
    await store.save_session_cas_merge(session)
    session.version = 0
    assert await store.is_current(session) is False


async def test_mvp_320_a_newer_write_of_another_worker_is_adopted(world) -> None:
    here, there = await world.started(), world.worker()
    await world.turn(there, CRITICAL_TEXT)
    state = await here.get_session_state(world.sid)
    assert state.current_risk == RiskLevel.CRITICAL
    assert here._session_manager.get_session(world.sid).messages == (await world.stored()).messages != []


async def _same_version_at_risk(world, worker) -> None:
    """Redis loses the session, and another worker writes it again up to the version that ``worker`` has."""
    mine = worker._session_manager.get_session(world.sid)
    other = await world.look.get_session(world.sid)
    await world.look._client.delete(_session_key(world.sid), _version_key(world.sid))
    other.current_risk, other.safety_flags = RiskLevel.CRITICAL, ["suicidal_ideation"]
    other.version = 0
    while other.version < mine.version:
        assert await world.look.try_save_session(other)
    assert await world.look.get_session_version(world.sid) == mine.version


async def test_mvp_320_a_risk_under_an_equal_version_is_not_missed(world) -> None:
    worker = await world.started()
    await world.turn(worker)
    await _same_version_at_risk(world, worker)
    assert (await worker.get_session_state(world.sid)).current_risk == RiskLevel.CRITICAL


async def test_mvp_320_a_copy_that_was_read_but_never_taken_over_is_read_again(world) -> None:
    """The store has read the blob, but the caller had no more time for it."""
    worker = await world.started()
    await world.turn(worker)
    await _same_version_at_risk(world, worker)
    lost = await worker._session_store.get_session(world.sid)
    assert lost.current_risk == RiskLevel.CRITICAL
    assert worker._session_manager.get_session(world.sid).current_risk == RiskLevel.NONE
    assert (await worker.get_session_state(world.sid)).current_risk == RiskLevel.CRITICAL


async def test_mvp_320_a_write_whose_reply_was_lost_leaves_the_copy_unconfirmed(world) -> None:
    worker = await world.started()

    async def _down() -> None:
        raise ConnectionError("no reply")
    pipeline, client = worker._session_store._client.pipeline, worker._session_store._client

    def _lost(*args, **kwargs):
        pipe = pipeline(*args, **kwargs)
        _once(pipe, "execute", after=_down)
        return pipe
    client.pipeline = _lost
    session = worker._session_manager.get_session(world.sid)
    assert await worker._persist_session(session) is False
    assert await worker._session_store.is_current(session) is False


async def test_mvp_320_a_blob_without_its_version_is_read(world, counting) -> None:
    """Such as one that was written before this version of the service."""
    worker = world.worker(session_store=RedisSessionRepository(
        client=counting(server=world.server, decode_responses=True)))
    world.sid = (await _start(worker, world.uid)).session_id
    await world.look._client.delete(_version_key(world.sid))
    counting.blob_reads = 0
    for _ in range(2):
        assert await worker.get_session_state(world.sid) is not None
    assert counting.blob_reads == 2
    await world.turn(worker)
    assert await world.look.get_session_version(world.sid) > 0


async def test_mvp_320_a_version_of_another_write_does_not_confirm_a_blob(world) -> None:
    """A worker without the version key has written the blob after the key: no copy of it may count as current."""
    worker, stale = await world.started(), await world.look._client.get(_version_key(world.sid))
    await world.turn(worker)
    await world.look._client.set(_version_key(world.sid), stale)
    reader = _store(world.server)
    assert await reader.is_current(await reader.get_session(world.sid)) is False


async def test_mvp_320_a_long_pause_does_not_make_a_stored_session_unconfirmed(world) -> None:
    worker = await world.started()
    await world.pause((MAX_UNCONFIRMED_COPY_SECONDS + 60) / 60)
    cached = worker._session_manager.get_session(world.sid)
    assert datetime.now(UTC) - cached.updated_at > timedelta(seconds=MAX_UNCONFIRMED_COPY_SECONDS)
    assert await worker.get_session_state(world.sid) is not None


@pytest.mark.parametrize("removal", ["remove_session", "delete_session", "delete_user_data"])
async def test_mvp_320_a_removal_takes_the_version_along(world, removal) -> None:
    worker, there = await world.started(), _store(world.server)
    await getattr(there, removal)(world.uid if removal == "delete_user_data" else world.sid)
    keys = await world.look._client.keys("solace:therapy:*")
    assert not [key for key in keys if str(world.sid) in key]
    assert await worker.get_session_state(world.sid) is None


async def test_mvp_320_a_changed_version_key_stops_a_write_that_is_under_way(world) -> None:
    await world.started()
    session = await world.look.get_session(world.sid)
    client = _store(world.server)._client

    async def _change() -> None:
        await client.set(_version_key(world.sid), "9:other")
    _at_exec(world.look, _change)
    assert await world.look.try_save_session(session) is False


async def test_mvp_320_the_store_keeps_no_session_in_memory() -> None:
    store, session = _store(fakeredis.FakeServer()), SessionState(user_id=uuid4())
    await store.save_session_cas_merge(session)
    assert await store.is_current(session) is True
    sid, gone = session.session_id, weakref.ref(session)
    del session
    gc.collect()
    assert gone() is None
    assert await store.is_current(SessionState(session_id=sid, user_id=uuid4(), version=1)) is False


async def test_mvp_320_the_store_remembers_a_bounded_number_of_stamps(monkeypatch) -> None:
    from services.therapy_service.src.infrastructure import redis_session_repository as module
    monkeypatch.setattr(module, "MAX_KNOWN_WRITES", 2)
    store = _store(fakeredis.FakeServer())
    sessions = [SessionState(user_id=uuid4()) for _ in range(3)]
    for session in sessions:
        await store.save_session_cas_merge(session)
    assert [await store.is_current(session) for session in sessions] == [False, True, True]


async def test_mvp_320_a_store_without_versions_is_read_every_time() -> None:
    uid, reads = uuid4(), []
    session = SessionState(user_id=uid)

    async def _get(session_id):
        reads.append(session_id)

    async def _no(*args):
        return None
    manager = SessionManager()
    manager.put_session(session)
    orch = TherapyOrchestrator(session_manager=manager, session_store=SimpleNamespace(
        get_session=_get, is_removed=_no, erased_until=_no))
    assert await orch._load_session(session.session_id) is session and reads == [session.session_id]
