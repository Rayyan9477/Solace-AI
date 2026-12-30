"""WS-15.F7: a session leaves the memory of the worker when nobody has used it for the pause that ends it, plus a margin.

The words of a session are in clear in the process, and encrypted in Redis. What Redis has as well goes. A crisis that it
does not have never goes. Synthetic data; the texts at risk are the constants of older tests.
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI

from services.therapy_service.src import main
from services.therapy_service.src.domain import service as service_module
from services.therapy_service.src.domain.service import (
    MAX_UNCONFIRMED_COPY_SECONDS,
    MEMORY_MARGIN_SECONDS,
    MEMORY_SWEEP_SECONDS,
    TherapyOrchestratorSettings,
)
from services.therapy_service.src.infrastructure import event_bridge
from services.therapy_service.src.schemas import RiskLevel
from services.therapy_service.tests.runtime_fakes import fake_runtime
from services.therapy_service.tests.test_mvp_190_durable_plans_and_risk import _failing
from services.therapy_service.tests.test_mvp_192_removed_sessions import _once
from services.therapy_service.tests.test_ws_15_f5_risk_belongs_to_the_person import (  # noqa: F401
    CRITICAL_TEXT,
    ELEVATED_TEXT,
    NORMAL,
    _warm_lexicon,
    _World,
    world,
)

WORDS = "synthetic words"
AFTER_THE_PAUSE = 91
FIFTEEN_DAYS = 15 * 1440
each_text = pytest.mark.parametrize("text", [WORDS, ELEVATED_TEXT, CRITICAL_TEXT], ids=["calm", "elevated", "critical"])


async def _pause(world: _World, minutes: float) -> None:  # noqa: F811
    """Nobody uses anything for ``minutes``."""
    await world.pause(minutes)
    for worker in world.workers:
        for session_id in worker._session_manager._last_used:
            worker._session_manager._last_used[session_id] -= minutes * 60


def _words(worker) -> list[str]:
    """What the user has said in the sessions in memory."""
    return [m["content"] for s in worker._session_manager._active_sessions.values() for m in s.messages if m["role"] == "user"]


async def _down(*args, **kwargs):
    raise ConnectionError("synthetic")


async def _talked(world: _World, *texts: str):  # noqa: F811
    worker = world.worker()
    await world.begin(worker)
    for text in texts:
        await world.says(worker, world.sid, text)
    return worker


# ---- What the store has goes ----

@each_text
async def test_a_session_that_nobody_uses_leaves_the_memory_and_stays_in_the_store(world, text) -> None:  # noqa: F811
    worker = await _talked(world, text, NORMAL)
    await _pause(world, AFTER_THE_PAUSE)
    before = await world.stored()
    assert await worker.drop_unused_sessions() == 1
    assert _words(worker) == [] and worker._session_manager._last_used == {}
    assert await world.stored() == before and before.messages[0]["content"] == text
    # Its user comes back: it is ended after the pause, and the next one has its risk and a higher number.
    result = await world.returns(worker)
    fresh = await world.stored()
    assert result.success and fresh.current_risk == before.current_risk and fresh.session_number == 2


async def test_a_session_of_a_running_conversation_stays(world) -> None:  # noqa: F811
    worker = await _talked(world, WORDS)
    await _pause(world, 89)
    assert await worker.drop_unused_sessions() == 0 and WORDS in _words(worker)
    await world.turn(worker, NORMAL)
    await _pause(world, 89)
    assert await worker.drop_unused_sessions() == 0


def test_a_copy_goes_while_the_marker_of_a_removal_is_still_there() -> None:
    """After that nobody could tell whether another worker has ended the session."""
    longest = TherapyOrchestratorSettings().session_timeout_minutes * 60 + MEMORY_MARGIN_SECONDS + MEMORY_SWEEP_SECONDS
    assert longest < MAX_UNCONFIRMED_COPY_SECONDS


async def test_a_copy_that_another_worker_has_left_behind_goes(world) -> None:  # noqa: F811
    here = await _talked(world, WORDS)
    there = world.worker()
    await world.turn(there, ELEVATED_TEXT)
    await _pause(world, AFTER_THE_PAUSE)
    assert await here.drop_unused_sessions() == 1 and _words(here) == []
    assert (await world.stored()).current_risk == RiskLevel.ELEVATED


async def test_every_field_of_a_session_with_techniques_and_homework_counts_as_stored(world) -> None:  # noqa: F811
    worker = await _talked(world, *[NORMAL] * 6)
    session = worker._session_manager.get_session(world.sid)
    assert session.techniques_used and session.homework_assigned
    await _pause(world, AFTER_THE_PAUSE)
    assert await worker.drop_unused_sessions() == 1


# ---- What the store does not have stays ----

@each_text
async def test_what_could_not_be_stored_stays(world, text) -> None:  # noqa: F811
    worker = await _talked(world, NORMAL)
    save = worker._session_store.save_session_cas_merge
    worker._session_store.save_session_cas_merge = _down
    await world.says(worker, world.sid, text)
    worker._session_store.save_session_cas_merge = save
    await _pause(world, AFTER_THE_PAUSE)
    assert await worker.drop_unused_sessions() == 0 and text in _words(worker)


async def test_a_crisis_of_which_only_the_flag_is_not_stored_stays(world) -> None:  # noqa: F811
    here = await _talked(world, WORDS)
    here._session_manager.get_session(world.sid).safety_flags.append("self_harm")
    await world.turn(world.worker(), NORMAL)  # the store has a newer copy, without the flag
    await _pause(world, AFTER_THE_PAUSE)
    assert await here.drop_unused_sessions() == 0
    assert here._session_manager.get_session(world.sid).safety_flags == ["self_harm"]


async def test_a_crisis_that_the_store_has_lost_stays_without_its_words(world) -> None:  # noqa: F811
    """The store keeps nobody's words for longer than 14 days, so the memory does not either."""
    worker = await _talked(world, WORDS, CRITICAL_TEXT)
    await world.look._client.flushall()
    await _pause(world, AFTER_THE_PAUSE)
    assert await worker.drop_unused_sessions() == 0 and CRITICAL_TEXT in _words(worker)
    await _pause(world, FIFTEEN_DAYS)
    assert await worker.drop_unused_sessions() == 0 and _words(worker) == []
    assert worker._session_manager.get_session(world.sid).current_risk == RiskLevel.CRITICAL
    assert (await worker.end_session(world.sid, world.uid)).success is True  # it still gets its record
    assert (await world.uow.sessions.get(world.sid)).current_risk == RiskLevel.CRITICAL


async def test_a_calm_session_that_the_store_has_lost_goes_after_the_time_of_the_store(world) -> None:  # noqa: F811
    worker = await _talked(world, WORDS)
    await world.look._client.flushall()
    await _pause(world, AFTER_THE_PAUSE)
    assert await worker.drop_unused_sessions() == 0  # an end can still make its record
    await _pause(world, FIFTEEN_DAYS)
    assert await worker.drop_unused_sessions() == 1 and _words(worker) == []


async def test_an_idle_end_that_nobody_confirmed_keeps_no_words_for_longer_either(world) -> None:  # noqa: F811
    """Until its removal is confirmed, such an end waits beside the cached copy, with the whole session."""
    worker, store = await _talked(world, WORDS), world.workers[0]._session_store
    await _pause(world, AFTER_THE_PAUSE)
    writes = "remove_session", "is_removed", "save_session_cas_merge"
    works = [getattr(store, name) for name in writes]
    for name in writes:
        setattr(store, name, _down)
    await world.turn(worker)
    assert world.sid in worker._unanswered_ends
    for name, call in zip(writes, works, strict=True):
        setattr(store, name, call)
    await world.look._client.flushall()
    await _pause(world, FIFTEEN_DAYS)
    await worker.drop_unused_sessions()
    assert _words(worker) == [] and world.sid not in worker._unanswered_ends


async def test_without_an_answer_of_the_store_an_old_crisis_keeps_its_words(world, monkeypatch) -> None:  # noqa: F811
    """Nobody knows then whether the store still has the session."""
    worker = await _talked(world, WORDS, CRITICAL_TEXT)
    worker._session_manager.get_session(world.sid).safety_flags.append("overdose")  # not stored
    await _pause(world, FIFTEEN_DAYS)
    monkeypatch.setattr(service_module, "MAX_CACHED_SESSIONS", 0)
    get_session, worker._session_store.get_session = worker._session_store.get_session, _down
    assert await worker.drop_unused_sessions() == 0 and CRITICAL_TEXT in _words(worker)
    worker._session_store.get_session = get_session
    assert await worker.drop_unused_sessions() == 0 and _words(worker) == []


async def test_a_flag_alone_is_a_crisis_also_after_the_time_of_the_store(world) -> None:  # noqa: F811
    worker = await _talked(world, WORDS)
    worker._session_manager.get_session(world.sid).safety_flags.append("self_harm")
    await world.look._client.flushall()
    await _pause(world, FIFTEEN_DAYS)
    assert await worker.drop_unused_sessions() == 0 and _words(worker) == []
    assert worker._session_manager.get_session(world.sid).safety_flags == ["self_harm"]


async def test_while_the_store_does_not_answer_everything_stays(world, monkeypatch) -> None:  # noqa: F811
    monkeypatch.setattr(service_module, "CRISIS_SESSION_STORE_TIMEOUT_SECONDS", 0.05)
    worker = await _talked(world, WORDS)
    await world.begin(worker)
    await _pause(world, AFTER_THE_PAUSE)
    asked = []

    async def _hangs(session_id):
        asked.append(session_id)
        await asyncio.sleep(30)
    get_session, worker._session_store.get_session = worker._session_store.get_session, _hangs
    assert await worker.drop_unused_sessions() == 0
    assert len(asked) == 1 and WORDS in _words(worker)  # the others would wait as long
    worker._session_store.get_session = get_session
    assert await worker.drop_unused_sessions() == 2


async def test_a_worker_without_a_store_keeps_its_sessions(world) -> None:  # noqa: F811
    """Only a development start has none: the memory is then all that there is."""
    worker = world.worker(session_store=None)
    await world.begin(worker)
    await _pause(world, FIFTEEN_DAYS)
    assert await worker.drop_unused_sessions() == 0
    assert worker._session_manager.get_session(world.sid) is not None


async def test_a_session_that_is_used_while_the_store_is_asked_stays(world) -> None:  # noqa: F811
    worker = await _talked(world, WORDS)
    await _pause(world, AFTER_THE_PAUSE)

    async def _state() -> None:
        assert await worker.get_session_state(world.sid) is not None
    _once(worker._session_store, "get_session", after=_state)
    assert await worker.drop_unused_sessions() == 0 and WORDS in _words(worker)


# ---- Gone on another worker ----

@pytest.mark.parametrize("how", ["ended", "deleted", "erased"])
async def test_the_copy_of_a_session_that_is_gone_goes_as_well(world, how) -> None:  # noqa: F811
    here, there = await _talked(world, WORDS), world.worker()
    if how == "ended":
        await there.end_session(world.sid, world.uid)
    elif how == "deleted":
        await there.delete_session(world.sid)
    else:
        await there.erase_user_data(world.uid)
    await _pause(world, AFTER_THE_PAUSE)
    await here.drop_unused_sessions()
    assert _words(here) == [] and here._session_manager.get_session(world.sid) is None
    assert (await world.uow.sessions.get(world.sid) is not None) is (how == "ended")


@pytest.mark.parametrize("record", ["works", "fails once"])
async def test_the_record_gets_the_risk_that_only_this_copy_knows(world, record) -> None:  # noqa: F811
    here, there = await _talked(world, WORDS), world.worker()
    here._session_manager.get_session(world.sid).current_risk = RiskLevel.CRITICAL
    await there.end_session(world.sid, world.uid)
    await _pause(world, AFTER_THE_PAUSE)
    if record == "fails once":
        get = here._unit_of_work.sessions.get
        _failing(here._unit_of_work.sessions, "get", ConnectionError("synthetic"))
        assert await here.drop_unused_sessions() == 0
        here._unit_of_work.sessions.get = get
        await _pause(world, AFTER_THE_PAUSE)
    assert await here.drop_unused_sessions() == 1
    assert (await world.uow.sessions.get(world.sid)).current_risk == RiskLevel.CRITICAL


# ---- The limit ----

async def _people(world: _World, worker, count: int) -> list:  # noqa: F811
    """One session of each of ``count`` more people, the first one unused for the longest time."""
    sessions = []
    for _ in range(count):
        started = await worker.start_session(uuid4(), uuid4(), {})
        for session_id in worker._session_manager._last_used:
            worker._session_manager._last_used[session_id] -= 61
        sessions.append(started.session_id)
    return sessions


async def _until(done) -> None:
    for _ in range(100):
        if done():
            break
        await asyncio.sleep(0.01)


async def test_above_the_limit_the_least_recently_used_ones_go(world, monkeypatch) -> None:  # noqa: F811
    worker = world.worker()
    first, second, third, fourth = await _people(world, worker, 4)
    assert await worker.get_session_state(first) is not None  # used again
    monkeypatch.setattr(service_module, "MAX_CACHED_SESSIONS", 2)
    assert await worker.drop_unused_sessions() == 2
    assert set(worker._session_manager._active_sessions) == {fourth, first}
    assert await worker.get_session_state(second) is not None  # from the store


async def test_a_new_session_above_the_limit_makes_room_by_itself(world, monkeypatch) -> None:  # noqa: F811
    worker = world.worker()
    monkeypatch.setattr(service_module, "MAX_CACHED_SESSIONS", 2)
    sessions = await _people(world, worker, 4)
    await _until(lambda: worker._session_manager.get_active_session_count() <= 2)
    assert set(worker._session_manager._active_sessions) == set(sessions[-2:])


async def test_a_message_above_the_limit_makes_room_as_well(world, monkeypatch) -> None:  # noqa: F811
    worker = world.worker()
    await _people(world, worker, 3)
    await world.begin(worker)
    monkeypatch.setattr(service_module, "MAX_CACHED_SESSIONS", 1)
    assert (await world.turn(worker)).success
    await _until(lambda: worker._session_manager.get_active_session_count() <= 1)
    assert set(worker._session_manager._active_sessions) == {world.sid}


@pytest.mark.parametrize("known", ["level", "flag"])
@pytest.mark.parametrize("store", ["up", "down"])
async def test_the_limit_takes_no_crisis_that_is_not_stored(world, monkeypatch, store, known) -> None:  # noqa: F811
    worker = world.worker()
    sessions = await _people(world, worker, 4)
    crisis = worker._session_manager._active_sessions[sessions[0]]
    if known == "level":
        crisis.current_risk = RiskLevel.CRITICAL
    else:
        crisis.safety_flags.append("self_harm")
    monkeypatch.setattr(service_module, "MAX_CACHED_SESSIONS", 1)
    if store == "down":
        worker._session_store.get_session = _down
    await worker.drop_unused_sessions()
    assert set(worker._session_manager._active_sessions) == {sessions[0]}


# The marker of a removal is still there after the first pause, and may have expired after the second one.
each_pause = pytest.mark.parametrize("minutes", [0, 120], ids=["soon", "after two hours"])


async def _unsaved(world: _World, monkeypatch, missing: str, minutes: float = 0):  # noqa: F811
    """A worker above its limit, whose least recently used session is calm and not stored as it is here since ``minutes``."""
    worker = world.worker()
    save, works = worker._session_store.save_session_cas_merge, missing == "the last turn"
    if not works:
        worker._session_store.save_session_cas_merge = _down
    await world.begin(worker)
    worker._session_store.save_session_cas_merge = _down
    await world.turn(worker, WORDS)
    worker._session_store.save_session_cas_merge = save
    await _pause(world, minutes)
    await _people(world, worker, 1)
    monkeypatch.setattr(service_module, "MAX_CACHED_SESSIONS", 1)
    return worker


@each_pause
@pytest.mark.parametrize("missing", ["the last turn", "the whole session"])
async def test_the_limit_stores_a_calm_session_before_it_goes(world, monkeypatch, missing, minutes) -> None:  # noqa: F811
    """A short fault of Redis was the reason. The store answers again, so nothing need be lost."""
    worker = await _unsaved(world, monkeypatch, missing, minutes)
    assert await worker.drop_unused_sessions() == 1 and _words(worker) == []
    assert WORDS in [m["content"] for m in (await world.stored()).messages]
    assert (await world.turn(worker)).success and WORDS in _words(worker)


@pytest.mark.parametrize("fault", ["down", "takes no writes"])
async def test_the_limit_holds_while_the_store_can_take_nothing(world, monkeypatch, fault) -> None:  # noqa: F811
    worker = await _unsaved(world, monkeypatch, "the last turn")
    worker._session_store.save_session_cas_merge = _down
    if fault == "down":
        worker._session_store.get_session = _down
    assert await worker.drop_unused_sessions() == 1 and _words(worker) == []


async def test_a_session_that_is_used_while_it_is_stored_stays(world, monkeypatch) -> None:  # noqa: F811
    worker = await _unsaved(world, monkeypatch, "the last turn")

    async def _state() -> None:
        assert await worker.get_session_state(world.sid) is not None
    _once(worker._session_store, "save_session_cas_merge", before=_state)
    await worker.drop_unused_sessions()
    assert WORDS in _words(worker)


@each_pause
async def test_the_limit_overwrites_no_later_turn_of_another_worker(world, monkeypatch, minutes) -> None:  # noqa: F811
    """The copy here has a window that the store lacks, and a turn less."""
    here = await _talked(world, WORDS)
    there = world.worker()
    await world.turn(there, NORMAL)
    await world.turn(there, "later words")
    await _pause(world, minutes)
    copy = here._session_manager.get_session(world.sid)
    copy.checkin_turns_left, copy.checkin_until = 2, service_module.window_end()
    await _people(world, here, 1)
    monkeypatch.setattr(service_module, "MAX_CACHED_SESSIONS", 1)
    assert await here.drop_unused_sessions() == 1
    stored = await world.stored()
    assert "later words" in [m["content"] for m in stored.messages] and stored.checkin_turns_left == 2


async def test_the_limit_brings_back_no_session_that_was_removed_long_ago(world, monkeypatch) -> None:  # noqa: F811
    """Its user may have deleted it on another worker; the marker that says so has expired."""
    worker = await _talked(world, WORDS)
    await world.look._client.flushall()
    await _pause(world, 120)
    await _people(world, worker, 1)
    monkeypatch.setattr(service_module, "MAX_CACHED_SESSIONS", 1)
    assert await worker.drop_unused_sessions() == 1 and await world.stored() is None


async def test_a_session_that_the_limit_takes_is_nowhere_in_the_memory(world, monkeypatch) -> None:  # noqa: F811
    """An idle end that nobody confirmed keeps the whole session beside the cached copy."""
    worker = await _talked(world, WORDS)
    await _pause(world, AFTER_THE_PAUSE)
    for name in ("remove_session", "is_removed", "save_session_cas_merge"):
        setattr(worker._session_store, name, _down)
    await world.turn(worker)
    assert world.sid in worker._unanswered_ends
    worker._session_store.get_session = _down
    await _people(world, worker, 1)
    monkeypatch.setattr(service_module, "MAX_CACHED_SESSIONS", 1)
    assert await worker.drop_unused_sessions() == 1
    assert _words(worker) == [] and worker._unanswered_ends == {}


async def test_the_limit_leaves_what_is_in_use(world, monkeypatch) -> None:  # noqa: F811
    worker = world.worker()
    monkeypatch.setattr(service_module, "MAX_CACHED_SESSIONS", 1)
    for _ in range(3):
        await worker.start_session(uuid4(), uuid4(), {})
    assert await worker.drop_unused_sessions() == 0
    assert worker._session_manager.get_active_session_count() == 3


# ---- What the user sees ----

@pytest.mark.parametrize("store", ["up", "down"])
async def test_the_progress_of_the_user_still_has_the_running_session(world, store) -> None:  # noqa: F811
    worker = await _talked(world, *[NORMAL] * 3)
    await _pause(world, AFTER_THE_PAUSE)
    before = await worker.get_user_progress(world.uid)
    await _pause(world, AFTER_THE_PAUSE)
    assert await worker.drop_unused_sessions() == 1 and before["total_sessions"] == 1 and before["techniques_used"]
    if store == "down":
        worker._session_store.get_active_sessions = _down
    after = await worker.get_user_progress(world.uid)
    names = ("total_sessions", "engagement_score", "streak_days")
    assert [after[n] for n in names] == ([before[n] for n in names] if store == "up" else [0, 0.0, 0])
    assert set(after["techniques_used"]) == (set(before["techniques_used"]) if store == "up" else set())


async def test_the_progress_has_no_session_that_ends_while_it_is_read(world) -> None:  # noqa: F811
    worker = await _talked(world, *[NORMAL] * 3)
    await _pause(world, AFTER_THE_PAUSE)
    assert await worker.drop_unused_sessions() == 1

    async def _end() -> None:
        assert (await worker.end_session(world.sid, world.uid)).success
    _once(worker._session_store, "get_active_sessions", after=_end)
    assert (await worker.get_user_progress(world.uid))["total_sessions"] == 0


# ---- The task ----

async def test_the_sweep_goes_on_after_an_error(world, monkeypatch) -> None:  # noqa: F811
    monkeypatch.setattr(service_module, "MEMORY_SWEEP_SECONDS", 0.01)
    worker, rounds = world.worker(), []

    async def _round() -> int:
        rounds.append(1)
        raise RuntimeError("synthetic")
    worker.drop_unused_sessions = _round
    task = asyncio.create_task(worker.run_memory_sweep())
    await asyncio.sleep(0.2)
    assert len(rounds) > 1 and not task.done()
    task.cancel()


@pytest.mark.parametrize("has_store", [True, False])
async def test_the_service_runs_the_sweep_when_it_has_a_store(world, monkeypatch, has_store) -> None:  # noqa: F811
    runtime = fake_runtime()

    @asynccontextmanager
    async def _bracket(app, spec):
        yield runtime

    async def _components(runtime, settings):
        return SimpleNamespace(orchestrator=world.worker(), llm_client=object(), event_bus=object(),
                               session_store=world.look if has_store else None, crisis_retrier=None)

    async def _bridge(**kwargs):
        return object()
    monkeypatch.setattr(main, "service_runtime", _bracket)
    monkeypatch.setattr(main, "build_therapy_components", _components)
    monkeypatch.setattr(event_bridge, "initialize_event_bridge", _bridge)
    async with main.lifespan(FastAPI()):
        assert ("therapy_memory_sweep" in runtime.background_tasks) is has_store
        for task in runtime.background_tasks.values():
            assert not task.done()
            task.cancel()
