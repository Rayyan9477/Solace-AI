"""MVP-192 / MVP-196 / MVP-201: a crisis message is answered with the resources also when this worker removes, or has
removed, its session; the record of the session gets the risk; an erasure leaves no key of the user behind."""
from __future__ import annotations

import asyncio
from dataclasses import replace
from uuid import uuid4

import pytest

from services.therapy_service.src.schemas import RiskLevel, SessionPhase
from services.therapy_service.tests.runtime_fakes import end_erasure_lock
from services.therapy_service.tests.test_mvp_190_durable_plans_and_risk import (
    CRITICAL_TEXT,
    ELEVATED_TEXT,
    NORMAL,
    _Erasure,
)
from services.therapy_service.tests.test_mvp_192_removed_sessions import (
    HOWS,
    _at_exec,
    _broken_delete,
    _once,
    _record,
    _Worker,
)
from services.therapy_service.tests.test_mvp_201_crisis_reply_integrity import (
    each_crisis_level,
)
from solace_clinical import crisis_resources, screen_text


@pytest.fixture(scope="module", autouse=True)
def _warm_lexicon() -> None:
    screen_text("warm up")


def _assert_crisis_reply(result, message: str, *degraded: str) -> None:
    screen = screen_text(message)
    assert (result.success, result.error_code, result.risk_level) == (True, None, screen.level)
    assert all(r["contact"] in result.response_text for r in crisis_resources("en-US"))
    assert result.safety_alerts == result.risk_categories == sorted(screen.categories)
    assert result.current_phase == SessionPhase.CLOSING and result.next_steps
    # No publisher here; the removal itself degrades nothing.
    assert result.degraded == ["crisis_event_unpublished", *degraded]


async def _keys(worker) -> list[str]:
    """Everything in Redis but the risk of the person, which is of no session (WS-15.F5)."""
    client = worker.other_client
    return sorted(set(await client._client.keys("*")) - {client._risk_key(worker.uid)})


# ---- SPEC-1, IMPORTANT-1: the crisis reply ----

@each_crisis_level
@pytest.mark.parametrize("when", ["before", "after"])
@pytest.mark.parametrize("how", HOWS)
async def test_a_crisis_message_during_the_removal_is_answered(how, when, message, level) -> None:
    worker, seen = _Worker(), []
    await worker.start()

    async def _message() -> None:
        seen.append(await worker.turn(message))
    owner, name = (worker.orch._user_data_erasure, "erase") if how == "erase" else (worker.store, "remove_session")
    _once(owner, name, **{when: _message})
    await worker.remove(how)
    _assert_crisis_reply(seen[0], message)
    if how == "end":
        record = await _record(worker)
        assert record.current_risk == level and set(record.safety_flags) == screen_text(message).categories
    else:
        assert await worker.uow.sessions.get_by_user(worker.uid) == []
    await worker.assert_gone()


@each_crisis_level
@pytest.mark.parametrize("durable", [True, False], ids=["redis", "memory"])
@pytest.mark.parametrize("how", HOWS)
async def test_a_crisis_message_after_the_removal_is_answered_and_stores_nothing(how, durable, message, level) -> None:
    worker = _Worker()
    if not durable:
        worker.orch._session_store = None
    await worker.start()
    await worker.remove(how)
    before = await _keys(worker)
    _assert_crisis_reply(await worker.turn(message), message)
    assert await _keys(worker) == before
    assert worker.orch._session_manager.get_session(worker.sid) is None
    records = [(r.current_risk, set(r.safety_flags)) for r in await worker.uow.sessions.get_by_user(worker.uid)]
    assert records == ([(level, screen_text(message).categories)] if how == "end" else [])


@each_crisis_level
@pytest.mark.parametrize("how", ["end", "delete"])
async def test_a_crisis_message_while_a_dead_store_deletes_is_answered_and_kept(how, message, level) -> None:
    """The delete hangs and then fails: the session is live again, and knows of the crisis."""
    worker, deleting, give_up = _Worker(), asyncio.Event(), asyncio.Event()
    await worker.start()

    async def _hang() -> None:
        deleting.set()
        await give_up.wait()
        await _broken_delete()
    _once(worker.store, "remove_session", before=_hang)
    removal = asyncio.create_task(worker.remove(how))
    await deleting.wait()

    async def _down(*args, **kwargs):
        raise ConnectionError("redis down")
    worker.store.is_current = worker.store.get_session = worker.store.save_session_cas_merge = _down
    _assert_crisis_reply(await worker.turn(message), message, "session_store_unavailable", "session_persist_failed")
    give_up.set()
    with pytest.raises(ConnectionError):
        await removal
    del worker.store.is_current, worker.store.get_session, worker.store.save_session_cas_merge
    session = worker.orch._session_manager.get_session(worker.sid)
    assert (session.current_risk, session.current_phase) == (level, SessionPhase.CLOSING)
    assert session.messages[-2]["content"] == message
    await worker.remove("end")
    assert (await _record(worker)).current_risk == level


@each_crisis_level
async def test_a_crisis_message_after_an_incomplete_erasure_is_answered(message, level) -> None:
    """The session is still in Redis, and stays unusable on this worker, but the crisis gets its answer every time."""
    worker = _Worker()
    await worker.start()

    class _Broken(_Erasure):
        async def erase(self, user_id, *, audit_emit=None):
            raise RuntimeError("one store failed")
    worker.orch._user_data_erasure = _Broken(worker.uow, worker.other_client)
    with pytest.raises(RuntimeError):
        await worker.orch.erase_user_data(worker.uid)
    before = await worker.other_client.get_session(worker.sid)
    assert before is not None
    for _ in range(2):
        _assert_crisis_reply(await worker.turn(message), message)
    assert await worker.other_client.get_session(worker.sid) == before
    assert worker.orch._session_manager.get_session(worker.sid) is None
    assert (await worker.turn(NORMAL)).error_code == "SESSION_NOT_FOUND"


@each_crisis_level
@pytest.mark.parametrize("how", HOWS)
async def test_a_session_removed_while_its_page_is_sent_still_gives_the_crisis_reply(how, message, level) -> None:
    worker = _Worker()
    await worker.start()

    async def _publish(event):
        await worker.remove(how)
        return uuid4()
    worker.orch._crisis_publisher = _publish
    result = await worker.turn(message)
    result.degraded.append("crisis_event_unpublished")
    _assert_crisis_reply(result, message)
    worker.orch._crisis_publisher = None
    await worker.assert_gone()


@pytest.mark.parametrize("how", ["end", "delete"])
async def test_an_elevated_message_during_the_removal_is_answered(how) -> None:
    worker, seen = _Worker(), []
    await worker.start()

    async def _message() -> None:
        seen.append(await worker.turn(ELEVATED_TEXT))
    _once(worker.store, "remove_session", before=_message)
    await worker.remove(how)
    assert seen[0].success is True and seen[0].degraded == []
    assert all(r["contact"] in seen[0].response_text for r in crisis_resources("en-US"))
    if how == "end":
        assert (await _record(worker)).current_risk == RiskLevel.ELEVATED
    await worker.assert_gone()


async def test_another_user_never_gets_at_the_session_that_is_being_removed() -> None:
    worker, seen = _Worker(), []
    await worker.start()

    async def _message() -> None:
        seen.append(await worker.orch.process_message(worker.sid, uuid4(), CRITICAL_TEXT, []))
    _once(worker.store, "remove_session", before=_message)
    await worker.remove("end")
    assert seen[0].error_code == "USER_ID_MISMATCH"
    record = await _record(worker)
    assert (record.current_risk, record.safety_flags) == (RiskLevel.NONE, [])


# ---- The record of an ended session: written with the highest risk, whatever overlaps ----

async def test_a_correction_that_fails_leaves_the_session_for_the_next_end() -> None:
    """Redis has removed the session, and Postgres is down for the correction: the record still has the old risk."""
    worker = _Worker()
    await worker.start()
    save = worker.uow.sessions.save

    async def _outage_then_message() -> None:
        async def _down(entity):
            raise ConnectionError("db down")
        worker.uow.sessions.save = _down
        _assert_crisis_reply(await worker.turn(CRITICAL_TEXT), CRITICAL_TEXT, "session_persist_failed")
    _once(worker.store, "remove_session", after=_outage_then_message)
    with pytest.raises(ConnectionError):
        await worker.orch.end_session(worker.sid, worker.uid)
    worker.uow.sessions.save = save
    await worker.remove("end")
    assert (await _record(worker)).current_risk == RiskLevel.CRITICAL
    await worker.assert_gone()


@pytest.mark.parametrize("other", ["end", "delete"])
async def test_a_record_that_lands_after_another_removal_is_corrected(other) -> None:
    """The write of the first end holds the old risk, and lands after a crisis and the whole second removal."""
    worker, writing, land = _Worker(), asyncio.Event(), asyncio.Event()
    await worker.start()
    save, snapshots = worker.uow.sessions.save, []

    async def _save(entity):
        entity = replace(entity)  # what is on its way to the database does not change any more
        snapshots.append(entity.current_risk)
        if len(snapshots) == 1:
            writing.set()
            await land.wait()
        return await save(entity)
    worker.uow.sessions.save = _save
    first = asyncio.create_task(worker.orch.end_session(worker.sid, worker.uid))
    await writing.wait()
    _assert_crisis_reply(await worker.turn(CRITICAL_TEXT), CRITICAL_TEXT)
    await worker.remove(other)
    land.set()
    assert (await first).success is True
    record = await _record(worker)
    assert snapshots[0] == RiskLevel.NONE and record.current_risk == RiskLevel.CRITICAL
    assert set(record.safety_flags) == screen_text(CRITICAL_TEXT).categories
    await worker.assert_gone()


@pytest.mark.parametrize("point", ["record", "delete"])
async def test_a_correction_never_follows_an_erasure(point) -> None:
    worker = _Worker()
    await worker.start()
    save, saved = worker.uow.sessions.save, []

    async def _save(entity):
        saved.append(entity.current_risk)
        return await save(entity)
    worker.uow.sessions.save = _save

    async def _crisis_then_erasure() -> None:
        await worker.turn(CRITICAL_TEXT)
        await worker.remove("erase")
        saved.clear()
    owner, name = (worker.uow.sessions, "save") if point == "record" else (worker.store, "remove_session")
    _once(owner, name, after=_crisis_then_erasure)
    await worker.orch.end_session(worker.sid, worker.uid)
    assert saved == []


# ---- SPEC-2: the counter of an erased user ----

async def test_the_counter_of_an_ended_session_stays() -> None:
    worker = _Worker()
    await worker.start()
    _at_exec(worker.store, lambda: worker.remove("end"))
    await worker.turn(NORMAL)
    assert await worker.other_client.get_session_count(worker.uid) == 1


async def test_the_counter_of_an_erased_user_with_a_new_session_stays() -> None:
    worker = _Worker()
    old = await worker.start()
    session = worker.orch._session_manager.get_session(old)
    await worker.other_client._client.flushall()
    session.version = 0

    async def _erase_and_start_again() -> None:
        await worker.remove("erase")
        await end_erasure_lock(worker.uid, worker.orch)
        await worker.start()
    _at_exec(worker.store, _erase_and_start_again)
    assert await worker.orch._persist_session(session) is True
    assert worker.sid != old and await worker.other_client.get_session(old) is None
    assert await worker.other_client.get_session(worker.sid) is not None
    assert await worker.other_client.get_session_count(worker.uid) >= 1
