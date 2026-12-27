"""MVP-192 / MVP-196: a removal that fails leaves the session live for every worker, with the risk that a message raised
while it ran. When only the answer of the removal was lost, the session is gone for every worker, a second try succeeds,
and the record has that risk. Turns and removals of two workers never undo each other."""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import replace
from uuid import uuid4

import pytest

from services.therapy_service.src.domain import service as service_module
from services.therapy_service.src.schemas import RiskLevel
from services.therapy_service.tests.runtime_fakes import AnsweringLLM
from services.therapy_service.tests.test_mvp_190_durable_plans_and_risk import (
    CRITICAL_TEXT,
    ELEVATED_TEXT,
    NORMAL,
    _Erasure,
    _orch,
)
from services.therapy_service.tests.test_mvp_192_removed_sessions import (
    HOWS,
    _at_exec,
    _at_read,
    _once,
    _record,
    _user_keys,
    _Worker,
)
from solace_clinical import level_rank, screen_text


class RedisDownError(ConnectionError):
    """Redis fails."""


class DatabaseDownError(ConnectionError):
    """Postgres fails."""


OTHER_TEXT = "I slept well after our last talk"
TEXTS = pytest.mark.parametrize("text", [ELEVATED_TEXT, CRITICAL_TEXT], ids=["elevated", "critical"])
ANY_TEXT = pytest.mark.parametrize("text", [NORMAL, ELEVATED_TEXT, CRITICAL_TEXT], ids=["none", "elevated", "critical"])
ERRORS = pytest.mark.parametrize("error", [RedisDownError, asyncio.CancelledError], ids=["down", "cancelled"])
REMOVALS = pytest.mark.parametrize("how", ["end", "delete"])


@pytest.fixture(scope="module", autouse=True)
def _warm_lexicon() -> None:
    screen_text("warm up")


async def _started(**kwargs) -> _Worker:
    """A worker whose database keeps what was written, not the object that the service goes on to change."""
    worker = _Worker(**kwargs)
    await worker.start()
    save = worker.uow.sessions.save

    async def _save(entity):
        return await save(replace(entity))
    worker.uow.sessions.save = _save
    return worker


def _other_worker(worker) -> _Worker:
    """A second worker on the same Redis and database, for the same session."""
    other = object.__new__(_Worker)
    other.__dict__.update(worker.__dict__)
    other.store = other.other_client
    other.orch = _orch(worker.uow, worker.server, session_store=other.store, llm_client=AnsweringLLM(),
                       user_data_erasure=_Erasure(worker.uow, other.store))
    return other


def _raising(error: BaseException):
    async def _raise(*args, **kwargs):
        raise error
    return _raise


async def _hang(*args, **kwargs) -> None:
    await asyncio.sleep(30)


class _Waiting:
    """A removal that waits for the answer of Redis; with ``removed``, Redis has removed the session by then."""

    def __init__(self, worker, how: str, *, removed: bool = False) -> None:
        self.worker, self.how, self.removed = worker, how, removed
        self.waiting, self.answer = asyncio.Event(), None

    async def start(self) -> None:
        self.answer = asyncio.get_running_loop().create_future()

        async def _wait() -> None:
            self.waiting.set()
            await self.answer
        _once(self.worker.store, "remove_session", **{"after" if self.removed else "before": _wait})
        self.removal = asyncio.create_task(self.worker.remove(self.how))
        await asyncio.wait_for(self.waiting.wait(), 10)

    async def fail(self) -> None:
        self.answer.set_exception(RedisDownError())
        with pytest.raises(RedisDownError):
            await self.removal

    async def succeed(self) -> None:
        self.answer.set_result(None)
        await self.removal


async def _fails(worker, how: str, *actions, removed: bool = False) -> None:
    """A removal that fails after ``actions`` ran, also when Redis did remove the session."""
    async def _act() -> None:
        for action in actions:
            await action()
        raise RedisDownError
    _once(worker.store, "remove_session", **{"after" if removed else "before": _act})
    with pytest.raises(RedisDownError):
        await worker.remove(how)


def _turn(worker, text: str):
    async def _send() -> None:
        assert (await worker.turn(text)).success is True
    return _send


def _late_turn(worker, text: str):
    """A turn for a session that is gone: a crisis is answered, any other message is refused; nothing degrades it."""
    async def _send() -> None:
        result = await worker.turn(text)
        assert result.error_code == (None if text == CRITICAL_TEXT else "SESSION_NOT_FOUND")
        assert "session_persist_failed" not in result.degraded
    return _send


async def _stored(worker):
    return await worker.other_client.get_session(worker.sid)


async def _expire(worker) -> None:
    """The key is gone, and the cached session is at the version of a new one, so no write finds a conflict."""
    await worker.other_client._client.delete(worker.store._session_key(worker.sid))
    worker.orch._session_manager.get_session(worker.sid).version = 0


def _said(session) -> list[str]:
    return [m["content"] for m in session.messages if m["role"] == "user"]


async def _assert_recorded(worker, *texts: str) -> None:
    """The record has the highest risk and all the flags of ``texts``."""
    screens, record = [screen_text(text) for text in texts], await _record(worker)
    assert record.current_risk == max((s.level for s in screens), key=level_rank)
    assert set(record.safety_flags) == set().union(*(s.categories for s in screens))


async def _assert_live(worker, text: str) -> None:
    """Redis has the session with the risk of ``text``, and another worker ends it with that risk in the record."""
    screen = screen_text(text)
    stored = await _stored(worker)
    assert (stored.current_risk, set(stored.safety_flags)) == (screen.level, screen.categories)
    assert stored.messages[-2]["content"] == text
    await _other_worker(worker).remove("end")
    await _assert_recorded(worker, text)


async def _assert_removed(worker, how: str, *texts: str) -> None:
    """The session is gone for good; to end it once more succeeds, here and elsewhere, and the record has the risk."""
    assert await _stored(worker) is None
    if how == "end":
        for each in (_other_worker(worker), worker):
            await each.remove("end")
            await _assert_recorded(worker, *texts)
    else:
        await worker.remove("delete")
        assert await worker.uow.sessions.get_by_user(worker.uid) == []
    await _other_worker(worker).assert_gone()
    await worker.assert_gone()


# ---- The risk of a message during a removal that fails ----

@TEXTS
@REMOVALS
@ERRORS
async def test_a_message_during_a_removal_that_fails_reaches_the_other_workers(error, how, text) -> None:
    """Also when the caller went away."""
    worker = await _started()

    async def _message_then_failure() -> None:
        result = await worker.turn(text)
        assert result.success is True and "session_persist_failed" not in result.degraded
        raise error
    _once(worker.store, "remove_session", before=_message_then_failure)
    with pytest.raises(error):
        await worker.remove(how)
    await _assert_live(worker, text)


@TEXTS
@REMOVALS
@ERRORS
@pytest.mark.parametrize("when", ["before", "after"])
async def test_a_removal_whose_answer_got_lost_has_happened(when, error, how, text) -> None:
    """The message comes before the removal, or while Redis has removed the session and the caller does not know."""
    worker = await _started()
    remove = worker.store.remove_session

    async def _lost(*args, **kwargs):
        stored = await remove(*args, **kwargs)
        if stored is None:
            worker.store.remove_session = remove
            if when == "after":
                await _late_turn(worker, text)()
            raise error
        return stored
    worker.store.remove_session = _lost
    if when == "before":
        _once(worker.uow.sessions, "save", after=_turn(worker, text))
        if how == "delete":
            await _turn(worker, text)()
    with pytest.raises(error):
        await worker.remove(how)
    await _assert_removed(worker, how, text)


@TEXTS
@REMOVALS
@pytest.mark.parametrize("fails", [True, False], ids=["fails", "succeeds"])
async def test_a_message_that_reads_the_session_when_the_removal_starts_counts(fails, how, text) -> None:
    """After a restart: the message found no cached session, and the removal starts while the message reads."""
    worker = await _started()
    worker.orch._session_manager._active_sessions.clear()
    removal = _Waiting(worker, how)
    _once(worker.store, "get_session", after=removal.start)
    assert (await worker.turn(text)).success is True
    if fails:
        await removal.fail()
        await _assert_live(worker, text)
        return
    await removal.succeed()
    await _assert_removed(worker, how, text)


async def test_a_message_that_reads_during_a_removal_never_replaces_the_cached_session() -> None:
    """The copy that the removal has cached knows of a crisis that is stored nowhere else yet."""
    worker = await _started()
    worker.orch._session_manager._active_sessions.clear()
    removal = _Waiting(worker, "end")

    async def _removal_and_crisis() -> None:
        await removal.start()
        assert (await worker.turn(CRITICAL_TEXT)).success is True
    _once(worker.store, "get_session", after=_removal_and_crisis)
    assert (await worker.turn(ELEVATED_TEXT)).success is True
    await removal.fail()
    stored = await _stored(worker)
    assert stored.current_risk == RiskLevel.CRITICAL
    assert set(stored.safety_flags) == screen_text(ELEVATED_TEXT).categories | screen_text(CRITICAL_TEXT).categories
    await _assert_recorded(worker, ELEVATED_TEXT, CRITICAL_TEXT)


@TEXTS
async def test_a_correction_that_fails_leaves_the_risk_for_every_worker(text) -> None:
    """Redis has removed the session, then Postgres refuses the higher risk: the marker keeps it for the next end."""
    worker = await _started()
    save = worker.uow.sessions.save

    async def _outage_then_message() -> None:
        worker.uow.sessions.save = _raising(DatabaseDownError())
        assert "session_persist_failed" in (await worker.turn(text)).degraded
    _once(worker.store, "remove_session", after=_outage_then_message)
    with pytest.raises(DatabaseDownError):
        await worker.remove("end")
    worker.uow.sessions.save = save
    assert (await _record(worker)).current_risk == RiskLevel.NONE
    await _assert_removed(worker, "end", text)


@TEXTS
@ERRORS
async def test_the_record_gets_the_risk_also_when_the_removal_fails(error, text) -> None:
    """Redis is down for good, so the record that the end has already written is the only place left."""
    worker = await _started()

    async def _outage_then_message() -> None:
        worker.store.save_session_cas_merge = worker.store.raise_removed = _raising(RuntimeError())
        assert "session_persist_failed" in (await worker.turn(text)).degraded
        raise error
    _once(worker.store, "remove_session", before=_outage_then_message)
    with pytest.raises(error):
        await worker.remove("end")
    await _assert_recorded(worker, text)
    assert worker.orch._session_manager.get_session(worker.sid).current_risk == screen_text(text).level


async def test_a_risk_that_only_a_failed_end_has_recorded_never_goes_down() -> None:
    """The write of the crisis turn and the removal failed. Another worker, which knows of no risk, ends the session."""
    worker = await _started()
    worker.store.save_session_cas_merge = _raising(RedisDownError())
    assert "session_persist_failed" in (await worker.turn(CRITICAL_TEXT)).degraded
    await _fails(worker, "end")
    await _assert_recorded(worker, CRITICAL_TEXT)
    assert (await _stored(worker)).current_risk == RiskLevel.NONE
    await _other_worker(worker).remove("end")
    await _assert_recorded(worker, CRITICAL_TEXT)


@pytest.mark.parametrize("removed", [False, True], ids=["kept", "removed"])
async def test_a_failed_removal_reports_its_own_error_when_postgres_fails_too(removed) -> None:
    worker = await _started()
    save = worker.uow.sessions.save

    async def _message_then_outage() -> None:
        worker.uow.sessions.save = _raising(DatabaseDownError())
        await worker.turn(CRITICAL_TEXT)
        raise RedisDownError
    _once(worker.store, "remove_session", **{"after" if removed else "before": _message_then_outage})
    with pytest.raises(RedisDownError):
        await worker.remove("end")
    worker.uow.sessions.save = save
    if removed:
        await _assert_removed(worker, "end", CRITICAL_TEXT)
    else:
        await _assert_live(worker, CRITICAL_TEXT)


async def test_what_follows_a_failed_removal_is_bounded(monkeypatch) -> None:
    monkeypatch.setattr(service_module, "CRISIS_SESSION_STORE_TIMEOUT_SECONDS", 0.1)
    worker = await _started()

    async def _message_then_silence() -> None:
        worker.orch._session_manager.get_session(worker.sid).current_risk = RiskLevel.CRITICAL
        worker.uow.sessions.save = worker.store.save_session_cas_merge = _hang
        raise RedisDownError
    _once(worker.store, "remove_session", before=_message_then_silence)
    began = time.perf_counter()
    with pytest.raises(RedisDownError):
        await worker.remove("end")
    assert time.perf_counter() - began < 5


async def test_a_message_while_the_failed_end_corrects_its_record_is_stored() -> None:
    worker = await _started()

    async def _elevated_then_failure() -> None:
        await worker.turn(ELEVATED_TEXT)
        _once(worker.uow.sessions, "save", after=lambda: worker.turn(CRITICAL_TEXT))
        raise RedisDownError
    _once(worker.store, "remove_session", before=_elevated_then_failure)
    with pytest.raises(RedisDownError):
        await worker.remove("end")
    assert (await _stored(worker)).current_risk == RiskLevel.CRITICAL
    assert (await _record(worker)).current_risk == RiskLevel.CRITICAL


@REMOVALS
async def test_a_failed_removal_never_brings_an_erased_session_back(how) -> None:
    worker = await _started()

    async def _erasure_then_failure() -> None:
        await worker.turn(CRITICAL_TEXT)
        await worker.remove("erase")
        worker.uow.sessions._storage.clear()  # the erasure of these tests does not have the records
        raise RedisDownError
    _once(worker.store, "remove_session", before=_erasure_then_failure)
    with pytest.raises(RedisDownError):
        await worker.remove(how)
    assert await worker.uow.sessions.get_by_user(worker.uid) == []
    assert await _user_keys(worker) == []
    await worker.assert_gone()


async def test_a_cancelled_correction_leaves_a_live_session_whose_next_end_has_the_risk() -> None:
    worker, correcting, save = await _started(), asyncio.Event(), None
    save = worker.uow.sessions.save

    async def _correct(entity) -> None:
        correcting.set()
        await _hang()

    async def _risk_then_silence() -> None:
        worker.orch._session_manager.get_session(worker.sid).current_risk = RiskLevel.CRITICAL
        worker.uow.sessions.save = _correct
        raise RedisDownError
    _once(worker.store, "remove_session", before=_risk_then_silence)
    removal = asyncio.create_task(worker.remove("end"))
    await asyncio.wait_for(correcting.wait(), 10)
    removal.cancel()
    with pytest.raises(asyncio.CancelledError):
        await removal
    worker.uow.sessions.save = save
    assert await _stored(worker) is not None
    await worker.remove("end")
    assert (await _record(worker)).current_risk == RiskLevel.CRITICAL


# ---- Removals that overlap on one worker ----

class _Overlap:
    """Two removals of one session. The first one waits before its removal, the second one after it (``ran``)."""

    def __init__(self, worker, *, ran: bool = True) -> None:
        self.worker, self.real, self.ran = worker, worker.store.remove_session, ran
        self.answers: list[asyncio.Future] = []
        worker.store.remove_session = self._remove

    async def _remove(self, *args, **kwargs):
        answer, number = asyncio.get_running_loop().create_future(), len(self.answers)
        self.answers.append(answer)
        if number == 1 and self.ran:
            result = await self.real(*args, **kwargs)
            await answer
            return result
        if number < 2:
            await answer
        return await self.real(*args, **kwargs)

    async def start(self, *hows: str) -> list[asyncio.Task]:
        tasks = []
        for number, how in enumerate(hows):
            tasks.append(asyncio.create_task(self.worker.remove(how)))
            async with asyncio.timeout(10):
                while len(self.answers) <= number:
                    await asyncio.sleep(0.001)
        return tasks


@pytest.mark.parametrize("text", [NORMAL, CRITICAL_TEXT], ids=["none", "critical"])
@pytest.mark.parametrize("second", ["end", "delete"])
@pytest.mark.parametrize("first", ["end", "delete"])
@pytest.mark.parametrize("fails", [0, 1])
async def test_of_two_removals_the_one_that_fails_changes_nothing_for_the_other(fails, first, second, text) -> None:
    """The first one fails before Redis got it, or only the answer of the second one is lost."""
    worker = await _started()
    overlap = _Overlap(worker)
    removals = await overlap.start(first, second)
    overlap.answers[fails].set_exception(RedisDownError())
    with pytest.raises(RedisDownError):
        await removals[fails]
    await _late_turn(worker, text)()
    overlap.answers[1 - fails].set_result(None)
    await removals[1 - fails]
    if "end" in (first, second):
        assert (await _record(worker)).current_risk == screen_text(text).level
    await worker.assert_gone()


async def test_two_removals_that_both_fail_leave_a_live_session() -> None:
    worker = await _started()
    overlap = _Overlap(worker, ran=False)
    removals = await overlap.start("delete", "delete")
    for number in (0, 1):
        overlap.answers[number].set_exception(RedisDownError())
        with pytest.raises(RedisDownError):
            await removals[number]
        if number == 0:
            await _turn(worker, CRITICAL_TEXT)()
            assert (await _stored(worker)).current_risk == RiskLevel.CRITICAL
    await _assert_live(worker, CRITICAL_TEXT)


async def test_a_removed_session_is_refused_whatever_this_process_still_remembers(monkeypatch) -> None:
    monkeypatch.setattr(service_module, "MAX_REMOVAL_MARKS", 1)
    worker = await _started()
    removed = worker.sid
    session = worker.orch._session_manager.get_session(removed)

    async def _others() -> None:
        for _ in range(2):
            await worker.start()
            await worker.remove("delete")
        await worker.orch._persist_session(session)
    _once(worker.store, "remove_session", after=_others)
    await worker.orch.delete_session(removed)
    assert await worker.other_client.get_session(removed) is None


# ---- Two workers: what one of them stored or removed is never undone by the other ----

@REMOVALS
@pytest.mark.parametrize("other_how", HOWS)
@pytest.mark.parametrize("when", ["before", "during"])
async def test_a_removal_never_brings_back_what_another_worker_removed(when, other_how, how) -> None:
    worker = await _started()
    await worker.turn(CRITICAL_TEXT)
    other = _other_worker(worker)
    if when == "during":
        await _fails(worker, how, lambda: other.remove(other_how))
    else:
        await other.remove(other_how)
        if how == "end":  # a second end succeeds; after an erasure there is nothing left to end
            assert (await worker.orch.end_session(worker.sid, worker.uid)).success is (other_how != "erase")
        else:
            await worker.remove(how)
    assert await _stored(worker) is None
    await _late_turn(worker, NORMAL)()
    await worker.assert_gone()


@REMOVALS
async def test_a_failed_removal_without_a_message_leaves_the_store_as_it_is(how) -> None:
    worker = await _started()
    other, seen = _other_worker(worker), []

    async def _look() -> None:
        seen.append(await _stored(worker))
    await _fails(worker, how, _turn(other, OTHER_TEXT), _look)
    assert await _stored(worker) == seen[0] and _said(seen[0]) == [OTHER_TEXT]


@REMOVALS
@ANY_TEXT
async def test_the_messages_of_both_workers_during_a_failed_removal_are_kept(text, how) -> None:
    """The newer copy is adopted by the first worker too, with the higher risk and the flags of both."""
    worker = await _started()
    await _fails(worker, how, _turn(worker, text), _turn(_other_worker(worker), OTHER_TEXT))
    await worker.orch.get_session_state(worker.sid)
    for session in (await _stored(worker), worker.orch._session_manager.get_session(worker.sid)):
        assert _said(session) == [text, OTHER_TEXT]
        assert (session.current_risk, set(session.safety_flags)) == (screen_text(text).level, screen_text(text).categories)


@REMOVALS
async def test_the_risk_that_another_worker_stored_never_goes_down(how) -> None:
    worker = await _started()
    await _fails(worker, how, _turn(worker, ELEVATED_TEXT), _turn(_other_worker(worker), CRITICAL_TEXT))
    stored = await _stored(worker)
    assert stored.current_risk == RiskLevel.CRITICAL
    assert set(stored.safety_flags) == screen_text(ELEVATED_TEXT).categories | screen_text(CRITICAL_TEXT).categories


@REMOVALS
async def test_a_message_during_a_failed_removal_is_stored_when_nobody_else_wrote(how) -> None:
    worker = await _started()
    await _fails(worker, how, _turn(worker, NORMAL))
    assert _said(await _stored(worker)) == [NORMAL]


@REMOVALS
@pytest.mark.parametrize("other_how", HOWS)
@pytest.mark.parametrize("text", [NORMAL, CRITICAL_TEXT], ids=["none", "same-risk"])
async def test_a_message_without_news_on_the_risk_never_creates_the_session_again(text, other_how, how) -> None:
    worker = await _started()
    await worker.turn(CRITICAL_TEXT)
    other = _other_worker(worker)
    await _fails(worker, how, _turn(worker, text), lambda: other.remove(other_how))
    assert await _stored(worker) is None


@TEXTS
@REMOVALS
@pytest.mark.parametrize("other_how", HOWS)
@pytest.mark.parametrize("sent", ["before", "after"])
async def test_a_crisis_never_creates_a_session_again_that_another_worker_removed(sent, other_how, how, text) -> None:
    """The risk is in the record of the other worker's end instead."""
    worker = await _started()
    other = _other_worker(worker)
    actions = [_turn(worker, text), _turn(worker, NORMAL), lambda: other.remove(other_how)]
    if sent == "after":
        actions = [lambda: other.remove(other_how), _late_turn(worker, text)]
    await _fails(worker, how, *actions)
    assert await _stored(worker) is None
    if other_how == "end":
        await _assert_recorded(worker, text)


async def test_a_new_category_at_the_same_risk_reaches_the_record_of_a_removed_session() -> None:
    worker = await _started()
    session = worker.orch._session_manager.get_session(worker.sid)
    session.current_risk = RiskLevel.CRITICAL
    await worker.orch._persist_session(session)
    await _fails(worker, "end", _late_turn(worker, CRITICAL_TEXT), removed=True)
    await _assert_removed(worker, "end", CRITICAL_TEXT)


async def test_a_crisis_that_waits_for_its_page_when_the_removal_starts_is_recorded() -> None:
    """The cached session has the risk before the removal starts, and the store never had it."""
    worker = await _started()
    paging, paged = asyncio.Event(), asyncio.Event()

    async def _publish(event):
        paging.set()
        await paged.wait()
    worker.orch._crisis_publisher = _publish
    turn = asyncio.create_task(worker.turn(CRITICAL_TEXT))
    await paging.wait()

    async def _turn_ends() -> None:
        paged.set()
        assert (await turn).success is True
    await _fails(worker, "end", _turn_ends, removed=True)
    await _assert_removed(worker, "end", CRITICAL_TEXT)


@pytest.mark.parametrize("first_write", ["stored", "failed"])
async def test_the_last_write_of_a_turn_never_creates_the_removed_session_again(first_write) -> None:
    llm = AnsweringLLM()
    worker = await _started(llm_client=llm)
    answering, answer = asyncio.Event(), asyncio.Event()

    async def _wait() -> None:
        answering.set()
        await answer.wait()
    _once(llm, "generate", before=_wait)
    if first_write == "failed":
        _once(worker.store, "save_session_cas_merge", before=_raising(RedisDownError()))
    turn = asyncio.create_task(worker.turn(ELEVATED_TEXT))
    await answering.wait()

    async def _turn_ends() -> None:
        answer.set()
        assert (await turn).success is True
    await _fails(worker, "end", _turn_ends, removed=True)
    await _assert_removed(worker, "end", ELEVATED_TEXT)


async def test_a_correction_that_fails_after_the_removal_is_made_up_for_by_the_next_end() -> None:
    """Nobody but the cached session has the risk that the record did not get."""
    worker = await _started()
    save = worker.uow.sessions.save

    async def _risk_then_outage() -> None:
        worker.orch._session_manager.get_session(worker.sid).current_risk = RiskLevel.CRITICAL
        worker.uow.sessions.save = _raising(DatabaseDownError())
    _once(worker.store, "remove_session", after=_risk_then_outage)
    with pytest.raises(DatabaseDownError):
        await worker.remove("end")
    worker.uow.sessions.save = save
    assert await _stored(worker) is None
    await worker.remove("end")
    assert (await _record(worker)).current_risk == RiskLevel.CRITICAL
    await worker.assert_gone()


@pytest.mark.parametrize("landed", [True, False], ids=["landed", "not-landed"])
async def test_a_normal_write_that_overlaps_a_failed_removal_does_not_lose_the_stored_risk(landed) -> None:
    worker = await _started()
    await worker.turn(CRITICAL_TEXT)
    removal = _Waiting(worker, "delete")
    if landed:
        _at_exec(worker.store, removal.start)
    else:
        _once(worker.store, "try_save_session", before=removal.start)
    assert (await worker.turn(NORMAL)).success is True
    assert (await _stored(worker)).current_risk == RiskLevel.CRITICAL
    await removal.fail()
    stored = await _stored(worker)
    assert stored.current_risk == RiskLevel.CRITICAL and _said(stored)[-1] == NORMAL


@TEXTS
@REMOVALS
async def test_a_crisis_after_a_crisis_that_could_not_be_stored_never_creates_the_session_again(how, text) -> None:
    """The cached session has the risk already, but the store never had it."""
    worker = await _started()
    worker.store.save_session_cas_merge = _raising(RedisDownError())
    assert "session_persist_failed" in (await worker.turn(text)).degraded
    del worker.store.save_session_cas_merge
    assert (await _stored(worker)).current_risk == RiskLevel.NONE
    await _fails(worker, how, _late_turn(worker, text), removed=True)
    await _assert_removed(worker, how, text)


@TEXTS
@REMOVALS
@pytest.mark.parametrize("point", ["read", "write"])
@pytest.mark.parametrize("fails", [True, False], ids=["fails", "succeeds"])
async def test_a_crisis_that_the_removal_overtakes_is_recorded(fails, point, how, text) -> None:
    """The removal starts while the turn reads the session after a restart, or before its write; the key is gone."""
    worker = await _started()
    removal = _Waiting(worker, how, removed=True)
    if point == "read":
        worker.orch._session_manager._active_sessions.clear()
        _once(worker.store, "get_session", after=removal.start)
    else:
        _once(worker.store, "try_save_session", before=removal.start)
    result = await worker.turn(text)
    assert result.success is True and "session_persist_failed" not in result.degraded
    assert await _stored(worker) is None
    await (removal.fail() if fails else removal.succeed())
    await _assert_removed(worker, how, text)


@REMOVALS
@pytest.mark.parametrize("other_text", [OTHER_TEXT, CRITICAL_TEXT], ids=["other-none", "other-critical"])
@ANY_TEXT
async def test_a_write_never_deletes_what_another_worker_stored_on_top(text, other_text, how) -> None:
    """The removal is on its way when the write of the turn commits; it then fails."""
    worker = await _started()
    other, removal = _other_worker(worker), _Waiting(worker, how)
    _at_exec(worker.store, removal.start)
    await _turn(worker, text)()
    await _turn(other, other_text)()
    await removal.fail()
    stored = await _stored(worker)
    assert _said(stored)[-1] == other_text
    assert stored.current_risk == max((screen_text(t).level for t in (text, other_text)), key=level_rank)
    await worker.remove("end")
    assert (await _record(worker)).current_risk == stored.current_risk


async def test_a_turn_whose_write_comes_last_keeps_what_another_worker_stored() -> None:
    worker = await _started()
    other, removal = _other_worker(worker), _Waiting(worker, "delete")
    session = worker.orch._session_manager.get_session(worker.sid)

    async def _others_then_removal() -> None:
        assert await worker.orch._persist_session(session) is True
        await _turn(other, CRITICAL_TEXT)()
        await removal.start()
    _once(worker.store, "try_save_session", before=_others_then_removal)
    await _turn(worker, NORMAL)()
    assert (await _stored(worker)).current_risk == RiskLevel.CRITICAL
    await removal.fail()
    assert (await _stored(worker)).current_risk == RiskLevel.CRITICAL


@TEXTS
@REMOVALS
@pytest.mark.parametrize("fails", [True, False], ids=["fails", "succeeds"])
async def test_a_write_after_the_removal_is_refused_also_when_the_key_had_expired(fails, how, text) -> None:
    """Without the marker Redis would take the write, because the key looks the same as before."""
    worker = await _started()
    await _expire(worker)
    removal = _Waiting(worker, how, removed=True)
    _at_exec(worker.store, removal.start)
    await _turn(worker, text)()
    assert await _stored(worker) is None
    await (removal.fail() if fails else removal.succeed())
    await _assert_removed(worker, how, text)


@TEXTS
@REMOVALS
@pytest.mark.parametrize("other_how", HOWS)
async def test_a_risk_that_another_worker_had_stored_goes_with_the_session(other_how, how, text) -> None:
    worker = await _started()
    other = _other_worker(worker)
    await other.turn(text)
    assert worker.orch._session_manager.get_session(worker.sid).current_risk == RiskLevel.NONE
    await _fails(worker, how, _turn(worker, text), lambda: other.remove(other_how))
    assert await _stored(worker) is None


async def test_a_risk_that_another_worker_stored_during_the_end_is_recorded_before_the_session_goes() -> None:
    """The record cannot be written again, so the session stays, with the risk, until it can."""
    worker = await _started()
    other, save = _other_worker(worker), worker.uow.sessions.save

    async def _crisis_then_outage() -> None:
        await _turn(other, CRITICAL_TEXT)()
        worker.uow.sessions.save = _raising(DatabaseDownError())
    _once(worker.uow.sessions, "save", after=_crisis_then_outage)
    with pytest.raises(DatabaseDownError):
        await worker.remove("end")
    worker.uow.sessions.save = save
    assert (await _record(worker)).current_risk == RiskLevel.NONE
    await _assert_live(worker, CRITICAL_TEXT)


@ANY_TEXT
async def test_the_record_of_an_end_holds_the_turn_that_another_worker_stored_meanwhile(text) -> None:
    worker = await _started()
    other = _other_worker(worker)

    async def _turn_with_topic() -> None:
        await _turn(other, text)()
        await other.orch._load_session(other.sid)
        session = other.orch._session_manager.get_session(other.sid)
        session.topics_covered.append("sleep")
        await other.orch._persist_session(session)
    _once(worker.uow.sessions, "save", after=_turn_with_topic)
    await worker.remove("end")
    await _assert_recorded(worker, text)
    assert (await _record(worker)).topics_covered == ["sleep"]


@pytest.mark.parametrize("lost", ["version-lower", "same-version"])
async def test_a_key_that_another_worker_created_again_during_the_end_is_not_overlooked(lost) -> None:
    """The versions of a re-created key start again, so an equal version is no proof of an equal state."""
    worker = await _started()
    other = _other_worker(worker)
    if lost == "version-lower":
        await worker.turn(NORMAL)
    assert await other.orch.get_session_state(worker.sid) is not None

    async def _lost_and_created_again() -> None:
        await worker.other_client._client.flushall()
        await _turn(other, CRITICAL_TEXT)()
    remove, recorded = worker.store.remove_session, []

    async def _remove(*args, **kwargs):
        stored = await remove(*args, **kwargs)
        if stored is None:
            recorded.append((await _record(worker)).current_risk)
        return stored
    worker.store.remove_session = _remove
    _once(worker.uow.sessions, "save", after=_lost_and_created_again)
    await worker.remove("end")
    assert recorded == [RiskLevel.CRITICAL]  # before the session went
    await _assert_removed(worker, "end", CRITICAL_TEXT)


@REMOVALS
async def test_a_removal_that_other_turns_always_overtake_fails_and_leaves_a_live_session(how) -> None:
    """The number of tries is bounded, so the request ends."""
    worker, turns = await _started(), []
    other, remove = _other_worker(worker), worker.store.remove_session

    async def _overtaken(*args, **kwargs):
        turns.append(CRITICAL_TEXT)
        await _turn(other, CRITICAL_TEXT)()
        return await remove(*args, **kwargs)
    worker.store.remove_session = _overtaken
    with pytest.raises(RuntimeError, match="did not converge"):
        await worker.remove(how)
    assert 2 <= len(turns) <= 10
    del worker.store.remove_session
    assert _said(await _stored(worker)) == turns
    if how == "end":
        await _assert_recorded(worker, CRITICAL_TEXT)
    await worker.remove("end")
    await _assert_removed(worker, "end", CRITICAL_TEXT)


async def test_a_message_that_read_the_risk_before_the_removals_never_creates_the_session_again() -> None:
    """After a restart: what the turn read is all that this worker knows of a session that is gone by now."""
    worker = await _started()
    await worker.turn(CRITICAL_TEXT)
    worker.orch._session_manager._active_sessions.clear()
    other, removal = _other_worker(worker), _Waiting(worker, "delete")

    async def _removals() -> None:
        await other.remove("end")
        await removal.start()
    _once(worker.store, "get_session", after=_removals)
    await _turn(worker, NORMAL)()
    await removal.fail()
    assert await _stored(worker) is None


# ---- What only a refused turn knows reaches the record, and nothing else changes it ----

@TEXTS
@pytest.mark.parametrize("cached", [True, False], ids=["cached", "restarted"])
async def test_a_message_after_the_end_by_another_worker_raises_the_record(cached, text) -> None:
    worker = await _started()
    await _other_worker(worker).remove("end")
    if not cached:
        worker.orch._session_manager._active_sessions.clear()
    await _late_turn(worker, text)()
    await _assert_removed(worker, "end", text)


@pytest.mark.parametrize("cached", [True, False], ids=["cached", "restarted"])
async def test_a_message_of_another_user_never_raises_the_record_of_a_removed_session(cached) -> None:
    worker = await _started()
    await _other_worker(worker).remove("end")
    owner = worker.uid
    if not cached:
        worker.orch._session_manager._active_sessions.clear()
    stranger = _other_worker(worker)
    stranger.uid = type(owner)(int=owner.int ^ 1)
    for each in (stranger, worker):
        result = await each.orch.process_message(worker.sid, stranger.uid, CRITICAL_TEXT, [])
        assert result.success is True and "session_persist_failed" not in result.degraded  # as for any session that is gone
        assert (await each.orch.end_session(worker.sid, stranger.uid)).success is False
    # The cached copy may hold a risk that only its owner can record: row level security hides the record from others.
    assert (worker.orch._session_manager.get_session(worker.sid) is not None) is cached
    await _assert_removed(worker, "end", NORMAL)


@pytest.mark.parametrize("ours", [True, False], ids=["owner", "stranger"])
async def test_the_record_tells_whose_session_it_was_when_the_marker_does_not(ours) -> None:
    worker = await _started()
    await worker.remove("end")
    await worker.other_client._client.flushall()  # the marker has expired; this worker still knows of the removal
    result = await worker.orch.process_message(worker.sid, worker.uid if ours else uuid4(), CRITICAL_TEXT, [])
    assert result.success is True and "session_persist_failed" not in result.degraded
    await _assert_recorded(worker, CRITICAL_TEXT if ours else NORMAL)


@TEXTS
async def test_a_message_after_a_delete_never_creates_a_record(text) -> None:
    worker = await _started()
    await _other_worker(worker).remove("delete")
    await _late_turn(worker, text)()
    await _assert_removed(worker, "delete")


@pytest.mark.parametrize("marker", ["there", "expired"])
async def test_a_message_never_lowers_the_record_of_a_removed_session(marker) -> None:
    worker = await _started()
    await worker.turn(CRITICAL_TEXT)
    await worker.remove("end")
    if marker == "expired":
        await worker.other_client._client.flushall()
    before = await _record(worker)
    await _late_turn(worker, ELEVATED_TEXT)()
    record = await _record(worker)
    assert record.current_risk == RiskLevel.CRITICAL
    assert set(record.safety_flags) == screen_text(ELEVATED_TEXT).categories | screen_text(CRITICAL_TEXT).categories
    assert replace(record, safety_flags=before.safety_flags) == before  # nothing but the flags has changed


async def test_a_message_never_writes_a_record_that_an_erasure_has_overtaken() -> None:
    """The message has read the record, and the erasure deletes it before the write."""
    worker = await _started()
    await worker.remove("end")

    async def _erasure() -> None:
        await worker.remove("erase")
        worker.uow.sessions._storage.clear()  # the erasure of these tests does not have the records
    get, reads = worker.uow.sessions.get, []

    async def _get(session_id):
        record = await get(session_id)
        reads.append(record)
        if len(reads) == 2:  # the first read tells whose record it is
            await _erasure()
        return record
    worker.uow.sessions.get = _get
    assert (await worker.turn(CRITICAL_TEXT)).success is True
    assert reads[1] is not None and await worker.uow.sessions.get_by_user(worker.uid) == []


@TEXTS
@pytest.mark.parametrize("broken", ["read", "write", "marker"])
@pytest.mark.parametrize("fault", ["fails", "hangs"])
async def test_a_late_risk_that_cannot_be_recorded_degrades_the_turn_in_time_and_is_made_up_for(
        fault, broken, text, monkeypatch) -> None:
    monkeypatch.setattr(service_module, "CRISIS_SESSION_STORE_TIMEOUT_SECONDS", 0.2)
    worker = await _started()
    await _other_worker(worker).remove("end")
    owner, name = {"read": (worker.uow.sessions, "get"), "write": (worker.uow.sessions, "save"),
                   "marker": (worker.store, "raise_removed")}[broken]
    real = getattr(owner, name)
    setattr(owner, name, _hang if fault == "hangs" else _raising(DatabaseDownError()))
    began = time.perf_counter()
    result = await worker.turn(text)
    assert time.perf_counter() - began < 5
    assert result.error_code == (None if text == CRITICAL_TEXT else "SESSION_NOT_FOUND")
    assert result.degraded[-1] == "session_persist_failed"
    setattr(owner, name, real)
    await _late_turn(worker, NORMAL)()  # the next message on this worker, whatever it says
    await _assert_recorded(worker, text)


@TEXTS
@pytest.mark.parametrize("landed", ["before", "after"])
async def test_a_slow_record_of_another_end_never_hides_the_risk(landed, text) -> None:
    """The first end wrote its record before the message, and its write lands after the whole second end; the message
    was stored before that end, or came after it."""
    worker = await _started()
    other, writing, land = _other_worker(worker), asyncio.Event(), asyncio.Event()
    save, saves = worker.uow.sessions.save, []

    async def _slow(entity):
        saves.append(entity)
        if len(saves) == 1:
            writing.set()
            await land.wait()
        return await save(entity)
    worker.uow.sessions.save = _slow
    first = asyncio.create_task(worker.orch.end_session(worker.sid, worker.uid))
    await writing.wait()
    if landed == "before":
        await _turn(other, text)()
    await other.remove("end")
    if landed == "after":
        await _late_turn(_other_worker(worker), text)()
    land.set()
    assert (await first).success is True and saves[0].current_risk == RiskLevel.NONE
    await _assert_removed(worker, "end", text)


@TEXTS
@pytest.mark.parametrize("sender", ["deleter", "restarted"])
@pytest.mark.parametrize("ours", [True, False], ids=["owner", "stranger"])
async def test_a_message_after_a_delete_reaches_the_record_of_an_end_that_still_writes_it(ours, sender, text) -> None:
    """There is no record yet and no cached copy, so only the marker can tell whose session it was."""
    worker = await _started()
    other, writing, land = _other_worker(worker), asyncio.Event(), asyncio.Event()
    save = worker.uow.sessions.save

    async def _slow(entity):
        writing.set()
        await land.wait()
        return await save(entity)
    worker.uow.sessions.save = _slow
    end = asyncio.create_task(worker.orch.end_session(worker.sid, worker.uid))
    await writing.wait()
    await other.remove("delete")
    sender = other if sender == "deleter" else _other_worker(worker)
    result = await sender.orch.process_message(worker.sid, worker.uid if ours else uuid4(), text, [])
    assert "session_persist_failed" not in result.degraded
    land.set()
    assert (await end).success is True
    await _assert_removed(worker, "end", text if ours else NORMAL)


async def test_a_record_that_is_lowered_while_the_marker_is_raised_is_corrected() -> None:
    """The message reads the record, another end overwrites it, and only then does the marker get the risk."""
    worker = await _started()
    other = _other_worker(worker)
    await other.remove("end")
    before = await _record(worker)
    await _turn(worker, CRITICAL_TEXT)()
    _once(worker.store, "raise_removed", before=lambda: worker.uow.sessions.save(before))
    await _turn(worker, CRITICAL_TEXT)()
    await _assert_recorded(worker, CRITICAL_TEXT)
    _once(worker.store, "raise_removed", after=lambda: worker.uow.sessions.save(before))
    await _turn(worker, CRITICAL_TEXT)()
    await _assert_recorded(worker, CRITICAL_TEXT)


async def test_a_second_end_answers_from_the_record_with_the_summary_of_the_first() -> None:
    worker = await _started()
    first = await _other_worker(worker).orch.end_session(worker.sid, worker.uid)
    worker.orch._session_manager._active_sessions.clear()
    second = await worker.orch.end_session(worker.sid, worker.uid)
    assert second.success is True and second.duration_minutes == first.duration_minutes
    assert second.summary == first.summary and second.recommendations == first.recommendations
    assert (await worker.orch.end_session(worker.sid, worker.uid, generate_summary=False)).summary is None


# ---- Probes of the last review rounds ----

@pytest.mark.parametrize("other_text", [ELEVATED_TEXT, CRITICAL_TEXT], ids=["elevated", "critical"])
@REMOVALS
@pytest.mark.parametrize("other_how", HOWS)
@pytest.mark.parametrize("when", ["before", "during"])
async def test_a_crisis_of_another_worker_during_the_llm_call_never_brings_the_session_back(
        when, other_how, how, other_text) -> None:
    """This worker's write merged the risk, so its cached session has it; then the other worker removes the session."""
    llm = AnsweringLLM()
    worker = await _started(llm_client=llm)
    other = _other_worker(worker)
    _once(llm, "generate", before=_turn(other, other_text))
    await _turn(worker, NORMAL)()
    assert (await _stored(worker)).current_risk == screen_text(other_text).level
    if when == "during":
        await _fails(worker, how, _turn(worker, NORMAL), lambda: other.remove(other_how))
    else:
        await other.remove(other_how)
        await _late_turn(worker, NORMAL)()
    assert await _stored(worker) is None
    if other_how == "end":
        await _assert_recorded(worker, other_text)


@pytest.mark.parametrize("other_how", HOWS)
async def test_a_risk_that_a_write_has_merged_goes_with_the_session(other_how) -> None:
    """The crisis of the other worker is stored between the read and the write of a message without risk."""
    worker = await _started()
    other = _other_worker(worker)
    _once(worker.store, "try_save_session", before=_turn(other, CRITICAL_TEXT))
    await _turn(worker, NORMAL)()
    assert (await _stored(worker)).current_risk == RiskLevel.CRITICAL
    await other.remove(other_how)
    await _fails(worker, "delete", _late_turn(worker, NORMAL))
    assert await _stored(worker) is None


@pytest.mark.parametrize("change", [{"current_phase": "a_later_release"}, {"treatment_plan_id": None}], ids=["enum", "schema"])
async def test_a_session_that_cannot_be_read_can_be_deleted(change) -> None:
    worker = await _started()
    client, key = worker.other_client._client, worker.store._session_key(worker.sid)
    await client.set(key, json.dumps({**json.loads(await client.get(key)), **change}))
    await worker.remove("delete")
    assert await client.get(key) is None
    await worker.assert_gone()


async def test_a_delete_after_an_end_that_failed_takes_the_last_risk_into_the_record() -> None:
    """The end has left a record without the crisis; the delete creates none, but corrects this one."""
    worker = await _started()
    await _fails(worker, "end")
    assert (await _record(worker)).current_risk == RiskLevel.NONE
    other = _other_worker(worker)
    await _turn(other, CRITICAL_TEXT)()
    await worker.remove("delete")
    await _assert_recorded(worker, CRITICAL_TEXT)
    await worker.assert_gone()


@pytest.mark.parametrize("key", ["live", "expired", "same-version"])
async def test_a_crisis_that_overtakes_a_delete_is_in_the_record_before_the_session_goes(key) -> None:
    """Another worker stores it after the delete has read the session, also when there was nothing to read. Postgres
    fails, so the session stays, with the risk."""
    worker = await _started()
    await _fails(worker, "end")
    other, get = _other_worker(worker), worker.uow.sessions.get
    assert await other.orch.get_session_state(worker.sid) is not None
    if key == "expired":
        await _expire(worker)

    async def _crisis_then_outage() -> None:
        if key == "same-version":
            await _expire(worker)
            other.orch._session_manager.get_session(worker.sid).version = 0
        await _turn(other, CRITICAL_TEXT)()
        worker.uow.sessions.get = _raising(DatabaseDownError())
    _once(worker.store, "remove_session", before=_crisis_then_outage)
    with pytest.raises(DatabaseDownError):
        await worker.remove("delete")
    worker.uow.sessions.get = get
    assert (await _stored(worker)).current_risk == RiskLevel.CRITICAL
    assert (await _record(worker)).current_risk == RiskLevel.NONE
    await worker.remove("delete")
    await _assert_recorded(worker, CRITICAL_TEXT)
    await worker.assert_gone()


async def test_a_delete_that_cannot_correct_the_record_leaves_a_session_whose_key_had_expired() -> None:
    """Only the cached copy has the risk. With the marker set, the next DELETE would not find the session."""
    worker = await _started()
    await _fails(worker, "end")
    await _expire(worker)
    worker.orch._session_manager.get_session(worker.sid).current_risk = RiskLevel.CRITICAL
    get, worker.uow.sessions.get = worker.uow.sessions.get, _raising(DatabaseDownError())
    with pytest.raises(DatabaseDownError):
        await worker.remove("delete")
    worker.uow.sessions.get = get
    assert (await worker.orch.get_session_state(worker.sid)).current_risk == RiskLevel.CRITICAL
    await worker.remove("delete")
    assert (await _record(worker)).current_risk == RiskLevel.CRITICAL
    await worker.assert_gone()


async def test_an_end_finishes_a_delete_that_failed_after_the_session_had_gone() -> None:
    """The way for DELETE when the session is gone: the owner's end corrects the record, and nobody else's."""
    worker = await _started()
    await _fails(worker, "end")
    get = worker.uow.sessions.get

    async def _outage_then_crisis() -> None:
        worker.uow.sessions.get = _raising(DatabaseDownError())
        assert "session_persist_failed" in (await worker.turn(CRITICAL_TEXT)).degraded
    _once(worker.store, "remove_session", after=_outage_then_crisis)
    with pytest.raises(DatabaseDownError):
        await worker.remove("delete")
    worker.uow.sessions.get = get
    other = _other_worker(worker)
    assert await other.orch.get_session_state(worker.sid) is None
    stranger = await other.orch.end_session(worker.sid, uuid4(), generate_summary=False)
    assert stranger.error_code == "SESSION_NOT_FOUND"
    assert (await _record(worker)).current_risk == RiskLevel.NONE
    assert (await other.orch.end_session(worker.sid, worker.uid, generate_summary=False)).success
    await _assert_recorded(worker, CRITICAL_TEXT)


@pytest.mark.parametrize("calls", [1, 3])
async def test_a_record_that_a_late_write_has_lowered_is_corrected_after_a_short_outage_of_redis(calls) -> None:
    """The slow record of this end lands after the other worker has recorded the crisis and ended the session."""
    worker = await _started()
    other, save, broken = _other_worker(worker), worker.uow.sessions.save, []
    raise_removed = worker.store.raise_removed

    async def _raise_removed(*args, **kwargs):
        if len(broken) < calls:
            broken.append(1)
            raise RedisDownError
        return await raise_removed(*args, **kwargs)

    async def _late(entity):
        worker.uow.sessions.save = save
        await _turn(other, CRITICAL_TEXT)()
        await other.remove("end")
        await save(entity)
        assert (await _record(worker)).current_risk == RiskLevel.NONE
        worker.store.raise_removed = _raise_removed
        raise RedisDownError
    worker.uow.sessions.save = _late
    with pytest.raises(RedisDownError):
        await worker.remove("end")
    assert len(broken) == calls
    await _assert_recorded(worker, CRITICAL_TEXT)


def _silent(seconds: float, waited: list[str], name: str):
    """A client whose server does not answer: it gives up after ``seconds``, and notes that it waited so long."""
    async def _wait(*args, **kwargs):
        await asyncio.sleep(seconds)
        waited.append(name)
        raise TimeoutError
    return _wait


@pytest.mark.parametrize("call", ["raise_removed", "get", "save"])
@pytest.mark.parametrize("how", ["end", "delete", "delete-first-look", "second-end"])
async def test_a_removal_waits_only_once_for_a_server_that_does_not_answer(how, call, monkeypatch) -> None:
    """The last look at the record tries again after a call that breaks at once, not after the full time limit of a
    client: with the 60 s of Postgres the request would hang for minutes."""
    worker, waited = await _started(), []
    await _fails(worker, "end")
    unraised = await _record(worker)
    await _turn(worker, CRITICAL_TEXT)()
    sessions = worker.uow.sessions
    owner = worker.store if call == "raise_removed" else sessions
    real, save = getattr(owner, call), sessions.save

    async def _silence() -> None:
        await save(unraised)  # what a late write of another worker leaves
        setattr(owner, call, _silent(0.6, waited, call))
    if how == "second-end":
        await worker.remove("end")
    if how in ("end", "delete"):
        _once(worker.store, "remove_session", after=_silence)
    else:
        await _silence()
    monkeypatch.setattr(service_module, "RECORD_RETRY_SECONDS", 0.5, raising=False)
    monkeypatch.setattr(service_module, "CRISIS_SESSION_STORE_TIMEOUT_SECONDS", 0.1)  # the correction of a failed end
    with pytest.raises(TimeoutError):
        await worker.remove("delete" if how.startswith("delete") else "end")
    assert waited == [call]
    setattr(owner, call, real)
    monkeypatch.undo()
    await worker.remove("end")
    await _assert_recorded(worker, CRITICAL_TEXT)


async def test_slow_failures_of_a_correction_share_one_time_limit() -> None:
    """Each call is within the limit of 1 s, all four tries together are not."""
    worker, waited = await _started(), []
    await _fails(worker, "end")
    await _turn(worker, CRITICAL_TEXT)()
    get, worker.uow.sessions.get = worker.uow.sessions.get, _silent(0.6, waited, "get")
    with pytest.raises(TimeoutError):
        await worker.remove("delete")
    assert 1 <= len(waited) <= 2
    worker.uow.sessions.get = get
    await worker.remove("delete")
    await _assert_recorded(worker, CRITICAL_TEXT)


async def test_a_message_whose_read_fails_while_its_session_ends_is_recorded() -> None:
    """The cached copy is gone when the read fails, so only the screen of the message has the risk."""
    worker = await _started()

    async def _end_then_outage() -> None:
        await worker.remove("end")
        raise RedisDownError
    for text in (ELEVATED_TEXT, CRITICAL_TEXT):
        _at_read(worker.store, before=_end_then_outage)
        result = await worker.turn(text)
        assert result.error_code == (None if text == CRITICAL_TEXT else "SESSION_NOT_FOUND")
        assert result.degraded[-1] == "session_store_unavailable"
        await _assert_recorded(worker, text)
        worker.orch._user_risks.clear()  # another person, as it were: the next session starts without the first risk
        await worker.store._client.delete(worker.store._risk_key(worker.uid))
        await worker.start()
        worker.uow.sessions._storage.clear()


async def test_a_risk_that_could_not_be_stored_is_not_dropped_by_another_turn_of_the_removed_session() -> None:
    """The turn whose write is refused holds an older copy than the cached one, which has the only trace of a crisis."""
    worker = await _started()
    other, held = _other_worker(worker), worker.orch._session_manager.get_session(worker.sid)

    async def _unstored_crisis_then_end() -> None:
        await _turn(other, OTHER_TEXT)()
        worker.store.save_session_cas_merge = _raising(RedisDownError())
        assert "session_persist_failed" in (await worker.turn(CRITICAL_TEXT)).degraded
        del worker.store.save_session_cas_merge
        await other.remove("end")
        assert worker.orch._session_manager.get_session(worker.sid) is not held
        held.current_risk, held.safety_flags = RiskLevel.NONE, []
    _once(worker.store, "try_save_session", before=_unstored_crisis_then_end)
    assert await worker.orch._persist_session(held) is True
    assert worker.orch._session_manager.get_session(worker.sid) is None
    await _assert_recorded(worker, CRITICAL_TEXT)


@TEXTS
async def test_a_record_that_does_not_answer_never_holds_up_a_turn_that_the_marker_refuses(text) -> None:
    """The session goes at the write of the turn, and Postgres is silent."""
    worker = await _started()
    worker.orch._settings.max_processing_time_ms = 2500
    if text == CRITICAL_TEXT:
        worker.orch._settings.max_processing_time_ms = 60_000  # a crisis turn has its own limit

    async def _end_then_silence() -> None:
        await _other_worker(worker).remove("end")
        worker.uow.sessions.get = _hang
    get = worker.uow.sessions.get
    _once(worker.store, "try_save_session", before=_end_then_silence)
    began = time.perf_counter()
    result = await worker.turn(text)
    assert time.perf_counter() - began < 10
    assert result.success is True and "session_persist_failed" in result.degraded
    worker.uow.sessions.get = get
    await _late_turn(worker, NORMAL)()
    await _assert_recorded(worker, text)


@pytest.mark.parametrize("other_how", HOWS)
async def test_a_message_never_creates_a_session_that_is_removed_after_its_read(other_how) -> None:
    worker = await _started()
    other = _other_worker(worker)
    _at_read(worker.store, after=_turn(worker, CRITICAL_TEXT))
    await worker.orch.get_session_state(worker.sid)
    await other.remove(other_how)
    await _fails(worker, "delete", _late_turn(worker, NORMAL))
    assert await _stored(worker) is None


@ANY_TEXT
async def test_a_write_whose_answer_comes_after_a_removal_with_a_lost_answer(text) -> None:
    """Redis took the write, then the removal, whose answer is lost, and only then does the turn hear of its write."""
    worker = await _started()
    client, pipeline = worker.store._client, worker.store._client.pipeline

    def _pipeline(*args, **kwargs):
        client.pipeline = pipeline
        pipe = pipeline(*args, **kwargs)
        _once(pipe, "execute", after=lambda: _fails(worker, "end", removed=True))
        return pipe
    client.pipeline = _pipeline
    result = await worker.turn(text)
    assert result.success is True and "session_persist_failed" not in result.degraded
    await _assert_removed(worker, "end", text)


async def test_a_crisis_is_stored_although_a_removal_runs_and_a_read_fails() -> None:
    worker = await _started()
    removal = _Waiting(worker, "delete")
    _once(worker.store, "try_save_session", before=removal.start)
    assert "session_persist_failed" not in (await worker.turn(CRITICAL_TEXT)).degraded
    worker.store.get_session = _raising(RedisDownError())
    await removal.fail()
    del worker.store.get_session
    await _assert_live(worker, CRITICAL_TEXT)
