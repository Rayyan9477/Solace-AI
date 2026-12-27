"""MVP-192 / MVP-196: a session that was ended, deleted or erased is never stored again by a call that was still
running, and the record of an ended session holds the highest risk that it reached."""
from __future__ import annotations

from uuid import UUID, uuid4

import fakeredis
import pytest

from services.therapy_service.src.domain import service as service_module
from services.therapy_service.src.infrastructure.repository import create_unit_of_work
from services.therapy_service.src.schemas import RiskLevel
from services.therapy_service.tests.runtime_fakes import AnsweringLLM, end_erasure_lock
from services.therapy_service.tests.test_mvp_190_durable_plans_and_risk import (
    CRITICAL_TEXT,
    ELEVATED_TEXT,
    NORMAL,
    _Erasure,
    _orch,
    _plan_with_progress,
    _store,
)
from solace_clinical import crisis_resources, screen_text

HOWS = ["end", "delete", "erase"]
TEXTS = pytest.mark.parametrize("text", [NORMAL, ELEVATED_TEXT, CRITICAL_TEXT], ids=["none", "elevated", "critical"])


@pytest.fixture(scope="module", autouse=True)
def _warm_lexicon() -> None:
    screen_text("warm up")


class _Worker:
    """One worker with one live session, and the ways to remove that session."""

    def __init__(self, **kwargs) -> None:
        self.uow, self.server, self.uid = create_unit_of_work("memory"), fakeredis.FakeServer(), uuid4()
        self.store, self.other_client = _store(self.server), _store(self.server)
        kwargs.setdefault("llm_client", AnsweringLLM())
        self.orch = _orch(self.uow, self.server, session_store=self.store,
                          user_data_erasure=_Erasure(self.uow, self.other_client), **kwargs)

    async def start(self) -> UUID:
        self.sid = (await self.orch.start_session(self.uid, uuid4(), {})).session_id
        return self.sid

    async def turn(self, text: str):
        return await self.orch.process_message(self.sid, self.uid, text, [])

    async def remove(self, how: str) -> None:
        if how == "end":
            assert (await self.orch.end_session(self.sid, self.uid)).success is True
        elif how == "delete":
            await self.orch.delete_session(self.sid)
        else:
            assert (await self.orch.erase_user_data(self.uid)).complete

    async def assert_gone(self) -> None:
        assert await self.other_client.get_session(self.sid) is None
        assert self.orch._session_manager.get_session(self.sid) is None
        assert (await self.turn(NORMAL)).error_code == "SESSION_NOT_FOUND"
        assert await self.other_client.get_session(self.sid) is None


async def _user_keys(worker) -> list[str]:
    """The keys in Redis, without the markers of removed sessions and erased users: those name neither of them."""
    markers = ("solace:removal-marker:", "solace:erasure-marker:")
    keys = sorted(await worker.other_client._client.keys("*"))
    assert not [k for k in keys if k.startswith(markers) and str(worker.uid) in k]
    return [k for k in keys if not k.startswith(markers)]


def _once(owner, name: str, *, before=None, after=None) -> None:
    """Run ``before`` / ``after`` around the next call of ``owner.name`` only."""
    real = getattr(owner, name)

    async def _call(*args, **kwargs):
        setattr(owner, name, real)
        if before:
            await before()
        result = await real(*args, **kwargs)
        if after:
            await after()
        return result
    setattr(owner, name, _call)


def _at_read(store, *, before=None, after=None) -> None:
    """:func:`_once` for the next read of a session: of its blob or, for a copy that is current, of its version alone."""
    is_current, get_session = store.is_current, store.get_session

    def _done() -> None:
        store.is_current, store.get_session = is_current, get_session

    async def _is_current(session):
        if before:
            _done()
            await before()
        if current := await is_current(session):
            _done()
            if after:
                await after()
        return current

    async def _get_session(session_id):
        _done()
        if before:
            await before()
        result = await get_session(session_id)
        if after:
            await after()
        return result
    store.is_current, store.get_session = _is_current, _get_session


def _at_exec(store, action) -> None:
    """Run ``action`` between the check of the next write and its EXEC."""
    client, pipeline = store._client, store._client.pipeline

    def _pipeline(*args, **kwargs):
        client.pipeline = pipeline
        pipe = pipeline(*args, **kwargs)
        _once(pipe, "execute", before=action)
        return pipe
    client.pipeline = _pipeline


def _assert_answered(result, text: str, how: str) -> None:
    """The user of the running turn still gets the reply; only an erased plan can end a turn without risk."""
    assert result.risk_level == screen_text(text).level
    if how == "erase" and text == NORMAL:
        assert result.error_code == "TREATMENT_PLAN_NOT_FOUND"
        return
    assert result.success is True and "session_persist_failed" not in result.degraded
    if text != NORMAL:
        assert all(r["contact"] in result.response_text for r in crisis_resources("en-US"))


# ---- R0-IMPORTANT-1: a turn that is still running ----

@TEXTS
@pytest.mark.parametrize("how", HOWS)
@pytest.mark.parametrize("when", ["before", "after"])
async def test_a_session_removed_during_the_read_of_a_turn_stays_removed(when, how, text) -> None:
    worker = _Worker()
    await worker.start()
    _at_read(worker.store, **{when: lambda: worker.remove(how)})
    _assert_answered(await worker.turn(text), text, how)
    await worker.assert_gone()


@TEXTS
@pytest.mark.parametrize("how", HOWS)
async def test_a_session_removed_at_the_exec_of_a_turn_stays_removed(how, text) -> None:
    worker = _Worker()
    await worker.start()
    _at_exec(worker.store, lambda: worker.remove(how))
    _assert_answered(await worker.turn(text), text, how)
    await worker.assert_gone()


@pytest.mark.parametrize("how", ["delete", "erase"])
@pytest.mark.parametrize("point", ["watch", "reload", "exec"])
async def test_a_session_whose_key_had_expired_is_not_re_created_after_its_removal(point, how) -> None:
    """Without a key Redis reports no conflict on it, so only the marker stops the write; an erasure that finds no
    index marks no session, and there the marker of the user does it."""
    worker = _Worker()
    await worker.start()
    session = worker.orch._session_manager.get_session(worker.sid)
    await worker.other_client._client.flushall()
    if point == "reload":  # the version is wrong, so the write reads the session again
        _once(worker.store, "get_session", after=lambda: worker.remove(how))
    else:
        session.version = 0
        if point == "watch":
            _once(worker.store, "try_save_session", before=lambda: worker.remove(how))
        else:
            _at_exec(worker.store, lambda: worker.remove(how))
    assert await worker.orch._persist_session(session) is True
    if how == "erase":  # not even the index and the counter of the user
        assert await _user_keys(worker) == []
    await worker.assert_gone()


@pytest.mark.parametrize("how", HOWS)
@pytest.mark.parametrize("text", [NORMAL, ELEVATED_TEXT], ids=["none", "elevated"])
async def test_a_session_removed_while_the_llm_answers_stays_removed(text, how) -> None:
    llm = AnsweringLLM()
    worker = _Worker(llm_client=llm)
    await worker.start()
    _once(llm, "generate", before=lambda: worker.remove(how))
    result = await worker.turn(text)
    assert result.success is True and result.degraded == [] and result.next_steps
    await worker.assert_gone()


async def test_a_removed_session_needs_no_store() -> None:
    """The store is not even asked, so its outage does not mark the turn as degraded."""
    llm = AnsweringLLM()
    worker = _Worker(llm_client=llm)
    await worker.start()

    async def _broken(*args) -> None:
        raise ConnectionError("redis down")

    async def _end_then_outage() -> None:
        await worker.remove("end")
        worker.store.save_session_cas_merge = worker.store.raise_removed = _broken
    _once(llm, "generate", before=_end_then_outage)
    assert (await worker.turn(NORMAL)).degraded == []


@TEXTS
@pytest.mark.parametrize("how", HOWS)
async def test_a_turn_that_read_a_removed_session_never_caches_it(how, text) -> None:
    """After a restart the session is in Redis only, so the running turn is the one that would cache it."""
    worker = _Worker()
    await worker.start()
    worker.orch._session_manager._active_sessions.clear()
    _once(worker.store, "get_session", after=lambda: worker.remove(how))
    _assert_answered(await worker.turn(text), text, how)
    if how == "end":
        record, screen = await _record(worker), screen_text(text)
        assert (record.current_risk, set(record.safety_flags)) == (screen.level, screen.categories)
    await worker.assert_gone()


@pytest.mark.parametrize("how", HOWS)
async def test_a_message_during_the_removal_does_not_bring_the_session_back(how) -> None:
    """Until the store has removed the session it is live, and answers; an erasure drops the cached copy first."""
    worker = _Worker()
    await worker.start()
    seen = []

    async def _message() -> None:
        seen.append((await worker.turn(NORMAL)).error_code)
    owner, name = (worker.orch._user_data_erasure, "erase") if how == "erase" else (worker.store, "remove_session")
    real = getattr(owner, name)

    async def _removal(*args, **kwargs):
        if not seen:
            await _message()
        result = await real(*args, **kwargs)
        if how == "erase" or result is None:  # else the message was stored first, and the removal looks at it and tries again
            await _message()
        return result
    setattr(owner, name, _removal)
    await worker.remove(how)
    assert seen == ["SESSION_NOT_FOUND" if how == "erase" else None, "SESSION_NOT_FOUND"]
    await worker.assert_gone()


async def test_a_write_that_overlaps_the_erasure_at_session_start_is_taken_back() -> None:
    worker = _Worker()
    _at_exec(worker.store, lambda: worker.remove("erase"))
    await worker.start()
    assert await _user_keys(worker) == []  # not even the index and the counter of the user
    await worker.assert_gone()


async def test_an_erased_user_can_start_a_new_session_on_the_same_worker() -> None:
    worker = _Worker()
    old = await worker.start()
    await worker.remove("erase")
    await end_erasure_lock(worker.uid, worker.orch)  # until then they are refused (WS-15.13)
    new = await worker.start()
    assert (await worker.turn(NORMAL)).success is True
    assert await worker.other_client.get_session(new) is not None and await worker.other_client.get_session(old) is None


async def test_the_marks_of_removed_sessions_are_bounded(monkeypatch) -> None:
    monkeypatch.setattr(service_module, "MAX_REMOVAL_MARKS", 2)
    monkeypatch.setattr(service_module, "MAX_ERASED_USERS", 2)
    worker = _Worker()
    ended = []
    for _ in range(3):
        ended.append(await worker.start())
        await worker.remove("end")
    assert list(worker.orch._removed_sessions) == ended[1:]
    for _ in range(3):
        worker.uid = uuid4()
        await worker.remove("erase")
    assert len(worker.orch._erased_users) == 2


# ---- R0-IMPORTANT-1, the same defect in Postgres and in the cache of plans ----

@pytest.mark.parametrize("point", ["record", "plan-read"])
async def test_an_end_that_overlaps_the_erasure_writes_nothing_back(point) -> None:
    worker = _Worker()
    await worker.start()

    class _Bus:
        async def publish(self, event) -> None:
            await worker.remove("erase")

        def purge_user(self, user_id) -> int:
            return 0
    if point == "record":
        worker.orch._event_bus = _Bus()
    else:
        _once(worker.uow.treatment_plans, "get", before=lambda: worker.remove("erase"))
    assert (await worker.orch.end_session(worker.sid, worker.uid)).error_code == "SESSION_NOT_FOUND"
    assert await worker.uow.sessions.get_by_user(worker.uid) == [] == await worker.uow.treatment_plans.get_by_user(worker.uid)
    await worker.assert_gone()


async def test_a_plan_read_that_overlaps_the_erasure_is_not_cached() -> None:
    worker, plan_id = _Worker(), uuid4()
    await worker.uow.treatment_plans.save(_plan_with_progress(worker.uid, plan_id))
    _once(worker.uow.treatment_plans, "get", after=lambda: worker.remove("erase"))
    await worker.orch._get_plan(plan_id, worker.uid)
    assert worker.orch._treatment_plans == {} and await worker.orch._get_plan(plan_id, worker.uid) is None


# ---- R0-MINOR-1: the recorded risk is the highest that the session reached ----

async def _record(worker):
    [record] = await worker.uow.sessions.get_by_user(worker.uid)
    return record


async def test_a_crisis_while_the_record_is_written_is_recorded() -> None:
    """Also the second time: the record is written until the session has nothing to add."""
    worker, messages = _Worker(), [ELEVATED_TEXT, CRITICAL_TEXT]
    await worker.start()
    save, saved = worker.uow.sessions.save, []

    async def _save(entity):
        saved.append(entity.current_risk)
        if messages:
            assert (await worker.turn(messages.pop(0))).success is True
        return await save(entity)
    worker.uow.sessions.save = _save
    await worker.remove("end")
    assert saved == [RiskLevel.NONE, RiskLevel.ELEVATED, RiskLevel.CRITICAL]
    record = await _record(worker)
    assert record.current_risk == RiskLevel.CRITICAL
    assert set(record.safety_flags) == screen_text(ELEVATED_TEXT).categories | screen_text(CRITICAL_TEXT).categories
    await worker.assert_gone()


async def test_a_new_category_at_the_same_risk_is_recorded_as_well() -> None:
    worker = _Worker()
    await worker.start()
    session = worker.orch._session_manager.get_session(worker.sid)
    session.current_risk, session.safety_flags = RiskLevel.CRITICAL, ["self_harm"]

    async def _new_flag() -> None:
        session.safety_flags.append("suicidal_ideation")
    _once(worker.uow.sessions, "save", before=_new_flag)
    await worker.remove("end")
    assert (await _record(worker)).safety_flags == ["self_harm", "suicidal_ideation"]


async def test_a_record_without_news_is_written_once() -> None:
    worker, saved = _Worker(), []
    await worker.start()
    await worker.turn(CRITICAL_TEXT)
    save = worker.uow.sessions.save

    async def _save(entity):
        saved.append(entity.current_risk)
        return await save(entity)
    worker.uow.sessions.save = _save
    await worker.remove("end")
    assert saved == [RiskLevel.CRITICAL]


@pytest.mark.parametrize("point", ["publish", "read"])
async def test_a_crisis_message_that_came_before_the_end_is_recorded(point) -> None:
    """The turn still waits for its page or for its read when the whole end of the session runs."""
    worker = _Worker()
    await worker.start()
    if point == "publish":
        async def _publish(event):
            await worker.remove("end")
            return uuid4()
        worker.orch._crisis_publisher = _publish
    else:
        _at_read(worker.store, after=lambda: worker.remove("end"))
    assert (await worker.turn(CRITICAL_TEXT)).risk_level == RiskLevel.CRITICAL
    record = await _record(worker)
    assert record.current_risk == RiskLevel.CRITICAL
    assert set(record.safety_flags) == screen_text(CRITICAL_TEXT).categories
    await worker.assert_gone()


async def test_a_message_of_another_user_never_changes_the_risk_of_the_session() -> None:
    worker = _Worker()
    await worker.start()
    result = await worker.orch.process_message(worker.sid, uuid4(), CRITICAL_TEXT, [])
    assert result.error_code == "USER_ID_MISMATCH"
    session = worker.orch._session_manager.get_session(worker.sid)
    assert (session.current_risk, session.safety_flags) == (RiskLevel.NONE, [])


async def test_two_requests_that_load_the_session_share_one_copy() -> None:
    """The later read of the two must not replace a copy that has seen a crisis in the meantime."""
    worker = _Worker()
    await worker.start()
    worker.orch._session_manager._active_sessions.clear()

    async def _broken(session):
        raise ConnectionError("redis down")

    async def _crisis() -> None:
        worker.store.save_session_cas_merge = _broken
        assert (await worker.turn(CRITICAL_TEXT)).degraded[-1] == "session_persist_failed"
        del worker.store.save_session_cas_merge
    _once(worker.store, "get_session", after=_crisis)
    assert (await worker.orch._load_session(worker.sid)).current_risk == RiskLevel.CRITICAL
    assert worker.orch._session_manager.get_session(worker.sid).current_risk == RiskLevel.CRITICAL


# ---- R0-MINOR-2: a removal that fails leaves the session as it was ----

async def _unstored_crisis(worker) -> None:
    """Only the cached session knows of the crisis: its write to Redis failed."""
    async def _broken(session):
        raise ConnectionError("redis down")
    worker.store.save_session_cas_merge = _broken
    assert (await worker.turn(CRITICAL_TEXT)).degraded[-1] == "session_persist_failed"
    del worker.store.save_session_cas_merge


async def _broken_delete() -> None:
    raise ConnectionError("redis down")


async def test_an_end_that_is_retried_after_a_failed_delete_keeps_the_risk() -> None:
    worker = _Worker()
    await worker.start()
    await _unstored_crisis(worker)
    _once(worker.store, "remove_session", before=_broken_delete)
    with pytest.raises(ConnectionError):
        await worker.orch.end_session(worker.sid, worker.uid)
    assert (await _record(worker)).current_risk == RiskLevel.CRITICAL
    await worker.remove("end")
    record = await _record(worker)
    assert record.current_risk == RiskLevel.CRITICAL and record.safety_flags
    await worker.assert_gone()


@pytest.mark.parametrize("how", ["end", "delete"])
async def test_a_session_whose_removal_failed_can_go_on(how) -> None:
    worker = _Worker()
    await worker.start()
    await _unstored_crisis(worker)
    _once(worker.store, "remove_session", before=_broken_delete)
    with pytest.raises(ConnectionError):
        await worker.remove(how)
    assert (await worker.turn(NORMAL)).success is True
    assert (await worker.other_client.get_session(worker.sid)).current_risk == RiskLevel.CRITICAL
    await worker.remove(how)
    await worker.assert_gone()


async def test_a_crisis_message_during_a_delete_that_fails_is_in_the_record_of_the_retry() -> None:
    worker = _Worker()
    await worker.start()

    async def _message_then_failure() -> None:
        assert (await worker.turn(CRITICAL_TEXT)).risk_level == RiskLevel.CRITICAL
        raise ConnectionError("redis down")
    _once(worker.store, "remove_session", before=_message_then_failure)
    with pytest.raises(ConnectionError):
        await worker.orch.end_session(worker.sid, worker.uid)
    await worker.remove("end")
    assert (await _record(worker)).current_risk == RiskLevel.CRITICAL


async def test_a_second_removal_that_fails_does_not_bring_the_session_back() -> None:
    """Two deletes at once: the first one succeeds, the second one fails afterwards."""
    worker = _Worker()
    await worker.start()
    session = worker.orch._session_manager.get_session(worker.sid)

    async def _second_fails_after_the_first() -> None:
        real = worker.store.remove_session

        async def _fail(*args, **kwargs):
            worker.store.remove_session = real
            await worker.remove("delete")
            raise ConnectionError("redis down")
        worker.store.remove_session = _fail
        with pytest.raises(ConnectionError):
            await worker.remove("delete")
    await _second_fails_after_the_first()
    await worker.orch._persist_session(session)
    await worker.assert_gone()
