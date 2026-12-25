"""MVP-128: the end of a session removes only what it has saved. A turn that is answered while the session row is being
written, here or on another worker, is in the row, and an older end never replaces a later one."""
from __future__ import annotations

import asyncio
import copy
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import fakeredis
import fakeredis.aioredis
import pytest
from fakeredis.aioredis import FakeRedis
from redis.asyncio.client import Pipeline
from structlog.testing import capture_logs

from services.diagnosis_service.src.domain.differential import (
    DifferentialGenerator,
    DifferentialSettings,
)
from services.diagnosis_service.src.domain.models import DiagnosisSessionNotFound, SessionErased, SessionState
from services.diagnosis_service.src.domain.service import DiagnosisService
from services.diagnosis_service.src.domain.symptom_extractor import (
    SymptomExtractor,
    SymptomExtractorSettings,
)
from services.diagnosis_service.src.events import DiagnosisRecordedEvent
from services.diagnosis_service.src.infrastructure.redis_session_repository import (
    DiagnosisSessionStore,
    SessionPersistConflict,
    has_unstored,
)
from services.diagnosis_service.src.schemas import DiagnosisPhase
from services.diagnosis_service.tests.fixtures import InMemoryDiagnosisRepository
from services.diagnosis_service.tests.runtime_fakes import CapturingDispatcher, CapturingPublisher
from solace_clinical.lexicon import load_lexicon
from solace_clinical.phrases import load_phrase_set
from solace_common.enums import CrisisLevel
from solace_common.request_context import get_current_user_id
from solace_security.phi_codec import PHICodec

pytestmark = pytest.mark.asyncio
CRISIS_TEXT = next(p.text for p in load_phrase_set().positive if p.min_level is CrisisLevel.CRITICAL)
SYMPTOMS = "I feel sad and hopeless, I can't sleep and I have no energy"
CALM = "We planted tomatoes and watched a film on Saturday"
PLANNING = "Consider safety planning"


@pytest.fixture(scope="module", autouse=True)
def _lexicon_is_loaded() -> None:
    """As at the start of the service: the load is slow, and must not use up the time of the first turn."""
    load_lexicon()


class _Repository(InMemoryDiagnosisRepository):
    """Runs the next of ``meanwhile`` while a session waits for its transaction, and of ``committed`` right after it.
    Keeps every row that is saved."""

    def __init__(self) -> None:
        super().__init__()
        self.meanwhile, self.committed, self.rows = [], [], []

    async def save_completed_session(self, session, record, **parts):
        if self.meanwhile:
            await self.meanwhile.pop(0)()
        await super().save_completed_session(session, record, **parts)
        self.rows.append(copy.deepcopy(session))
        if self.committed:
            await self.committed.pop(0)()


class _Store(DiagnosisSessionStore):
    """Runs ``before_delete`` or ``after_delete`` once, around the next delete of a stored session."""

    def __init__(self, server) -> None:
        super().__init__(client=FakeRedis(server=server, decode_responses=True), codec=PHICodec(
            active_key_id="test-k1", keys={"test-k1": bytes(range(32))}, search_salt=b"s" * 16, allow_plaintext=False))
        self.before_delete = self.after_delete = None

    async def delete_session(self, *args):
        before, self.before_delete = self.before_delete, None
        if before is not None:
            await before()
        result = await super().delete_session(*args)
        after, self.after_delete = self.after_delete, None
        if after is not None:
            await after()
        return result


def _svc(repo, server, **parts) -> DiagnosisService:
    return DiagnosisService(
        symptom_extractor=SymptomExtractor(SymptomExtractorSettings()),
        differential_generator=DifferentialGenerator(DifferentialSettings()), repository=repo,
        session_store=None if server is None else _Store(server), **{"event_publisher": CapturingPublisher().publish,
                                                                     **parts})


async def _assess(svc, uid, sid, message):
    return await asyncio.wait_for(
        svc.assess(user_id=uid, session_id=sid, message=message, conversation_history=[], existing_symptoms=[],
                   current_phase=DiagnosisPhase.RAPPORT, current_differential=None, user_context={}), 10)


async def _workers(workers: str, **parts):
    """The worker that ends the session, the one that takes the turn, their repository, the user and the session."""
    repo, server = _Repository(), None if workers == "no-store" else fakeredis.FakeServer()
    here = _svc(repo, server, **parts)
    there = _svc(repo, server) if workers == "two" else here
    await here.initialize()
    await there.initialize()
    uid = uuid4()
    sid = (await here.start_session(uid, "assessment", {}, None)).session_id
    await _assess(here, uid, sid, SYMPTOMS)
    return here, there, repo, uid, sid


async def _nothing_left(svc, sid) -> bool:
    store = svc._session_store
    return svc._active_sessions == {} and not svc._deleting and (
        store is None or await store._client.keys("*session:*") == await store._client.keys("*user_sessions:*") == [])


def _texts(row) -> list[str]:
    return [m["content"] for m in row.messages if m["role"] == "user"]


each_setup = pytest.mark.parametrize("workers", ["no-store", "one", "two"])


# --- 1. a turn during the end -------------------------------------------------------------------------------


@each_setup
async def test_mvp_128_a_crisis_turn_during_the_save_is_in_the_row(workers) -> None:
    dispatcher, publisher = CapturingDispatcher(), CapturingPublisher()
    here, there, repo, uid, sid = await _workers(workers, event_dispatcher=dispatcher, event_publisher=publisher.publish)
    turns = []

    async def _crisis() -> None:
        turns.append(await _assess(there, uid, sid, CRISIS_TEXT))

    repo.meanwhile = [_crisis]
    end = await here.end_session(uid, sid, True)
    [turn], row, [record] = turns, await repo.get_session(sid), await repo.list_user_records(uid)
    assert turn.risk_level is CrisisLevel.CRITICAL and turn.degraded == [] and turn.safety_flags
    assert _texts(row) == [SYMPTOMS, CRISIS_TEXT] and row.phase is DiagnosisPhase.CRISIS
    assert set(turn.safety_flags) <= set(row.safety_flags)
    # The answer, the record and the history say what the row says.
    assert end.recommendations == row.recommendations == record.recommendations and end.recommendations[0] == PLANNING
    assert (end.messages_exchanged, end.summary) == (len(row.messages), row.summary)
    assert [h["phase"] for h in here._user_history[uid]] == ["crisis"]
    assert await _nothing_left(here, sid)
    # The event was captured with each of the two rows; it is one event for its consumers and for this process.
    completed = [e for e in publisher.events if e.event_type == "diagnosis.completed"]
    assert len({e.metadata.event_id for e in completed}) == 1 and {e.assessment_id for e in completed} == {record.id}
    assert len([e for e in dispatcher.events if isinstance(e, DiagnosisRecordedEvent)]) == 1


@each_setup
async def test_mvp_128_a_quiet_end_saves_once(workers) -> None:
    here, _, repo, uid, sid = await _workers(workers)
    before = datetime.now(UTC)
    assert (await here.end_session(uid, sid, True)).messages_exchanged == 2
    assert len(repo.rows) == 1 and await _nothing_left(here, sid)
    assert before <= repo.rows[0].ended_at <= datetime.now(UTC)


async def test_mvp_128_a_look_at_the_session_during_the_save_does_not_repeat_the_end() -> None:
    here, _, repo, uid, sid = await _workers("one")

    async def _look() -> None:
        assert (await here.get_session_state(sid, uid))["degraded"] == []

    repo.meanwhile = [_look]
    await here.end_session(uid, sid, True)
    assert len(repo.rows) == 1 and await _nothing_left(here, sid)


async def test_mvp_128_a_turn_that_is_stored_after_the_commit_is_in_the_row() -> None:
    """The other worker writes to Redis when this one has already taken the session out of its memory."""
    here, there, repo, uid, sid = await _workers("two")
    turns = []

    async def _crisis() -> None:
        turns.append(await _assess(there, uid, sid, CRISIS_TEXT))

    here._session_store.before_delete = _crisis
    end = await here.end_session(uid, sid, True)
    row = await repo.get_session(sid)
    assert turns[0].degraded == [] and set(turns[0].safety_flags) <= set(row.safety_flags)
    assert _texts(row) == [SYMPTOMS, CRISIS_TEXT] and end.messages_exchanged == 4 and await _nothing_left(here, sid)


async def test_mvp_128_a_turn_that_only_this_worker_has_stays_in_the_row_when_the_end_is_repeated() -> None:
    here, there, repo, uid, sid = await _workers("two")
    store = here._session_store
    good, store.save_session_cas_merge = store.save_session_cas_merge, None  # any use fails
    assert (await _assess(here, uid, sid, f"{CALM} here")).degraded == ["session_persist_failed"]

    async def _turn() -> None:
        store.save_session_cas_merge = good  # until now the end could not store the turn either
        assert (await _assess(there, uid, sid, f"{CALM} there")).degraded == []

    store.before_delete = _turn
    assert (await here.end_session(uid, sid, True)).messages_exchanged == 6
    assert _texts(await repo.get_session(sid)) == [SYMPTOMS, f"{CALM} there", f"{CALM} here"]
    assert await _nothing_left(here, sid)


async def test_mvp_128_a_turn_that_changed_the_session_and_is_being_stored_does_not_outlive_the_end() -> None:
    """The snapshot has the turn already, but the stored copy is replaced after it was taken."""
    here, _, repo, uid, sid = await _workers("one")
    store, writes, go = here._session_store, asyncio.Event(), asyncio.Event()
    save = store.try_save_session

    async def _slow(session):
        store.try_save_session = save  # only the write of the turn waits
        writes.set()
        await go.wait()
        return await save(session)

    store.try_save_session = _slow
    turn = asyncio.create_task(_assess(here, uid, sid, CRISIS_TEXT))
    await asyncio.wait_for(writes.wait(), 5)

    async def _stored() -> None:
        go.set()
        assert (await turn).degraded == []

    store.before_delete = _stored
    end = await here.end_session(uid, sid, True)
    row = await repo.get_session(sid)
    assert _texts(row) == [SYMPTOMS, CRISIS_TEXT] and end.messages_exchanged == 4 and row.safety_flags
    assert await _nothing_left(here, sid)


@pytest.mark.parametrize("message", [CALM, CRISIS_TEXT], ids=["ordinary", "crisis"])
async def test_mvp_128_a_turn_that_is_stored_after_the_end_elsewhere_says_that_it_is_not(message) -> None:
    """The other worker has read the session before the end and writes after it. The row does not have the turn, so the
    answer may not be a clean one, and the turn brings no session back that nobody would end again."""
    here, there, repo, uid, sid = await _workers("two")
    store = there._session_store
    save = store.try_save_session

    async def _after_the_end(session):
        store.try_save_session = save
        assert (await here.end_session(uid, sid, True)).messages_exchanged == 2
        return await save(session)

    store.try_save_session = _after_the_end
    turn = await _assess(there, uid, sid, message)
    assert turn.degraded == ["session_persist_failed"] and bool(turn.safety_flags) is (message == CRISIS_TEXT)
    assert _texts(await repo.get_session(sid)) == [SYMPTOMS]
    with pytest.raises(DiagnosisSessionNotFound):  # the caller then starts a session, with its own crisis watch
        await _assess(there, uid, sid, message)
    assert await _nothing_left(there, sid)


@pytest.mark.parametrize("unstored", [False, True])
async def test_mvp_128_a_session_that_ended_elsewhere_takes_no_turn_here(unstored) -> None:
    publisher = CapturingPublisher()
    here, there, repo, uid, sid = await _workers("two", event_publisher=publisher.publish)
    if unstored:
        store = here._session_store
        good, store.save_session_cas_merge = store.save_session_cas_merge, None  # any use fails
        await _assess(here, uid, sid, CALM)
        store.save_session_cas_merge = good
    await _assess(there, uid, sid, f"{CALM} there")
    await there.end_session(uid, sid, True)
    with capture_logs() as logs, pytest.raises(DiagnosisSessionNotFound):
        await _assess(here, uid, sid, CRISIS_TEXT)
    assert [e.event_type for e in publisher.events] == ["safety.crisis.detected"]  # the page does not need a session
    assert await _nothing_left(here, sid) and _texts(await repo.get_session(sid)) == [SYMPTOMS, f"{CALM} there"]
    assert [e["unstored_messages"] for e in logs if e["event"] == "session_ended_elsewhere"] == [2 if unstored else 0]


# --- 2. several ends ----------------------------------------------------------------------------------------


@each_setup
async def test_mvp_128_an_older_end_does_not_replace_a_later_one(workers) -> None:
    here, there, repo, uid, sid = await _workers(workers)

    async def _crisis_and_end() -> None:
        assert (await _assess(there, uid, sid, CRISIS_TEXT)).degraded == []
        await there.end_session(uid, sid, True)

    repo.meanwhile = [_crisis_and_end]
    with pytest.raises(DiagnosisSessionNotFound):  # as for any session that has ended
        await here.end_session(uid, sid, True)
    [record], row = await repo.list_user_records(uid), await repo.get_session(sid)
    assert _texts(row) == [SYMPTOMS, CRISIS_TEXT] and row.safety_flags and record.recommendations[0] == PLANNING
    assert len(repo.rows) == 1 and here._active_sessions == there._active_sessions == {}


@each_setup
async def test_mvp_128_a_turn_between_a_later_end_and_its_removal_is_in_the_row(workers) -> None:
    """The older end finds the later one stored, but the session is still there, and has one more turn."""
    here, there, repo, uid, sid = await _workers(workers)
    committed, go, later = asyncio.Event(), asyncio.Event(), []

    async def _hold() -> None:
        committed.set()
        await go.wait()

    async def _end_and_turn() -> None:
        repo.committed = [_hold]
        later.append(asyncio.create_task(there.end_session(uid, sid, True)))
        await asyncio.wait_for(committed.wait(), 5)
        assert (await _assess(there, uid, sid, CRISIS_TEXT)).degraded == []

    repo.meanwhile = [_end_and_turn]
    assert (await here.end_session(uid, sid, True)).messages_exchanged == 4
    go.set()
    await asyncio.gather(*later, return_exceptions=True)
    row = await repo.get_session(sid)
    assert _texts(row) == [SYMPTOMS, CRISIS_TEXT] and row.safety_flags
    assert here._active_sessions == there._active_sessions == {} and await _nothing_left(here, sid)


@pytest.mark.parametrize("redis_is_empty", [False, True])
async def test_mvp_128_a_worker_with_an_old_copy_does_not_end_the_session_a_second_time(redis_is_empty) -> None:
    """Its copy lacks the last turns, and the store no longer has the session. What it could not store is logged."""
    here, there, repo, uid, sid = await _workers("two")
    store = here._session_store
    good, store.save_session_cas_merge = store.save_session_cas_merge, None  # any use fails
    assert (await _assess(here, uid, sid, CALM)).degraded == ["session_persist_failed"]
    store.save_session_cas_merge = good
    await _assess(there, uid, sid, CRISIS_TEXT)
    await there.end_session(uid, sid, True)
    before = copy.deepcopy(await repo.get_session(sid))
    if redis_is_empty:  # it has also lost the mark of the end: only the stored row can tell
        await store._client.flushall()
    with capture_logs() as logs, pytest.raises(DiagnosisSessionNotFound):
        await here.end_session(uid, sid, True)
    assert await repo.get_session(sid) == before and _texts(before) == [SYMPTOMS, CRISIS_TEXT]
    assert ("warning", 2) in [(e["log_level"], e.get("unstored_messages")) for e in logs]
    assert await _nothing_left(here, sid) and here._user_history == {}


async def test_mvp_128_a_session_that_redis_has_lost_is_saved_as_of_its_last_write() -> None:
    here, _, repo, uid, sid = await _workers("one")
    await here._session_store.delete_session(sid)
    written = here._active_sessions[sid].updated_at
    assert (await here.end_session(uid, sid, True)).messages_exchanged == 2
    assert (await repo.get_session(sid)).ended_at == written and await _nothing_left(here, sid)


async def test_mvp_128_a_session_that_was_never_stored_ends_when_it_ends() -> None:
    here, _, repo, uid, _ = await _workers("one")
    store = here._session_store
    good, store.save_session_cas_merge = store.save_session_cas_merge, None  # any use fails
    sid = (await here.start_session(uid, "assessment", {}, None)).session_id
    store.save_session_cas_merge = good
    before = datetime.now(UTC)
    await here.end_session(uid, sid, True)
    assert (await repo.get_session(sid)).ended_at >= before


@each_setup
async def test_mvp_128_two_ends_at_once_both_say_what_the_row_says(workers) -> None:
    here, there, repo, uid, sid = await _workers(workers)
    both = asyncio.Barrier(2)
    repo.meanwhile = [both.wait, both.wait]
    first, second = await asyncio.wait_for(asyncio.gather(
        here.end_session(uid, sid, True), there.end_session(uid, sid, True), return_exceptions=True), 10)
    ends = [end for end in (first, second) if not isinstance(end, DiagnosisSessionNotFound)]
    row = await repo.get_session(sid)
    assert ends and all((e.messages_exchanged, e.summary) == (2, row.summary) for e in ends)
    assert await _nothing_left(here, sid)


# The mark of an end is gone: its time has passed, or Redis has lost everything. Only the stored row can tell.
each_lost_mark = pytest.mark.parametrize("lost", ["*ended:*", "*"], ids=["mark-expired", "redis-is-empty"])


async def _lose(store, pattern: str = "*") -> None:
    keys = await store._client.keys(pattern)
    assert keys
    await store._client.delete(*keys)


@each_lost_mark
@pytest.mark.parametrize("message", [CALM, CRISIS_TEXT], ids=["ordinary", "crisis"])
async def test_mvp_128_an_old_copy_takes_no_turn_after_the_mark_of_the_end_is_lost(lost, message) -> None:
    publisher = CapturingPublisher()
    here, there, repo, uid, sid = await _workers("two", event_publisher=publisher.publish)
    await _assess(there, uid, sid, CRISIS_TEXT)
    await there.end_session(uid, sid, True)
    before = copy.deepcopy(await repo.get_session(sid))
    await _lose(here._session_store, lost)
    with capture_logs() as logs, pytest.raises(DiagnosisSessionNotFound):
        await _assess(here, uid, sid, message)
    assert [e["log_level"] for e in logs if e["event"] == "session_ended_elsewhere"] == ["warning"]
    with pytest.raises(DiagnosisSessionNotFound):
        await here.end_session(uid, sid, True)
    assert await repo.get_session(sid) == before and before.safety_flags and before.phase is DiagnosisPhase.CRISIS
    assert len(publisher.events) == (message == CRISIS_TEXT)  # the page does not need a session
    assert await _nothing_left(here, sid)


async def test_mvp_128_a_turn_under_way_does_not_store_an_ended_session_again_when_redis_is_empty() -> None:
    """The turn has read the session before the end. When it writes, neither the session nor the mark is there."""
    here, there, repo, uid, sid = await _workers("two")
    store = there._session_store
    save = store.try_save_session

    async def _after_the_end(session):
        store.try_save_session = save
        await _assess(here, uid, sid, CRISIS_TEXT)
        await here.end_session(uid, sid, True)
        await _lose(store)
        return await save(session)

    store.try_save_session = _after_the_end
    assert (await _assess(there, uid, sid, CALM)).degraded == ["session_persist_failed"]
    for call in (_assess(there, uid, sid, CALM), there.end_session(uid, sid, True)):
        with pytest.raises(DiagnosisSessionNotFound):
            await call
    row = await repo.get_session(sid)
    assert _texts(row) == [SYMPTOMS, CRISIS_TEXT] and row.safety_flags and await _nothing_left(there, sid)


async def test_mvp_128_a_write_that_the_mark_refused_is_refused_when_the_mark_is_lost() -> None:
    """The end comes when the lost session is about to be created again. The refused copy is still a copy of a stored
    session, and not one that was never stored."""
    here, there, repo, uid, sid = await _workers("two")
    store = there._session_store
    save, ends = store.try_save_session, []

    async def _ended_before_the_second_try(session):
        if not session.write_id and not ends:
            ends.append(await _assess(here, uid, sid, CRISIS_TEXT))
            await here.end_session(uid, sid, True)
        return await save(session)

    assert (await _assess(there, uid, sid, f"{CALM} there")).degraded == []
    await here.get_session_state(sid)  # its copy has that turn too
    store.try_save_session = _ended_before_the_second_try
    await _lose(store)
    assert (await _assess(there, uid, sid, CALM)).degraded == ["session_persist_failed"] and ends
    assert there._active_sessions[sid].write_id
    await _lose(store)
    with pytest.raises(DiagnosisSessionNotFound):
        await there.end_session(uid, sid, True)
    assert _texts(await repo.get_session(sid)) == [SYMPTOMS, f"{CALM} there", CRISIS_TEXT]


async def test_mvp_128_while_the_row_cannot_be_read_an_old_copy_is_not_stored_again() -> None:
    here, there, repo, uid, sid = await _workers("two")
    await _assess(there, uid, sid, CRISIS_TEXT)
    await there.end_session(uid, sid, True)
    await _lose(here._session_store)
    good, repo.get_session_end = repo.get_session_end, None  # any use fails
    for message in (CALM, CRISIS_TEXT):
        turn = await _assess(here, uid, sid, message)
        assert turn.degraded == ["session_store_unavailable", "session_persist_failed"]
    with pytest.raises(TypeError):
        await here.end_session(uid, sid, True)
    assert await here._session_store._client.keys("*") == []
    repo.get_session_end = good
    with pytest.raises(DiagnosisSessionNotFound):
        await _assess(here, uid, sid, CALM)
    assert _texts(await repo.get_session(sid)) == [SYMPTOMS, CRISIS_TEXT]


async def test_mvp_128_the_row_is_read_as_the_user_of_the_session_and_only_if_the_store_lost_it() -> None:
    here, _, repo, uid, sid = await _workers("one")
    looks, look = [], repo.get_session_end

    async def _look(session_id):
        looks.append((session_id, get_current_user_id()))
        return await look(session_id)

    repo.get_session_end = _look
    assert (await _assess(here, uid, sid, CALM)).degraded == [] and looks == []
    await _lose(here._session_store)
    assert (await _assess(here, uid, sid, CALM)).degraded == []  # it was only lost: it goes on, and is stored again
    assert looks and set(looks) == {(sid, str(uid))}
    looks.clear()
    assert (await here.end_session(uid, sid, True)).messages_exchanged == 6 and looks == []


@pytest.mark.parametrize("written", [True, False], ids=["written", "only-read"])
async def test_mvp_128_a_turn_after_an_end_that_could_not_delete_is_not_lost_with_redis(written) -> None:
    """The row is older than this copy, so the session goes on: the copy has all that the row has, and more."""
    here, there, repo, uid, sid = await _workers("two")
    store = there._session_store
    good, store.delete_session = store.delete_session, None  # any use fails
    await there.end_session(uid, sid, True)
    store.delete_session = good
    if not written:
        here._session_store.try_save_session = None  # any use fails
    assert (await _assess(here, uid, sid, CRISIS_TEXT)).degraded == ([] if written else ["session_persist_failed"])
    await _lose(store)
    assert (await here.end_session(uid, sid, True)).messages_exchanged == 4
    row = await repo.get_session(sid)
    assert _texts(row) == [SYMPTOMS, CRISIS_TEXT] and row.safety_flags


async def test_mvp_128_without_a_repository_a_lost_session_goes_on() -> None:
    here, _, _, uid, sid = await _workers("one")
    here._repository = None
    await _lose(here._session_store)
    assert (await _assess(here, uid, sid, CALM)).degraded == []
    assert (await here._session_store.get_session(sid)).messages_total == 4


async def test_mvp_128_a_slow_read_does_not_make_a_copy_older() -> None:
    """Another request of this worker asked the store later, and was answered first."""
    here, _, _, _, sid = await _workers("one")
    session = here._active_sessions[sid]
    session.updated_at = later = datetime.now(UTC) + timedelta(seconds=5)
    assert await here._load_session(sid) is session and session.updated_at == later


async def test_mvp_128_an_end_and_a_turn_elsewhere_during_the_read_are_in_the_row() -> None:
    """The store has answered, but the answer is old when it arrives. The end is as of the question."""
    here, there, repo, uid, sid = await _workers("two")
    store = here._session_store
    read = store.get_session

    async def _slow(session_id):
        store.get_session = read
        answer = await read(session_id)
        assert (await _assess(there, uid, sid, CRISIS_TEXT)).degraded == []
        await there.end_session(uid, sid, True)
        return answer

    store.get_session = _slow
    with pytest.raises(DiagnosisSessionNotFound):
        await here.end_session(uid, sid, True)
    row = await repo.get_session(sid)
    assert _texts(row) == [SYMPTOMS, CRISIS_TEXT] and row.safety_flags and await _nothing_left(here, sid)


@pytest.mark.parametrize("stored", [True, False], ids=["stored-before", "never-stored"])
async def test_mvp_128_an_end_is_not_refused_by_its_own_first_save(stored) -> None:
    """A crisis turn during the save cannot be stored, and Redis comes back empty: only this process has the turn."""
    here, _, repo, uid, sid = await _workers("one")
    store = here._session_store
    good = store.save_session_cas_merge
    if not stored:
        store.save_session_cas_merge = None  # any use fails
        sid = (await here.start_session(uid, "assessment", {}, None)).session_id
        assert (await _assess(here, uid, sid, SYMPTOMS)).degraded == ["session_persist_failed"]

    async def _crisis() -> None:
        store.save_session_cas_merge = None
        turn = await _assess(here, uid, sid, CRISIS_TEXT)
        assert turn.degraded == ["session_persist_failed"] and turn.safety_flags
        store.save_session_cas_merge = good
        await _lose(store)

    repo.meanwhile = [_crisis]
    end = await here.end_session(uid, sid, True)
    row = await repo.get_session(sid)
    assert _texts(row) == [SYMPTOMS, CRISIS_TEXT] and row.safety_flags and row.phase is DiagnosisPhase.CRISIS
    assert end.messages_exchanged == 4 and end.recommendations == row.recommendations and PLANNING in row.recommendations
    assert repo.rows[0].ended_at <= repo.rows[1].ended_at and sid not in here._active_sessions
    assert await store.get_session(sid) is None


@pytest.mark.parametrize("then", ["turn", "end"])
async def test_mvp_128_a_session_whose_end_gave_up_is_not_refused_by_the_rows_of_that_end(then) -> None:
    """As above, but the rows are those of an earlier call: the session is still open, and Redis loses it."""
    here, _, repo, uid, sid = await _workers("one")
    store = here._session_store
    good, sent = store.save_session_cas_merge, []

    async def _turn() -> None:
        sent.append(f"{CALM} {len(sent)}")
        assert (await _assess(here, uid, sid, sent[-1])).degraded == ["session_persist_failed"]

    store.save_session_cas_merge, repo.meanwhile = None, [_turn] * 50  # any use fails
    with pytest.raises(SessionPersistConflict):
        await asyncio.wait_for(here.end_session(uid, sid, True), 30)
    store.save_session_cas_merge, repo.meanwhile = good, []
    await _lose(store)
    if then == "turn":
        assert (await _assess(here, uid, sid, CRISIS_TEXT)).degraded == []
        sent.append(CRISIS_TEXT)
    await here.end_session(uid, sid, True)
    assert _texts(await repo.get_session(sid)) == [SYMPTOMS, *sent] and await _nothing_left(here, sid)


async def _keep_a_crisis_to_itself(worker, uid, sid, how: str) -> None:
    """A crisis turn that only the memory of ``worker`` has: Redis did not take it, or came back without it."""
    store = worker._session_store
    await worker.get_session_state(sid, uid)
    if how == "redis-went-back":
        older = await store._client.get(store._session_key(sid))
        assert (await _assess(worker, uid, sid, CRISIS_TEXT)).degraded == []
        await store._client.set(store._session_key(sid), older)
        return
    save, read = store.save_session_cas_merge, store.get_session
    store.save_session_cas_merge = None  # any use fails
    if how != "not-stored":
        store.get_session = None
    if how == "kept-until-read":
        worker._active_sessions.clear()
    turn = await _assess(worker, uid, sid, CRISIS_TEXT)
    assert "session_persist_failed" in turn.degraded and turn.safety_flags
    store.save_session_cas_merge, store.get_session = save, read


@pytest.mark.parametrize("how, redis_is_empty", [
    ("not-stored", False), ("not-read", False), ("kept-until-read", False), ("redis-went-back", False),
    ("not-stored", True), ("not-read", True)])
async def test_mvp_128_an_end_elsewhere_does_not_replace_a_row_with_a_turn_that_redis_never_got(
        how, redis_is_empty) -> None:
    """The caller repeats the end, and the second one reaches a worker that knows the session from Redis only. It reads
    it while the first end waits for its transaction, and commits after it."""
    here, there, repo, uid, sid = await _workers("two")
    await _keep_a_crisis_to_itself(there, uid, sid, how)
    await here.get_session_state(sid, uid)  # a later read than the last one of the other worker
    if redis_is_empty:
        await _lose(here._session_store)
    committed, second = asyncio.Event(), []

    async def _second_end() -> None:
        waits = asyncio.Event()

        async def _wait() -> None:
            waits.set()
            await committed.wait()

        async def _committed() -> None:
            committed.set()

        repo.meanwhile, repo.committed = [_wait], [_committed]
        second.append(asyncio.create_task(here.end_session(uid, sid, True)))
        await asyncio.wait_for(waits.wait(), 5)

    repo.meanwhile = [_second_end]
    first = await asyncio.wait_for(there.end_session(uid, sid, True), 10)
    [last] = await asyncio.wait_for(asyncio.gather(*second, return_exceptions=True), 10)
    row = await repo.get_session(sid)
    assert row.safety_flags and row.phase is DiagnosisPhase.CRISIS and row.recommendations[0] == PLANNING
    assert _texts(row) == ([SYMPTOMS] if how == "kept-until-read" else [SYMPTOMS, CRISIS_TEXT])
    for end in (first, last):
        assert isinstance(end, DiagnosisSessionNotFound) or (
            end.messages_exchanged == len(row.messages) and end.recommendations[0] == PLANNING)
    assert await _nothing_left(there, sid) and here._active_sessions == {}


@pytest.mark.parametrize("how", ["not-stored", "not-read", "kept-until-read", "redis-went-back"])
async def test_mvp_128_a_copy_read_during_an_end_does_not_replace_its_row_when_the_mark_is_lost(how) -> None:
    here, there, repo, uid, sid = await _workers("two")
    await _keep_a_crisis_to_itself(there, uid, sid, how)

    async def _look() -> None:
        assert (await here.get_session_state(sid, uid))["degraded"] == []

    repo.meanwhile = [_look]
    await there.end_session(uid, sid, True)
    before = copy.deepcopy(await repo.get_session(sid))
    assert before.safety_flags and before.phase is DiagnosisPhase.CRISIS
    await _lose(here._session_store)
    # The copy has all that the row has, so the session may go on.
    assert (await _assess(here, uid, sid, CALM)).phase is DiagnosisPhase.CRISIS
    await here.end_session(uid, sid, True)
    row = await repo.get_session(sid)
    assert _texts(row) == [*_texts(before), CALM] and set(before.safety_flags) <= set(row.safety_flags)
    assert row.phase is DiagnosisPhase.CRISIS and row.recommendations[0] == PLANNING


async def test_mvp_128_a_copy_read_while_an_end_writes_its_turn_is_older_than_the_row(monkeypatch) -> None:
    """The other worker asks after the moment of the write, but before Redis has it."""
    here, there, repo, uid, sid = await _workers("two")
    await _keep_a_crisis_to_itself(there, uid, sid, "not-stored")
    execute, looks = Pipeline.execute, []

    async def _execute(pipe, *args, **kwargs):
        if not looks:
            looks.append(await here.get_session_state(sid, uid))
        return await execute(pipe, *args, **kwargs)

    monkeypatch.setattr(Pipeline, "execute", _execute)
    await there.end_session(uid, sid, True)
    assert looks and _texts(here._active_sessions[sid]) == [SYMPTOMS]
    before = copy.deepcopy(await repo.get_session(sid))
    await _lose(here._session_store)
    with pytest.raises(DiagnosisSessionNotFound):
        await here.end_session(uid, sid, True)
    assert await repo.get_session(sid) == before and _texts(before) == [SYMPTOMS, CRISIS_TEXT]


async def test_mvp_128_a_turn_that_comes_while_an_end_writes_is_written_too(monkeypatch) -> None:
    """Redis takes neither turn from the turn itself. What waits for the transaction is what Redis has."""
    here, _, repo, uid, sid = await _workers("one")
    await _keep_a_crisis_to_itself(here, uid, sid, "not-stored")
    execute, turns, stored = Pipeline.execute, [], []
    store = here._session_store

    async def _execute(pipe, *args, **kwargs):
        if not turns:
            turns.append(CALM)
            save, store.save_session_cas_merge = store.save_session_cas_merge, None  # any use fails
            assert (await _assess(here, uid, sid, CALM)).degraded == ["session_persist_failed"]
            store.save_session_cas_merge = save
        return await execute(pipe, *args, **kwargs)

    async def _what_redis_has() -> None:
        stored.append(_texts(await store.get_session(sid)))

    monkeypatch.setattr(Pipeline, "execute", _execute)
    repo.meanwhile = [_what_redis_has]
    assert (await here.end_session(uid, sid, True)).messages_exchanged == 6
    assert stored == [[SYMPTOMS, CRISIS_TEXT, CALM]] and len(repo.rows) == 1
    assert _texts(repo.rows[0]) == stored[0] and await _nothing_left(here, sid)


async def test_mvp_128_an_end_whose_turn_redis_still_refuses_saves_it_all_the_same() -> None:
    here, _, repo, uid, sid = await _workers("one")
    await _keep_a_crisis_to_itself(here, uid, sid, "not-stored")
    here._session_store.try_save_session = None  # any use fails
    assert (await here.end_session(uid, sid, True)).messages_exchanged == 4
    row = await repo.get_session(sid)
    assert _texts(row) == [SYMPTOMS, CRISIS_TEXT] and row.safety_flags and len(repo.rows) == 1
    assert await _nothing_left(here, sid)


@pytest.mark.parametrize("redis_takes_it", [True, False])
async def test_mvp_128_an_erasure_while_an_end_writes_its_turn_leaves_nothing(redis_takes_it) -> None:
    """The end does not save the copy that it still holds: its user has been told that everything is gone."""
    publisher = CapturingPublisher()
    here, _, repo, uid, sid = await _workers("one", event_publisher=publisher.publish)
    await _keep_a_crisis_to_itself(here, uid, sid, "not-stored")
    sent, save, erased = len(publisher.events), here._session_store.try_save_session, []

    async def _erase(session):
        if not erased:
            await here.delete_user_data(uid)
            erased.append(await repo.get_session(sid))
        if not redis_takes_it:
            raise ConnectionError
        return await save(session)

    here._session_store.try_save_session = _erase
    with pytest.raises(DiagnosisSessionNotFound):
        await here.end_session(uid, sid, True)
    assert erased == [None] and repo.rows == [] and await repo.get_session(sid) is None
    assert uid not in here._user_history and len(publisher.events) == sent and await _nothing_left(here, sid)


@pytest.mark.parametrize("copy_is", ["written", "read", "adopted", "merged"])
async def test_mvp_128_an_end_writes_nothing_that_redis_has(copy_is) -> None:
    """Two ends at once would else change the session for each other, again and again."""
    here, there, repo, uid, sid = await _workers("two")
    if copy_is == "merged":
        await _keep_a_crisis_to_itself(here, uid, sid, "not-stored")
    if copy_is != "written":
        await _assess(there, uid, sid, CRISIS_TEXT)
    if copy_is == "read":
        here._active_sessions.clear()
    if copy_is == "merged":
        assert (await _assess(here, uid, sid, CALM)).degraded == []
    writes, save = [], here._session_store.try_save_session

    async def _save(session):
        writes.append(session.session_id)
        return await save(session)

    here._session_store.try_save_session = _save
    await here.end_session(uid, sid, True)
    assert writes == [] and len(repo.rows) == 1 and await _nothing_left(here, sid)


# --- 2b. a copy that leaves the memory while another request reads the session ------------------------------


@pytest.mark.parametrize("message", [CALM, CRISIS_TEXT], ids=["ordinary", "crisis"])
@pytest.mark.parametrize("by", ["a-third-request", "an-erasure"])
async def test_mvp_128_an_ended_copy_that_another_request_drops_is_no_error(by, message) -> None:
    """This worker has no copy at first. A second request reads one while the first waits, the session ends elsewhere,
    and the copy is dropped while the first request asks about the end."""
    publisher = CapturingPublisher()
    here, there, repo, uid, sid = await _workers("two", event_publisher=publisher.publish)
    here._active_sessions.clear()
    store, go, others = here._session_store, asyncio.Event(), []
    read, has_ended, erase = store.get_session, store.has_ended, store.delete_user_data

    async def _slow_read(session_id):
        store.get_session = read
        assert (await here.get_session_state(sid, uid))["degraded"] == []
        await there.end_session(uid, sid, True)
        return await read(session_id)

    async def _slow_answer(session_id):
        store.has_ended = has_ended
        answer = await has_ended(session_id)
        if by == "a-third-request":
            with pytest.raises(DiagnosisSessionNotFound):
                await here.get_session_state(sid, uid)
        else:
            others.append(asyncio.create_task(here.delete_user_data(uid)))
            await asyncio.wait_for(erasing.wait(), 5)
        return answer

    erasing = asyncio.Event()

    async def _slow_erasure(user_id):
        erasing.set()
        await go.wait()
        return await erase(user_id)

    store.get_session, store.has_ended, store.delete_user_data = _slow_read, _slow_answer, _slow_erasure
    with pytest.raises(DiagnosisSessionNotFound):
        await _assess(here, uid, sid, message)
    go.set()
    await asyncio.gather(*others)
    assert len(publisher.events) == (message == CRISIS_TEXT)  # the page does not need a session
    assert await _nothing_left(here, sid) and len(repo.rows) == 1


async def test_mvp_128_an_old_answer_does_not_bring_back_a_copy_that_was_dropped_meanwhile() -> None:
    """As above, but the store has answered the first request before the end."""
    here, there, repo, uid, sid = await _workers("two")
    here._active_sessions.clear()
    store = here._session_store
    read = store.get_session

    async def _slow_read(session_id):
        store.get_session = read
        answer = await read(session_id)
        assert (await here.get_session_state(sid, uid))["degraded"] == []
        await there.end_session(uid, sid, True)
        with pytest.raises(DiagnosisSessionNotFound):
            await here.get_session_state(sid, uid)
        return answer

    store.get_session = _slow_read
    with pytest.raises(DiagnosisSessionNotFound):
        await _assess(here, uid, sid, CALM)
    assert await _nothing_left(here, sid) and _texts(await repo.get_session(sid)) == [SYMPTOMS]


# --- 3. no end in sight -------------------------------------------------------------------------------------


@each_setup
async def test_mvp_128_an_end_that_never_catches_up_fails_and_loses_nothing(workers) -> None:
    here, there, repo, uid, sid = await _workers(workers)
    sent = []

    async def _turn() -> None:
        sent.append(f"{CALM} {len(sent)}")
        assert (await _assess(there, uid, sid, sent[-1])).degraded == []

    repo.meanwhile = [_turn] * 50
    with pytest.raises(SessionPersistConflict):
        await asyncio.wait_for(here.end_session(uid, sid, True), 30)
    assert 1 < len(sent) < 10
    repo.meanwhile = []
    assert (await _assess(there, uid, sid, CALM)).degraded == []  # the session is still there
    end = await here.end_session(uid, sid, True)
    assert _texts(await repo.get_session(sid)) == [SYMPTOMS, *sent, CALM] and end.messages_exchanged == 2 * len(sent) + 4
    assert len(here._user_history[uid]) == 1 and await _nothing_left(here, sid)


async def test_mvp_128_after_an_end_that_gave_up_the_session_can_be_stored_again() -> None:
    """Each delete finds a newer stored copy. The session then goes on, also when Redis loses it."""
    here, there, _, uid, sid = await _workers("two")
    store, delete = here._session_store, DiagnosisSessionStore.delete_session

    async def _delete(session_id, saved=None):
        await _assess(there, uid, sid, CALM)
        return await delete(store, session_id, saved)

    store.delete_session = _delete
    with pytest.raises(SessionPersistConflict):
        await asyncio.wait_for(here.end_session(uid, sid, True), 30)
    await delete(store, sid)  # Redis lost it
    assert (await _assess(here, uid, sid, CALM)).degraded == []
    assert (await store.get_session(sid)).messages_total > 2


async def test_mvp_128_an_erasure_during_the_end_is_not_undone() -> None:
    """The delete finds a newer stored copy, and the user is erased before the end can go on."""
    here, there, repo, uid, sid = await _workers("two")
    held = here._active_sessions[sid]  # by a turn that is still under way

    async def _turn() -> None:
        await _assess(there, uid, sid, CALM)

    async def _erase() -> None:
        await here.delete_user_data(uid)

    here._session_store.before_delete, here._session_store.after_delete = _turn, _erase
    with pytest.raises(DiagnosisSessionNotFound):
        await here.end_session(uid, sid, True)
    with pytest.raises(SessionErased):  # WS-16.13: the marker of the erasure, and no conflict
        await here._session_store.save_session_cas_merge(held)
    assert await _nothing_left(here, sid) and await repo.get_session(sid) is None
    assert await repo.list_user_records(uid) == [] and here._user_history == {}


# --- 4. the store -------------------------------------------------------------------------------------------


async def _stored() -> tuple[_Store, SessionState]:
    store, session = _Store(fakeredis.FakeServer()), SessionState(user_id=uuid4())
    await store.save_session_cas_merge(session)
    return store, session


async def test_mvp_128_the_store_deletes_the_write_that_was_saved() -> None:
    store, session = await _stored()
    assert await store.delete_session(session.session_id, session) is True
    assert await store._client.keys("*session:*") == await store._client.keys("*user_sessions:*") == []
    assert await store.delete_session(session.session_id, session) is True  # there is nothing that could be lost


@pytest.mark.parametrize("same_version", [False, True])
async def test_mvp_128_the_store_keeps_another_write(same_version) -> None:
    store, session = await _stored()
    newer = await store.get_session(session.session_id)
    newer.safety_flags = ["newer"]
    if same_version:  # Redis had lost the key
        await store.delete_session(session.session_id)
        newer.version, newer.write_id = 0, ""
    await store.save_session_cas_merge(newer)
    assert (newer.version == session.version) is same_version
    assert await store.delete_session(session.session_id, session) is False
    assert (await store.get_session(session.session_id)).safety_flags == ["newer"]
    assert len(await store._client.keys("*user_sessions:*")) == 1


async def test_mvp_128_the_mark_of_an_end_lasts_as_long_as_a_session_and_names_nobody() -> None:
    store, session = await _stored()
    assert await store.has_ended(session.session_id) is False
    await store.delete_session(session.session_id, session)
    assert await store.has_ended(session.session_id) is True
    [key] = await store._client.keys("*ended*")
    assert str(session.user_id) not in key + await store._client.get(key)
    assert 0 < await store._client.ttl(key) <= store.settings.session_ttl
    other = SessionState(user_id=session.user_id)
    await store.save_session_cas_merge(other)
    await store.delete_session(other.session_id)  # not an end: the session may come back
    assert await store.has_ended(other.session_id) is False


async def test_mvp_128_an_end_between_the_check_and_the_write_of_a_lost_session_is_seen(monkeypatch) -> None:
    store, session = await _stored()
    saved = session.snapshot()
    await store.delete_session(session.session_id)  # Redis lost it
    execute, ended = Pipeline.execute, []

    async def _execute(pipe, *args, **kwargs):
        if not ended:
            ended.append(True)
            assert await store.delete_session(saved.session_id, saved) is True
        return await execute(pipe, *args, **kwargs)

    monkeypatch.setattr(Pipeline, "execute", _execute)
    with pytest.raises(SessionPersistConflict):
        await store.save_session_cas_merge(session)
    assert ended and await store.get_session(session.session_id) is None


@pytest.mark.parametrize("change", ["written", "deleted"])
async def test_mvp_128_a_change_between_the_check_and_the_delete_is_seen(monkeypatch, change) -> None:
    store, session = await _stored()
    execute, changed = Pipeline.execute, []

    async def _execute(pipe, *args, **kwargs):
        if not changed:
            changed.append(change)
            if change == "deleted":
                await store._client.delete(store._session_key(session.session_id))
            else:
                other = await store.get_session(session.session_id)
                await store.save_session_cas_merge(other)
        return await execute(pipe, *args, **kwargs)

    monkeypatch.setattr(Pipeline, "execute", _execute)
    assert await store.delete_session(session.session_id, session) is (change == "deleted")
    assert changed and (await store.get_session(session.session_id) is None) is (change == "deleted")


async def test_mvp_128_a_write_does_not_make_a_copy_older() -> None:
    """The copy was read again after the write had taken its time."""
    before = datetime.now(UTC) - timedelta(days=1)
    store, session = _Store(fakeredis.FakeServer()), SessionState(user_id=uuid4(), updated_at=before)
    await store.save_session_cas_merge(session)
    assert session.updated_at > before + timedelta(hours=23)
    session.updated_at = read = datetime.now(UTC) + timedelta(seconds=5)
    await store.save_session_cas_merge(session)
    assert session.updated_at == read


@pytest.mark.parametrize("ended", [False, True])
async def test_mvp_128_the_store_asks_before_it_creates_a_lost_session_again(ended) -> None:
    store, session = await _stored()
    asked = []

    async def _has_ended(lost) -> bool:
        asked.append((lost.version, lost.write_id))
        return ended

    await store.save_session_cas_merge(session, has_ended=_has_ended)
    assert asked == []
    held = session.version, session.write_id
    await _lose(store)
    if ended:
        with pytest.raises(SessionPersistConflict):
            await store.save_session_cas_merge(session, has_ended=_has_ended)
        assert (session.version, session.write_id) == held and await store._client.keys("*") == []
    else:
        await store.save_session_cas_merge(session, has_ended=_has_ended)
        assert (await store.get_session(session.session_id)).write_id == session.write_id
    assert asked == [held]


@pytest.mark.parametrize("ended", [False, True])
async def test_mvp_128_a_copy_that_could_not_be_stored_again_still_comes_from_its_last_write(ended) -> None:
    """Redis loses the session again and again while it is being written. The last look finds that it has ended."""
    store, session = await _stored()
    held, tries, save, looks = (session.version, session.write_id), [], store.try_save_session, []

    async def _lost_again(copy_):
        tries.append(copy_.write_id)
        await store._client.set(store._session_key(session.session_id), '{"version": 9, "write_id": "other"}')
        assert await save(copy_) is False
        await _lose(store)
        return False

    async def _has_ended(_) -> bool:
        looks.append(1)
        return ended and len(looks) == 3

    store.try_save_session = _lost_again
    with pytest.raises(SessionPersistConflict):
        await store.save_session_cas_merge(session, has_ended=_has_ended)
    assert (session.version, session.write_id) == held and tries[0] == held[1]
    assert len(tries) == len(looks) == (3 if ended else 5)


async def test_mvp_128_a_merged_copy_that_could_not_be_stored_comes_from_the_write_that_it_was_merged_with() -> None:
    store, session = await _stored()
    other = await store.get_session(session.session_id)
    other.safety_flags = ["other"]
    await store.save_session_cas_merge(other)
    save, tries = store.try_save_session, []

    async def _lost_after_the_merge(copy_):
        tries.append(copy_.write_id)
        if len(tries) == 2:
            await _lose(store)
        return False if len(tries) > 2 else await save(copy_)

    store.try_save_session = _lost_after_the_merge
    with pytest.raises(SessionPersistConflict):
        await store.save_session_cas_merge(session)
    assert (session.version, session.write_id) == (other.version, other.write_id) and session.safety_flags == ["other"]


# --- 5. the snapshot ----------------------------------------------------------------------------------------


changes = {
    "message": lambda s: s.messages.append({"role": "user", "content": "new"}),
    "reply": lambda s: s.messages[0].update(content="new"),
    "flag": lambda s: s.safety_flags.append("new"), "symptom": lambda s: s.symptoms.append(s.symptoms[0]),
    "step": lambda s: s.reasoning_history.append(s.reasoning_history[0]),
    "phase": lambda s: setattr(s, "phase", DiagnosisPhase.CLOSURE),
    "watch": lambda s: setattr(s, "crisis_watch_turns_left", 9), "write": lambda s: setattr(s, "write_id", "new")}


@pytest.mark.parametrize("change", changes.values(), ids=changes)
async def test_mvp_128_a_snapshot_shows_every_change_and_takes_none_over(change) -> None:
    here, _, _, _, sid = await _workers("one")
    session = here._active_sessions[sid]
    saved = session.snapshot()
    before = copy.deepcopy(saved)
    assert saved == session
    change(session)
    assert saved != session and saved == before


@pytest.mark.parametrize("change", [c for name, c in changes.items() if name != "write"],
                         ids=[name for name in changes if name != "write"])
async def test_mvp_128_a_copy_knows_whether_the_store_has_all_of_it(change) -> None:
    here, _, _, _, sid = await _workers("one")
    store, written = here._session_store, here._active_sessions[sid]
    for session in (written, await store.get_session(sid)):
        assert not has_unstored(session, store.settings)
        change(session)
        assert has_unstored(session, store.settings)
    await store.save_session_cas_merge(written)
    assert not has_unstored(written, store.settings)
    assert has_unstored(SessionState(), store.settings)  # nobody has stored it yet
