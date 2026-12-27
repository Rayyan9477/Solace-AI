"""MVP-251/254/255/256: no global lock across Redis I/O, merged history, bounded memory, durable numbering and
truthful greetings. Synthetic data only."""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from uuid import UUID, uuid4

import fakeredis
import fakeredis.aioredis
import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError
from structlog.testing import capture_logs

from services.diagnosis_service.src.api import router
from services.diagnosis_service.src.domain import service as service_module
from services.diagnosis_service.src.domain.entities import DiagnosisRecordEntity, DiagnosisSessionEntity
from services.diagnosis_service.src.domain.models import (
    DiagnosisHistoryUnavailable,
    DiagnosisSessionForbidden,
    DiagnosisSessionNotFound,
    SessionState,
)
from services.diagnosis_service.src.domain.service import DiagnosisService, DiagnosisServiceSettings
from services.diagnosis_service.src.domain.symptom_extractor import SymptomExtractor, SymptomExtractorSettings
from services.diagnosis_service.src.infrastructure.redis_session_repository import (
    DiagnosisSessionStore,
    build_session_store,
)
from services.diagnosis_service.src.schemas import DiagnosisPhase, DifferentialDTO, HypothesisDTO, SymptomDTO, SymptomType
from services.diagnosis_service.tests.fixtures import InMemoryDiagnosisRepository
from services.diagnosis_service.tests.runtime_fakes import CapturingPublisher
from solace_clinical.phrases import load_phrase_set
from solace_common.enums import CrisisLevel
from solace_common.request_context import get_current_user_id
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user

CRISIS_TEXT = next(p.text for p in load_phrase_set().positive if p.min_level is CrisisLevel.CRITICAL)
CALM = "We planted tomatoes and watched a film on Saturday"
SECRET = "secret detail"
FINDING = "Synthetic Disorder"


class _SlowStore(DiagnosisSessionStore):
    def __init__(self, *a, gate: asyncio.Event, slow_id, **kw) -> None:
        super().__init__(*a, **kw)
        self._gate, self._slow_id = gate, slow_id

    async def get_session(self, session_id):
        if session_id == self._slow_id:
            await self._gate.wait()
        return await super().get_session(session_id)


def _store(server=None) -> DiagnosisSessionStore:
    return build_session_store(
        fakeredis.aioredis.FakeRedis(server=server or fakeredis.FakeServer(), decode_responses=True))


async def _svc(**parts) -> DiagnosisService:
    svc = DiagnosisService(symptom_extractor=SymptomExtractor(SymptomExtractorSettings()),
                           event_publisher=CapturingPublisher().publish, **parts)
    await svc.initialize()
    return svc


async def _start(svc: DiagnosisService, uid: UUID, previous: UUID | None = None):
    return await asyncio.wait_for(svc.start_session(uid, "assessment", {}, previous), 10)


async def _assess(svc: DiagnosisService, uid: UUID, sid: UUID, message: str):
    return await asyncio.wait_for(
        svc.assess(user_id=uid, session_id=sid, message=message, conversation_history=[], existing_symptoms=[],
                   current_phase=DiagnosisPhase.RAPPORT, current_differential=None, user_context={}), 20)


async def _history(svc: DiagnosisService, uid: UUID, limit: int = 10) -> list[dict]:
    return (await svc.get_history(uid, limit, True, True)).sessions


async def _fails(*_args, **_kwargs):
    raise ConnectionError(SECRET)


async def _hangs(*_args, **_kwargs):
    await asyncio.sleep(60)


def _found(session: SessionState) -> SessionState:
    """The session with a symptom and a finding, so that its end writes a record."""
    session.symptoms = [SymptomDTO(symptom_id=uuid4(), name="synthetic_symptom", description="synthetic",
                                   symptom_type=SymptomType.EMOTIONAL)]
    session.differential = DifferentialDTO(primary=HypothesisDTO(
        hypothesis_id=uuid4(), name=FINDING, confidence=Decimal("0.6")))
    return session


# --- 1. MVP-251: the lock --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mvp_251_one_slow_read_does_not_block_other_sessions() -> None:
    """A guard: WS-16.3 has moved the read out of the lock already."""
    gate, slow = asyncio.Event(), uuid4()
    svc = DiagnosisService(session_store=_SlowStore(client=fakeredis.aioredis.FakeRedis(decode_responses=True), gate=gate, slow_id=slow))
    await svc.initialize()
    uid = uuid4()
    other = await svc.start_session(uid, "assessment", {}, None)
    blocked = asyncio.create_task(svc._load_session(slow))
    await asyncio.sleep(0)
    assert await asyncio.wait_for(svc.get_session_state(other.session_id, uid), timeout=0.5) is not None
    gate.set()
    await blocked


# --- 2. MVP-254: the history -----------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mvp_254_history_merges_and_errors_are_not_empty() -> None:
    repo, uid, old_sid = InMemoryDiagnosisRepository(), uuid4(), uuid4()
    await repo.save_record(DiagnosisRecordEntity(user_id=uid, session_id=old_sid, primary_diagnosis="Persistent Depressive Disorder"))
    restarted = DiagnosisService(repository=repo)  # a fresh process: the persisted record is not in memory
    await restarted.initialize()
    restarted._store_session_history(uid, SessionState(user_id=uid))  # one entry from this process
    sessions = (await restarted.get_history(uid, 10, True, True)).sessions
    assert len(sessions) == 2 and str(old_sid) in {s["session_id"] for s in sessions}

    class _Broken(InMemoryDiagnosisRepository):
        async def list_user_records(self, user_id, limit=10):
            raise ConnectionError("db down")

    broken = DiagnosisService(repository=_Broken())
    await broken.initialize()
    with pytest.raises(DiagnosisHistoryUnavailable):
        await broken.get_history(uid, 10, True, True)


@pytest.mark.asyncio
async def test_mvp_254_a_session_with_a_record_is_listed_once_as_it_is_stored() -> None:
    repo, uid = InMemoryDiagnosisRepository(), uuid4()
    svc = await _svc(repository=repo)
    sid = (await _start(svc, uid)).session_id
    _found(svc._active_sessions[sid])
    await svc.end_session(uid, sid, True)
    silent = (await _start(svc, uid)).session_id  # nothing was found: it ends without a record
    await svc.end_session(uid, silent, True)
    [record] = await repo.list_user_records(uid)
    record.primary_diagnosis = "Reviewed Disorder"  # what is stored counts, not what this process remembers
    entries = {e["session_id"]: e for e in await _history(svc, uid)}
    assert set(entries) == {str(sid), str(silent)}
    assert entries[str(sid)] == {
        "session_id": str(sid), "date": record.created_at.isoformat(), "phase": "rapport", "symptom_count": 1,
        "primary_diagnosis": "Reviewed Disorder", "confidence": "0.6"}
    assert entries[str(silent)].keys() == entries[str(sid)].keys()
    assert (entries[str(silent)]["primary_diagnosis"], entries[str(silent)]["confidence"]) == (None, None)


@pytest.mark.asyncio
async def test_mvp_254_an_entry_of_this_process_says_what_a_record_would_say() -> None:
    svc, uid = await _svc(), uuid4()  # without a repository
    session = _found(SessionState(user_id=uid))
    svc._store_session_history(uid, session)
    withheld = SessionState(user_id=uid, symptoms=session.symptoms, withheld_confidence=Decimal("0.2"))
    svc._store_session_history(uid, withheld)
    seen = {e["session_id"]: (e["primary_diagnosis"], e["confidence"]) for e in await _history(svc, uid)}
    assert seen == {str(session.session_id): (FINDING, "0.6"), str(withheld.session_id): ("undetermined", "0.2")}


@pytest.mark.asyncio
async def test_mvp_254_the_newest_come_first_and_the_limit_counts_after_the_merge() -> None:
    repo, uid, now = InMemoryDiagnosisRepository(), uuid4(), datetime.now(UTC)
    svc = await _svc(repository=repo)
    ids = [uuid4() for _ in range(6)]  # the oldest first; stored and remembered ones take turns
    for age, sid in zip(range(6, 0, -1), ids, strict=True):
        when = now - timedelta(days=age)
        if age % 2:
            svc._store_session_history(uid, SessionState(user_id=uid, session_id=sid, started_at=when))
        else:
            await repo.save_record(DiagnosisRecordEntity(user_id=uid, session_id=sid, created_at=when))
    newest_first = [str(sid) for sid in reversed(ids)]
    assert [e["session_id"] for e in await _history(svc, uid)] == newest_first
    assert [e["session_id"] for e in await _history(svc, uid, limit=3)] == newest_first[:3]


@pytest.mark.asyncio
async def test_mvp_254_half_a_history_is_an_error_too_and_quotes_nothing() -> None:
    repo, uid = InMemoryDiagnosisRepository(), uuid4()
    svc = await _svc(repository=repo)
    svc._store_session_history(uid, SessionState(user_id=uid))
    repo.list_user_records = _fails
    with capture_logs() as logs, pytest.raises(DiagnosisHistoryUnavailable) as failure:
        await _history(svc, uid)
    assert SECRET not in str(failure.value) and failure.value.__cause__ is None and SECRET not in str(logs)
    assert [e["error_type"] for e in logs if e["event"] == "history_repo_load_failed"] == ["ConnectionError"]


@pytest.mark.asyncio
async def test_mvp_254_the_rows_are_read_as_the_user_whose_history_it_is() -> None:
    """Row level security gives any other reader an empty answer, and not an error."""
    repo, uid, seen = InMemoryDiagnosisRepository(), uuid4(), []

    async def _watched(user_id, limit=10):
        seen.append((get_current_user_id(), limit))
        return []

    repo.list_user_records = _watched
    assert await _history(await _svc(repository=repo), uid, limit=7) == []
    assert seen == [(str(uid), 7)] and get_current_user_id() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("when", ["before", "meanwhile"])
async def test_mvp_254_an_erased_user_has_an_empty_history(when) -> None:
    repo, uid = InMemoryDiagnosisRepository(), uuid4()
    svc = await _svc(repository=repo)
    record = DiagnosisRecordEntity(user_id=uid, session_id=uuid4())

    async def _erased_meanwhile(user_id, limit=10):
        await svc.purge_user_caches(uid)
        return [record]  # read before the erasure deleted it

    if when == "before":
        await svc.purge_user_caches(uid)
        repo.list_user_records = _fails
    else:
        repo.list_user_records = _erased_meanwhile
    assert await _history(svc, uid) == []


async def _post_history(svc: DiagnosisService, uid: UUID):
    app = FastAPI()
    app.include_router(router, prefix="/api/v1/diagnosis")
    app.state.diagnosis_service = svc
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=str(uid), roles=["user"], token_type=TokenType.ACCESS)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        return await client.post("/api/v1/diagnosis/history", json={"user_id": str(uid)})


@pytest.mark.asyncio
async def test_mvp_254_the_route_says_that_the_history_is_unavailable() -> None:
    repo, uid = InMemoryDiagnosisRepository(), uuid4()
    svc = await _svc(repository=repo)
    assert (await _post_history(svc, uid)).status_code == 200
    repo.list_user_records = _fails
    response = await _post_history(svc, uid)
    assert response.status_code == 503
    assert response.json()["detail"] == {
        "code": "HISTORY_UNAVAILABLE", "message": "Diagnosis history is temporarily unavailable"}


@pytest.mark.asyncio
async def test_mvp_254_a_history_that_does_not_come_is_unavailable_in_time(monkeypatch) -> None:
    """The pool would wait for 10 s and the query for 60 s: by then nobody listens to the answer."""
    monkeypatch.setattr(service_module, "HISTORY_WAIT_SECONDS", 0.2)
    repo, uid = InMemoryDiagnosisRepository(), uuid4()
    svc = await _svc(repository=repo)
    svc._store_session_history(uid, SessionState(user_id=uid))
    ended = asyncio.Event()

    async def _never_comes(*_args, **_kwargs):
        try:
            await asyncio.sleep(60)
        finally:
            ended.set()  # it gives its connection back

    repo.list_user_records = _never_comes
    with capture_logs() as logs:
        response = await asyncio.wait_for(_post_history(svc, uid), 10)
    assert response.status_code == 503 and response.json()["detail"]["code"] == "HISTORY_UNAVAILABLE"
    assert [e["error_type"] for e in logs if e["event"] == "history_repo_load_failed"] == ["TimeoutError"]
    await asyncio.wait_for(ended.wait(), 10)


# --- 3. MVP-255: the numbering ---------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mvp_255_numbering_survives_a_restart() -> None:
    server, uid = fakeredis.FakeServer(), uuid4()
    store = lambda: build_session_store(fakeredis.aioredis.FakeRedis(server=server, decode_responses=True))
    first = DiagnosisService(session_store=store())
    await first.initialize()
    await first.start_session(uid, "assessment", {}, None)
    restarted = DiagnosisService(session_store=store())
    await restarted.initialize()
    second = await restarted.start_session(uid, "assessment", {}, None)
    assert second.session_number == 2 and "session 2" in second.greeting


@pytest.mark.asyncio
async def test_mvp_255_numbering_survives_the_counter_in_redis() -> None:
    """Its key expires with the sessions. The rows of the ended sessions stay."""
    repo, uid = InMemoryDiagnosisRepository(), uuid4()
    before = await _svc(repository=repo, session_store=_store())
    for _ in range(3):
        await before.end_session(uid, (await _start(before, uid)).session_id, False)
    after = await _svc(repository=repo, session_store=_store())  # a new process and an empty Redis
    third = await _start(after, uid)
    assert third.session_number == 4 and after._active_sessions[third.session_id].session_number == 4
    assert (await _start(after, uid)).session_number == 5  # from the memory of the process: no row has the 4 yet
    assert (await _start(after, uuid4())).session_number == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("broken", [_fails, _hangs], ids=["fails", "hangs"])
async def test_mvp_255_a_session_starts_also_when_nobody_can_say_its_number(monkeypatch, broken) -> None:
    monkeypatch.setattr(service_module, "STORE_WAIT_SECONDS", 0.3)
    repo, store, uid = InMemoryDiagnosisRepository(), _store(), uuid4()
    svc = await _svc(repository=repo, session_store=store)
    assert (await _start(svc, uid)).session_number == 1
    store.get_session_count = repo.list_user_sessions = repo.get_session = broken
    with capture_logs() as logs:
        start = await _start(svc, uid, uuid4())
    assert start.session_number == 2 and start.loaded_context is False
    assert await store.get_session(start.session_id) is not None
    failed = [e for e in logs if e["event"] == "diagnosis_session_start_read_failed"]
    assert len(failed) == 3 and SECRET not in str(logs)


@pytest.mark.asyncio
async def test_mvp_255_the_three_reads_of_a_start_run_at_once(monkeypatch) -> None:
    """One wait for a store that is slow, and not three. No read gets its answer before all three are under way."""
    monkeypatch.setattr(service_module, "STORE_WAIT_SECONDS", 3.0)
    repo, store, uid = InMemoryDiagnosisRepository(), _store(), uuid4()
    previous = DiagnosisSessionEntity(user_id=uid, session_number=6)
    await repo.save_session(previous)
    svc = await _svc(repository=repo, session_store=store)
    under_way, all_there = [], asyncio.Event()

    def _together(read):
        async def _read(*args, **kwargs):
            under_way.append(read.__name__)
            if len(under_way) == 3:
                all_there.set()
            await all_there.wait()
            return await read(*args, **kwargs)
        return _read

    store.get_session_count = _together(store.get_session_count)
    repo.list_user_sessions, repo.get_session = _together(repo.list_user_sessions), _together(repo.get_session)
    with capture_logs() as logs:
        start = await _start(svc, uid, previous.id)
    assert not [e for e in logs if e["event"] == "diagnosis_session_start_read_failed"]
    assert sorted(under_way) == ["get_session", "get_session_count", "list_user_sessions"]
    assert (start.session_number, start.loaded_context) == (7, True)


# --- 4. MVP-255: the memory of the process ---------------------------------------------------------------------


def test_mvp_255_the_limit_of_the_sessions_is_a_setting(monkeypatch) -> None:
    assert DiagnosisServiceSettings().max_cached_sessions == 1024
    monkeypatch.setenv("DIAGNOSIS_SERVICE_MAX_CACHED_SESSIONS", "7")
    assert DiagnosisServiceSettings().max_cached_sessions == 7
    monkeypatch.setenv("DIAGNOSIS_SERVICE_MAX_CACHED_SESSIONS", "0")
    with pytest.raises(ValidationError):
        DiagnosisServiceSettings()


async def _small(limit: int, **parts) -> DiagnosisService:
    return await _svc(settings=DiagnosisServiceSettings(max_cached_sessions=limit), **parts)


@pytest.mark.asyncio
async def test_mvp_255_the_session_that_was_used_least_recently_goes_first_and_comes_back() -> None:
    svc, uid = await _small(2, session_store=_store()), uuid4()
    first, second = [(await _start(svc, uid)).session_id for _ in range(2)]
    await _assess(svc, uid, first, CRISIS_TEXT)
    third = (await _start(svc, uid)).session_id
    assert list(svc._active_sessions) == [first, third]
    evicted = await svc._load_session(second)
    assert list(svc._active_sessions) == [third, second] and evicted is svc._active_sessions[second]
    # The crisis has left the memory, and not the session.
    assert (await svc.get_session_state(first, uid))["phase"] == "crisis"
    assert svc._active_sessions[first].crisis_watch_turns_left > 0 and len(svc._active_sessions) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["write", "read"])
async def test_mvp_255_a_crisis_that_is_not_stored_is_never_evicted(monkeypatch, fault) -> None:
    """This process may hold the only copy of its watch."""
    monkeypatch.setattr(service_module, "STORE_WAIT_SECONDS", 0.5)
    store, uid = _store(), uuid4()
    svc = await _small(1, session_store=store)
    sid = (await _start(svc, uid)).session_id
    name = "save_session_cas_merge" if fault == "write" else "get_session"  # the turn is not even written then
    works = getattr(store, name)
    setattr(store, name, _fails)
    assert "session_persist_failed" in (await _assess(svc, uid, sid, CRISIS_TEXT)).degraded
    setattr(store, name, works)
    with capture_logs() as logs:
        others = [(await _start(svc, uid)).session_id for _ in range(3)]
    assert list(svc._active_sessions) == [sid, others[-1]]  # and the others, which are stored, do not pile up
    over = [e for e in logs if e["event"] == "diagnosis_unstored_sessions_over_limit"]
    assert over and all((e["log_level"], e["count"]) == ("error", 1) for e in over)
    assert (await _assess(svc, uid, sid, CALM)).degraded == []  # now it is stored
    await _start(svc, uid)
    assert sid not in svc._active_sessions and (await store.get_session(sid)).phase is DiagnosisPhase.CRISIS


@pytest.mark.asyncio
async def test_mvp_255_a_crisis_that_was_kept_for_an_unread_session_is_not_evicted_with_it() -> None:
    svc, uid = await _small(1, session_store=_store()), uuid4()
    sid = (await _start(svc, uid)).session_id
    await _start(svc, uid)  # the first one is only in the store now
    svc._keep_unread_crisis(sid, uid, ["synthetic_flag"])
    session = await svc._load_session(sid)
    assert session.phase is DiagnosisPhase.CRISIS and svc._unread_crises == {}
    await _start(svc, uid)
    assert svc._active_sessions[sid] is session and session.safety_flags == ["synthetic_flag"]


def _pause_extraction(svc: DiagnosisService, change=lambda extraction: None) -> tuple[asyncio.Event, asyncio.Event]:
    """Let a turn reach its reasoning and wait there: the event of its arrival, and the one that lets it go on."""
    there, go_on, extract = asyncio.Event(), asyncio.Event(), svc._symptom_extractor.extract

    async def _extract(*args, **kwargs):
        there.set()
        await go_on.wait()
        extraction = await extract(*args, **kwargs)
        change(extraction)
        return extraction

    svc._symptom_extractor.extract = _extract
    return there, go_on


@pytest.mark.asyncio
@pytest.mark.parametrize(("limit", "fault"), [(2, True), (1, True), (1, False)], ids=["unread", "unread-1", "read-1"])
async def test_mvp_255_the_session_of_a_running_turn_is_never_evicted(limit, fault) -> None:
    """Nothing of the turn is in the session yet, so it still looks stored. If the store could not be read, it does not
    even count as used."""
    store, uid = _store(), uuid4()
    svc = await _small(limit, session_store=store)
    sid = [(await _start(svc, uid)).session_id for _ in range(limit)][0]
    there, go_on = _pause_extraction(svc)
    read = store.get_session
    if fault:
        store.get_session = _fails
    turn = asyncio.create_task(_assess(svc, uid, sid, CALM))
    await asyncio.wait_for(there.wait(), 10)
    with capture_logs() as logs:
        for _ in range(3):
            await _start(svc, uuid4())
    assert not [e for e in logs if e["event"] == "diagnosis_unstored_sessions_over_limit"]  # it is not unstored
    go_on.set()
    assert ("session_persist_failed" in (await turn).degraded) is fault
    store.get_session = read
    assert svc._active_sessions[sid].messages_total == 2
    assert (await _assess(svc, uid, sid, CALM)).degraded == []
    assert [m["role"] for m in (await store.get_session(sid)).messages] == ["user", "assistant"] * 2
    for _ in range(limit):
        await _start(svc, uid)
    assert sid not in svc._active_sessions and not svc._in_use  # the turn is over


@pytest.mark.asyncio
async def test_mvp_255_a_crisis_that_only_the_reasoning_finds_keeps_its_session() -> None:
    def _finds_a_crisis(extraction) -> None:
        extraction.risk_level, extraction.risk_indicators = CrisisLevel.CRITICAL, ["synthetic_flag"]

    store, uid = _store(), uuid4()
    svc = await _small(1, session_store=store)
    sid = (await _start(svc, uid)).session_id
    there, go_on = _pause_extraction(svc, _finds_a_crisis)
    turn = asyncio.create_task(_assess(svc, uid, sid, CALM))
    await asyncio.wait_for(there.wait(), 10)
    await _start(svc, uuid4())
    go_on.set()
    result = await turn
    assert result.phase is DiagnosisPhase.CRISIS and result.degraded == []
    stored = await store.get_session(sid)
    assert stored.phase is DiagnosisPhase.CRISIS and stored.safety_flags and stored.crisis_watch_turns_left > 0


@pytest.mark.asyncio
async def test_mvp_255_a_turn_keeps_its_session_from_its_first_moment(monkeypatch) -> None:
    """The crisis screen comes before the read of the session. If that read then fails, only this copy is left."""
    store, uid = _store(), uuid4()
    svc = await _small(1, session_store=store)
    sid = (await _start(svc, uid)).session_id
    there, go_on, screen = asyncio.Event(), asyncio.Event(), service_module.screen_off_loop

    async def _slow_screen(*args):
        there.set()
        await go_on.wait()
        return await screen(*args)

    monkeypatch.setattr(service_module, "screen_off_loop", _slow_screen)
    store.get_session = _fails
    turn = asyncio.create_task(_assess(svc, uid, sid, CALM))
    await asyncio.wait_for(there.wait(), 10)
    await _start(svc, uuid4())
    go_on.set()
    assert (await turn).degraded == ["session_store_unavailable", "session_persist_failed"]
    assert svc._active_sessions[sid].messages_total == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("call", ["state", "challenge"])
async def test_mvp_255_a_request_keeps_the_session_while_the_store_does_not_answer(call) -> None:
    """It goes on with the copy in memory, so the copy must still be there when the read has failed."""
    store, uid = _store(), uuid4()
    svc = await _small(1, session_store=store)
    sid = (await _start(svc, uid)).session_id
    there, go_on = asyncio.Event(), asyncio.Event()

    async def _fails_later(_session_id):
        there.set()
        await go_on.wait()
        raise ConnectionError(SECRET)

    store.get_session = _fails_later
    request = asyncio.create_task(
        svc.get_session_state(sid, uid) if call == "state" else svc.challenge_hypothesis(sid, uuid4(), uid))
    await asyncio.wait_for(there.wait(), 10)
    await _start(svc, uuid4())
    go_on.set()
    answer = await request
    degraded = answer["degraded"] if call == "state" else answer.degraded
    assert degraded == ["session_store_unavailable"] and not svc._in_use


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ["unknown", "foreign", "cancelled"])
async def test_mvp_255_a_turn_that_does_not_end_well_keeps_no_session_in_memory(end) -> None:
    svc, uid = await _small(1, session_store=_store()), uuid4()
    sid = (await _start(svc, uid)).session_id
    if end == "cancelled":
        there, _ = _pause_extraction(svc)
        turns = [asyncio.create_task(_assess(svc, uid, sid, CALM)) for _ in range(2)]  # two at once count as two
        await asyncio.wait_for(there.wait(), 10)
        turns[0].cancel()
        await asyncio.wait(turns[:1])
        await _start(svc, uid)
        assert sid in svc._active_sessions  # the other one goes on
        turns[1].cancel()
        await asyncio.wait(turns)
    else:
        with pytest.raises(DiagnosisSessionNotFound if end == "unknown" else DiagnosisSessionForbidden):
            await _assess(svc, uuid4(), uuid4() if end == "unknown" else sid, CALM)
    assert not svc._in_use
    await _start(svc, uid)
    assert sid not in svc._active_sessions


@pytest.mark.asyncio
async def test_mvp_255_without_a_store_no_session_is_evicted() -> None:
    svc, uid = await _small(1), uuid4()
    with capture_logs() as logs:
        sids = [(await _start(svc, uid)).session_id for _ in range(3)]
    assert list(svc._active_sessions) == sids
    assert not [e for e in logs if e["event"] == "diagnosis_unstored_sessions_over_limit"]


@pytest.mark.asyncio
async def test_mvp_255_an_evicted_session_is_neither_ended_nor_erased() -> None:
    """A turn that still holds the object must be able to store it."""
    store, uid = _store(), uuid4()
    svc = await _small(1, session_store=store)
    sid = (await _start(svc, uid)).session_id
    held = svc._active_sessions[sid]
    await _start(svc, uid)
    assert sid not in svc._active_sessions and held.removed is False
    held.safety_flags.append("synthetic_flag")
    assert await svc._persist_session(held) and (await store.get_session(sid)).safety_flags == ["synthetic_flag"]


@pytest.mark.asyncio
async def test_mvp_255_the_history_and_the_counts_in_memory_are_bounded(monkeypatch) -> None:
    assert (service_module.MAX_HISTORY_ENTRIES, service_module.MAX_REMEMBERED_USERS) == (20, 1024)
    monkeypatch.setattr(service_module, "MAX_REMEMBERED_USERS", 3)
    svc, uid = await _svc(), uuid4()
    sessions = [SessionState(user_id=uid) for _ in range(25)]
    for session in sessions:
        svc._store_session_history(uid, session)
    assert [e["session_id"] for e in svc._user_history[uid]] == [str(s.session_id) for s in sessions[-20:]]
    others = [uuid4() for _ in range(3)]
    await _start(svc, uid)
    for number, other in enumerate(others):
        svc._store_session_history(other, SessionState(user_id=other))
        await _start(svc, other)
        if number == 0:  # the one who was there last stays
            svc._store_session_history(uid, sessions[0])
            assert (await _start(svc, uid)).session_number == 2
    assert set(svc._user_history) == set(svc._user_session_counts) == {uid, *others[1:]}


# --- 5. MVP-256: the greeting ----------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mvp_256_unknown_previous_session_is_not_remembered() -> None:
    svc = DiagnosisService(repository=InMemoryDiagnosisRepository())
    await svc.initialize()
    result = await svc.start_session(uuid4(), "assessment", {}, uuid4())
    assert result.loaded_context is False and "remember" not in result.greeting.lower()


@pytest.mark.asyncio
@pytest.mark.parametrize("whose", ["own", "foreign"])
async def test_mvp_256_only_a_stored_session_of_the_caller_is_welcomed_back(whose) -> None:
    repo, uid, seen = InMemoryDiagnosisRepository(), uuid4(), []
    previous = DiagnosisSessionEntity(user_id=uid if whose == "own" else uuid4())
    await repo.save_session(previous)
    read = repo.get_session

    async def _watched(session_id):
        seen.append(get_current_user_id())
        return await read(session_id)  # it does not look at the owner: the service must

    repo.get_session = _watched
    result = await _start(await _svc(repository=repo), uid, previous.id)
    assert result.loaded_context is (whose == "own") and result.greeting.startswith("Welcome back") is (whose == "own")
    assert "remember" not in result.greeting.lower()  # nothing of the old session is loaded
    assert seen == [str(uid)]


@pytest.mark.asyncio
async def test_mvp_256_an_erasure_during_the_start_still_refuses_it() -> None:
    repo, uid = InMemoryDiagnosisRepository(), uuid4()
    svc = await _svc(repository=repo, session_store=_store())
    read = repo.list_user_sessions

    async def _erased_meanwhile(user_id, limit=10):
        rows = await read(user_id, limit)
        await svc.delete_user_data(uid)
        return rows

    repo.list_user_sessions = _erased_meanwhile
    with pytest.raises(DiagnosisSessionNotFound):
        await _start(svc, uid)
    assert not svc._active_sessions and not svc._user_session_counts
