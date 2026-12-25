"""MVP-121: the erasure marker in Redis. ``user.deleted`` reaches one worker; the marker stops the writes of all of them."""
from __future__ import annotations

import asyncio
import random
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from uuid import uuid4

import fakeredis
import pytest
import redis.exceptions
from fakeredis.aioredis import FakeRedis
from redis.asyncio.client import Pipeline
from structlog.testing import capture_logs

from services.diagnosis_service.src.domain import models
from services.diagnosis_service.src.domain import service as service_module
from services.diagnosis_service.src.domain.differential import DifferentialGenerator, DifferentialSettings
from services.diagnosis_service.src.domain.erasure import build_user_data_erasure
from services.diagnosis_service.src.domain.models import DiagnosisSessionNotFound, SessionState
from services.diagnosis_service.src.domain.service import DiagnosisService
from services.diagnosis_service.src.domain.symptom_extractor import SymptomExtractor, SymptomExtractorSettings
from services.diagnosis_service.src.events import EventDispatcher
from services.diagnosis_service.src.infrastructure import redis_session_repository as store_module
from services.diagnosis_service.src.infrastructure.redis_session_repository import DiagnosisSessionStore
from services.diagnosis_service.src.schemas import DiagnosisPhase
from services.diagnosis_service.tests.fixtures import InMemoryDiagnosisRepository
from services.diagnosis_service.tests.runtime_fakes import CapturingPublisher
from solace_clinical.phrases import load_phrase_set
from solace_common.enums import CrisisLevel
from solace_infrastructure.gdpr import ErasureIncomplete
from solace_security.phi_codec import PHICodec

pytestmark = pytest.mark.asyncio
CRISIS_TEXT = next(p.text for p in load_phrase_set().positive if p.min_level is CrisisLevel.CRITICAL)
SYMPTOMS = "I feel sad and hopeless, I can't sleep and I have no energy"
CALM = "We planted tomatoes and watched a film on Saturday"
NOT_STORED = "session_persist_failed"


def _marker(uid) -> str:
    return f"solace:erasure-marker:diagnosis:{sha256(str(uid).encode()).hexdigest()}"


def _time(uid) -> str:
    return f"solace:erasure-time:diagnosis:{sha256(str(uid).encode()).hexdigest()}"


async def _refused(store, uid) -> bool:
    """Whether the store has the marker of the user."""
    erasure = await store.get_erasure(uid)
    return erasure is not None and erasure.refused_for > 0


def _store(server) -> DiagnosisSessionStore:
    return DiagnosisSessionStore(client=FakeRedis(server=server, decode_responses=True), codec=PHICodec(
        active_key_id="test-k1", keys={"test-k1": bytes(range(32))}, search_salt=b"s" * 16, allow_plaintext=False))


class _Repository(InMemoryDiagnosisRepository):
    """Runs the next of ``meanwhile`` while a session waits for its transaction."""

    def __init__(self) -> None:
        super().__init__()
        self.meanwhile = []

    async def save_completed_session(self, *args, **kwargs):
        if self.meanwhile:
            await self.meanwhile.pop(0)()
        await super().save_completed_session(*args, **kwargs)


class _Extractor(SymptomExtractor):
    """Runs the next of ``meanwhile`` while a turn is in its extraction."""

    def __init__(self) -> None:
        super().__init__(SymptomExtractorSettings())
        self.meanwhile = []

    async def extract(self, *args, **kwargs):
        if self.meanwhile:
            await self.meanwhile.pop(0)()
        return await super().extract(*args, **kwargs)


def _svc(repo, server, publisher=None) -> DiagnosisService:
    return DiagnosisService(
        symptom_extractor=_Extractor(), differential_generator=DifferentialGenerator(DifferentialSettings()),
        repository=repo, session_store=_store(server), event_dispatcher=EventDispatcher(),
        event_publisher=(publisher or CapturingPublisher()).publish)


async def _assess(svc, uid, sid, message=SYMPTOMS):
    return await asyncio.wait_for(
        svc.assess(user_id=uid, session_id=sid, message=message, conversation_history=[], existing_symptoms=[],
                   current_phase=DiagnosisPhase.RAPPORT, current_differential=None, user_context={}), 20)


async def _workers():
    """The worker that takes the calls and holds a session with one turn, the worker that erases, and the parts."""
    server, repo, publisher = fakeredis.FakeServer(), _Repository(), CapturingPublisher()
    here, there = _svc(repo, server, publisher), _svc(repo, server)
    uid = uuid4()
    sid = (await here.start_session(uid, "assessment", {}, None)).session_id
    await _assess(here, uid, sid)
    return here, there, repo, publisher, uid, sid


def _holds_nothing(svc) -> bool:
    return (svc._active_sessions, svc._user_history, svc._user_session_counts, svc._unread_crises, svc._ending,
            svc._event_dispatcher.get_event_log()) == ({}, {}, {}, {}, {}, [])


def _knows_nothing_of(svc, uid) -> bool:
    return (uid not in {s.user_id for s in [*svc._active_sessions.values(), *svc._ending.values()]}
            and uid not in svc._user_history and uid not in svc._user_session_counts
            and not [key for key in svc._unread_crises if uid in key]
            and not [e for e in svc._event_dispatcher.get_event_log(limit=1000) if e.user_id == uid])


async def _nothing_is_stored(svc, repo, uid) -> bool:
    keys = await svc._session_store._client.keys("*")
    return ([k for k in keys if not k.startswith(("solace:erasure-marker:", "solace:erasure-time:", "solace:diagnosis:ended:"))] == []
            and await repo.list_user_sessions(uid) == await repo.list_user_records(uid) == [])


# --- 1. the store -------------------------------------------------------------------------------------------


async def test_mvp_121_the_erasure_leaves_a_marker_that_names_nobody_and_ends_by_itself() -> None:
    server, uid = fakeredis.FakeServer(), uuid4()
    store = _store(server)
    live, ended = SessionState(user_id=uid), SessionState(user_id=uid)
    for session in (live, ended):
        await store.save_session_cas_merge(session)
    await store.delete_session(ended.session_id, ended)  # leaves the mark of an end
    assert await store.get_erasure(uid) is None
    assert await store.delete_user_data(uid) == 1
    assert 7190 <= (await store.get_erasure(uid)).refused_for <= 7200 and await store.get_erasure(uuid4()) is None
    assert 7190 <= await store._client.ttl(_marker(uid)) <= 7200
    # The time stays longer: for as long as a worker may hold a copy that it has not used.
    assert 30 * 86400 - 10 <= await store._client.ttl(_time(uid)) <= 30 * 86400
    for key in await store._client.keys("*"):  # nothing leads to the user or to a session of theirs
        for name in (uid, live.session_id, ended.session_id):
            assert str(name) not in key and str(name) not in str(await store._client.get(key))
    assert await store.has_ended(ended.session_id) is await store.has_ended(live.session_id) is True
    assert await store.delete_user_data(uid) == 0  # safe to repeat


async def test_mvp_121_the_marker_is_there_before_anything_is_deleted() -> None:
    store, session = _store(fakeredis.FakeServer()), SessionState(user_id=uuid4())
    await store.save_session_cas_merge(session)
    delete, erased = store._client.delete, []

    async def _delete(*keys):
        erased.append(await _refused(store, session.user_id))
        return await delete(*keys)

    store._client.delete = _delete
    await store.delete_user_data(session.user_id)
    assert erased and all(erased)


async def test_mvp_121_the_time_of_the_erasure_parts_the_sessions_before_it_from_those_after_the_marker(monkeypatch) -> None:
    """The clocks of two workers differ. No session starts while the marker is there, so a difference does not matter."""
    store, uid = _store(fakeredis.FakeServer()), uuid4()
    began = datetime.now(timezone.utc)
    await store.delete_user_data(uid)
    before = (await store.get_erasure(uid)).before
    assert timedelta(minutes=59) < before - began < timedelta(minutes=61)
    await store._client.delete(_marker(uid))
    assert await store.get_erasure(uid) == (0, before)
    # Between the two writes of the erasure there is only the marker.
    await store._client.delete(_time(uid))
    await store._client.set(_marker(uid), "1", ex=7200)
    assert await _refused(store, uid)


@pytest.mark.parametrize("stored", [True, False], ids=["stored", "new"])
async def test_mvp_121_a_write_of_an_erased_user_is_refused_and_is_no_conflict(stored) -> None:
    store, session = _store(fakeredis.FakeServer()), SessionState(user_id=uuid4())
    if stored:
        await store.save_session_cas_merge(session)
    held = session.version, session.write_id
    await store.delete_user_data(session.user_id)
    for save in (store.try_save_session, store.save_session_cas_merge):
        with pytest.raises(models.SessionErased):
            await save(session)
    assert (session.version, session.write_id) == held and await store._client.keys("*session*") == []
    await store.save_session_cas_merge(SessionState(user_id=uuid4()))  # somebody else


async def test_mvp_121_a_marker_that_comes_during_the_write_stops_it(monkeypatch) -> None:
    """The write watches the marker: it commits before the marker, and is then deleted, or not at all."""
    server, session = fakeredis.FakeServer(), SessionState(user_id=uuid4())
    store, other, execute, erased = _store(server), _store(server), Pipeline.execute, []

    async def _execute(pipe, *args, **kwargs):
        if not erased:
            erased.append(await other.delete_user_data(session.user_id))
        return await execute(pipe, *args, **kwargs)

    monkeypatch.setattr(Pipeline, "execute", _execute)
    with pytest.raises(models.SessionErased):
        await store.save_session_cas_merge(session)
    assert erased == [0] and await store._client.keys("*session*") == []


async def test_mvp_121_the_stored_sessions_are_erased_before_the_rows() -> None:
    order = []

    class _Rows:
        async def delete_user_data(self, user_id):
            order.append("rows")
            return 2

    class _Sessions:
        async def delete_user_data(self, user_id):
            order.append("sessions")
            return 1

    report = await build_user_data_erasure(_Rows(), session_store=_Sessions()).erase(str(uuid4()))
    assert order == ["sessions", "rows"] and report.deleted == {"diagnosis_postgres": 2, "diagnosis_redis_session": 1}
    assert build_user_data_erasure(None, session_store=_Sessions()).store_names == ("diagnosis_redis_session",)


async def test_mvp_121_without_a_repository_the_stored_sessions_are_erased_all_the_same() -> None:
    """This was skipped in silence, and the route answered 204."""
    svc, uid = _svc(None, fakeredis.FakeServer()), uuid4()
    await svc.start_session(uid, "assessment", {}, None)
    await svc.delete_user_data(uid)
    assert await _nothing_is_stored(svc, InMemoryDiagnosisRepository(), uid)


# --- 2. a worker that did not get the event -------------------------------------------------------------------


@pytest.mark.parametrize("message", [CALM, CRISIS_TEXT], ids=["ordinary", "crisis"])
async def test_mvp_121_a_session_in_the_memory_of_another_worker_does_not_come_back(message) -> None:
    here, there, repo, publisher, uid, sid = await _workers()
    await there.delete_user_data(uid)
    assert sid in here._active_sessions and here._event_dispatcher.get_event_log()
    with pytest.raises(DiagnosisSessionNotFound):
        await _assess(here, uid, sid, message)
    assert _holds_nothing(here) if message == CALM else here._active_sessions == {}
    assert await _nothing_is_stored(here, repo, uid)
    assert len(publisher.events) == (message == CRISIS_TEXT)


@pytest.mark.parametrize("call", ["state", "challenge", "end", "extract", "start"])
async def test_mvp_121_every_call_on_another_worker_finds_no_session(call) -> None:
    here, there, repo, publisher, uid, sid = await _workers()
    await there.delete_user_data(uid)
    calls = {"state": lambda: here.get_session_state(sid, uid), "challenge": lambda: here.challenge_hypothesis(sid, uuid4(), uid),
             "end": lambda: here.end_session(uid, sid, True), "extract": lambda: here.extract_symptoms(uid, sid, CALM, [], []),
             "start": lambda: here.start_session(uid, "assessment", {}, None)}
    with pytest.raises(DiagnosisSessionNotFound):
        await calls[call]()
    assert _holds_nothing(here) and await _nothing_is_stored(here, repo, uid) and publisher.events == []


async def test_mvp_121_the_history_in_the_memory_of_another_worker_is_not_shown() -> None:
    here, there, repo, _, uid, sid = await _workers()
    await here.end_session(uid, sid, True)
    assert len((await here.get_history(uid, 10, True, True)).sessions) == 1
    await there.delete_user_data(uid)
    assert (await here.get_history(uid, 10, True, True)).sessions == [] and _holds_nothing(here)


@pytest.mark.parametrize("by", ["another-worker", "this-worker"])
async def test_mvp_121_an_erasure_while_a_turn_reasons_leaves_nothing(by) -> None:
    here, there, repo, publisher, uid, sid = await _workers()
    here._symptom_extractor.meanwhile = [lambda: (there if by == "another-worker" else here).delete_user_data(uid)]
    for message in (SYMPTOMS, CALM):
        with pytest.raises(DiagnosisSessionNotFound) as refusal:
            await _assess(here, uid, sid, message)
        assert refusal.value.degraded == [] and _holds_nothing(here) and await _nothing_is_stored(here, repo, uid)


@pytest.mark.parametrize("by", ["another-worker", "this-worker"])
async def test_mvp_121_an_erasure_while_a_turn_reasons_is_told_also_if_the_reasoning_fails(by) -> None:
    """A 500 would make the caller send the message again, and nothing else asks for the marker on such a turn."""
    here, there, repo, _, uid, sid = await _workers()

    async def _erase_and_fail(*args, **kwargs):
        await (there if by == "another-worker" else here).delete_user_data(uid)
        raise RuntimeError("synthetic")

    here._differential_generator.generate = _erase_and_fail
    with pytest.raises(DiagnosisSessionNotFound):
        await _assess(here, uid, sid, "I feel anxious and I worry all the time")
    assert _holds_nothing(here) and await _nothing_is_stored(here, repo, uid)


async def test_mvp_121_a_reasoning_that_fails_is_still_an_error_for_everybody_else() -> None:
    here, _, _, _, uid, sid = await _workers()

    async def _fail(*args, **kwargs):
        raise RuntimeError("synthetic")

    here._differential_generator.generate = _fail
    with pytest.raises(RuntimeError, match="synthetic"):
        await _assess(here, uid, sid, "I feel anxious and I worry all the time")
    assert sid in here._active_sessions


async def test_mvp_121_an_erasure_while_a_turn_reasons_past_its_time_is_told(monkeypatch) -> None:
    here, there, repo, _, uid, sid = await _workers()

    async def _erase_and_hang():
        await there.delete_user_data(uid)
        await asyncio.sleep(60)

    here._symptom_extractor.meanwhile = [_erase_and_hang]
    monkeypatch.setattr(here._settings, "max_reasoning_time_ms", 300)
    with pytest.raises(DiagnosisSessionNotFound):
        await _assess(here, uid, sid, CALM)
    assert _holds_nothing(here) and await _nothing_is_stored(here, repo, uid)


async def test_mvp_121_the_question_after_the_reasoning_leaves_the_write_its_time(monkeypatch) -> None:
    """The two share the time of the store: a marker that does not answer neither fails the turn nor its write."""
    here, _, _, _, uid, sid = await _workers()
    save, waited = here._session_store.save_session_cas_merge, []

    async def _silent(user_id):
        await asyncio.sleep(60)

    async def _goes_silent() -> None:
        here._session_store.get_erasure = _silent

    async def _slow_save(session, **kwargs):
        await asyncio.sleep(0.2)
        return await save(session, **kwargs)

    async def _within(call, seconds):
        waited.append(seconds)
        return await within(call, seconds)

    within, here._within = here._within, _within
    monkeypatch.setattr(service_module, "STORE_WAIT_SECONDS", 3.0)
    here._symptom_extractor.meanwhile = [_goes_silent]
    here._session_store.save_session_cas_merge = _slow_save
    assert (await _assess(here, uid, sid, CALM)).degraded == []
    marker, write = waited[-2:]
    assert marker == 1.5 and 0.2 < write <= 1.5


@pytest.mark.parametrize("found_by, erased", [("screen", "at-the-write"), ("extractor", "at-the-write"),
                                              ("extractor", "while-it-reasons")])
async def test_mvp_121_a_crisis_turn_keeps_its_reply_when_its_user_is_erased_meanwhile(found_by, erased) -> None:
    """The person gets the safety question once more. The turn leaves nothing."""
    here, there, repo, publisher, uid, sid = await _workers()
    save, extract = here._session_store.try_save_session, here._symptom_extractor.extract
    if erased == "while-it-reasons":
        here._symptom_extractor.meanwhile = [lambda: there.delete_user_data(uid)]

    async def _erase_first(session):
        await there.delete_user_data(uid)
        return await save(session)

    async def _crisis(*args, **kwargs):
        found = await extract(*args, **kwargs)
        found.risk_level = CrisisLevel.HIGH
        return found

    here._session_store.try_save_session = _erase_first
    if found_by == "extractor":
        here._symptom_extractor.extract = _crisis
    result = await _assess(here, uid, sid, CRISIS_TEXT if found_by == "screen" else CALM)
    assert result.next_question == service_module.CRISIS_SAFETY_QUESTION and result.degraded == [NOT_STORED]
    assert _holds_nothing(here) and await _nothing_is_stored(here, repo, uid) and len(publisher.events) == 1


async def _no_answer(*args, **kwargs):
    raise redis.exceptions.ConnectionError("synthetic")


@pytest.mark.parametrize("marker", ["there", "expired"])
@pytest.mark.parametrize("message", [CALM, CRISIS_TEXT], ids=["ordinary", "crisis"])
async def test_mvp_121_a_turn_that_could_not_read_its_session_does_not_keep_it_for_an_erased_user(message, marker) -> None:
    """Such a turn writes nothing, so no write meets the marker."""
    here, there, repo, publisher, uid, sid = await _workers()
    await there.delete_user_data(uid)
    if marker == "expired":
        await here._session_store._client.delete(_marker(uid))
    here._session_store.get_session = _no_answer
    if message == CRISIS_TEXT:
        assert (await _assess(here, uid, sid, message)).degraded == ["session_store_unavailable", NOT_STORED]
    else:
        with pytest.raises(DiagnosisSessionNotFound):
            await _assess(here, uid, sid, message)
    assert here._active_sessions == here._unread_crises == {} and await _nothing_is_stored(here, repo, uid)
    assert not [e for e in here._event_dispatcher.get_event_log() if e.event_type != "safety_flag_raised"]
    assert len(publisher.events) == (message == CRISIS_TEXT)


@pytest.mark.parametrize("message", [CALM, CRISIS_TEXT], ids=["ordinary", "crisis"])
async def test_mvp_121_a_silent_store_does_not_make_the_turn_longer_than_its_limit(monkeypatch, message) -> None:
    here, _, _, _, uid, sid = await _workers()

    async def _silent(*args, **kwargs):
        await asyncio.sleep(60)

    here._session_store.get_session = here._session_store.get_erasure = _silent
    here._symptom_extractor.extract = _silent
    began = asyncio.get_running_loop().time()
    assert (await _assess(here, uid, sid, message)).degraded[-1] == NOT_STORED
    assert asyncio.get_running_loop().time() - began < service_module.TURN_LIMIT_SECONDS + 0.5


@pytest.mark.parametrize("message", [CALM, CRISIS_TEXT], ids=["ordinary", "crisis"])
async def test_mvp_121_the_worker_that_erased_refuses_the_user_also_without_the_store(message) -> None:
    here, _, _, publisher, uid, sid = await _workers()
    await here.delete_user_data(uid)
    here._session_store.get_session = here._session_store.get_erasure = _no_answer
    with pytest.raises(DiagnosisSessionNotFound):
        await _assess(here, uid, sid, message)
    assert _holds_nothing(here) and len(publisher.events) == (message == CRISIS_TEXT)


async def test_mvp_121_a_crisis_that_could_not_be_stored_is_not_kept_for_a_user_who_was_erased_meanwhile() -> None:
    here, _, repo, publisher, uid, sid = await _workers()

    async def _erase_first(session_id):
        here._session_store.get_session = _no_answer
        await here.delete_user_data(uid)
        await _no_answer()

    here._session_store.get_session = _erase_first
    result = await _assess(here, uid, sid, CRISIS_TEXT)
    assert result.risk_level is CrisisLevel.CRITICAL and result.degraded == ["session_store_unavailable", NOT_STORED]
    assert _holds_nothing(here) and await _nothing_is_stored(here, repo, uid) and len(publisher.events) == 1


@pytest.mark.parametrize("session", ["erased", "never-there", "foreign"])
@pytest.mark.parametrize("message", [CALM, CRISIS_TEXT], ids=["ordinary", "crisis"])
async def test_mvp_121_a_refused_turn_leaves_nothing_on_a_worker_that_did_not_know_of_the_erasure(message, session) -> None:
    """No session leads such a worker to the marker: the erased one is gone, also after a restart of the worker."""
    here, there, repo, publisher, uid, sid = await _workers()
    await there.delete_user_data(uid)
    if session == "erased":
        here = _svc(repo, here._session_store._client.connection_pool.connection_kwargs["server"], publisher)
    else:
        assert here._event_dispatcher.get_event_log()
        sid = uuid4() if session == "never-there" else (
            await here.start_session(uuid4(), "assessment", {}, None)).session_id
    for turn in (1, 2):
        with pytest.raises(DiagnosisSessionNotFound) as refusal:
            await _assess(here, uid, sid, message)
        assert refusal.value.degraded == [] and _knows_nothing_of(here, uid)
        assert len(publisher.events) == (turn if message == CRISIS_TEXT else 0)
    assert await _nothing_is_stored(here, repo, uid) or session == "foreign"


async def test_mvp_121_the_page_of_a_refused_turn_that_ends_after_the_answer_leaves_nothing(monkeypatch) -> None:
    """The page takes the whole turn. The marker is asked for meanwhile, not in the time that is left after it."""
    here, there, _, publisher, uid, _ = await _workers()
    await there.delete_user_data(uid)
    publish, ask = publisher.publish, here._session_store.get_erasure

    async def _slow(event):
        await asyncio.sleep(1)
        return await publish(event)

    async def _as_over_a_network(user_id):
        await asyncio.sleep(0.02)
        return await ask(user_id)

    here._event_publisher, here._session_store.get_erasure = _slow, _as_over_a_network
    monkeypatch.setattr(service_module, "TURN_LIMIT_SECONDS", 0.4)
    with pytest.raises(DiagnosisSessionNotFound) as refusal:
        await _assess(here, uid, uuid4(), CRISIS_TEXT)
    assert refusal.value.degraded == [service_module.CRISIS_EVENT_PUBLISH_FAILED] and publisher.events == []
    await here.finish_crisis_pages()
    assert len(publisher.events) == 1 and _knows_nothing_of(here, uid)


async def test_mvp_121_a_refused_turn_waits_for_a_silent_marker_no_longer_than_its_limit(monkeypatch) -> None:
    here, _, _, publisher, uid, _ = await _workers()

    async def _silent(*args, **kwargs):
        await asyncio.sleep(60)

    here._session_store.get_erasure = _silent
    monkeypatch.setattr(service_module, "TURN_LIMIT_SECONDS", 0.5)
    monkeypatch.setattr(service_module, "STORE_WAIT_SECONDS", 5.0)
    began = asyncio.get_running_loop().time()
    with pytest.raises(DiagnosisSessionNotFound) as refusal:
        await _assess(here, uid, uuid4(), CRISIS_TEXT)
    assert asyncio.get_running_loop().time() - began < 3
    assert refusal.value.degraded == [] and len(publisher.events) == 1


@pytest.mark.parametrize("case", ["write-fails", "ended-meanwhile"])
async def test_mvp_121_a_turn_that_was_not_stored_leaves_nothing_of_a_user_who_was_erased_elsewhere(case) -> None:
    """Neither turn writes, so no write meets the marker."""
    here, there, repo, _, uid, sid = await _workers()

    async def _erase() -> None:
        if case == "ended-meanwhile":
            await here.end_session(uid, sid, True)
        await there.delete_user_data(uid)

    here._symptom_extractor.meanwhile = [_erase]
    if case == "write-fails":
        here._session_store.try_save_session = _no_answer
    with pytest.raises(DiagnosisSessionNotFound):
        await _assess(here, uid, sid, SYMPTOMS)
    assert _holds_nothing(here) and await _nothing_is_stored(here, repo, uid)


@pytest.mark.parametrize("session", ["never-there", "foreign"])
@pytest.mark.parametrize("call", ["state", "challenge", "end", "history"])
async def test_mvp_121_every_call_of_an_erased_user_empties_a_worker_that_did_not_know(call, session) -> None:
    """Also one for a session that is none of theirs. It learns nothing of the session of somebody else."""
    here, there, _, _, uid, _ = await _workers()
    await there.delete_user_data(uid)
    sid = uuid4() if session == "never-there" else (await here.start_session(uuid4(), "assessment", {}, None)).session_id
    assert not _knows_nothing_of(here, uid)
    calls = {"state": lambda: here.get_session_state(sid, uid), "challenge": lambda: here.challenge_hypothesis(sid, uuid4(), uid),
             "end": lambda: here.end_session(uid, sid, True)}
    if call == "history":
        assert (await here.get_history(uid, 10, True, True)).sessions == []
    else:
        with pytest.raises(DiagnosisSessionNotFound):
            await calls[call]()
    assert _knows_nothing_of(here, uid)


async def test_mvp_121_a_start_that_meets_the_erasure_elsewhere_leaves_nothing() -> None:
    here, there, repo, _, uid, _ = await _workers()
    save = here._session_store.try_save_session

    async def _erase_first(session):
        await there.delete_user_data(uid)
        return await save(session)

    here._session_store.try_save_session = _erase_first
    with pytest.raises(DiagnosisSessionNotFound):
        await here.start_session(uid, "assessment", {}, None)
    assert _holds_nothing(here) and await _nothing_is_stored(here, repo, uid)


async def test_mvp_121_a_living_account_can_start_again_when_the_marker_has_expired(monkeypatch) -> None:
    """The direct delete route erases this service only, and leaves the account."""
    monkeypatch.setattr(service_module, "ERASED_MARKER_TTL_SECONDS", 1, raising=False)
    monkeypatch.setattr(store_module, "ERASED_MARKER_TTL_SECONDS", 1, raising=False)
    here, there, repo, _, uid, sid = await _workers()
    await here.delete_user_data(uid)
    for svc in (here, there):
        with pytest.raises(DiagnosisSessionNotFound):
            await svc.start_session(uid, "assessment", {}, None)
    await asyncio.sleep(1.1)
    for svc in (here, there):
        start = await svc.start_session(uid, "assessment", {}, None)
        assert (await _assess(svc, uid, start.session_id, CALM)).degraded == []
        with pytest.raises(DiagnosisSessionNotFound):
            await _assess(svc, uid, sid, CALM)


async def test_mvp_121_an_old_copy_on_another_worker_does_not_outlive_the_marker(monkeypatch) -> None:
    """The marker of the user ends first. A copy that nobody has used since then must not be stored again."""
    monkeypatch.setattr(store_module, "ERASED_MARKER_TTL_SECONDS", 1)
    here, there, repo, publisher, uid, sid = await _workers()
    await there.delete_user_data(uid)
    await asyncio.sleep(1.1)
    assert await _refused(here._session_store, uid) is False and sid in here._active_sessions
    for message in (CRISIS_TEXT, CALM):
        with pytest.raises(DiagnosisSessionNotFound):
            await _assess(here, uid, sid, message)
    assert here._active_sessions == {} and await _nothing_is_stored(here, repo, uid) and len(publisher.events) == 1


async def _meets_the_marker(here, there, uid, sid) -> None:
    """``there`` erases the user, and another request finds the marker on ``here``."""
    await there.delete_user_data(uid)
    with pytest.raises(DiagnosisSessionNotFound):
        await here.get_session_state(sid, uid)
    assert _holds_nothing(here)


async def test_mvp_121_a_turn_leaves_nothing_on_a_worker_that_has_met_the_marker_before_its_end() -> None:
    here, there, repo, _, uid, sid = await _workers()
    here._symptom_extractor.meanwhile = [lambda: _meets_the_marker(here, there, uid, sid)]
    with pytest.raises(DiagnosisSessionNotFound):
        await _assess(here, uid, sid, SYMPTOMS)
    assert _holds_nothing(here) and await _nothing_is_stored(here, repo, uid)


async def test_mvp_121_an_end_leaves_nothing_on_a_worker_that_has_met_the_marker_before_its_answer() -> None:
    here, there, repo, _, uid, sid = await _workers()
    save = repo.save_completed_session

    async def _slow_answer(*args, **kwargs):
        await save(*args, **kwargs)
        await _meets_the_marker(here, there, uid, sid)

    repo.save_completed_session = _slow_answer
    with pytest.raises(DiagnosisSessionNotFound):
        await here.end_session(uid, sid, True)
    assert _holds_nothing(here) and await _nothing_is_stored(here, repo, uid)


async def test_mvp_121_a_read_from_before_the_erasure_fills_no_worker_that_has_met_the_marker_since() -> None:
    here, there, repo, _, uid, sid = await _workers()
    await here._forget_user(uid)  # as on a worker that has not seen the session yet
    ask = here._session_store.get_erasure

    async def _slow_answer(user_id):
        answer, here._session_store.get_erasure = await ask(user_id), ask
        await there.delete_user_data(uid)
        with pytest.raises(DiagnosisSessionNotFound):
            await here.start_session(uid, "assessment", {}, None)
        return answer

    here._session_store.get_erasure = _slow_answer
    with pytest.raises(DiagnosisSessionNotFound):
        await here.get_session_state(sid, uid)
    assert _holds_nothing(here)


@pytest.mark.parametrize("met_by", ["read", "write", "end"])
async def test_mvp_121_a_worker_that_met_the_marker_refuses_the_user_no_longer_than_the_marker_does(monkeypatch, met_by) -> None:
    """The direct delete route leaves the account alive."""
    monkeypatch.setattr(store_module, "ERASED_MARKER_TTL_SECONDS", 1)  # not the 2 h of this process itself
    here, there, repo, _, uid, sid = await _workers()
    save = here._session_store.try_save_session

    async def _erase_first(session):
        await there.delete_user_data(uid)
        return await save(session)

    if met_by == "read":
        await there.delete_user_data(uid)
    elif met_by == "write":
        here._session_store.try_save_session = _erase_first
    else:
        repo.meanwhile = [lambda: there.delete_user_data(uid)]
    if met_by == "write":
        assert (await _assess(here, uid, sid, CALM)).degraded == [NOT_STORED]
    else:
        with pytest.raises(DiagnosisSessionNotFound):
            await (here.end_session(uid, sid, True) if met_by == "end" else _assess(here, uid, sid, CALM))
    here._session_store.try_save_session = save
    assert here._erased_here(uid)
    await asyncio.sleep(1.1)
    start = await here.start_session(uid, "assessment", {}, None)
    assert start.session_number == 1 and (await _assess(here, uid, start.session_id, CALM)).degraded == []


async def test_mvp_121_an_answer_about_an_older_erasure_does_not_shorten_the_refusal() -> None:
    svc, uid = _svc(None, fakeredis.FakeServer()), uuid4()
    await svc.purge_user_caches(uid)
    svc._refuse_user(uid, 0.05)
    await asyncio.sleep(0.1)
    assert svc._erased_here(uid)


async def _unstored_session(svc, uid):
    """A session with one turn that only the memory of ``svc`` has: the store took no write."""
    save, svc._session_store.save_session_cas_merge = svc._session_store.save_session_cas_merge, _no_answer
    sid = (await svc.start_session(uid, "assessment", {}, None)).session_id
    assert (await _assess(svc, uid, sid)).degraded == [NOT_STORED]
    svc._session_store.save_session_cas_merge = save
    return sid


@pytest.mark.parametrize("call", ["turn", "end", "state"])
async def test_mvp_121_a_session_that_was_never_stored_does_not_outlive_the_marker(call) -> None:
    """The erasure did not know of it, so it has no mark of its own. The time of the erasure tells."""
    here, there, repo, publisher, uid, _ = await _workers()
    sid = await _unstored_session(here, uid)
    await there.delete_user_data(uid)
    await here._session_store._client.delete(_marker(uid))
    with pytest.raises(DiagnosisSessionNotFound):
        await {"turn": lambda: _assess(here, uid, sid, CALM), "end": lambda: here.end_session(uid, sid, True),
               "state": lambda: here.get_session_state(sid, uid)}[call]()
    assert _holds_nothing(here) and await _nothing_is_stored(here, repo, uid) and publisher.events == []


@pytest.mark.parametrize("call", ["history", "start", "extract"])
async def test_mvp_121_no_copy_on_another_worker_outlives_the_marker(call) -> None:
    here, there, repo, _, uid, sid = await _workers()
    await here.end_session(uid, sid, True)
    await _unstored_session(here, uid)
    await there.delete_user_data(uid)
    await here._session_store._client.delete(_marker(uid))
    if call == "history":
        assert (await here.get_history(uid, 10, True, True)).sessions == []
    elif call == "extract":
        await here.extract_symptoms(uid, sid, CALM, [], [])
    else:  # the account is alive: it starts from nothing
        start = await here.start_session(uid, "assessment", {}, None)
        assert start.session_number == 1 and list(here._active_sessions) == [start.session_id]
        await here._forget_user(uid)
    assert _holds_nothing(here)


async def test_mvp_121_a_stored_copy_from_before_the_erasure_that_redis_brings_back_is_not_used() -> None:
    """After a restart from an older snapshot Redis can have the session again."""
    here, there, _, _, uid, sid = await _workers()
    redis_client, key = here._session_store._client, here._session_store._session_key(sid)
    blob = await redis_client.get(key)
    await there.delete_user_data(uid)
    await redis_client.delete(_marker(uid), here._session_store._ended_key(sid))
    await redis_client.set(key, blob)
    for svc in (here, there):
        with pytest.raises(DiagnosisSessionNotFound):
            await svc.get_session_state(sid, uid)
        assert _holds_nothing(svc)


async def test_mvp_121_what_came_after_the_marker_stays_when_the_older_copies_go() -> None:
    here, there, _, _, uid, sid = await _workers()
    await here.end_session(uid, sid, True)
    old = await _unstored_session(here, uid)
    ask, here._session_store.get_erasure = here._session_store.get_erasure, _no_answer  # the older copies stay so far
    await there.delete_user_data(uid)
    await here._session_store._client.delete(_marker(uid))
    # An hour is the least that lies between the erasure and a session after the marker.
    erased = (datetime.now(timezone.utc) - timedelta(hours=3)).isoformat()
    await here._session_store._client.set(_time(uid), erased, ex=1000)
    past = datetime.now(timezone.utc) - timedelta(hours=4)
    here._active_sessions[old].started_at = past
    here._user_history[uid][0]["date"] = past.isoformat()
    for event in here._event_dispatcher.get_event_log(limit=1000):
        event.timestamp = past
    ended = (await here.start_session(uid, "assessment", {}, None)).session_id
    await _assess(here, uid, ended)
    kept = [e.event_id for e in here._event_dispatcher.get_event_log(limit=1000) if e.timestamp != past]
    live = (await here.start_session(uid, "assessment", {}, None)).session_id
    unread, ending = SessionState(user_id=uid), SessionState(user_id=uid)  # of other requests that are under way
    here._unread_crises[unread.session_id, uid], here._ending[ending.session_id] = unread, ending
    here._session_store.get_erasure = ask
    await here.end_session(uid, ended, True)
    assert list(here._active_sessions) == [live] and here._user_session_counts == {uid: 3}
    assert [e["session_id"] for e in (await here.get_history(uid, 10, True, True)).sessions] == [str(ended)]
    assert [e["session_id"] for e in here._user_history[uid]] == [str(ended)]  # that was not the answer of the rows
    assert list(here._unread_crises) == [(unread.session_id, uid)] and list(here._ending) == [ending.session_id]
    assert not ending.removed
    assert [e.event_id for e in here._event_dispatcher.get_event_log(limit=1000)][:len(kept)] == kept != []
    assert (await _assess(here, uid, live, CALM)).degraded == []


# --- 3. an end that waits for its transaction -----------------------------------------------------------------


@pytest.mark.parametrize("by", ["another-worker", "this-worker"])
async def test_mvp_121_an_end_that_waits_for_its_transaction_saves_nothing_after_the_erasure(by) -> None:
    here, there, repo, publisher, uid, sid = await _workers()
    repo.meanwhile = [lambda: (there if by == "another-worker" else here).delete_user_data(uid)]
    with capture_logs() as logs, pytest.raises(DiagnosisSessionNotFound):
        await here.end_session(uid, sid, True)
    assert _holds_nothing(here) and await _nothing_is_stored(here, repo, uid) and publisher.events == []
    assert not [e for e in logs if e["event"] == "session_record_persist_failed"]  # nothing was lost


async def test_mvp_121_an_end_whose_answer_comes_after_the_erasure_leaves_nothing_in_the_process() -> None:
    """The row was committed first, so the erasure has deleted it. The end must not fill the history again."""
    here, _, repo, _, uid, sid = await _workers()
    save = repo.save_completed_session

    async def _slow_answer(*args, **kwargs):
        await save(*args, **kwargs)
        await here.delete_user_data(uid)

    repo.save_completed_session = _slow_answer
    with pytest.raises(DiagnosisSessionNotFound):
        await here.end_session(uid, sid, True)
    assert _holds_nothing(here) and await _nothing_is_stored(here, repo, uid)


async def test_mvp_121_an_erasure_while_the_end_removes_its_session_leaves_nothing_in_the_process() -> None:
    here, _, repo, _, uid, sid = await _workers()
    delete = here._session_store.delete_session

    async def _erase_first(*args):
        await here.delete_user_data(uid)
        return await delete(*args)

    here._session_store.delete_session = _erase_first
    await here.end_session(uid, sid, True)
    assert _holds_nothing(here) and await _nothing_is_stored(here, repo, uid)


@pytest.mark.parametrize("fault", ["raises", "hangs"])
async def test_mvp_121_an_end_that_cannot_ask_for_the_marker_saves_nothing_and_can_be_repeated(monkeypatch, fault) -> None:
    """Fail closed. Nothing is lost: the session is still there."""
    monkeypatch.setattr(service_module, "STORE_WAIT_SECONDS", 0.2)
    here, _, repo, publisher, uid, sid = await _workers()
    store = here._session_store
    ask = store.get_erasure

    async def _broken(user_id):
        if fault == "hangs":
            await asyncio.sleep(60)
        raise redis.exceptions.ConnectionError("synthetic")

    async def _break() -> None:
        store.get_erasure = _broken

    repo.meanwhile = [_break]
    async with asyncio.timeout(10) as guard:
        with pytest.raises((redis.exceptions.ConnectionError, TimeoutError)):
            await here.end_session(uid, sid, True)
    assert not guard.expired()  # the end gives up by itself: the erasure waits for its transaction
    assert await repo.list_user_sessions(uid) == [] and publisher.events == [] and sid in here._active_sessions
    store.get_erasure = ask
    await here.end_session(uid, sid, True)
    assert len(await repo.list_user_sessions(uid)) == len(await repo.list_user_records(uid)) == 1


async def test_mvp_121_an_extraction_goes_on_when_nobody_can_say_whether_the_user_is_erased() -> None:
    """It stores nothing, and an error would make the caller send the message, and page, again."""
    here, _, _, publisher, uid, sid = await _workers()

    async def _broken(user_id):
        raise redis.exceptions.ConnectionError(f"synthetic {user_id}")

    here._session_store.get_erasure = _broken
    with capture_logs() as logs:
        result = await here.extract_symptoms(uid, sid, CRISIS_TEXT, [], [])
        assert (await here.get_history(uid, 10, True, True)).sessions == []
    assert result.risk_level is CrisisLevel.CRITICAL and len(publisher.events) == 1 and "synthetic" not in str(logs)


async def test_mvp_121_a_marker_that_cannot_be_set_fails_the_erasure() -> None:
    here, _, repo, _, uid, _ = await _workers()

    async def _broken(*args, **kwargs):
        raise redis.exceptions.ConnectionError("synthetic")

    here._session_store._client.set = _broken
    with pytest.raises(ErasureIncomplete) as failure:
        await here.delete_user_data(uid)
    assert set(failure.value.failed) == {"diagnosis_redis_session"} and _holds_nothing(here)


# --- 4. any order -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(40))
async def test_mvp_121_no_order_of_two_workers_brings_an_erased_user_back(monkeypatch, seed) -> None:
    """Turns, starts and ends on two workers while one of them erases, with a random pause before every step."""
    dice = random.Random(seed)

    async def _pause() -> None:
        for _ in range(dice.randrange(12)):
            await asyncio.sleep(0)

    here, there, repo, publisher, uid, sid = await _workers()
    other = uuid4()
    kept = (await there.start_session(other, "assessment", {}, None)).session_id
    execute, command, save, delete = (Pipeline.execute, FakeRedis.execute_command, InMemoryDiagnosisRepository.save_session,
                                      InMemoryDiagnosisRepository.delete_user_data)

    def _paused(call):
        async def _call(*args, **kwargs):
            await _pause()
            result = await call(*args, **kwargs)
            await _pause()
            return result
        return _call

    for owner, name, call in ((Pipeline, "execute", execute), (FakeRedis, "execute_command", command),
                              (InMemoryDiagnosisRepository, "save_session", save),
                              (InMemoryDiagnosisRepository, "delete_user_data", delete)):
        monkeypatch.setattr(owner, name, _paused(call))

    async def _start(svc) -> None:
        started = await svc.start_session(uid, "assessment", {}, None)
        await _assess(svc, uid, started.session_id, CALM)
        await svc.end_session(uid, started.session_id, True)

    calls = [lambda: _assess(here, uid, sid, CALM), lambda: _assess(there, uid, sid, CRISIS_TEXT),
             lambda: here.end_session(uid, sid, True), lambda: there.end_session(uid, sid, True),
             lambda: _start(here), lambda: _start(there), lambda: here.delete_user_data(uid)]
    dice.shuffle(calls)

    async def _run(call):
        await _pause()
        return await call()

    done = await asyncio.wait_for(asyncio.gather(*(_run(call) for call in calls), return_exceptions=True), 60)
    monkeypatch.undo()
    for svc in (here, there):
        await svc.finish_crisis_pages()
        if svc._erased_here(uid):  # it has erased the user, or has met the marker: whatever ended later left nothing
            assert _knows_nothing_of(svc, uid)
    assert here._erased_here(uid)
    unexpected = [e for e in done if isinstance(e, BaseException)
                  and not isinstance(e, (DiagnosisSessionNotFound, store_module.SessionPersistConflict))]
    assert unexpected == []
    assert (await here._session_store._client.keys(f"*{uid}*")) == [] and await repo.list_user_sessions(uid) == []
    assert await repo.list_user_records(uid) == []
    assert await here._session_store._client.keys("solace:diagnosis:session:*") == [f"solace:diagnosis:session:{kept}"]
    for svc in (here, there):
        with pytest.raises(DiagnosisSessionNotFound):
            await svc.start_session(uid, "assessment", {}, None)
        assert _knows_nothing_of(svc, uid)
    assert (await _assess(there, other, kept, CALM)).degraded == []
