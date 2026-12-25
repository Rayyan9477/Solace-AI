"""MVP-252: the diagnosis Redis blob holds no plaintext messages or flags and stops growing with every turn."""
from __future__ import annotations

import json
from datetime import UTC, datetime
from uuid import uuid4

import fakeredis
import fakeredis.aioredis
import pytest
from pydantic import ValidationError
from structlog.testing import capture_logs

from services.diagnosis_service.src import main as diagnosis_main
from services.diagnosis_service.src.domain.models import SessionState
from services.diagnosis_service.src.domain.service import CRISIS_SAFETY_QUESTION, DiagnosisService
from services.diagnosis_service.src.domain.symptom_extractor import (
    SymptomExtractor,
    SymptomExtractorSettings,
)
from services.diagnosis_service.src.infrastructure.redis_session_repository import (
    DiagnosisSessionRedisSettings,
    DiagnosisSessionStore,
    adopt_stored_copy,
    build_session_store,
)
from services.diagnosis_service.src.main import (
    DiagnosisServiceAppSettings,
    build_diagnosis_components,
)
from services.diagnosis_service.src.schemas import (
    DiagnosisPhase,
    DifferentialDTO,
    HypothesisDTO,
    ReasoningStep,
    ReasoningStepResultDTO,
    SymptomDTO,
    SymptomType,
)
from services.diagnosis_service.tests.fixtures import InMemoryDiagnosisRepository
from services.diagnosis_service.tests.runtime_fakes import CapturingPublisher, fake_runtime
from solace_clinical.phrases import load_phrase_set
from solace_common.enums import CrisisLevel
from solace_infrastructure.runtime import StartupDependencyError
from solace_security.phi_codec import PHICodec, PHIDecryptError

MARKER = "zqxmarker"
CRISIS_TEXT = f"{next(p.text for p in load_phrase_set().positive if p.min_level is CrisisLevel.CRITICAL)}. {MARKER}"
CALM = f"We planted tomatoes and watched a film on Saturday {MARKER}"
FIELD = "diagnosis_session_blob"


def _codec(key_id: str = "test-k1", *, strict: bool = True) -> PHICodec:
    keys = {"test-k1": bytes(range(32)), "test-k2": b"\x02" * 32}
    return PHICodec(active_key_id=key_id, keys={key_id: keys[key_id]}, search_salt=b"s" * 16, allow_plaintext=not strict)


@pytest.fixture
def phi_codec() -> PHICodec:
    return _codec()


def _redis(server: fakeredis.FakeServer | None = None):
    return fakeredis.aioredis.FakeRedis(server=server or fakeredis.FakeServer(), decode_responses=True)


def _key(session_id) -> str:
    return f"solace:diagnosis:session:{session_id}"


def _step(step: ReasoningStep, text: str) -> ReasoningStepResultDTO:
    return ReasoningStepResultDTO(step=step, input_summary=text, output_summary=text, details={"note": text})


def _turn(text: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": text}, {"role": "assistant", "content": f"reply to {text}"}]


def _full_session() -> SessionState:
    """A session that has a value in every field."""
    return SessionState(
        user_id=uuid4(), session_number=3, phase=DiagnosisPhase.CRISIS,
        symptoms=[SymptomDTO(symptom_id=uuid4(), name=MARKER, description=MARKER, symptom_type=SymptomType.EMOTIONAL)],
        differential=DifferentialDTO(primary=HypothesisDTO(hypothesis_id=uuid4(), name=MARKER, confidence="0.6")),
        messages=_turn(MARKER), reasoning_history=[_step(step, MARKER) for step in ReasoningStep],
        safety_flags=["self_harm", MARKER], crisis_watch_turns_left=2, crisis_watch_until=datetime.now(UTC),
        phase_before_crisis=DiagnosisPhase.HISTORY)


def _svc(store, **parts) -> DiagnosisService:
    return DiagnosisService(symptom_extractor=SymptomExtractor(SymptomExtractorSettings()), session_store=store,
                            event_publisher=CapturingPublisher().publish, **parts)


async def _started(svc):
    await svc.initialize()
    uid = uuid4()
    return uid, (await svc.start_session(uid, "assessment", {}, None)).session_id


async def _assess(svc, uid, sid, message=CALM):
    return await svc.assess(user_id=uid, session_id=sid, message=message, conversation_history=[], existing_symptoms=[],
                            current_phase=DiagnosisPhase.RAPPORT, current_differential=None, user_context={})


# --- 1. the envelope ----------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mvp_252_blob_is_ciphertext(phi_codec) -> None:
    client = _redis()
    store = DiagnosisSessionStore(client=client, codec=phi_codec)
    session = SessionState(user_id=uuid4(), messages=[{"role": "user", "content": "my secret worry"}], safety_flags=["self_harm"])
    await store.save_session_cas_merge(session)
    raw = await client.get(f"solace:diagnosis:session:{session.session_id}")
    assert "my secret worry" not in raw and "self_harm" not in raw
    envelope = json.loads(raw)
    assert envelope["user_id"] == str(session.user_id) and envelope["enc"].startswith("enc:v1:") and envelope["version"] == 1
    loaded = await store.get_session(session.session_id)
    assert loaded.messages[-1]["content"] == "my secret worry" and loaded.safety_flags == ["self_harm"]


@pytest.mark.asyncio
async def test_mvp_252_only_the_owner_and_the_write_are_readable_and_every_field_survives(phi_codec) -> None:
    client, session = _redis(), _full_session()
    store = build_session_store(client, codec=phi_codec)
    await store.save_session_cas_merge(session)
    raw = await client.get(_key(session.session_id))
    envelope = json.loads(raw)
    assert set(envelope) == {"user_id", "version", "write_id", "enc"} and envelope["write_id"] == session.write_id
    assert MARKER not in raw and "crisis" not in raw
    assert await store.get_session(session.session_id) == session
    assert MARKER in phi_codec.decrypt(envelope["enc"], field=FIELD, owner_id=session.user_id)
    for key in await client.keys("*"):  # nothing else in Redis holds text either
        assert MARKER not in str(await client.smembers(key) if "user_sessions" in key else await client.get(key))


@pytest.mark.asyncio
@pytest.mark.parametrize("damage", ["another-key", "another-owner", "another-session", "clear", "clear-inside", "no-user", "no-json"])
async def test_mvp_252_a_blob_that_cannot_be_trusted_is_unreadable(phi_codec, damage) -> None:
    client, session, other = _redis(), _full_session(), _full_session()
    store = DiagnosisSessionStore(client=client, codec=phi_codec)
    other.user_id = session.user_id
    await store.save_session_cas_merge(session)
    await store.save_session_cas_merge(other)
    key = _key(session.session_id)
    envelope = json.loads(await client.get(key))
    clear = phi_codec.decrypt(envelope["enc"], field=FIELD, owner_id=session.user_id)
    if damage == "another-key":
        store = DiagnosisSessionStore(client=client, codec=_codec("test-k2"))
    elif damage == "another-session":
        await client.set(key, await client.get(_key(other.session_id)))
    elif damage in ("clear", "no-json"):
        await client.set(key, clear if damage == "clear" else clear[:-1])
    else:
        change = {"another-owner": {"user_id": str(uuid4())}, "clear-inside": {"enc": clear}, "no-user": {"user_id": ""}}
        await client.set(key, json.dumps({**envelope, **change[damage]}))
    with pytest.raises(PHIDecryptError) as failure:  # a ValueError would be a 400, as if the client were wrong
        await store.get_session(session.session_id)
    assert MARKER not in f"{failure.value!r} {failure.value.__cause__!r}"


@pytest.mark.asyncio
async def test_mvp_252_a_clear_blob_is_read_outside_strict_and_encrypted_by_the_next_write() -> None:
    client, session = _redis(), _full_session()
    await DiagnosisSessionStore(client=client).save_session_cas_merge(session)
    assert MARKER in await client.get(_key(session.session_id))  # written before the codec came
    store = DiagnosisSessionStore(client=client, codec=_codec(strict=False))
    loaded = await store.get_session(session.session_id)
    assert loaded == session
    await store.save_session_cas_merge(loaded)
    assert MARKER not in await client.get(_key(session.session_id)) and loaded.version == 2


@pytest.mark.asyncio
async def test_mvp_252_a_store_without_the_codec_does_not_read_an_encrypted_blob(phi_codec) -> None:
    client, session = _redis(), _full_session()
    await DiagnosisSessionStore(client=client, codec=phi_codec).save_session_cas_merge(session)
    with pytest.raises(PHIDecryptError):
        await DiagnosisSessionStore(client=client).get_session(session.session_id)


@pytest.mark.parametrize("environment", ["staging", "production"])
def test_mvp_252_strict_store_requires_a_codec(monkeypatch, phi_codec, environment) -> None:
    monkeypatch.setenv("ENVIRONMENT", environment)
    with pytest.raises(RuntimeError, match="PHI codec"):
        DiagnosisSessionStore(client=_redis())
    with pytest.raises(RuntimeError, match="PHI codec"):
        build_session_store(_redis())
    assert build_session_store(_redis(), codec=phi_codec) is not None


@pytest.mark.asyncio
async def test_mvp_252_a_store_without_the_codec_warns_once() -> None:
    with capture_logs() as logs:
        store = DiagnosisSessionStore(client=_redis())
        for _ in range(3):
            await store.save_session_cas_merge(_full_session())
    assert [e["log_level"] for e in logs if e["event"] == "diagnosis_session_store_without_phi_codec"] == ["warning"]
    with capture_logs() as logs:
        DiagnosisSessionStore(client=_redis(), codec=_codec())
    assert logs == []


@pytest.mark.asyncio
async def test_mvp_252_the_end_and_the_erasure_find_the_encrypted_sessions(phi_codec) -> None:
    client = _redis()
    store, first, second = DiagnosisSessionStore(client=client, codec=phi_codec), _full_session(), _full_session()
    second.user_id = first.user_id
    await store.save_session_cas_merge(first)
    await store.save_session_cas_merge(second)
    await store.delete_session(first.session_id)
    assert await client.smembers(f"solace:diagnosis:user_sessions:{first.user_id}") == {str(second.session_id)}
    assert await store.delete_user_data(first.user_id) == 1
    # WS-16.13: the marks of the erasure and of its session, which name nobody and hold nothing
    assert set(await client.keys("*")) == {store._erased_key(first.user_id), store._erasure_time_key(first.user_id),
                                           store._ended_key(second.session_id)}


# --- 2. the service on an encrypted store -------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mvp_252_a_crisis_turn_is_stored_encrypted_and_seen_by_another_worker(monkeypatch, phi_codec) -> None:
    monkeypatch.setenv("ENVIRONMENT", "production")
    server = fakeredis.FakeServer()
    here, there = (_svc(DiagnosisSessionStore(client=_redis(server), codec=phi_codec)) for _ in range(2))
    uid, sid = await _started(here)
    assert (await _assess(here, uid, sid, CRISIS_TEXT)).degraded == []
    raw = await _redis(server).get(_key(sid))
    assert MARKER not in raw and "crisis" not in raw
    after = await _assess(there, uid, sid)
    assert after.phase is DiagnosisPhase.CRISIS and after.next_question == CRISIS_SAFETY_QUESTION
    assert there._active_sessions[sid].crisis_watch_turns_left == 2 and there._active_sessions[sid].safety_flags


@pytest.mark.asyncio
async def test_mvp_252_a_conflict_is_merged_from_the_encrypted_copy(phi_codec) -> None:
    server = fakeredis.FakeServer()
    here, there = (DiagnosisSessionStore(client=_redis(server), codec=phi_codec) for _ in range(2))
    ours = _full_session()
    await here.save_session_cas_merge(ours)
    theirs = await there.get_session(ours.session_id)
    theirs.safety_flags.append("theirs")
    theirs.messages += _turn("theirs")
    ours.messages += _turn("ours")
    await there.save_session_cas_merge(theirs)
    await here.save_session_cas_merge(ours)
    stored = await there.get_session(ours.session_id)
    assert "theirs" in stored.safety_flags and stored.version == 3
    assert stored.messages == [*_turn(MARKER), *_turn("theirs"), *_turn("ours")]


@pytest.mark.asyncio
@pytest.mark.parametrize("message", [CALM, CRISIS_TEXT], ids=["ordinary", "crisis"])
async def test_mvp_252_an_unreadable_blob_never_fails_a_turn_of_a_session_in_memory(phi_codec, message) -> None:
    client = _redis()
    svc = _svc(DiagnosisSessionStore(client=client, codec=phi_codec))
    uid, sid = await _started(svc)
    svc._session_store._codec = _codec("test-k2")
    with capture_logs() as logs:
        result = await _assess(svc, uid, sid, message)
    assert result.degraded == ["session_store_unavailable", "session_persist_failed"] and result.response_text
    assert (result.phase is DiagnosisPhase.CRISIS) is (message == CRISIS_TEXT)
    assert {e["error_type"] for e in logs if e["event"] == "diagnosis_session_load_failed"} == {"PHIDecryptError"}
    assert MARKER not in json.dumps(logs, default=str)


# --- 3. the limits ------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mvp_252_blob_stops_growing(phi_codec) -> None:
    client = _redis()
    svc = _svc(DiagnosisSessionStore(client=client, codec=phi_codec))
    uid, sid = await _started(svc)
    sizes = []
    for i in range(40):
        await _assess(svc, uid, sid, f"I feel tired and sad today {i}")
        sizes.append(len(await client.get(_key(sid))))
    assert max(sizes[30:]) < 1.2 * sizes[29]
    session = svc._active_sessions[sid]
    assert len(session.messages) == 50 and session.messages[-2]["content"].endswith(" 39")
    assert [r.step for r in session.reasoning_history] == list(ReasoningStep) * 2


@pytest.mark.asyncio
async def test_mvp_252_the_limits_do_not_change_what_the_end_reports(phi_codec) -> None:
    """The count is that of the whole session. The stored transcript has the last turns, and says how many there were."""
    repo, small = InMemoryDiagnosisRepository(), DiagnosisSessionRedisSettings(max_messages=6)
    svc = _svc(DiagnosisSessionStore(small, client=_redis(), codec=phi_codec), repository=repo)
    uid, sid = await _started(svc)
    for i in range(7):
        await _assess(svc, uid, sid, f"{CALM} {i}")
    svc._active_sessions.clear()  # the next call reads the stored session, as another worker does
    assert (await svc.end_session(uid, sid, True)).messages_exchanged == 14
    saved = await repo.get_session(sid)
    assert [m["content"] for m in saved.messages if m["role"] == "user"] == [f"{CALM} {i}" for i in (4, 5, 6)]
    assert saved.metadata == {"messages_total": 14}


@pytest.mark.asyncio
async def test_mvp_252_a_flag_is_kept_once(phi_codec) -> None:
    svc = _svc(DiagnosisSessionStore(client=_redis(), codec=phi_codec))
    uid, sid = await _started(svc)
    for _ in range(3):
        assert (await _assess(svc, uid, sid, CRISIS_TEXT)).safety_flags  # every crisis turn still reports its own
    flags = (await svc._session_store.get_session(sid)).safety_flags
    assert flags and len(set(flags)) == len(flags)


@pytest.mark.asyncio
async def test_mvp_252_a_session_without_a_store_is_limited_too() -> None:
    svc = _svc(None)
    uid, sid = await _started(svc)
    svc._active_sessions[sid].messages = [m for i in range(40) for m in _turn(str(i))]
    await _assess(svc, uid, sid)
    assert len(svc._active_sessions[sid].messages) == 50
    assert (await svc.end_session(uid, sid, False)).messages_exchanged == 82


@pytest.mark.asyncio
@pytest.mark.parametrize("limit, kept", [(4, ["3", "4"]), (5, ["3", "4"]), (6, ["2", "3", "4"]), (50, list("01234"))])
async def test_mvp_252_a_turn_is_never_cut_in_two(phi_codec, limit, kept) -> None:
    store = DiagnosisSessionStore(DiagnosisSessionRedisSettings(max_messages=limit, max_reasoning_steps=2 * limit),
                                  client=_redis(), codec=phi_codec)
    session = SessionState(user_id=uuid4(), messages=[m for i in range(5) for m in _turn(str(i))],
                           reasoning_history=[_step(step, str(i)) for i in range(5) for step in ReasoningStep])
    await store.save_session_cas_merge(session)
    stored = await store.get_session(session.session_id)
    assert stored.messages == [m for name in kept for m in _turn(name)]
    assert [r.input_summary for r in stored.reasoning_history] == [n for n in kept for _ in ReasoningStep]
    assert stored.messages_total == session.messages_total == 10 and stored.steps_total == 20
    assert len(session.messages) == 10  # a write changes nothing in the session that is being used


@pytest.mark.parametrize("name, value", [("MAX_MESSAGES", "1"), ("MAX_REASONING_STEPS", "3")])
def test_mvp_252_the_limits_come_from_the_environment_and_keep_at_least_one_turn(monkeypatch, name, value) -> None:
    monkeypatch.setenv("DIAGNOSIS_SESSION_STORE_MAX_MESSAGES", "20")
    monkeypatch.setenv("DIAGNOSIS_SESSION_STORE_MAX_REASONING_STEPS", "12")
    settings = DiagnosisSessionRedisSettings()
    assert (settings.max_messages, settings.max_reasoning_steps) == (20, 12)
    assert DiagnosisSessionStore(settings, client=_redis()).settings is settings
    monkeypatch.setenv(f"DIAGNOSIS_SESSION_STORE_{name}", value)
    with pytest.raises(ValidationError):
        DiagnosisSessionRedisSettings()


# --- 4. a worker whose copy is behind the limited list ------------------------------------------------------


def _workers(phi_codec, count: int = 2):
    """Services of several workers on one Redis, with room for three turns and for the steps of two."""
    server = fakeredis.FakeServer()
    settings = DiagnosisSessionRedisSettings(max_messages=6, max_reasoning_steps=8)
    return [_svc(DiagnosisSessionStore(settings, client=_redis(server), codec=phi_codec)) for _ in range(count)]


async def _stored(svc, sid) -> tuple[list[str], SessionState]:
    session = await svc._session_store.get_session(sid)
    kept = [m["content"] for m in session.messages if m["role"] == "user"]
    # The steps are those of the last two of these turns: each first step names the length of its message.
    assert [r.input_summary for r in session.reasoning_history if r.step is ReasoningStep.ANALYZE] == [
        f"Message: {len(text)} chars" for text in kept[-2:]]
    assert session.steps_total == 2 * session.messages_total
    return kept, session


@pytest.mark.asyncio
@pytest.mark.parametrize("read_first", [False, True])
@pytest.mark.parametrize("turns", [1, 2, 3, 6])
async def test_mvp_252_turns_that_the_limit_has_cut_off_do_not_come_back(phi_codec, turns, read_first) -> None:
    here, there = _workers(phi_codec)
    uid, sid = await _started(here)
    texts = [f"{CALM} {'z' * i}" for i in range(3 + turns + 1)]
    for text in texts[:3]:
        await _assess(here, uid, sid, text)
    for text in texts[3:-1]:
        await _assess(there, uid, sid, text)
    if read_first:
        await here.get_session_state(sid, uid)
        assert here._active_sessions[sid] == (await _stored(there, sid))[1]
    assert (await _assess(here, uid, sid, texts[-1])).degraded == []
    kept, session = await _stored(there, sid)
    assert kept == texts[-3:] and session.messages_total == 2 * len(texts)
    assert here._active_sessions[sid].messages == session.messages  # the memory has the limits of the store


@pytest.mark.asyncio
async def test_mvp_252_a_worker_that_has_only_read_the_session_brings_no_old_turn_back(phi_codec) -> None:
    here, there = _workers(phi_codec)
    uid, sid = await _started(here)
    texts = ["z" * i for i in range(1, 10)]
    for text in texts[:2]:
        await _assess(here, uid, sid, text)
    await there.get_session_state(sid, uid)  # the first read fills the memory, the next one updates it
    await _assess(here, uid, sid, texts[2])
    await there.get_session_state(sid, uid)
    for text in texts[3:-1]:
        await _assess(here, uid, sid, text)
    await _assess(there, uid, sid, texts[-1])
    kept, session = await _stored(here, sid)
    assert kept == texts[-3:] and session.messages_total == 2 * len(texts)


@pytest.mark.asyncio
async def test_mvp_252_a_turn_that_was_not_stored_is_kept_over_several_reads(phi_codec) -> None:
    here, there = _workers(phi_codec)
    uid, sid = await _started(here)
    await _assess(here, uid, sid, "1")
    store = here._session_store
    good, store.save_session_cas_merge = store.save_session_cas_merge, None  # any use fails
    await _assess(here, uid, sid, "unstored")
    store.save_session_cas_merge = good
    theirs = ["there" + "z" * i for i in range(7)]
    for text in theirs:
        await _assess(there, uid, sid, text)
        await here.get_session_state(sid, uid)
    await _assess(here, uid, sid, "last one")
    kept, session = await _stored(there, sid)
    assert kept == [theirs[-1], "unstored", "last one"] and session.messages_total == 2 * 10


def test_mvp_252_a_stored_turn_that_redis_has_lost_is_kept_if_it_is_not_older_than_the_stored_list() -> None:
    """The first stored turn is the third of the session. Here the third is another one, so Redis has lost it."""
    session = SessionState(user_id=uuid4(), messages=[*_turn("1"), *_turn("2"), *_turn("3")], messages_stored=6)
    adopt_stored_copy(session, SessionState(session_id=session.session_id, user_id=session.user_id, version=9,
                                            messages=_turn("theirs"), messages_dropped=4))
    assert session.messages == [*_turn("theirs"), *_turn("3")]
    assert (session.messages_total, session.messages_stored) == (8, 6)


@pytest.mark.asyncio
@pytest.mark.parametrize("turns", [1, 3, 6])
async def test_mvp_252_a_turn_that_was_not_stored_joins_a_limited_list_once(phi_codec, turns) -> None:
    """Even if nothing that both workers have is left in the stored list."""
    here, there = _workers(phi_codec)
    uid, sid = await _started(here)
    for name in ("1", "2", "3"):
        await _assess(here, uid, sid, name)
    store = here._session_store
    good, store.save_session_cas_merge = store.save_session_cas_merge, None  # any use fails
    assert (await _assess(here, uid, sid, "unstored")).degraded == ["session_persist_failed"]
    store.save_session_cas_merge = good
    theirs = ["there" + "z" * i for i in range(turns)]
    for text in theirs:
        await _assess(there, uid, sid, text)
    await _assess(here, uid, sid, "last one")
    kept, session = await _stored(there, sid)
    assert kept == ["3", *theirs, "unstored", "last one"][-3:] and session.messages_total == 2 * (5 + turns)
    end = await here.end_session(uid, sid, False)
    assert end.messages_exchanged == 2 * (5 + turns)


@pytest.mark.asyncio
async def test_mvp_252_a_conflict_over_a_limited_list_keeps_the_newest_turn_of_both(phi_codec) -> None:
    here, there = _workers(phi_codec)
    uid, sid = await _started(here)
    for name in ("1", "2", "3"):
        await _assess(here, uid, sid, name)
    store = here._session_store
    good = store.try_save_session

    async def _after_two_turns_there(session):
        store.try_save_session = good
        await _assess(there, uid, sid, "there 1")
        await _assess(there, uid, sid, "there two")
        return await good(session)

    store.try_save_session = _after_two_turns_there
    assert (await _assess(here, uid, sid, "here")).degraded == []
    kept, session = await _stored(there, sid)
    assert kept == ["there 1", "there two", "here"] and session.messages_total == 12
    assert here._active_sessions[sid].messages[-6:] == session.messages


@pytest.mark.asyncio
async def test_mvp_252_an_older_limited_copy_does_not_throw_the_session_back(phi_codec) -> None:
    """Redis comes back with an older copy of the key: the later turns are still in memory here."""
    [svc] = _workers(phi_codec, 1)
    client = svc._session_store._client
    uid, sid = await _started(svc)
    for i in range(5):
        await _assess(svc, uid, sid, str(i))
    before = await client.get(_key(sid))
    for i in (5, 6):
        await _assess(svc, uid, sid, str(i))
    session = svc._active_sessions[sid]
    session.phase = DiagnosisPhase.ASSESSMENT
    await svc._session_store.save_session_cas_merge(session)
    await client.set(_key(sid), before)
    assert (await svc.get_session_state(sid, uid))["phase"] == DiagnosisPhase.ASSESSMENT.value
    await _assess(svc, uid, sid, "7")
    kept, stored = await _stored(svc, sid)
    assert kept == ["5", "6", "7"] and stored.messages_total == 16


@pytest.mark.asyncio
async def test_mvp_252_the_same_words_again_and_again_are_counted_right(phi_codec) -> None:
    """Turns are told apart by their content, and here all of them are the same."""
    here, there = _workers(phi_codec)
    uid, sid = await _started(here)
    for svc in (here, here, here, there, there, here):
        assert (await _assess(svc, uid, sid, "yes")).degraded == []
    kept, stored = await _stored(there, sid)
    assert kept == ["yes"] * 3 and stored.messages_total == 12


# --- 5. the start of the service ----------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(("service_env", "bare_env"), [("production", "test"), ("staging", "test"),
                                                       ("development", "production")])
async def test_mvp_252_a_strict_start_checks_redis_and_then_the_codec(monkeypatch, service_env, bare_env) -> None:
    monkeypatch.setenv("ENVIRONMENT", bare_env)
    settings = DiagnosisServiceAppSettings(environment=service_env)
    parts = {"pg_pool": object(), "event_plane": CapturingPublisher(), "environment": service_env}
    with pytest.raises(StartupDependencyError, match="phi_codec"):
        await build_diagnosis_components(fake_runtime(redis=_redis(), **parts), settings)
    if service_env != "development":
        with pytest.raises(StartupDependencyError, match="redis"):
            await build_diagnosis_components(fake_runtime(**parts), settings)


@pytest.mark.asyncio
@pytest.mark.parametrize("with_codec", [True, False])
async def test_mvp_252_the_composed_service_writes_nothing_in_clear(monkeypatch, with_codec) -> None:
    monkeypatch.setattr(diagnosis_main, "load_lexicon", lambda: None)
    client = _redis()
    runtime = fake_runtime(redis=client, phi_codec=_codec(strict=False) if with_codec else None)
    svc = (await build_diagnosis_components(runtime, DiagnosisServiceAppSettings())).service
    uid, sid = await _started(svc)
    result = await _assess(svc, uid, sid)
    check, critical = runtime.readiness_checks["diagnosis_session_store"]
    assert (await check())[0] is with_codec and critical is True and result.degraded == []
    assert await client.exists(_key(sid)) == int(with_codec)
    assert not with_codec or MARKER not in await client.get(_key(sid))
