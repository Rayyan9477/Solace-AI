"""MVP-320: the Redis session blob holds no plaintext transcript and does not grow without bound."""
from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import fakeredis
import fakeredis.aioredis
import httpx
import pytest
from pydantic import ValidationError
from structlog.testing import capture_logs

from services.therapy_service.src import main as therapy_main
from services.therapy_service.src.domain.models import SessionState
from services.therapy_service.src.domain.session_manager import SessionErased
from services.therapy_service.src.infrastructure.redis_session_repository import (
    RedisSessionRepository,
    RedisSessionRepositorySettings,
    build_session_store,
    marker_key,
)
from services.therapy_service.src.infrastructure.repository import create_unit_of_work
from services.therapy_service.src.schemas import (
    HomeworkDTO,
    RiskLevel,
    SessionPhase,
    TechniqueDTO,
    TherapyModality,
)
from services.therapy_service.tests.runtime_fakes import (
    AnsweringLLM,
    CapturingPublisher,
    fake_runtime,
)
from services.therapy_service.tests.test_mvp_190_durable_plans_and_risk import (
    CRITICAL_TEXT,
    ELEVATED_TEXT,
    NORMAL,
    _orch,
)
from services.therapy_service.tests.test_mvp_192_removed_sessions import _at_exec
from solace_clinical import crisis_resources, screen_text
from solace_infrastructure.runtime import StartupDependencyError
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user
from solace_security.phi_codec import (
    PHICodec,
    PHIDecryptError,
    get_phi_codec,
    reset_phi_codec,
)

MARK = "zqxmarker"
FIELD = "therapy_session_blob"


@pytest.fixture(scope="module", autouse=True)
def _warm_lexicon() -> None:
    screen_text("warm up")


@pytest.fixture
def phi_codec(monkeypatch) -> Iterator[PHICodec]:
    monkeypatch.setenv("ENCRYPTION_MASTER_KEY", "ab" * 32)
    monkeypatch.setenv("ENCRYPTION_KEY_ID", "test-k1")
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", "cd" * 16)
    reset_phi_codec()
    yield get_phi_codec(strict=True)
    reset_phi_codec()


def _other_codec(*, strict: bool = True) -> PHICodec:
    return PHICodec(active_key_id="test-k2", keys={"test-k2": b"\x02" * 32}, search_salt=b"s" * 16,
                    allow_plaintext=not strict)


def _redis(server: fakeredis.FakeServer | None = None):
    return fakeredis.aioredis.FakeRedis(server=server or fakeredis.FakeServer(), decode_responses=True)


def _key(session_id) -> str:
    return f"solace:therapy:session:{session_id}"


def _full_session(**values) -> SessionState:
    """A session that has a value in every field."""
    technique = TechniqueDTO(technique_id=uuid4(), name=MARK, modality=TherapyModality.CBT,
                             category="cognitive_restructuring", description=MARK)
    return SessionState(**{
        "user_id": uuid4(), "session_number": 3, "current_phase": SessionPhase.WORKING, "mood_rating": 4,
        "agenda_items": [MARK], "topics_covered": [MARK], "skills_practiced": [MARK], "insights_gained": [MARK],
        "techniques_used": [technique],
        "homework_assigned": [HomeworkDTO(homework_id=uuid4(), title=MARK, description=MARK, technique_id=uuid4())],
        "messages": [{"role": "user", "content": MARK}], "phase_history": [{"trigger": MARK}],
        "current_risk": RiskLevel.HIGH, "safety_flags": ["self_harm"], "engagement_score": 0.5, "session_rating": 4.0,
        "crisis_watch_turns_left": 2, "crisis_watch_until": datetime(2026, 1, 1, 12, 30, tzinfo=UTC),
        "checkin_turns_left": 1, "checkin_until": datetime(2026, 1, 1, 12, 45, tzinfo=UTC), "risk_seen_here": True,
        "chat_session_id": uuid4(), "risk_chats": {uuid4(): datetime(2026, 1, 1, 12, 0, tzinfo=UTC)},
        **values})


# ---- The envelope ----

@pytest.mark.asyncio
async def test_mvp_320_blob_is_ciphertext(phi_codec) -> None:
    client = fakeredis.aioredis.FakeRedis(decode_responses=True)
    store = RedisSessionRepository(client=client, codec=phi_codec)
    session = SessionState(user_id=uuid4(), messages=[{"role": "user", "content": "my secret worry"}])
    await store.save_session_cas_merge(session)
    raw = await client.get(f"solace:therapy:session:{session.session_id}")
    assert "my secret worry" not in raw
    envelope = json.loads(raw)
    assert envelope["user_id"] == str(session.user_id) and envelope["enc"].startswith("enc:v1:") and envelope["version"] == 1
    assert (await store.get_session(session.session_id)).messages[-1]["content"] == "my secret worry"


@pytest.mark.parametrize("write", ["save_session_cas_merge", "save_session"])
async def test_mvp_320_only_the_owner_and_the_version_are_readable_and_every_field_survives(phi_codec, write) -> None:
    client, session = _redis(), _full_session()
    store = build_session_store(client, codec=phi_codec)
    await getattr(store, write)(session)
    raw = await client.get(_key(session.session_id))
    envelope = json.loads(raw)
    assert set(envelope) == {"user_id", "version", "enc"} and envelope["version"] == session.version
    assert not [word for word in (MARK, "self_harm", "HIGH", "working") if word in raw]
    assert await store.get_session(session.session_id) == session
    assert await store.get_active_sessions(session.user_id) == [session] == await store.get_active_sessions()
    assert MARK in phi_codec.decrypt(envelope["enc"], field=FIELD, owner_id=session.user_id)
    for key in await client.keys("*"):  # nothing else in Redis holds text either
        assert MARK not in str(await client.smembers(key) if "user_sessions" in key else await client.get(key))


DAMAGES = ["another-key", "another-owner", "another-session", "clear", "clear-inside", "no-user", "no-json"]


async def _damage(damage: str, client, codec, session) -> RedisSessionRepository:
    """Spoil the stored session; returns the store that has to read it."""
    key, store = _key(session.session_id), RedisSessionRepository(client=client, codec=codec)
    envelope = json.loads(await client.get(key))
    clear = codec.decrypt(envelope["enc"], field=FIELD, owner_id=session.user_id)
    if damage == "another-key":
        return RedisSessionRepository(client=client, codec=_other_codec())
    if damage == "another-session":
        other = _full_session(user_id=session.user_id)
        await store.save_session_cas_merge(other)
        await client.set(key, await client.get(_key(other.session_id)))
    elif damage in ("clear", "no-json"):
        await client.set(key, clear if damage == "clear" else clear[:-1])
    else:
        change = {"another-owner": {"user_id": str(uuid4())}, "clear-inside": {"enc": clear}, "no-user": {"user_id": ""}}
        await client.set(key, json.dumps({**envelope, **change[damage]}))
    return store


@pytest.mark.parametrize("damage", DAMAGES)
async def test_mvp_320_a_blob_that_cannot_be_trusted_is_unreadable_and_is_never_overwritten(phi_codec, damage) -> None:
    """Nobody knows its risk, so no write may take its place. It can still be deleted, and then counts as HIGH."""
    client, session = _redis(), _full_session()
    await RedisSessionRepository(client=client, codec=phi_codec).save_session_cas_merge(session)
    store = await _damage(damage, client, phi_codec, session)
    before = await client.get(_key(session.session_id))
    calls = [store.get_session(session.session_id), store.remove_session(session.session_id, session.version)]
    calls += [store.try_save_session(session)]
    session.version = 0
    calls += [store.save_session_cas_merge(session)]
    for call in calls:
        with pytest.raises(PHIDecryptError) as failure:  # a ValueError would be a 400, as if the client were wrong
            await call
        chained = failure.value.__context__
        assert MARK not in f"{failure.value!r} {chained!r} {vars(chained) if chained else ''}"  # a JSON error holds the text
    assert await client.get(_key(session.session_id)) == before
    assert await store.remove_session(session.session_id) is None and await client.get(_key(session.session_id)) is None
    assert (await store.raise_removed(session.session_id, RiskLevel.NONE, []))[0] == RiskLevel.HIGH


async def test_mvp_320_a_clear_blob_is_read_outside_strict_and_encrypted_by_the_next_write() -> None:
    client, session = _redis(), _full_session()
    await RedisSessionRepository(client=client).save_session_cas_merge(session)
    assert MARK in await client.get(_key(session.session_id))  # written before the codec came
    store = RedisSessionRepository(client=client, codec=_other_codec(strict=False))
    loaded = await store.get_session(session.session_id)
    assert loaded == session
    await store.save_session_cas_merge(loaded)
    assert MARK not in await client.get(_key(session.session_id)) and loaded.version == 2


async def test_mvp_320_a_store_without_the_codec_does_not_read_an_encrypted_blob(phi_codec) -> None:
    client, session = _redis(), _full_session()
    await RedisSessionRepository(client=client, codec=phi_codec).save_session_cas_merge(session)
    with pytest.raises(PHIDecryptError):
        await RedisSessionRepository(client=client).get_session(session.session_id)


# ---- A strict environment ----

@pytest.mark.parametrize("environment", ["staging", "production"])
def test_mvp_320_a_strict_store_requires_a_codec(monkeypatch, phi_codec, environment) -> None:
    monkeypatch.setenv("ENVIRONMENT", environment)
    with pytest.raises(RuntimeError, match="PHI codec"):
        RedisSessionRepository(client=_redis())
    with pytest.raises(RuntimeError, match="PHI codec"):
        build_session_store(_redis())
    assert build_session_store(_redis(), codec=phi_codec) is not None


async def test_mvp_320_a_store_without_the_codec_warns_once() -> None:
    with capture_logs() as logs:
        store = RedisSessionRepository(client=_redis())
        for _ in range(3):
            await store.save_session_cas_merge(_full_session())
    assert [e["log_level"] for e in logs if e["event"] == "therapy_session_store_without_phi_codec"] == ["warning"]
    with capture_logs() as logs:
        RedisSessionRepository(client=_redis(), codec=_other_codec())
    assert logs == []


@pytest.mark.parametrize("service_env, bare_env", [("production", "test"), ("staging", "test"),
                                                   ("development", "production")])
async def test_mvp_320_a_strict_start_without_the_codec_is_refused(monkeypatch, service_env, bare_env) -> None:
    monkeypatch.setenv("ENVIRONMENT", bare_env)
    runtime = fake_runtime(redis=_redis(), event_plane=CapturingPublisher(), environment=service_env)
    with pytest.raises(StartupDependencyError, match="phi_codec"):
        await therapy_main.build_therapy_components(
            runtime, therapy_main.TherapyServiceAppSettings(environment=service_env))


async def test_mvp_320_the_composition_gives_the_store_its_codec(phi_codec) -> None:
    client = _redis()
    components = await therapy_main.build_therapy_components(
        fake_runtime(redis=client, phi_codec=phi_codec), therapy_main.TherapyServiceAppSettings())
    start = await components.orchestrator.start_session(uuid4(), uuid4(), {})
    assert set(json.loads(await client.get(_key(start.session_id)))) == {"user_id", "version", "enc"}


# ---- The limit ----

@pytest.mark.asyncio
async def test_mvp_320_messages_are_capped(phi_codec) -> None:
    store = RedisSessionRepository(RedisSessionRepositorySettings(max_messages=50),
                                   client=fakeredis.aioredis.FakeRedis(decode_responses=True), codec=phi_codec)
    session = SessionState(user_id=uuid4(), messages=[{"role": "user", "content": f"m{i}"} for i in range(300)])
    await store.save_session_cas_merge(session)
    loaded = await store.get_session(session.session_id)
    assert len(loaded.messages) == 50 and loaded.messages[-1]["content"] == "m299"
    assert session.messages == loaded.messages  # the copy in memory as well
    assert loaded == session


def test_mvp_320_the_limit_comes_from_the_environment_and_never_changes_a_phase_rule(monkeypatch) -> None:
    assert RedisSessionRepositorySettings().max_messages == 50
    monkeypatch.setenv("THERAPY_SESSION_STORE_MAX_MESSAGES", "30")
    assert RedisSessionRepositorySettings().max_messages == 30
    with pytest.raises(ValidationError):  # a rule of the closing phase asks for more than 10 turns, two messages each
        RedisSessionRepositorySettings(max_messages=21)


async def test_mvp_320_a_write_that_fails_takes_no_message_from_the_copy_in_memory(phi_codec) -> None:
    store = RedisSessionRepository(client=_redis(), codec=phi_codec)
    session = SessionState(user_id=uuid4(), messages=[{"role": "user", "content": f"m{i}"} for i in range(80)])

    async def _down() -> None:
        raise ConnectionError("down")
    _at_exec(store, _down)
    with pytest.raises(ConnectionError):
        await store.try_save_session(session)
    assert len(session.messages) == 80


async def test_mvp_320_the_blob_stops_growing_with_the_turns(phi_codec) -> None:
    client = _redis()
    orch = _orch(create_unit_of_work("memory"), None, llm_client=AnsweringLLM(), session_store=RedisSessionRepository(
        RedisSessionRepositorySettings(max_messages=22), client=client, codec=phi_codec))
    uid = uuid4()
    sid = (await orch.start_session(uid, uuid4(), {})).session_id
    sizes = []
    for i in range(30):
        assert (await orch.process_message(sid, uid, f"{NORMAL} {i:02}", [])).degraded == []
        sizes.append(len(await client.get(_key(sid))))
    assert max(sizes[15:]) < 1.2 * sizes[14]
    messages = orch._session_manager.get_session(sid).messages
    assert len(messages) == 22 and messages[-2]["content"] == f"{NORMAL} 29"


# ---- The service on an encrypted store ----

def _worker(server, codec, uow, **kwargs):
    kwargs.setdefault("llm_client", AnsweringLLM())
    return _orch(uow, server, session_store=RedisSessionRepository(client=_redis(server), codec=codec), **kwargs)


async def test_mvp_320_a_conflict_of_two_workers_is_merged_from_the_encrypted_copy(phi_codec) -> None:
    server = fakeredis.FakeServer()
    here, there = (RedisSessionRepository(client=_redis(server), codec=phi_codec) for _ in range(2))
    ours = _full_session(current_risk=RiskLevel.LOW, safety_flags=["self_harm"])
    await here.save_session_cas_merge(ours)
    theirs = await there.get_session(ours.session_id)
    theirs.current_risk, theirs.safety_flags = RiskLevel.CRITICAL, ["suicidal_ideation"]
    _at_exec(here, lambda: there.save_session_cas_merge(theirs))
    await here.save_session_cas_merge(ours)
    stored = await there.get_session(ours.session_id)
    assert (stored.current_risk, stored.version) == (RiskLevel.CRITICAL, 3)
    assert set(stored.safety_flags) == {"self_harm", "suicidal_ideation"}


async def test_mvp_320_an_equal_version_still_takes_over_the_risk_of_the_encrypted_copy(phi_codec) -> None:
    """A key that was created again reaches a version that another worker knows from a lost write."""
    server = fakeredis.FakeServer()
    here, there = (RedisSessionRepository(client=_redis(server), codec=phi_codec) for _ in range(2))
    ours = _full_session(current_risk=RiskLevel.NONE, safety_flags=[])
    await there.save_session_cas_merge(_full_session(
        session_id=ours.session_id, user_id=ours.user_id, current_risk=RiskLevel.CRITICAL))
    ours.version = 1
    assert await here.try_save_session(ours) is True
    assert (await there.get_session(ours.session_id)).current_risk == RiskLevel.CRITICAL == ours.current_risk


async def test_mvp_320_an_end_on_another_worker_reads_the_encrypted_session(phi_codec) -> None:
    server, uow, uid = fakeredis.FakeServer(), create_unit_of_work("memory"), uuid4()
    here, there = _worker(server, phi_codec, uow), _worker(server, phi_codec, uow)
    sid = (await here.start_session(uid, uuid4(), {})).session_id
    assert (await here.process_message(sid, uid, CRITICAL_TEXT, [])).success is True
    assert (await there.end_session(sid, uid)).success is True
    assert (await uow.sessions.get(sid)).current_risk == RiskLevel.CRITICAL
    marker = await _redis(server).get(marker_key("removal", sid))
    assert json.loads(marker)["risk"] == RiskLevel.CRITICAL.value
    assert await _redis(server).keys("solace:therapy:session:*") == [] == await _redis(server).keys("*user_sessions*")


async def test_mvp_320_the_erasure_finds_the_encrypted_sessions(phi_codec) -> None:
    client, first = _redis(), _full_session()
    store = RedisSessionRepository(client=client, codec=phi_codec)
    second = _full_session(user_id=first.user_id)
    for session in (first, second):
        await store.save_session_cas_merge(session)
    await store.delete_session(first.session_id)
    assert await client.smembers(store._user_index_key(first.user_id)) == {str(second.session_id)}
    assert await store.delete_user_data(first.user_id) == 1 and await client.keys("solace:therapy:*") == []


@pytest.mark.parametrize("cached", [True, False], ids=["cached", "restarted"])
@pytest.mark.parametrize("text", [NORMAL, ELEVATED_TEXT, CRITICAL_TEXT], ids=["calm", "elevated", "crisis"])
async def test_mvp_320_a_wrong_key_never_costs_the_user_a_crisis_reply_or_the_stored_session(
        phi_codec, text, cached) -> None:
    server, uow, uid, pages = fakeredis.FakeServer(), create_unit_of_work("memory"), uuid4(), CapturingPublisher()
    first = _worker(server, phi_codec, uow)
    sid = (await first.start_session(uid, uuid4(), {})).session_id
    before = await _redis(server).get(_key(sid))
    worker = _worker(server, _other_codec(), uow, crisis_publisher=pages.publish)
    if cached:
        worker._session_manager.put_session(first._session_manager.get_session(sid))
    with capture_logs() as logs:
        result = await worker.process_message(sid, uid, text, [])
    assert "session_store_unavailable" in result.degraded and result.risk_level == screen_text(text).level
    assert result.success is (cached or text == CRITICAL_TEXT)
    if not result.success:  # the caller starts a new session: with an error it would send every message here again
        assert result.error_code == "SESSION_NOT_FOUND"
    if text != NORMAL and result.success:
        assert all(r["contact"] in result.response_text for r in crisis_resources("en-US"))
    assert ("session_persist_failed" in result.degraded) is cached
    assert len(pages.events) == (text == CRITICAL_TEXT)
    assert await _redis(server).get(_key(sid)) == before
    assert "PHIDecryptError" in {e.get("error_type") for e in logs} and text not in str(logs)


@pytest.mark.parametrize("text, status", [(NORMAL, 404), (CRITICAL_TEXT, 200)], ids=["calm", "crisis"])
async def test_mvp_320_the_message_route_never_answers_500_for_a_wrong_key(phi_codec, text, status) -> None:
    server, uow, uid = fakeredis.FakeServer(), create_unit_of_work("memory"), uuid4()
    sid = (await _worker(server, phi_codec, uow).start_session(uid, uuid4(), {})).session_id
    app = therapy_main.create_application()
    app.state.therapy_orchestrator = _worker(server, _other_codec(), uow)
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=str(uid), token_type=TokenType.ACCESS, roles=["user"])
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        answer = await client.post(f"/api/v1/therapy/sessions/{sid}/message", json={
            "user_id": str(uid), "session_id": str(sid), "message": text})
    assert answer.status_code == status and "session_store_unavailable" in answer.text


async def test_mvp_320_a_session_that_cannot_be_decrypted_can_be_deleted(phi_codec) -> None:
    server, uow, uid = fakeredis.FakeServer(), create_unit_of_work("memory"), uuid4()
    sid = (await _worker(server, phi_codec, uow).start_session(uid, uuid4(), {})).session_id
    await _worker(server, _other_codec(), uow).delete_session(sid)
    assert await _redis(server).keys("solace:therapy:session:*") == [] == await _redis(server).keys("*user_sessions*")


@pytest.mark.parametrize("cached", [True, False], ids=["cached", "restarted"])
@pytest.mark.parametrize("damage", ["wrong-key", "no-session"])
async def test_mvp_320_the_owner_of_a_session_that_cannot_be_read_is_known(phi_codec, damage, cached) -> None:
    """The delete route needs no more than this: the state cannot be shown, but its user may delete it."""
    server, uow, uid = fakeredis.FakeServer(), create_unit_of_work("memory"), uuid4()
    first = _worker(server, phi_codec, uow)
    sid = (await first.start_session(uid, uuid4(), {})).session_id
    if damage == "no-session":  # it can be decrypted, and is not a session
        text = json.dumps({"session_id": str(sid), "user_id": str(uid)})
        await _redis(server).set(_key(sid), json.dumps({
            "user_id": str(uid), "version": 1, "enc": phi_codec.encrypt(text, field=FIELD, owner_id=uid)}))
    worker = _worker(server, _other_codec() if damage == "wrong-key" else phi_codec, uow)
    if cached:
        worker._session_manager.put_session(first._session_manager.get_session(sid))
    assert await worker.get_session_owner(sid) == uid
    await worker.delete_session(sid)
    assert await worker.get_session_owner(sid) is None and await _redis(server).exists(_key(sid)) == 0


@pytest.mark.parametrize("blob", ['{"enc": "x"}', '{"user_id": "nobody", "enc": "x"}', "[]", "no json"])
async def test_mvp_320_a_blob_that_names_no_user_has_no_owner(phi_codec, blob) -> None:
    server, sid = fakeredis.FakeServer(), uuid4()
    await _redis(server).set(_key(sid), blob)
    assert await _worker(server, phi_codec, create_unit_of_work("memory")).get_session_owner(sid) is None


async def test_mvp_320_the_owner_of_every_other_session_is_known_as_before(phi_codec) -> None:
    server, uow, uid = fakeredis.FakeServer(), create_unit_of_work("memory"), uuid4()
    here, there = _worker(server, phi_codec, uow), _worker(server, phi_codec, uow)
    sid = (await here.start_session(uid, uuid4(), {})).session_id
    assert await here.get_session_owner(sid) == await there.get_session_owner(sid) == uid
    assert await here.get_session_owner(uuid4()) is None
    gone = (await here.start_session(uid, uuid4(), {})).session_id
    await there.delete_session(gone)
    assert await here.get_session_owner(gone) is None and here._session_manager.get_session(gone) is not None
    copy = here._session_manager.get_session(sid)
    copy.updated_at -= timedelta(days=1)  # its key has expired: the user can still delete the copy of this worker
    await _redis(server).flushall()
    assert await here.get_session_owner(sid) == uid and await there.get_session_owner(sid) == uid
    await here.delete_session(sid)
    assert await here.get_session_owner(sid) is None and here._session_manager.get_session(sid) is None


async def test_mvp_320_the_marker_of_an_erased_user_is_asked_before_the_blob_is_opened(phi_codec) -> None:
    """A wrong key must not hide an erasure: the write is refused, and does not fail."""
    server = fakeredis.FakeServer()
    store, session = RedisSessionRepository(client=_redis(server), codec=phi_codec), _full_session()
    await store.save_session_cas_merge(session)
    raw = await store._client.get(_key(session.session_id))
    await store.delete_user_data(session.user_id)
    await store._client.set(_key(session.session_id), raw)  # what an older release has written during the deployment
    from services.therapy_service.src.domain.session_manager import SessionErased
    session.started_at = datetime.now(UTC) - timedelta(minutes=5)
    with pytest.raises(SessionErased):
        await RedisSessionRepository(client=_redis(server), codec=_other_codec()).save_session_cas_merge(session)


def test_mvp_320_the_test_session_has_a_value_in_every_field() -> None:
    empty, full = SessionState(), _full_session()
    default = SimpleNamespace(**vars(empty))
    same = [name for name, value in vars(full).items() if value == getattr(default, name)]
    assert same == ["version"]


@pytest.mark.parametrize("cached", [True, False], ids=["cached", "restarted"])
async def test_mvp_320_the_delete_route_removes_a_session_that_cannot_be_decrypted(phi_codec, cached) -> None:
    server, uow, uid = fakeredis.FakeServer(), create_unit_of_work("memory"), uuid4()
    first = _worker(server, phi_codec, uow)
    sid = (await first.start_session(uid, uuid4(), {})).session_id
    worker = _worker(server, _other_codec(), uow)
    if cached:
        worker._session_manager.put_session(first._session_manager.get_session(sid))
    app, answers = therapy_main.create_application(), []
    app.state.therapy_orchestrator = worker
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        for caller in (uuid4(), uid):
            app.dependency_overrides[get_current_user] = lambda caller=caller: AuthenticatedUser(
                user_id=str(caller), token_type=TokenType.ACCESS, roles=["user"])
            answers.append((await client.delete(f"/api/v1/therapy/sessions/{sid}")).status_code)
    assert answers == [403, 204] and await _redis(server).exists(_key(sid)) == 0


@pytest.mark.parametrize("cached", [True, False], ids=["cached", "restarted"])
async def test_mvp_320_a_delete_of_an_unreadable_session_that_fails_can_be_repeated(phi_codec, cached) -> None:
    """The record of an end that failed gets the risk before the only live copy goes (WS-15.9), here too."""
    server, uow, uid = fakeredis.FakeServer(), create_unit_of_work("memory"), uuid4()
    first = _worker(server, phi_codec, uow)
    sid = (await first.start_session(uid, uuid4(), {})).session_id

    async def _down(*_args, **_kwargs):
        raise ConnectionError("synthetic")

    remove, first._session_store.remove_session = first._session_store.remove_session, _down
    with pytest.raises(ConnectionError):
        await first.end_session(sid, uid)
    first._session_store.remove_session = remove
    assert (await uow.sessions.get(sid)).current_risk is RiskLevel.NONE  # the end that failed has left it
    worker = _worker(server, _other_codec(), uow)
    if cached:
        worker._session_manager.put_session(first._session_manager.get_session(sid))
    app = therapy_main.create_application()
    app.state.therapy_orchestrator = worker
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=str(uid), token_type=TokenType.ACCESS, roles=["user"])
    look = uow.sessions.get
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
                                 base_url="http://t") as client:
        uow.sessions.get = _down
        refused = (await client.delete(f"/api/v1/therapy/sessions/{sid}")).status_code
        uow.sessions.get = look
        assert await _redis(server).exists(_key(sid)) == 1, "the session went although its record was not reached"
        done = (await client.delete(f"/api/v1/therapy/sessions/{sid}")).status_code
    assert (refused, done) == (500, 204)
    assert (await uow.sessions.get(sid)).current_risk is RiskLevel.HIGH and await _redis(server).exists(_key(sid)) == 0


@pytest.mark.parametrize("cached", [True, False], ids=["cached", "restarted"])
async def test_mvp_320_a_session_whose_record_cannot_be_decrypted_either_is_removed(phi_codec, cached) -> None:
    """Both stores have the same key, so a worker without it reads neither the copy nor the record of a failed end. The
    risk of the record is in clear text and goes up; its flags stay as they are (JOINFIX-1)."""
    server, uow, uid = fakeredis.FakeServer(), create_unit_of_work("memory"), uuid4()
    first = _worker(server, phi_codec, uow)
    sid = (await first.start_session(uid, uuid4(), {})).session_id

    async def _down(*_args, **_kwargs):
        raise ConnectionError("synthetic")

    first._session_store.remove_session = _down
    with pytest.raises(ConnectionError):
        await first.end_session(sid, uid)
    worker = _worker(server, _other_codec(), uow)
    if cached:
        worker._session_manager.put_session(first._session_manager.get_session(sid))
    look = uow.sessions.get

    async def _no_key(_session_id):
        raise PHIDecryptError("synthetic")

    uow.sessions.get = _no_key
    await worker.delete_session(sid)
    uow.sessions.get = look
    record = await uow.sessions.get(sid)
    assert record.current_risk is RiskLevel.HIGH and record.safety_flags == []
    assert await _redis(server).exists(_key(sid)) == 0


async def _with_a_record_that_nobody_can_read(phi_codec, message: str | None = None):
    """A worker with a live session, a record that a failed end has left, and a repository that cannot decrypt it."""
    server, uow, uid = fakeredis.FakeServer(), create_unit_of_work("memory"), uuid4()
    worker = _worker(server, phi_codec, uow)
    sid = (await worker.start_session(uid, uuid4(), {})).session_id

    async def _down(*_args, **_kwargs):
        raise ConnectionError("synthetic")

    async def _no_key(_session_id):
        raise PHIDecryptError("synthetic")

    remove, worker._session_store.remove_session = worker._session_store.remove_session, _down
    with pytest.raises(ConnectionError):
        await worker.end_session(sid, uid)
    worker._session_store.remove_session = remove
    if message is not None:
        assert (await worker.process_message(sid, uid, message, [])).success
    look, uow.sessions.get = uow.sessions.get, _no_key
    return server, uow, uid, worker, sid, look


async def test_mvp_320_a_late_crisis_whose_flags_have_no_place_is_not_called_stored(phi_codec) -> None:
    """The risk of the record goes up, but its flags cannot: the turn says so and the cached copy keeps them (JOINFIX2-1)."""
    server, _uow, uid, worker, sid, look = await _with_a_record_that_nobody_can_read(phi_codec)
    await _worker(server, phi_codec, create_unit_of_work("memory"))._session_store.remove_session(sid)
    result = await worker.process_message(sid, uid, CRITICAL_TEXT, [])
    assert result.success and "session_persist_failed" in result.degraded
    assert (await look(sid)).current_risk is RiskLevel.CRITICAL and (await look(sid)).safety_flags == []
    kept = worker._session_manager.get_session(sid)
    assert kept is not None and set(kept.safety_flags) == screen_text(CRITICAL_TEXT).categories


async def test_mvp_320_a_readable_session_stays_while_its_flags_have_no_place(phi_codec) -> None:
    server, _uow, _uid, worker, sid, look = await _with_a_record_that_nobody_can_read(phi_codec, CRITICAL_TEXT)
    with pytest.raises(PHIDecryptError):
        await worker.delete_session(sid)
    assert await _redis(server).exists(_key(sid)) == 1
    assert (await look(sid)).current_risk is RiskLevel.CRITICAL


async def test_mvp_320_an_erasure_that_meets_an_unreadable_record_refuses_the_user(phi_codec) -> None:
    _server, uow, uid, worker, sid, _look = await _with_a_record_that_nobody_can_read(phi_codec)

    async def _erased(session_id, _risk):
        raise SessionErased(session_id)

    uow.sessions.raise_risk = _erased
    assert await worker._raise_record(sid, RiskLevel.HIGH) is False
    assert worker._session_manager.get_session(sid) is None and uid in worker._erased_users

