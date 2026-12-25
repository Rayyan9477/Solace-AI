"""MVP-029 / MVP-121 (diagnosis part) on the real Postgres and Redis: an erasure empties every store of one user, and an
end that is under way brings nothing back."""
from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from uuid import UUID, uuid4

import asyncpg
import pytest
import pytest_asyncio
import redis.asyncio
from redis.asyncio.client import Pipeline

from services.diagnosis_service.src.domain.differential import (
    DifferentialGenerator,
    DifferentialSettings,
)
from services.diagnosis_service.src.domain.entities import (
    DiagnosisRecordEntity,
    DiagnosisSessionEntity,
)
from services.diagnosis_service.src.domain.erasure import build_user_data_erasure
from services.diagnosis_service.src.domain.models import (
    DiagnosisSessionNotFound,
    SessionState,
)
from services.diagnosis_service.src.domain.service import DiagnosisService
from services.diagnosis_service.src.domain.symptom_extractor import (
    SymptomExtractor,
    SymptomExtractorSettings,
)
from services.diagnosis_service.src.infrastructure.postgres_repository import (
    PostgresDiagnosisRepository,
)
from services.diagnosis_service.src.infrastructure.redis_session_repository import (
    DiagnosisSessionStore,
)
from services.diagnosis_service.src.main import (
    DiagnosisServiceAppSettings,
    build_diagnosis_components,
)
from services.diagnosis_service.src.schemas import DiagnosisPhase
from services.diagnosis_service.tests.runtime_fakes import fake_runtime
from solace_clinical.lexicon import load_lexicon
from solace_common.request_context import acting_as_user
from solace_events.schemas import EventMetadata, UserDeletedKafkaEvent
from solace_events.service_plane import (
    shutdown_service_event_plane,
    start_service_event_plane,
)
from solace_infrastructure.database.connection_manager import ConnectionPoolManager
from solace_infrastructure.gdpr.consumer import erasure_group_id
from solace_security.phi_codec import PHICodec

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]
SERVICE = "diagnosis-service"
MESSAGE = "I feel sad and hopeless, I can't sleep and I have no energy"
TABLES = ("diagnosis_sessions", "diagnosis_records", "diagnosis_symptoms", "diagnosis_hypotheses")


@pytest.fixture(scope="module", autouse=True)
def _lexicon_is_loaded() -> None:
    """As at the start of the service: the load is slow, and must not use up the time of the first turn."""
    load_lexicon()


@pytest.fixture
def phi_codec() -> PHICodec:
    return PHICodec(active_key_id="test-k1", keys={"test-k1": bytes(range(32))}, search_salt=b"s" * 16,
                    allow_plaintext=False)


@pytest_asyncio.fixture(loop_scope="session")
async def client(redis_url) -> AsyncIterator[redis.asyncio.Redis]:
    connected = redis.asyncio.from_url(redis_url, decode_responses=True)
    yield connected
    await connected.aclose()


@pytest_asyncio.fixture(loop_scope="session")
async def plane(pg_migrated, monkeypatch):
    """The event plane on the real outbox, with a broker in memory."""
    async def audit(event_type, **kwargs) -> None: ...  # its row has its own suite (WS-09.11)

    monkeypatch.setenv("EVENTS_ENABLED", "true")
    monkeypatch.setattr("solace_security.audit_runtime.audit", audit)
    plane = await start_service_event_plane(SERVICE, pool=await ConnectionPoolManager.get_pool(), strict=False,
                                            use_mock=True)
    yield plane
    await shutdown_service_event_plane()


async def _insert_user(dsn_superuser: str) -> UUID:
    uid = uuid4()
    conn = await asyncpg.connect(dsn_superuser)
    try:
        await conn.execute("INSERT INTO users (id, created_at, updated_at, encryption_key_id, email, password_hash, display_name) "
                           "VALUES ($1, now(), now(), 'test-key', $2, 'x', 'Test User')", uid, f"{uid}@test.invalid")
    finally:
        await conn.close()
    return uid


async def _insert_details(dsn_superuser: str, user: UUID, session: UUID) -> None:
    """One symptom and one hypothesis of the session. No code writes these two tables yet."""
    conn = await asyncpg.connect(dsn_superuser)
    try:
        for table in ("diagnosis_symptoms", "diagnosis_hypotheses"):
            needed = await conn.fetch(
                "SELECT column_name, udt_name FROM information_schema.columns WHERE table_schema = 'public' AND "
                "table_name = $1 AND is_nullable = 'NO' AND column_default IS NULL", table)
            values = {"varchar": "'x'", "text": "'x'", "numeric": "0.5", "float8": "0.5", "int4": "1", "bool": "true",
                      "timestamptz": "now()", "jsonb": "'[]'::jsonb", "uuid": "gen_random_uuid()"}
            row = {r["column_name"]: values[r["udt_name"]] for r in needed}
            row |= {"id": "gen_random_uuid()", "user_id": f"'{user}'", "session_id": f"'{session}'"}
            await conn.execute(f"INSERT INTO {table} ({', '.join(row)}) VALUES ({', '.join(row.values())})")  # noqa: S608
    finally:
        await conn.close()


async def _counts(pg, user: UUID) -> list[int]:
    """The rows of the user in each table, as the superuser sees them."""
    return [(await pg.superuser_fetch(f"SELECT count(*) AS n FROM {table} WHERE user_id = $1", user))[0]["n"]  # noqa: S608
            for table in TABLES]


async def _outbox(pg, user: UUID, event_type: str) -> list[dict]:
    rows = await pg.superuser_fetch(
        "SELECT event_payload FROM event_outbox WHERE event_type = $1 AND event_payload->>'user_id' = $2 ORDER BY created_at",
        event_type, str(user))
    return [p if isinstance(p, dict) else json.loads(p) for p in (r["event_payload"] for r in rows)]


def _svc(repo, client, codec, publish=None) -> DiagnosisService:
    return DiagnosisService(
        symptom_extractor=SymptomExtractor(SymptomExtractorSettings()),
        differential_generator=DifferentialGenerator(DifferentialSettings()), repository=repo, event_publisher=publish,
        session_store=DiagnosisSessionStore(client=client, codec=codec))


async def _session(svc, user: UUID) -> UUID:
    sid = (await svc.start_session(user, "assessment", {}, None)).session_id
    await svc.assess(user_id=user, session_id=sid, message=MESSAGE, conversation_history=[], existing_symptoms=[],
                     current_phase=DiagnosisPhase.RAPPORT, current_differential=None, user_context={})
    return sid


async def test_mvp_029_diagnosis_erasure_removes_every_store(pg_migrated, client, phi_codec) -> None:
    user_a, user_b = [await _insert_user(pg_migrated.dsn_superuser) for _ in range(2)]
    repo, store = PostgresDiagnosisRepository(codec=phi_codec), DiagnosisSessionStore(client=client, codec=phi_codec)
    sessions = {}
    for user in (user_a, user_b):
        ended, live = SessionState(user_id=user), SessionState(user_id=user)
        with acting_as_user(str(user)):
            row = DiagnosisSessionEntity(id=ended.session_id, user_id=user, is_active=False)
            await repo.save_completed_session(row, DiagnosisRecordEntity(user_id=user, session_id=row.id))
        for session in (ended, live):
            await store.save_session_cas_merge(session)
        await store.delete_session(ended.session_id, ended)
        sessions[user] = ended.session_id, live.session_id
    with acting_as_user(str(user_a)):
        report = await build_user_data_erasure(repo, session_store=store).erase(str(user_a))
    assert report.complete is True and report.deleted == {"diagnosis_postgres": 2, "diagnosis_redis_session": 1}
    assert await _counts(pg_migrated, user_a) == [0, 0, 0, 0] and await _counts(pg_migrated, user_b) == [1, 1, 0, 0]
    keys = await client.keys("*")
    assert not [key for key in keys for name in (user_a, *sessions[user_a]) if str(name) in key]
    assert f"solace:diagnosis:session:{sessions[user_b][1]}" in keys


async def test_mvp_029_the_symptoms_and_hypotheses_are_erased_and_counted(pg_migrated, phi_codec) -> None:
    """With the session they would go in a cascade that nobody counts."""
    users = [await _insert_user(pg_migrated.dsn_superuser) for _ in range(2)]
    repo = PostgresDiagnosisRepository(codec=phi_codec)
    for user in users:
        row = DiagnosisSessionEntity(user_id=user)
        with acting_as_user(str(user)):
            await repo.save_completed_session(row, DiagnosisRecordEntity(user_id=user, session_id=row.id))
        await _insert_details(pg_migrated.dsn_superuser, user, row.id)
    with acting_as_user(str(users[0])):
        assert await repo.delete_user_data(users[0]) == 4 and await repo.delete_user_data(users[0]) == 0
    assert await _counts(pg_migrated, users[0]) == [0] * 4 and await _counts(pg_migrated, users[1]) == [1] * 4


async def test_mvp_121_an_end_that_is_in_its_transaction_is_erased_too(pg_migrated, client, phi_codec, plane) -> None:
    """The end has asked for the marker and written its rows, but they are not committed: a delete cannot see them, so
    the erasure waits for the end."""
    user, wrote, go = await _insert_user(pg_migrated.dsn_superuser), asyncio.Event(), asyncio.Event()

    async def _publish(event, *, conn=None):
        event_id = await plane.publish(event, conn=conn)
        wrote.set()
        await go.wait()
        return event_id

    repo = PostgresDiagnosisRepository(codec=phi_codec)
    svc, there = _svc(repo, client, phi_codec, _publish), _svc(repo, client, phi_codec)
    with acting_as_user(str(user)):
        sid = await _session(svc, user)
        end = asyncio.create_task(svc.end_session(user, sid, True))
        await asyncio.wait_for(wrote.wait(), 10)
    erasure = asyncio.create_task(there.delete_user_data(user))
    await asyncio.sleep(0.5)
    waits = not erasure.done()
    go.set()
    await asyncio.wait_for(asyncio.gather(end, erasure, return_exceptions=True), 20)
    assert erasure.exception() is None and waits
    assert await _counts(pg_migrated, user) == [0, 0, 0, 0]
    with pytest.raises(DiagnosisSessionNotFound):
        await svc.end_session(user, sid, True)
    assert await client.keys(f"*{user}*") == [] and await client.keys("*session:*") == []


async def test_mvp_121_an_end_that_waits_for_its_transaction_writes_nothing_after_the_erasure(
        pg_migrated, client, phi_codec, plane) -> None:
    user, meanwhile = await _insert_user(pg_migrated.dsn_superuser), []

    class _Waiting(PostgresDiagnosisRepository):
        async def save_completed_session(self, *args, **kwargs):
            while meanwhile:
                await meanwhile.pop()()
            await super().save_completed_session(*args, **kwargs)

    svc = _svc(_Waiting(codec=phi_codec), client, phi_codec, plane.publish)
    there = _svc(PostgresDiagnosisRepository(codec=phi_codec), client, phi_codec)
    with acting_as_user(str(user)):
        sid = await _session(svc, user)
        meanwhile.append(lambda: there.delete_user_data(user))
        with pytest.raises(DiagnosisSessionNotFound):
            await svc.end_session(user, sid, True)
    assert await _counts(pg_migrated, user) == [0, 0, 0, 0] and await client.keys(f"*{user}*") == []
    assert await _outbox(pg_migrated, user, "diagnosis.completed") == []


async def test_mvp_121_a_real_redis_refuses_the_write_that_meets_the_marker(client, phi_codec, monkeypatch) -> None:
    store, session = DiagnosisSessionStore(client=client, codec=phi_codec), SessionState(user_id=uuid4())
    execute, erased = Pipeline.execute, []

    async def _execute(pipe, *args, **kwargs):
        if not erased:
            erased.append(await store.delete_user_data(session.user_id))  # on another connection of the pool
        return await execute(pipe, *args, **kwargs)

    monkeypatch.setattr(Pipeline, "execute", _execute)
    from services.diagnosis_service.src.domain.models import SessionErased
    with pytest.raises(SessionErased):
        await store.save_session_cas_merge(session)
    assert erased == [0] and await client.keys("*session*") == []


async def test_mvp_029_user_deleted_erases_the_user_and_their_event_rows(pg_migrated, client, phi_codec, plane) -> None:
    gone, other = [await _insert_user(pg_migrated.dsn_superuser) for _ in range(2)]
    runtime = fake_runtime(redis=client, pg_pool=pg_migrated.app_pool, event_plane=plane, phi_codec=phi_codec)
    svc = (await build_diagnosis_components(runtime, DiagnosisServiceAppSettings())).service
    for user in (gone, other):
        with acting_as_user(str(user)):
            await svc.end_session(user, await _session(svc, user), True)
            await _session(svc, user)
    before = await _counts(pg_migrated, other)
    assert before == await _counts(pg_migrated, gone) == [1, 1, 0, 0]
    assert len(await _outbox(pg_migrated, gone, "diagnosis.completed")) == 1
    for _ in range(2):  # WS-14.F3 publishes it again
        event = UserDeletedKafkaEvent(user_id=gone, metadata=EventMetadata(source_service="user-service"))
        await plane._groups[erasure_group_id(SERVICE)].consumer._process_message(
            "solace.users", 0, 0, json.dumps(event.to_dict()).encode())
    assert await _counts(pg_migrated, gone) == [0, 0, 0, 0] and await _counts(pg_migrated, other) == before
    assert await _outbox(pg_migrated, gone, "diagnosis.completed") == []
    assert len(await _outbox(pg_migrated, other, "diagnosis.completed")) == 1
    first, second = await _outbox(pg_migrated, gone, "user.erasure.completed")
    assert first["stores"] == {"diagnosis_redis_session": 1, "diagnosis_postgres": 2, "event_tables": 1}
    assert set(second["stores"].values()) == {0} and await client.keys(f"*{gone}*") == []
    assert {s.user_id for s in svc._active_sessions.values()} == {other}


async def test_mvp_121_a_real_redis_tells_the_other_worker_what_was_erased(client, phi_codec) -> None:
    """It refuses the user for as long as the marker does, and knows a session from before the erasure later on too."""
    erases = DiagnosisSessionStore(client=client, codec=phi_codec)
    here, gone, old = _svc(None, client, phi_codec), uuid4(), SessionState(user_id=uuid4())
    for user in (gone, old.user_id):
        await erases.delete_user_data(user)
    await client.delete(erases._erased_key(old.user_id))
    here._active_sessions[old.session_id] = old  # it was never stored: no mark of its own
    await client.pexpire(erases._erased_key(gone), 5000)
    with pytest.raises(DiagnosisSessionNotFound):
        await here.start_session(gone, "assessment", {}, None)
    assert here._erased_here(gone) and 0 < (await erases.get_erasure(gone)).refused_for <= 5
    with pytest.raises(DiagnosisSessionNotFound):
        await here.get_session_state(old.session_id, old.user_id)
    assert here._active_sessions == {} and not here._erased_here(old.user_id)
    assert await client.keys("*session*") == []
