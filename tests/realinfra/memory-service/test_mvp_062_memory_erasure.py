"""MVP-062 on the migrated schema and a real Redis (WS-17.11)."""
from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
import pytest_asyncio
import redis.asyncio as aioredis

from services.memory_service.src import main as memory_main
from services.memory_service.src.domain.service import MemoryService
from solace_common.request_context import acting_as_user
from solace_events.errors import RetryableEventError
from solace_events.schemas import EventMetadata, UserDeletedKafkaEvent
from solace_infrastructure.gdpr import ErasureIncomplete

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]
TABLES = ("memory_records", "session_summaries", "therapeutic_events", "memory_user_profiles")


class _Plane:
    """An event plane that records the handler and the published events; Kafka is not the subject here."""

    def __init__(self) -> None:
        self.handler, self.published = None, []

    def subscribe(self, topic, event_types, handler, *, group_id, max_attempts=5) -> None:
        self.handler = handler

    async def publish(self, event, *, conn=None) -> None:
        self.published.append(event)


@pytest_asyncio.fixture(loop_scope="session")
async def client(redis_url: str) -> AsyncIterator[aioredis.Redis]:
    connection = aioredis.from_url(redis_url, decode_responses=True)
    try:
        yield connection
    finally:
        await connection.aclose()


@pytest.fixture
def plane(monkeypatch) -> _Plane:
    async def _audit(event_type, **kwargs) -> None: ...

    async def _no_events(user_id) -> int:
        return 0

    # The audit row and the event tables have their own real-infra suites (WS-09.11, WS-06.11).
    monkeypatch.setattr("solace_security.audit_runtime.audit", _audit)
    monkeypatch.setattr("solace_infrastructure.gdpr.consumer.erase_user_events", _no_events)
    return _Plane()


def _deleted(user_id: UUID) -> UserDeletedKafkaEvent:
    return UserDeletedKafkaEvent(user_id=user_id, reason="user_request",
                                 metadata=EventMetadata(correlation_id=uuid4(), source_service="user-service"))


@pytest_asyncio.fixture(loop_scope="session")
async def service(cpm_default, phi_codec, client, monkeypatch) -> MemoryService:
    monkeypatch.delenv("WEAVIATE_ENABLED", raising=False)
    runtime = SimpleNamespace(pg_pool=object(), redis=client, phi_codec=phi_codec, event_plane=None)
    service = memory_main.build_memory_service(runtime, memory_main.SETTINGS)
    await service._redis.initialize()  # as the lifespan does
    await service.initialize()
    return service


async def _fill(service: MemoryService, superuser_conn, user_id: UUID) -> list[str]:
    """One row in each table, a session with a message in Redis and an older session that nothing points to.

    Returns the Redis keys of the user, also those that do not name the user.
    """
    sessions = []
    with acting_as_user(user_id):
        for _ in range(2):
            sessions.append((await service.start_session(user_id, "therapy", {})).session_id)
            await service.add_message(user_id=user_id, session_id=sessions[-1], role="user",
                                      content="synthetic erasure probe", emotion_detected=None,
                                      importance_override=None, metadata={})
        await service._postgres_repo.store_session_summary(
            {"session_id": sessions[0], "user_id": user_id, "session_number": 1, "summary_text": "synthetic",
             "session_date": datetime.now(UTC)})
    # Nothing in the service writes these two tables yet.
    await superuser_conn.execute(
        "INSERT INTO memory_user_profiles (id, user_id, created_at, updated_at, encryption_key_id) "
        "VALUES ($1, $2, now(), now(), 'test-k1')", uuid4(), user_id)
    await superuser_conn.execute(
        "INSERT INTO therapeutic_events (id, user_id, created_at, updated_at, encryption_key_id, event_type, "
        "title, description, occurred_at, ingested_at) "
        "VALUES ($1, $2, now(), now(), 'test-k1', 'note', 'enc:v1:synthetic', 'enc:v1:synthetic', now(), now())",
        uuid4(), user_id)
    keys = [f"solace:memory:session:{session_id}" for session_id in sessions]
    keys += [f"solace:memory:working:{user_id}:{session_id}" for session_id in sessions]
    keys.append(f"solace:memory:user_session:{user_id}")
    assert await client_keys(service, keys) == sorted(keys)
    return keys


async def client_keys(service: MemoryService, keys: list[str]) -> list[str]:
    """Those of ``keys`` that Redis still holds."""
    return sorted([key for key in keys if await service._redis._client.exists(key)])


async def _rows(superuser_conn, user_id: UUID) -> list[int]:
    return [await superuser_conn.fetchval(f"SELECT count(*) FROM {table} WHERE user_id = $1", user_id)  # noqa: S608
            for table in TABLES]


async def test_mvp_062_erasure_removes_every_store_and_spares_others(
        service, client, seed_users, superuser_conn) -> None:
    target, other = await seed_users(2)
    keys, others = await _fill(service, superuser_conn, target), await _fill(service, superuser_conn, other)
    assert await _rows(superuser_conn, target) == await _rows(superuser_conn, other) == [2, 1, 1, 1]
    with acting_as_user(target):
        report = await service.build_erasure().erase(str(target))
    assert report.deleted == {"memory_postgres": 5, "memory_redis": 5}
    assert await _rows(superuser_conn, target) == [0, 0, 0, 0]
    assert await _rows(superuser_conn, other) == [2, 1, 1, 1]
    assert await client_keys(service, keys) == []
    assert [key async for key in client.scan_iter(match=f"solace:memory:*{target}*")] == []
    assert await client_keys(service, others) == sorted(others)
    await service.delete_user_data(other)


async def test_mvp_062_user_deleted_erases_the_user_and_a_second_delivery_reports_again(
        service, plane, seed_users, superuser_conn) -> None:
    [target] = await seed_users(1)
    keys = await _fill(service, superuser_conn, target)
    memory_main.register_memory_erasure(plane, service)
    event = _deleted(target)
    await plane.handler(event)
    assert await _rows(superuser_conn, target) == [0, 0, 0, 0]
    assert await client_keys(service, keys) == []
    assert target not in service._tier_3_session and target not in service._user_profiles
    await plane.handler(event)
    assert [report.stores for report in plane.published] == [
        {"memory_postgres": 5, "memory_redis": 5, "event_tables": 0},
        {"memory_postgres": 0, "memory_redis": 0, "event_tables": 0}]


async def test_mvp_062_an_erasure_as_somebody_else_fails_and_removes_no_row(
        service, seed_users, superuser_conn) -> None:
    """Row level security would hide the target's rows: 0 deleted, reported as complete."""
    target, other = await seed_users(2)
    await _fill(service, superuser_conn, target)
    with acting_as_user(other), pytest.raises(ErasureIncomplete) as exc_info:
        await service.build_erasure().erase(str(target))
    assert set(exc_info.value.failed) == {"memory_postgres"}
    assert await _rows(superuser_conn, target) == [2, 1, 1, 1]
    await service.delete_user_data(target)
    assert await _rows(superuser_conn, target) == [0, 0, 0, 0]


async def test_mvp_062_a_restart_without_redis_reports_nothing_until_redis_is_erased(
        service, plane, phi_codec, seed_users, superuser_conn) -> None:
    """The entries of the earlier run are still in Redis, which did not answer when the service started again."""
    [target] = await seed_users(1)
    keys, event = await _fill(service, superuser_conn, target), _deleted(target)
    runtime = SimpleNamespace(pg_pool=object(), redis=None, phi_codec=phi_codec, event_plane=None)
    memory_main.register_memory_erasure(plane, memory_main.build_memory_service(runtime, memory_main.SETTINGS))
    with pytest.raises(RetryableEventError, match="memory_redis$"):
        await plane.handler(event)
    assert await _rows(superuser_conn, target) == [0, 0, 0, 0]
    assert await client_keys(service, keys) == sorted(keys) and plane.published == []
    memory_main.register_memory_erasure(plane, service)
    await plane.handler(event)
    assert await client_keys(service, keys) == []
    assert [report.stores["memory_redis"] for report in plane.published] == [5]
