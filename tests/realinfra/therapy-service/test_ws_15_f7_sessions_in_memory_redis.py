"""WS-15.F7: a session leaves the memory of one worker and comes back from a real Redis, encrypted, on the next message."""
from __future__ import annotations

import json
from collections.abc import AsyncIterator
from datetime import timedelta
from uuid import uuid4

import pytest
import pytest_asyncio
import redis.asyncio

from services.therapy_service.src.domain import service as service_module
from services.therapy_service.src.domain.service import TherapyOrchestrator
from services.therapy_service.src.domain.session_manager import SessionManager
from services.therapy_service.src.domain.technique_selector import TechniqueSelector
from services.therapy_service.src.infrastructure.redis_session_repository import (
    BLOB_FIELD,
    RedisSessionRepository,
)
from services.therapy_service.src.infrastructure.repository import create_unit_of_work
from services.therapy_service.src.schemas import RiskLevel
from solace_security.phi_codec import PHICodec

pytestmark = [pytest.mark.realinfra, pytest.mark.integration, pytest.mark.asyncio(loop_scope="session")]


@pytest_asyncio.fixture(loop_scope="session")
async def worker(redis_url) -> AsyncIterator[TherapyOrchestrator]:
    codec = PHICodec(active_key_id="test-k1", keys={"test-k1": b"\x01" * 32}, search_salt=b"s" * 16, allow_plaintext=False)
    client = redis.asyncio.Redis.from_url(redis_url, decode_responses=True)
    yield TherapyOrchestrator(
        technique_selector=TechniqueSelector(), session_manager=SessionManager(),
        unit_of_work=create_unit_of_work("memory"), session_store=RedisSessionRepository(client=client, codec=codec))
    await client.aclose()


async def _unused(worker: TherapyOrchestrator, by: timedelta) -> None:
    for session_id in worker._session_manager._last_used:
        worker._session_manager._last_used[session_id] -= by.total_seconds()


async def test_a_session_at_risk_leaves_the_memory_and_comes_back_whole(worker) -> None:
    user = uuid4()
    sid = (await worker.start_session(user, uuid4(), {"diagnosis": "Anxiety"})).session_id
    await worker.process_message(sid, user, "synthetic words", [], reported_risk=RiskLevel.HIGH)
    session = worker._session_manager.get_session(sid)
    await _unused(worker, timedelta(minutes=91))
    assert await worker.drop_unused_sessions() == 1 and worker._session_manager.get_active_session_count() == 0
    assert "synthetic words" not in await worker._session_store._client.get(worker._session_store._session_key(sid))
    assert await worker._load_session(sid) == session and session.current_risk is RiskLevel.HIGH


async def test_a_session_that_another_worker_has_removed_goes_and_a_lost_one_with_a_risk_stays(worker) -> None:
    user, store = uuid4(), worker._session_store
    ended, lost = [(await worker.start_session(user, uuid4(), {})).session_id for _ in range(2)]
    await worker.process_message(lost, user, "synthetic words", [], reported_risk=RiskLevel.HIGH)
    await store.remove_session(ended)
    await store._client.delete(store._session_key(lost), store._version_key(lost))
    await _unused(worker, timedelta(minutes=91))
    assert await worker.drop_unused_sessions() == 1
    assert [s.session_id for s in worker._session_manager.get_user_sessions(user)] == [lost]


async def test_the_limit_stores_the_last_turn_that_a_fault_has_left_out(worker, monkeypatch) -> None:
    user, store = uuid4(), worker._session_store
    sid = (await worker.start_session(user, uuid4(), {})).session_id
    save = store.save_session_cas_merge

    async def _down(*args, **kwargs):
        raise ConnectionError("synthetic")
    store.save_session_cas_merge = _down
    await worker.process_message(sid, user, "synthetic words", [])
    store.save_session_cas_merge = save
    await _unused(worker, timedelta(seconds=61))
    monkeypatch.setattr(service_module, "MAX_CACHED_SESSIONS", 0)
    assert await worker.drop_unused_sessions() == 1 and worker._session_manager.get_active_session_count() == 0
    assert "synthetic words" in [m["content"] for m in (await store.get_session(sid)).messages]


async def test_a_session_of_another_release_hides_no_other_one_and_can_be_deleted(worker) -> None:
    user, store = uuid4(), worker._session_store
    strange, whole = [(await worker.start_session(user, uuid4(), {})).session_id for _ in range(2)]
    key = store._session_key(strange)
    stored = json.loads(await store._client.get(key))
    data = json.loads(store._codec.decrypt(stored["enc"], field=BLOB_FIELD, owner_id=stored["user_id"]))
    enc = store._codec.encrypt(json.dumps({**data, "risk_chats": None}), field=BLOB_FIELD, owner_id=user)
    await store._client.set(key, json.dumps({**stored, "enc": enc}))
    await store._client.delete(store._version_key(strange))
    assert [s.session_id for s in await store.get_active_sessions(user)] == [whole]
    worker._session_manager.drop_session(strange)
    assert (await worker.process_message(strange, user, "synthetic words", [])).error_code == "SESSION_NOT_FOUND"
    assert await worker.get_session_owner(strange) == user
    await worker.delete_session(strange)
    assert await store._client.get(key) is None
