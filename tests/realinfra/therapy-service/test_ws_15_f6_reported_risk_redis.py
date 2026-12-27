"""WS-15.F6: a risk that the orchestrator reports, on a real Redis: two workers, the encryption and an erasure."""
from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
import pytest_asyncio
import redis.asyncio

from services.therapy_service.src.domain.models import SessionState
from services.therapy_service.src.domain.service import TherapyOrchestrator
from services.therapy_service.src.domain.session_manager import SessionManager
from services.therapy_service.src.infrastructure.redis_session_repository import (
    RedisSessionRepository,
)
from services.therapy_service.src.schemas import RiskLevel
from solace_security.phi_codec import PHICodec

pytestmark = [pytest.mark.realinfra, pytest.mark.integration, pytest.mark.asyncio(loop_scope="session")]


@pytest_asyncio.fixture(loop_scope="session")
async def workers(redis_url) -> AsyncIterator[list[TherapyOrchestrator]]:
    codec = PHICodec(active_key_id="test-k1", keys={"test-k1": b"\x01" * 32}, search_salt=b"s" * 16, allow_plaintext=False)
    clients = [redis.asyncio.Redis.from_url(redis_url, decode_responses=True) for _ in range(2)]
    yield [TherapyOrchestrator(session_manager=SessionManager(),
                               session_store=RedisSessionRepository(client=client, codec=codec)) for client in clients]
    for client in clients:
        await client.aclose()


async def test_the_other_worker_knows_the_report_and_a_repeated_one_changes_nothing(workers) -> None:
    here, there = workers
    user, chat, at = uuid4(), uuid4(), datetime.now(UTC) - timedelta(minutes=2)
    for worker in (here, there, here):
        assert await worker.take_risk_report(user, chat, RiskLevel.HIGH, ["self_harm"], at) == "recorded"
    store = there._session_store
    found = await store.share_risk(SessionState(user_id=user))
    assert (found.current_risk, found.safety_flags, found.risk_chats) == (RiskLevel.HIGH, ["self_harm"], {chat: at})
    assert found.checkin_until == found.crisis_watch_until == at + timedelta(minutes=30)
    assert (found.checkin_turns_left, found.crisis_watch_turns_left) == (3, 3)
    stored = await store._client.get(store._risk_key(user))
    assert str(chat) not in stored and "self_harm" not in stored
    assert 13 * 86400 < await store._client.ttl(store._risk_key(user)) <= 14 * 86400


async def test_a_report_after_an_erasure_by_another_worker_leaves_no_trace(workers) -> None:
    here, there = workers
    user, chat, at = uuid4(), uuid4(), datetime.now(UTC)
    await here.take_risk_report(user, chat, RiskLevel.HIGH, ["self_harm"], at)
    await there._session_store.delete_user_data(user)
    assert await here.take_risk_report(user, chat, RiskLevel.HIGH, ["self_harm"], at) == "erased"
    assert user not in here._user_risks
    assert await here._session_store._client.exists(here._session_store._risk_key(user)) == 0
