"""WS-15.F5: the risk of a person on a real Redis: two workers, the encryption, the lifetime and an erasure."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest
import pytest_asyncio
import redis.asyncio

from services.therapy_service.src.domain.models import SessionState
from services.therapy_service.src.domain.session_manager import SessionErased
from services.therapy_service.src.infrastructure.redis_session_repository import (
    RedisSessionRepository,
)
from services.therapy_service.src.schemas import RiskLevel
from solace_security.phi_codec import PHICodec

pytestmark = [pytest.mark.realinfra, pytest.mark.integration, pytest.mark.asyncio(loop_scope="session")]


@pytest_asyncio.fixture(loop_scope="session")
async def stores(redis_url) -> AsyncIterator[list[RedisSessionRepository]]:
    codec = PHICodec(active_key_id="test-k1", keys={"test-k1": b"\x01" * 32}, search_salt=b"s" * 16, allow_plaintext=False)
    clients = [redis.asyncio.Redis.from_url(redis_url, decode_responses=True) for _ in range(2)]
    yield [RedisSessionRepository(client=client, codec=codec) for client in clients]
    for client in clients:
        await client.aclose()


def _risk(user: UUID, level: RiskLevel, flag: str, minutes: int) -> SessionState:
    return SessionState(user_id=user, current_risk=level, safety_flags=[flag], checkin_turns_left=3,
                        checkin_until=datetime.now(UTC) + timedelta(minutes=minutes))


async def test_what_two_workers_share_at_once_is_all_there(stores) -> None:
    here, there = stores
    user = uuid4()
    risks = [_risk(user, RiskLevel.ELEVATED, "self_harm", 40), _risk(user, RiskLevel.CRITICAL, "means_access", 30)]
    await asyncio.gather(here.share_risk(risks[0]), there.share_risk(risks[1]))
    found = await here.share_risk(SessionState(user_id=user))
    assert (found.current_risk, set(found.safety_flags)) == (RiskLevel.CRITICAL, {"self_harm", "means_access"})
    assert (found.checkin_until, found.checkin_turns_left) == (risks[0].checkin_until, 3)
    key = here._risk_key(user)
    assert "CRITICAL" not in await here._client.get(key)
    assert 13 * 86400 < await here._client.ttl(key) <= 14 * 86400
    assert await there.share_risk(SessionState(user_id=uuid4())) is None


async def test_an_erasure_takes_it_and_refuses_the_next_one(stores) -> None:
    here, there = stores
    user = uuid4()
    await here.share_risk(_risk(user, RiskLevel.HIGH, "self_harm", 30))
    await there.delete_user_data(user)
    assert await here._client.exists(here._risk_key(user)) == 0
    with pytest.raises(SessionErased):
        await here.share_risk(_risk(user, RiskLevel.HIGH, "self_harm", 30))
    assert await here._client.exists(here._risk_key(user)) == 0
