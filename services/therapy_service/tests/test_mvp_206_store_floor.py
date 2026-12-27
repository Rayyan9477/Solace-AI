"""MVP-206: the smallest allowed limit of the session store changes no phase rule."""
from uuid import uuid4

import fakeredis.aioredis
import pytest
from pydantic import ValidationError

from services.therapy_service.src.domain.session_manager import SessionManager
from services.therapy_service.src.infrastructure.redis_session_repository import (
    RedisSessionRepository, RedisSessionRepositorySettings)
from services.therapy_service.src.schemas import SessionPhase


def _smallest_limit() -> int:
    for limit in range(1, 51):
        try:
            return RedisSessionRepositorySettings(max_messages=limit).max_messages
        except ValidationError:
            continue
    raise AssertionError("no limit up to the default is allowed")


@pytest.mark.parametrize("turns, met", [(10, False), (11, True), (30, True)])
async def test_mvp_206_the_smallest_limit_of_the_store_keeps_the_phase_rules(turns, met) -> None:
    store = RedisSessionRepository(RedisSessionRepositorySettings(max_messages=_smallest_limit()),
                                   client=fakeredis.aioredis.FakeRedis(decode_responses=True))
    manager = SessionManager()
    _, session = manager.create_session(uuid4(), uuid4(), {})
    session.current_phase = SessionPhase.CLOSING
    for i in range(turns):
        session.messages += [{"role": "user", "content": f"u{i}"}, {"role": "assistant", "content": f"a{i}"}]
    await store.save_session_cas_merge(session)
    stored = await store.get_session(session.session_id)
    result = manager.validate_transition(stored, SessionPhase.POST_SESSION)
    assert ("session_reviewed" in result["criteria_met"]) is met
