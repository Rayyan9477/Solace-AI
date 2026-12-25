"""WS-11.17 on a real Redis: two processes share the limits of the WebSocket, and a Redis that hangs lets chat through."""
from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator

import pytest
import pytest_asyncio
import redis.asyncio as redis_asyncio

from services.orchestrator_service.src import websocket
from services.orchestrator_service.src.websocket import WS_LIMITER_ERRORS, WsLimiter

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

USER = "8a3f0d4e-0000-4000-8000-000000000001"
OTHER = "9b4e1f5a-0000-4000-8000-000000000009"
REDIS_SECONDS = websocket.LIMITER_REDIS_SECONDS


@pytest_asyncio.fixture(loop_scope="session")
async def limiters(redis_url: str, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[tuple[WsLimiter, WsLimiter]]:
    """
    Two processes, each with a client like the one of the runtime.

    They wait longer for Redis than in production: to open a connection can take more than 0.2 s on a busy machine, and
    then nothing would be limited.
    """
    monkeypatch.setattr(websocket, "LIMITER_REDIS_SECONDS", 10.0)
    monkeypatch.setattr(websocket, "_RENEW_LIMIT_SECONDS", 10.0)
    clients = [redis_asyncio.from_url(redis_url, decode_responses=True, socket_timeout=5.0) for _ in range(2)]
    try:
        yield tuple(WsLimiter(c, max_per_user=2, max_frame_bytes=8192, messages_per_minute=3) for c in clients)
    finally:
        for client in clients:
            await client.aclose()


@pytest.fixture
def answered():
    """Redis answers every call of the test: a limit that is not applied is a fault of the limiter."""
    before = WS_LIMITER_ERRORS._value.get()
    yield
    assert WS_LIMITER_ERRORS._value.get() == before


async def _refused_are_gone(*limiters):
    """A socket that is refused is taken out of the count next to the answer."""
    for limiter in limiters:
        await asyncio.gather(*limiter._releases)


async def test_mvp_158_two_processes_share_the_cap(limiters, answered):
    one, two = limiters
    # At the same moment: the cap holds also when both ask before either has an answer.
    taken = await asyncio.gather(*(limiter.register(USER, f"c{n}") for n, limiter in enumerate([one, two] * 3)))
    assert sum(taken) <= 2
    await _refused_are_gone(one, two)
    for n, limiter in enumerate([one, two] * 3):
        await limiter.release(USER, f"c{n}")
    assert [await one.register(USER, "a"), await two.register(USER, "b"), await two.register(USER, "c")] == [True, True, False]
    await one.renew()
    await one.release(USER, "a")
    await _refused_are_gone(two)
    assert await two.register(USER, "d")


async def test_mvp_158_two_processes_share_the_rate(limiters, answered, monkeypatch):
    allowed = await asyncio.gather(*(limiter.allow_message(USER) for limiter in limiters * 4))
    assert sum(allowed) == 3
    # The connections are open now, so these calls are fast.
    monkeypatch.setattr(websocket, "LIMIT_WINDOW_SECONDS", 3)
    assert [await limiters[n % 2].allow_message(OTHER) for n in range(4)] == [True, True, True, False]
    await asyncio.sleep(3.1)
    assert await limiters[0].allow_message(OTHER) and not await limiters[0].allow_message(USER)


async def test_mvp_158_a_redis_that_hangs_is_not_waited_for_and_the_counts_are_right_after_it(limiters, redis_url, monkeypatch):
    """A call that is given up must not leave its answer to the next one on the same connection."""
    one, _ = limiters
    assert await one.register(USER, "a") and await one.allow_message(USER)
    control = redis_asyncio.from_url(redis_url)
    try:
        await control.execute_command("CLIENT", "PAUSE", "1500", "ALL")
        monkeypatch.setattr(websocket, "LIMITER_REDIS_SECONDS", REDIS_SECONDS)
        started = time.monotonic()
        assert await one.allow_message(USER) and await one.register(USER, "b")
        assert time.monotonic() - started < 1.2
        monkeypatch.setattr(websocket, "LIMITER_REDIS_SECONDS", 10.0)
        await control.ping()  # answered when the pause is over
        await one.renew()
        assert not await one.register(USER, "c")
        for _ in range(3):
            await one.allow_message(USER)
        assert not await one.allow_message(USER)
    finally:
        await control.aclose()
