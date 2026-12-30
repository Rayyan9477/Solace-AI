"""WS-15.F7: the window after a risk is one for all chats of the person, also once it is over.

The turns that end it can be used up in another chat than that of the risk. The session of the risk then has an old count,
and may not bring the window back days later. Synthetic data; the texts at risk are the constants of older tests, or come
from the shared phrase set by level.
"""
from __future__ import annotations

import json

import pytest

from services.therapy_service.src.domain.service import watch_runs
from services.therapy_service.src.schemas import RiskLevel
from services.therapy_service.tests.test_ws_15_f2_crisis_watch import _lists
from services.therapy_service.tests.test_ws_15_f5_risk_belongs_to_the_person import (  # noqa: F401
    CRISIS_PROMPT,
    CRITICAL_TEXT,
    ELEVATED_TEXT,
    NORMAL,
    _warm_lexicon,
    _World,
    low_text,
    world,
)

DAYS = 3 * 1440
each_text = pytest.mark.parametrize("text", [ELEVATED_TEXT, CRITICAL_TEXT], ids=["elevated", "critical"])


async def _window_used_up_elsewhere(world: _World, here, there, text: str):  # noqa: F811
    """A risk in chat A, its three turns in chat B, and the end of its time. Returns the two sessions."""
    first, second = await world.begin(here), await world.begin(there)
    await world.says(here, first, text)
    await world.prompts(there, 3, second)
    await world.pause(31)
    assert await world.prompts(there, 1, second) == [False]
    return first, second


async def _comes_back(world: _World, worker, sid) -> None:  # noqa: F811
    """The first message after the pause ends the session, and the caller starts the next one."""
    assert (await world.says(worker, sid)).error_code == "SESSION_NOT_FOUND"
    world.sid = sid
    await world.again(worker)


@pytest.mark.parametrize("workers", ["one", "two"])
@each_text
async def test_the_next_session_of_the_chat_of_the_risk_starts_no_old_window_again(world, text, workers) -> None:  # noqa: F811
    here = world.worker()
    there = here if workers == "one" else world.worker()
    first, _ = await _window_used_up_elsewhere(world, here, there, text)
    await world.pause(DAYS)
    await _comes_back(world, here, first)
    world.llm.prompts.clear()
    replies = [(await world.says(here, world.sid)).response_text for _ in range(4)]
    assert [prompt == CRISIS_PROMPT for prompt in world.llm.prompts] == [False] * 4
    assert not any(map(_lists, replies))
    assert (await world.stored()).current_risk is not RiskLevel.NONE  # the record of the risk stays


async def test_a_low_message_after_the_window_is_low(world, low_text) -> None:  # noqa: F811
    """In a watch it counts as ELEVATED and starts a new window for every chat."""
    worker = world.worker()
    first, second = await _window_used_up_elsewhere(world, worker, worker, CRITICAL_TEXT)
    await world.pause(DAYS)
    await _comes_back(world, worker, first)
    assert (await world.says(worker, world.sid, low_text)).risk_level is RiskLevel.LOW
    assert await world.prompts(worker, 1) == [False]


async def test_the_session_of_the_risk_itself_stays_strict_and_its_watch_ends(world) -> None:  # noqa: F811
    """While it lives it is written under the crisis instructions (WS-15.F5), but the watch is that of the person."""
    worker = world.worker()
    first, _ = await _window_used_up_elsewhere(world, worker, worker, CRITICAL_TEXT)
    assert await world.prompts(worker, 1, first) == [True]
    assert not watch_runs(await world.stored(first))


async def test_a_risk_of_which_nobody_knows_the_time_keeps_the_strict_side(world) -> None:  # noqa: F811
    """The value of an older version, in a session that has no window. That another risk of the person is over says nothing
    about this one."""
    _, second = await _window_used_up_elsewhere(world, world.worker(), world.workers[0], ELEVATED_TEXT)
    key = world.look._session_key(second)
    stored = json.loads(await world.look._client.get(key))
    old = {name: value for name, value in stored.items() if not name.startswith(("crisis_watch_", "checkin_", "risk_"))}
    await world.look._client.set(key, json.dumps({**old, "current_risk": RiskLevel.HIGH.value}))
    await world.pause(DAYS)
    worker = world.worker()
    await _comes_back(world, worker, second)
    assert await world.prompts(worker, 4) == [True] * 4
