"""WS-11.F5 on the clock of the event loop: a row a minute at most, and no 429 that waits for one."""
# ruff: noqa: F811 - the fixtures of another test module are imported, and are arguments here
from __future__ import annotations

import asyncio

import pytest

from services.orchestrator_service.src import api
from services.orchestrator_service.tests.test_mvp_160_refused_chat_message import (  # noqa: F401 - two are fixtures
    BATCH,
    CHAT,
    CRISIS_TEXT,
    STATIC,
    USER,
    _is_refused,
    edge,
    jwt_manager,
)
from services.orchestrator_service.tests.test_ws11_f5_missed_message_rows import (  # noqa: F401 - these are fixtures
    LONG,
    OTHER,
    TWO,
    _facts,
    _missed,
    _send,
    broken_screen,
    no_place,
    store,
)

pytestmark = pytest.mark.timeout(60, func_only=True)


def test_a_user_and_reason_has_one_row_a_minute_with_the_count_of_the_others(edge, jwt_manager, store, no_place,
                                                                             in_virtual_time):
    async def work():
        app = edge()
        for _ in range(3):  # three minutes and a half
            for _ in range(5):
                await _missed(app, jwt_manager, 4)
                await asyncio.sleep(10)
            await asyncio.sleep(20)
        await asyncio.sleep(120)
        first = _facts(await store.rows())
        store.records.clear()
        await _missed(app, jwt_manager, 1)
        return first, _facts(await store.rows()), api._missed_rows
    (first, later, rows), _ = in_virtual_time(work)
    assert all(fact[:2] == (USER, "not_screened_no_place") for fact in first)
    # The first at once, then one at the end of each minute; no message is left out of the counts.
    assert first[0][2] == 1 and sum(fact[2] for fact in first) == 60 and len(first) in (4, 5)
    assert later == [(USER, "not_screened_no_place", 1)] and len(rows._held) == 1  # a user who is quiet is forgotten


def test_two_reasons_and_two_users_do_not_hold_back_each_other(edge, jwt_manager, store, no_place, broken_screen,
                                                               in_virtual_time):
    async def work():
        app = edge()
        for user in (USER, OTHER):
            await _send(app, jwt_manager, CHAT, LONG, user)
            await _send(app, jwt_manager, CHAT, {"message": CRISIS_TEXT}, user)
        return _facts(await store.rows())
    facts, _ = in_virtual_time(work)
    assert sorted(facts) == sorted((user, reason, 1) for user in (USER, OTHER)
                                   for reason in ("not_screened_no_place", "not_screened_failed"))


@pytest.mark.parametrize("trouble", ["hung", "fails"])
def test_the_429_is_the_same_and_as_fast_with_a_store_in_trouble(edge, jwt_manager, store, no_place, broken_screen,
                                                                 in_virtual_time, trouble):
    async def work():
        app = edge()
        answers = [await _send(app, jwt_manager, path, body)
                   for path, body in ((CHAT, LONG), (BATCH, TWO), (CHAT, {"message": CRISIS_TEXT}))]
        assert all(_is_refused(answer) and set(answer.json()) == STATIC for answer in answers)
        return [answer.json() for answer in answers]
    before, seconds = in_virtual_time(work)
    api._missed_rows = api._MissedRows()
    asked = len(store.records)
    setattr(store, trouble, True)
    after, slower = in_virtual_time(work)
    assert after == before and seconds < 0.05 and slower < 0.05
    assert 1 <= asked < len(store.records)  # the second run has asked the store too
