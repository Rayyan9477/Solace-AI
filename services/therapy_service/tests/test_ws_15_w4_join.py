"""The join of the W4 session record (WS-15.17, WS-15.19) with the fixes of WS-15.F2 and WS-15.F3.

Each case needs both sides: the replies, the agenda and the risk of a record on one, the crisis watch and the session that
waits for its start on the other. Synthetic data; the texts at risk are the constants of older tests.
"""
from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest

from services.therapy_service.src.domain.entities import TherapySessionEntity
from services.therapy_service.src.domain.models import SessionState
from services.therapy_service.src.domain.service import watch_runs
from services.therapy_service.src.domain.session_manager import count_user_turns
from services.therapy_service.src.infrastructure.redis_session_repository import merge_risk
from services.therapy_service.src.schemas import RiskLevel, SessionPhase
from services.therapy_service.tests.test_mvp_190_durable_plans_and_risk import (
    CHECK_IN,
    CRITICAL_TEXT,
    NORMAL,
)
from services.therapy_service.tests.test_mvp_192_removed_sessions import _once
from services.therapy_service.tests.test_ws_15_f3_session_ends_and_begins import (  # noqa: F401
    _lists,
    _set_phase,
    _World,
    world,
)
from solace_clinical import screen_text


@pytest.fixture(scope="module", autouse=True)
def _warm_lexicon() -> None:
    screen_text("warm up")


async def _at_risk_in_the_record_only(world: _World, worker) -> None:  # noqa: F811
    """An end that failed has recorded a risk that the store does not have."""
    session = await world.stored()
    record = await worker._save_record(session, None, session.updated_at, True)
    await world.uow.sessions.save(
        replace(record, current_risk=RiskLevel.CRITICAL, safety_flags=["suicidal_ideation"]))


@pytest.mark.parametrize("who", ["same", "other"])
async def test_the_next_session_has_a_risk_that_only_the_record_knew(world, who) -> None:  # noqa: F811
    worker = await world.started()
    await world.turn(worker)
    await _at_risk_in_the_record_only(world, worker)
    await world.pause(61)
    ends = worker if who == "same" else world.worker()
    _once(ends._session_store, "raise_removed", before=lambda: asyncio.sleep(0.05))  # as slow as a real one
    await world.returns(ends)
    fresh = await world.stored()
    assert (fresh.current_risk, fresh.safety_flags) == (RiskLevel.CRITICAL, ["suicidal_ideation"])


async def test_a_session_that_waited_for_its_start_gets_the_agenda(world) -> None:  # noqa: F811
    """It has no message before its first turn: by that the next start knows it."""
    worker = await world.started()
    await world.turn(worker, CRITICAL_TEXT)
    await world.pause(61)
    await world.turn(worker)
    [waiting] = await world.look.get_active_sessions(world.uid)
    assert waiting.current_phase == SessionPhase.PRE_SESSION and waiting.agenda_items == waiting.messages == []
    started = await worker.start_session(world.uid, waiting.treatment_plan_id, {})
    fresh = await world.stored(started.session_id)
    assert started.session_id == waiting.session_id and watch_runs(fresh)
    assert fresh.agenda_items == started.suggested_agenda != [] and fresh.messages == []


async def test_the_check_in_without_a_plan_stores_its_reply_and_its_count_together(world) -> None:  # noqa: F811
    worker = await world.started()
    await world.turn(worker, CRITICAL_TEXT)
    worker._treatment_plans.clear()

    async def _no_plan(*args, **kwargs):
        return None
    worker._get_plan = _no_plan
    for turns, left in ((2, 2), (3, 1)):
        result = await world.turn(worker)
        stored = await world.stored()
        assert CHECK_IN in result.response_text and stored.messages[-1]["content"] == result.response_text
        assert count_user_turns(stored) == turns and len(stored.messages) == 2 * turns
        assert (stored.crisis_watch_turns_left, stored.checkin_turns_left) == (left, left)


@pytest.mark.parametrize(("text", "left"), [(NORMAL, 1), (CRITICAL_TEXT, 3)], ids=["calm", "critical"])
async def test_the_check_in_without_a_plan_counts_on_the_newest_copy(world, text, left) -> None:  # noqa: F811
    """Another worker has answered a turn meanwhile: both turns count, but not for a watch that began after them."""
    here, there = await world.started(), world.worker()
    await world.turn(here, CRITICAL_TEXT)

    async def _slow_plan(*args, **kwargs):
        await world.turn(there, text)
        return None
    here._get_plan = _slow_plan
    assert _lists((await world.turn(here)).response_text)
    stored = await world.stored()
    assert stored.crisis_watch_turns_left == stored.checkin_turns_left == left and count_user_turns(stored) == 3


async def test_replies_do_not_open_the_work_early_nor_does_the_start_of_a_long_session_close_it(world) -> None:  # noqa: F811
    """The turns are those of the user, and the 15 minutes count from the return of a user who goes on."""
    worker = await world.started()
    await world.pause(5)
    phases = [(await world.turn(worker)).current_phase for _ in range(6)]
    assert phases == [SessionPhase.OPENING] * 5 + [SessionPhase.WORKING]
    await _set_phase(world, worker, SessionPhase.CLOSING, minutes=20)
    assert [(await world.turn(worker)).current_phase for _ in range(3)] == [SessionPhase.WORKING] * 3


def test_a_record_gives_its_risk_to_a_session_and_leaves_the_watch_alone() -> None:
    session = SessionState(current_risk=RiskLevel.HIGH, safety_flags=["self_harm"], crisis_watch_turns_left=2)
    merge_risk(session, TherapySessionEntity(
        current_risk=RiskLevel.ELEVATED, safety_flags=["self_harm", "means_access"]))
    assert (session.current_risk, session.safety_flags) == (RiskLevel.HIGH, ["self_harm", "means_access"])
    assert session.crisis_watch_turns_left == 2
