"""The risk state of a user in ``safety_user_risk_state`` (slot 014, WS-12.15, MVP-175).

Levels, one time and a count, so nothing is encrypted. The module is apart from ``repository``, whose classes write PHI in
clear and must stay unwired (tests/solace_security/test_mvp_055_codec_adoption.py).
"""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager
from typing import Any
from uuid import UUID

from solace_common.request_context import acting_as_user
from solace_infrastructure.database.connection_manager import ConnectionPoolManager

from ..domain.risk_state import RiskState

# A statement that was given up is over within this time, or its connection is closed. The crisis records use the same
# pool, and on a silent connection asyncpg waits without a limit for the answer to the cancellation.
_CLEAN_UP_TIMEOUT_SECONDS = 1.0

_LOAD = """
    SELECT user_id, last_crisis_level, last_crisis_at, crisis_events, recent_levels
    FROM safety_user_risk_state WHERE user_id = $1
"""

# As RiskState.merged_with: another process, or the one before a database outage, may know a crisis that this one does not.
_NEWER = """EXCLUDED.last_crisis_at IS NOT NULL
            AND (stored.last_crisis_at IS NULL OR EXCLUDED.last_crisis_at > stored.last_crisis_at)"""
_SAVE = f"""
    INSERT INTO safety_user_risk_state AS stored
        (user_id, last_crisis_level, last_crisis_at, crisis_events, recent_levels, updated_at)
    VALUES ($1, $2, $3, $4, $5::text[], now())
    ON CONFLICT (user_id) DO UPDATE SET
        last_crisis_level = CASE WHEN {_NEWER} THEN EXCLUDED.last_crisis_level ELSE stored.last_crisis_level END,
        last_crisis_at = CASE WHEN {_NEWER} THEN EXCLUDED.last_crisis_at ELSE stored.last_crisis_at END,
        crisis_events = GREATEST(stored.crisis_events, EXCLUDED.crisis_events),
        recent_levels = EXCLUDED.recent_levels,
        updated_at = now()
"""  # noqa: S608 - only the constant above is put in


async def run_as_user(acquire: Callable[[], AbstractAsyncContextManager[Any]], user_id: UUID,
                      statement: Callable[[Any], Awaitable[Any]]) -> Any:
    """The result of ``statement`` on a connection that acts as ``user_id``.

    When the caller is cancelled, this ends after the clean-up: the statement is over and the connection is back in the
    pool, or it was silent and is closed. The statement can have been committed all the same.
    """
    async def run() -> Any:
        with acting_as_user(user_id):
            async with acquire() as conn:
                return await statement(conn)

    def retrieve_error(done: asyncio.Task[Any]) -> None:
        if not done.cancelled():  # else asyncio logs the text of the error, which can quote the row
            done.exception()

    task = asyncio.create_task(run())
    task.add_done_callback(retrieve_error)
    try:
        await asyncio.wait({task})
    finally:
        if not task.done():
            task.cancel()
            try:
                await asyncio.wait({task}, timeout=_CLEAN_UP_TIMEOUT_SECONDS)
            finally:
                if not task.done():  # the reset of the user hangs: when that is cancelled, the pool closes the connection
                    task.cancel()
                    await asyncio.wait({task}, timeout=_CLEAN_UP_TIMEOUT_SECONDS)
    return task.result()


class PostgresRiskStateRepository:
    """One row per user, under FORCE RLS: each call acts as the user, or it would find nothing and raise nothing.

    There is no delete here: ``SafetyClinicalTablesEraser.delete_risk_state`` is the one of the erasure.
    """

    def __init__(self, acquire: Callable[[], AbstractAsyncContextManager[Any]] = ConnectionPoolManager.acquire) -> None:
        self._acquire = acquire

    async def load(self, user_id: UUID) -> RiskState | None:
        row = await run_as_user(self._acquire, user_id, lambda conn: conn.fetchrow(_LOAD, user_id))
        if row is None:
            return None
        return RiskState(
            user_id=user_id,
            last_crisis_level=row["last_crisis_level"],
            last_crisis_at=row["last_crisis_at"],
            crisis_events=row["crisis_events"],
            recent_levels=tuple(row["recent_levels"]),
        )

    async def save(self, state: RiskState) -> None:
        await run_as_user(self._acquire, state.user_id, lambda conn: conn.execute(
            _SAVE, state.user_id, state.last_crisis_level, state.last_crisis_at, state.crisis_events,
            list(state.recent_levels)))
