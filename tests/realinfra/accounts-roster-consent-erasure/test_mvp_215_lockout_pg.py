"""MVP-215: on Postgres, as solace_app, an expired lock restarts the failure count and an active lock never moves.

``services/user-service/tests/test_mvp_215_lockout_state.py`` holds the same checks on the entity and in memory.
"""
from __future__ import annotations

import asyncio
from datetime import timedelta
from types import SimpleNamespace

import pytest
import pytest_asyncio

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]
EXPIRED = "login_attempts = 5, locked_until = now() - interval '1 second'"
LOCKED = "login_attempts = 5, locked_until = now() + interval '10 minutes'"


@pytest_asyncio.fixture(loop_scope="session")
async def env(us, cpm_default, superuser_conn, seed_user) -> SimpleNamespace:
    users = us.mod("infrastructure.postgres_repository").PostgresUserRepository()
    svc = us.mod("domain.service").UserService(
        user_repository=users,
        preferences_repository=us.mod("infrastructure.postgres_repository").PostgresUserPreferencesRepository())
    uid = await seed_user(role="user", status="active", locale="en-US", email_verified=True)

    async def change(columns: str) -> None:
        await superuser_conn.execute(f"UPDATE users SET {columns} WHERE id = $1", uid)  # noqa: S608

    async def lock() -> SimpleNamespace:
        """The stored lock, and how long it still runs by the database's clock."""
        return SimpleNamespace(**dict(await superuser_conn.fetchrow(
            "SELECT login_attempts AS attempts, locked_until AS until, locked_until - now() AS left "
            "FROM users WHERE id = $1", uid)))

    async def fail(times: int = 1) -> None:
        for _ in range(times):
            await svc.record_login_attempt(uid, success=False)

    return SimpleNamespace(svc=svc, uid=uid, conn=superuser_conn, change=change, lock=lock, fail=fail)


async def _overlapping_failures(env, columns: str, count: int) -> None:
    """Start ``count`` failures while a change of ``columns`` is not committed yet; commit once they all wait for it."""
    async with env.conn.transaction():
        await env.change(columns)
        tasks = [asyncio.create_task(env.fail()) for _ in range(count)]
        try:
            async with asyncio.timeout(30):
                while await env.conn.fetchval("SELECT count(DISTINCT pid) FROM pg_locks WHERE NOT granted") < count:
                    await asyncio.sleep(0.02)
        except BaseException:
            for task in tasks:
                task.cancel()
            raise
    await asyncio.gather(*tasks)


def _full_lock(left: timedelta) -> bool:
    return timedelta(minutes=29) < left <= timedelta(minutes=30)


async def test_mvp_215_one_wrong_password_after_expiry_does_not_lock_again(env) -> None:
    await env.change(EXPIRED)
    await env.fail()
    lock = await env.lock()
    assert (lock.attempts, lock.until) == (1, None)
    assert await env.svc.record_login_attempt(env.uid, success=True) is True


async def test_mvp_215_five_new_failures_after_expiry_lock_again(env) -> None:
    await env.change(EXPIRED)
    await env.fail(4)
    lock = await env.lock()
    assert (lock.attempts, lock.until) == (4, None)
    await env.fail()
    lock = await env.lock()
    assert lock.attempts == 5 and _full_lock(lock.left)


async def test_mvp_215_failures_during_an_active_lock_do_not_extend_it(env) -> None:
    await env.change(LOCKED)
    before = await env.lock()
    await env.fail(3)
    after = await env.lock()
    assert (after.attempts, after.until) == (5, before.until)


async def test_mvp_215_failures_that_waited_for_the_lock_do_not_extend_it(env) -> None:
    await _overlapping_failures(env, LOCKED, 3)
    lock = await env.lock()
    assert lock.attempts == 5 and lock.left <= timedelta(minutes=10)


async def test_mvp_215_parallel_failures_after_expiry_all_count_and_lock(env) -> None:
    await _overlapping_failures(env, EXPIRED, 5)
    lock = await env.lock()
    assert lock.attempts == 5 and _full_lock(lock.left)


async def test_mvp_215_parallel_failures_after_expiry_below_the_limit_do_not_lock(env) -> None:
    await _overlapping_failures(env, EXPIRED, 4)
    lock = await env.lock()
    assert (lock.attempts, lock.until) == (4, None)
