"""MVP-274: a timeout inside the caller's block is not reported as pool exhaustion."""
from __future__ import annotations

import asyncio

import pytest
from structlog.testing import capture_logs

from solace_common.exceptions import DatabaseError
from solace_common.request_context import reset_current_user_id, set_current_user_id
from solace_infrastructure.database import connection_manager as cm
from solace_infrastructure.database.connection_manager import ConnectionPoolManager as CPM
from solace_infrastructure.postgres import PostgresSettings


class _Conn:
    def __init__(self, set_times_out: bool = False) -> None:
        self._set_times_out = set_times_out

    async def execute(self, sql, *args):
        if args and self._set_times_out:
            raise asyncio.TimeoutError()
        return "OK"


class _CM:
    def __init__(self, fail: bool, set_times_out: bool = False, release_times_out: bool = False) -> None:
        self._fail, self._set_times_out, self._release_times_out = fail, set_times_out, release_times_out

    async def __aenter__(self):
        if self._fail:
            raise asyncio.TimeoutError()
        return _Conn(self._set_times_out)

    async def __aexit__(self, *exc):
        if self._release_times_out:
            raise asyncio.TimeoutError()
        return False


class _Pool:
    def __init__(self, fail_acquire: bool, **later_timeouts: bool) -> None:
        self._fail, self._later_timeouts = fail_acquire, later_timeouts

    def acquire(self, timeout=None):
        return _CM(self._fail, **self._later_timeouts)

    def get_size(self):
        return 1

    def get_idle_size(self):
        return 0


def _use(monkeypatch, pool) -> None:
    async def _get_pool(name="default"):
        return pool

    monkeypatch.setattr(CPM, "get_pool", _get_pool)
    CPM.reset_metrics("mvp274")


async def test_mvp_274_query_timeout_inside_the_block_propagates_unchanged(monkeypatch) -> None:
    _use(monkeypatch, _Pool(fail_acquire=False))
    with pytest.raises(asyncio.TimeoutError):
        async with CPM.acquire("mvp274"):
            raise asyncio.TimeoutError()  # e.g. asyncpg command_timeout
    assert CPM.get_metrics("mvp274").connection_timeouts == 0


async def test_mvp_274_rls_set_timeout_propagates_unchanged(monkeypatch) -> None:
    _use(monkeypatch, _Pool(fail_acquire=False, set_times_out=True))
    token = set_current_user_id("27400000-0000-4000-8000-000000000274")
    try:
        with pytest.raises(asyncio.TimeoutError):
            async with CPM.acquire("mvp274"):
                pytest.fail("the body must not run when the user could not be set")
    finally:
        reset_current_user_id(token)
    metrics = CPM.get_metrics("mvp274")
    assert metrics.connection_timeouts == 0 and metrics.active_connections == 0


async def test_mvp_274_release_timeout_propagates_unchanged(monkeypatch) -> None:
    _use(monkeypatch, _Pool(fail_acquire=False, release_times_out=True))
    body_ran = False
    with pytest.raises(asyncio.TimeoutError):
        async with CPM.acquire("mvp274"):
            body_ran = True
    metrics = CPM.get_metrics("mvp274")
    assert body_ran and metrics.connection_timeouts == 0 and metrics.active_connections == 0


async def test_mvp_274_pool_acquire_timeout_still_maps_to_database_error(monkeypatch) -> None:
    _use(monkeypatch, _Pool(fail_acquire=True))
    with pytest.raises(DatabaseError, match="Timeout acquiring connection"):
        async with CPM.acquire("mvp274"):
            pass
    assert CPM.get_metrics("mvp274").connection_timeouts == 1


async def test_mvp_274_failed_pool_creation_does_not_echo_the_driver_text(monkeypatch) -> None:
    async def _create_pool(**kwargs):
        raise OSError("driver text quoting synthetic-value-q9")

    monkeypatch.setattr(cm.asyncpg, "create_pool", _create_pool)
    await CPM.register_pool("mvp274_create", PostgresSettings(password="synthetic-pw-274", host="db.internal"))
    try:
        with capture_logs() as logs, pytest.raises(DatabaseError) as exc:
            await CPM.get_pool("mvp274_create")
    finally:
        CPM._pool_configs.pop("mvp274_create", None)
        CPM._locks.pop("mvp274_create", None)
    assert "Failed to create connection pool 'mvp274_create' (OSError)" in str(exc.value)
    assert any(e.get("error_code") == "DATABASE_ERROR" for e in logs)
    assert "synthetic-value-q9" not in repr(logs) + repr(exc.value.to_internal_dict())
