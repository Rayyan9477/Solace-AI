"""WS-04.F3 on real PostgreSQL: /ready says no in time while the server is frozen, leaves no connection of the pool
stuck, and says yes again when the server is back."""
from __future__ import annotations

import asyncio
import secrets
import time

import asyncpg
import pytest
from fastapi import FastAPI

from solace_infrastructure.runtime import ServiceRuntimeSpec, start_service_runtime, stop_service_runtime
from solace_infrastructure.runtime import bootstrap as bs
from solace_infrastructure.runtime import datastores as ds

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

POOL_SIZE = 3


async def _no_connection_is_stuck(pool: asyncpg.Pool) -> None:
    """Every open connection is free again soon after the probe was cut off, while the server is still frozen."""
    until = time.monotonic() + 2
    while pool.get_size() != pool.get_idle_size():
        assert time.monotonic() < until, f"{pool.get_size() - pool.get_idle_size()} connections stuck"
        await asyncio.sleep(0.05)


async def test_ready_says_no_in_time_while_postgres_is_frozen(pg_migrated, monkeypatch) -> None:
    pool = await asyncpg.create_pool(pg_migrated.dsn_superuser, min_size=POOL_SIZE, max_size=POOL_SIZE)

    async def get_pool(name: str = "default") -> asyncpg.Pool:
        return pool

    monkeypatch.setattr(ds.ConnectionPoolManager, "get_pool", get_pool)
    # The stop of the runtime closes every registered pool, and pg_migrated.app_pool of the later tests is one.
    for registry in ("_pools", "_pool_configs", "_locks"):
        monkeypatch.setattr(ds.ConnectionPoolManager, registry, {})
    monkeypatch.setattr(ds, "DATASTORE_PROBE_INTERVAL_SECONDS", 0.0)
    monkeypatch.setattr(bs, "READINESS_CACHE_SECONDS", 0.0)
    monkeypatch.setattr(bs.ProductionGuards, "assert_startup", classmethod(lambda cls, env, **kw: None))
    monkeypatch.setenv("AUTH_SECRET_KEY", secrets.token_urlsafe(48))
    monkeypatch.setattr("solace_security.service_auth._service_token_manager", None)  # put back afterwards
    server = pg_migrated._server.container.get_wrapped_container()
    runtime = await start_service_runtime(
        FastAPI(), ServiceRuntimeSpec(service_name="memory-service", environment="development", uses_postgres=True))
    try:
        assert (await runtime.evaluate_readiness()).ready
        server.pause()
        try:
            for _ in range(2 * POOL_SIZE):  # more probes than the pool has connections
                evaluation = asyncio.ensure_future(runtime.evaluate_readiness())
                done, _pending = await asyncio.wait({evaluation}, timeout=5)
                assert done, "no answer in 5 s"
                assert evaluation.result().checks["postgres"].detail == "TimeoutError"
                await _no_connection_is_stuck(pool)
        finally:
            server.unpause()
        until = time.monotonic() + 10
        while not (await runtime.evaluate_readiness()).ready:
            assert time.monotonic() < until, "not ready again after the server came back"
            await asyncio.sleep(0.2)
        connections = [await pool.acquire(timeout=5) for _ in range(POOL_SIZE)]
        for connection in connections:
            assert await connection.fetchval("SELECT 1") == 1
            await pool.release(connection)
    finally:
        await stop_service_runtime(runtime)
        pool.terminate()
