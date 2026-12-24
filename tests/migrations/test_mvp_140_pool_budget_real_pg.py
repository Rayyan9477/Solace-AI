"""MVP-140: nine service pools at the defaults fit a stock max_connections with headroom."""
from __future__ import annotations

import asyncpg
import pytest

from solace_infrastructure.postgres import PostgresSettings

SERVICE_POOLS = 9
ORCHESTRATOR_SECOND_POOL = 4  # WS-10.10: the orchestrator's psycopg checkpoint pool (max_pool_size=4)
OPS_HEADROOM = 10  # the migrate job and ops sessions


@pytest.mark.realinfra
async def test_mvp_140_nine_service_pools_fit_stock_max_connections(
    pg_server, migrated_database, monkeypatch, tmp_path
) -> None:
    monkeypatch.chdir(tmp_path)
    for key in ("POSTGRES_MIN_POOL_SIZE", "POSTGRES_MAX_POOL_SIZE"):
        monkeypatch.delenv(key, raising=False)
    s = PostgresSettings(host=pg_server.host, port=pg_server.port, user="solace_app",
                         password=pg_server.app_password, database=migrated_database)
    count_sql = "SELECT count(*) FROM pg_stat_activity WHERE usename = 'solace_app' AND datname = $1"
    pools, held = [], []
    su = await asyncpg.connect(pg_server.superuser_dsn(migrated_database))
    try:
        for _ in range(SERVICE_POOLS):
            pools.append(await asyncpg.create_pool(dsn=s.get_dsn(), min_size=s.min_pool_size,
                                                   max_size=s.max_pool_size))
        assert await su.fetchval(count_sql, migrated_database) == SERVICE_POOLS
        for pool in pools:
            for _ in range(pool.get_max_size()):
                held.append((pool, await pool.acquire()))
        busy = await su.fetchval(count_sql, migrated_database)
        limit = (int(await su.fetchval("SHOW max_connections"))
                 - int(await su.fetchval("SHOW superuser_reserved_connections")))
        assert busy == 72 and busy + ORCHESTRATOR_SECOND_POOL + OPS_HEADROOM <= limit
        extra = await asyncpg.connect(pg_server.migrator_dsn(migrated_database))  # room for migrate and ops
        await extra.close()
    finally:
        for pool, conn in held:
            await pool.release(conn)
        for pool in pools:
            await pool.close()
        await su.close()
