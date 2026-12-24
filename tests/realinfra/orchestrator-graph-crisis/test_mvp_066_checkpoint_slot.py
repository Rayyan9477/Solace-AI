"""MVP-066: slot 017 creates the LangGraph checkpoint tables so no runtime DDL is needed."""
from __future__ import annotations

import asyncio
from uuid import uuid4

import asyncpg
import psycopg
import pytest
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.postgres.base import BasePostgresSaver
from psycopg.rows import dict_row

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

SLOT, BEFORE_SLOT = "017_orchestrator_checkpoints", "016_orchestrator_threads"
TABLES = {"checkpoints", "checkpoint_blobs", "checkpoint_writes", "checkpoint_migrations"}
INDEXES = {"checkpoints_thread_id_idx": "checkpoints", "checkpoint_blobs_thread_id_idx": "checkpoint_blobs",
           "checkpoint_writes_thread_id_idx": "checkpoint_writes"}
ALL_VERSIONS = list(range(len(BasePostgresSaver.MIGRATIONS)))


async def _versions(pg) -> list[int]:
    return [r["v"] for r in await pg.superuser_fetch("SELECT v FROM checkpoint_migrations ORDER BY v")]


async def _valid_indexes(pg) -> dict[str, str]:
    rows = await pg.superuser_fetch(
        "SELECT i.indexrelid::regclass::text AS name, i.indrelid::regclass::text AS on_table, i.indisvalid AND i.indisready AS ok "
        "FROM pg_index i WHERE i.indexrelid::regclass::text = ANY($1)", list(INDEXES))
    return {r["name"]: r["on_table"] for r in rows if r["ok"]}


async def _index_oids(pg) -> dict[str, int]:
    return {r["relname"]: r["oid"] for r in await pg.superuser_fetch(
        "SELECT relname, oid FROM pg_class WHERE relkind = 'i' AND relname = ANY($1)", list(INDEXES))}


async def test_mvp_066_checkpoint_tables_exist_owned_by_migrator(pg_migrated) -> None:
    rows = await pg_migrated.superuser_fetch(
        "SELECT tablename, tableowner FROM pg_tables WHERE schemaname='public' AND tablename = ANY($1)", list(TABLES))
    assert {r["tablename"]: r["tableowner"] for r in rows} == dict.fromkeys(TABLES, "solace_migrator")
    assert await _versions(pg_migrated) == ALL_VERSIONS  # every library migration, with no gap


async def test_mvp_066_app_role_has_dml_but_no_ddl(pg_migrated) -> None:
    async with pg_migrated.app_pool.acquire() as conn:
        await conn.execute("INSERT INTO checkpoint_migrations (v) VALUES (9999)")
        await conn.execute("DELETE FROM checkpoint_migrations WHERE v = 9999")
        with pytest.raises(asyncpg.exceptions.InsufficientPrivilegeError):
            await conn.execute("DROP TABLE checkpoint_writes")


async def test_mvp_066_thread_indexes_are_valid(pg_migrated) -> None:
    """An interrupted concurrent build leaves an invalid index, which IF NOT EXISTS then skips."""
    assert await _valid_indexes(pg_migrated) == INDEXES


async def test_mvp_066_the_library_saver_works_as_app_role_without_setup(pg_migrated) -> None:
    thread = f"mvp066-{uuid4()}"
    config = {"configurable": {"thread_id": thread, "checkpoint_ns": ""}}
    checkpoint = empty_checkpoint()
    checkpoint["channel_values"] = {"steps": ["synthetic"]}  # a list goes to checkpoint_blobs
    checkpoint["channel_versions"] = {"steps": "1"}
    async with await psycopg.AsyncConnection.connect(
            pg_migrated.dsn_app, autocommit=True, prepare_threshold=0, row_factory=dict_row) as conn:
        saver = AsyncPostgresSaver(conn)
        saved = await saver.aput(config, checkpoint, {"source": "loop", "step": 1}, {"steps": "1"})
        await saver.aput_writes(saved, [("steps", ["pending"])], task_id="task-1", task_path="~node")
        found = await saver.aget_tuple(config)
        assert found is not None and found.checkpoint["channel_values"] == {"steps": ["synthetic"]}
        assert found.pending_writes == [("task-1", "steps", ["pending"])]
        paths = await pg_migrated.superuser_fetch("SELECT task_path FROM checkpoint_writes WHERE thread_id = $1", thread)
        assert [r["task_path"] for r in paths] == ["~node"]
        await saver.adelete_thread(thread)
        assert await saver.aget_tuple(config) is None


async def test_mvp_066_a_stopped_upgrade_is_completed_by_the_next_run(pg_migrated) -> None:
    """The slot commits before its concurrent indexes, so a stop there leaves the tables without the revision."""
    from scripts.db.migrate import run_migrations

    pg = await pg_migrated.create_database("mvp066_stopped", migrate_to=BEFORE_SLOT)
    migrator = await asyncpg.connect(pg.dsn_migrator)
    try:
        for statement in BasePostgresSaver.MIGRATIONS[:7]:  # the tables and the first of the three indexes
            await migrator.execute(statement)
    finally:
        await migrator.close()
    await asyncio.to_thread(run_migrations, pg.dsn_migrator, "upgrade", SLOT)
    assert await _versions(pg) == ALL_VERSIONS
    assert await _valid_indexes(pg) == INDEXES
    assert await pg.superuser_fetch("SELECT 1 FROM information_schema.columns "
                                    "WHERE table_name = 'checkpoint_writes' AND column_name = 'task_path'")


@pytest.mark.parametrize("name", INDEXES)
async def test_mvp_066_an_index_left_invalid_is_rebuilt_by_the_next_run(pg_migrated, name) -> None:
    """A concurrent build is really interrupted here: it waits for an open writer until the statement times out."""
    from scripts.db.migrate import run_migrations

    pg = await pg_migrated.create_database(f"mvp066_{INDEXES[name]}", migrate_to=BEFORE_SLOT)
    build = next(i for i, statement in enumerate(BasePostgresSaver.MIGRATIONS) if f" {name} " in statement)
    writer, migrator = await asyncpg.connect(pg.dsn_migrator), await asyncpg.connect(pg.dsn_migrator)
    try:
        for statement in BasePostgresSaver.MIGRATIONS[:build]:
            await migrator.execute(statement)
        built_before = await _index_oids(pg)
        await migrator.execute("SET statement_timeout = '1s'")
        async with writer.transaction():
            await writer.execute(f"LOCK TABLE {INDEXES[name]} IN ROW EXCLUSIVE MODE")  # what an INSERT holds until it commits
            with pytest.raises(asyncpg.exceptions.QueryCanceledError):
                await migrator.execute(BasePostgresSaver.MIGRATIONS[build])
    finally:
        await writer.close()
        await migrator.close()
    assert name in await _index_oids(pg) and name not in await _valid_indexes(pg)  # the leftover is there, and invalid

    await asyncio.to_thread(run_migrations, pg.dsn_migrator, "upgrade", SLOT)
    assert await _valid_indexes(pg) == INDEXES
    assert await _versions(pg) == ALL_VERSIONS
    assert (await _index_oids(pg)).items() >= built_before.items()  # a valid index is kept, not built again
