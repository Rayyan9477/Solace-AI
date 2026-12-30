"""WS-17.F3: migration 023 makes a session summary unique for the person and the session, and keeps every row."""
from __future__ import annotations

import uuid

import asyncpg
import pytest

BEFORE = "022_registration_admission"
AFTER = "023_memory_session_summaries"


@pytest.mark.realinfra
async def test_ws17_f3_the_new_key_keeps_every_row_and_lets_two_people_share_a_session_id(
        pg_server, fresh_database, run_migration, insert_minimal) -> None:
    url = pg_server.migrator_dsn(fresh_database)
    assert run_migration(url, "upgrade", BEFORE).returncode == 0
    su = await asyncpg.connect(pg_server.superuser_dsn(fresh_database))
    try:
        a, b, shared = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
        for user in (a, b):
            await insert_minimal(su, "users", id=user, email=f"{user}@test.invalid")
        await insert_minimal(su, "session_summaries", user_id=a, session_id=shared)
        before = await su.fetch("SELECT * FROM session_summaries")
        with pytest.raises(asyncpg.exceptions.UniqueViolationError):
            await insert_minimal(su, "session_summaries", user_id=b, session_id=shared)

        r = run_migration(url, "upgrade", AFTER)
        assert r.returncode == 0, r.stderr[-2000:]
        assert await su.fetch("SELECT * FROM session_summaries") == before
        with pytest.raises(asyncpg.exceptions.UniqueViolationError):
            await insert_minimal(su, "session_summaries", user_id=a, session_id=shared)

        # Back is possible while no two people share an id, and it is refused, with every row kept, after that
        assert run_migration(url, "downgrade", BEFORE).returncode == 0
        assert run_migration(url, "upgrade", AFTER).returncode == 0
        await insert_minimal(su, "session_summaries", user_id=b, session_id=shared)
        assert run_migration(url, "downgrade", BEFORE).returncode != 0
        assert await su.fetchval("SELECT count(*) FROM session_summaries") == 2
        assert await su.fetchval("SELECT version_num FROM alembic_version") == AFTER
    finally:
        await su.close()


def test_ws17_f3_the_table_description_says_the_same_as_the_migration() -> None:
    from solace_infrastructure.database.entities.memory_entities import SessionSummary

    unique = {tuple(c.name for c in index.columns) for index in SessionSummary.__table__.indexes if index.unique}
    assert unique == {("user_id", "session_id")}
    assert ("session_id",) in {tuple(c.name for c in index.columns) for index in SessionSummary.__table__.indexes}
