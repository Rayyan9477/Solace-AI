"""MVP-060 on the migrated schema as solace_app under RLS (WS-17.5)."""
from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from uuid import uuid4

import pytest

from services.memory_service.src import main as memory_main
from services.memory_service.src.domain.models import MemoryRecord
from services.memory_service.src.infrastructure import postgres_repo
from solace_common.request_context import acting_as_user

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

TABLES = ("memory_records", "session_summaries", "therapeutic_events", "memory_user_profiles")


def _service(phi_codec):
    runtime = SimpleNamespace(pg_pool=object(), redis=None, phi_codec=phi_codec, event_plane=None)
    return memory_main.build_memory_service(runtime, memory_main.SETTINGS)


async def _rows(conn, table: str, user_id) -> int:
    return await conn.fetchval(f"SELECT count(*) FROM {table} WHERE user_id = $1", user_id)  # noqa: S608


async def test_mvp_060_store_persists_a_ciphertext_row(cpm_default, seed_users, phi_codec, superuser_conn) -> None:
    (user_id,) = await seed_users(1)
    service = _service(phi_codec)
    with acting_as_user(str(user_id)):
        result = await service.store_memory(
            user_id=user_id, session_id=uuid4(), content="synthetic worry about exams", content_type="message",
            tier="tier_3_session", retention_category="medium_term", importance_score=Decimal("0.5"),
            metadata={"role": "user"})
    row = await superuser_conn.fetchrow(
        "SELECT content, record_metadata::text AS meta, encryption_key_id, is_safety_critical "
        "FROM memory_records WHERE id = $1", result.record_id)
    assert row is not None
    assert row["content"].startswith("enc:v1:") and "exams" not in row["content"]
    assert row["meta"].startswith('"enc:v1:')
    assert row["encryption_key_id"] == phi_codec.active_key_id
    assert row["is_safety_critical"] is False
    assert phi_codec.decrypt(row["content"], field="memory_records.content",
                             owner_id=user_id) == "synthetic worry about exams"
    assert json.loads(phi_codec.decrypt(json.loads(row["meta"]), field="memory_records.record_metadata",
                                        owner_id=user_id)) == {"role": "user"}


async def test_mvp_060_summary_and_fact_land_in_migrated_tables(cpm_default, seed_users, phi_codec, superuser_conn) -> None:
    (user_id,) = await seed_users(1)
    repo = _service(phi_codec)._postgres_repo
    session_id = uuid4()
    with acting_as_user(str(user_id)):
        await repo.store_session_summary({"session_id": session_id, "user_id": user_id, "session_number": 1,
                                          "summary_text": "synthetic summary", "message_count": 4})
        await repo.store_user_fact({"user_id": user_id, "category": "general", "content": "synthetic fact",
                                    "importance": Decimal("0.7"), "source_session_id": session_id})
    assert await superuser_conn.fetchval("SELECT count(*) FROM session_summaries WHERE user_id = $1", user_id) == 1
    assert await superuser_conn.fetchval(
        "SELECT count(*) FROM memory_records WHERE user_id = $1 AND tier = 'tier_5_semantic' "
        "AND content_type = 'fact'", user_id) == 1


async def test_mvp_060_rls_rejects_a_write_for_another_user(cpm_default, seed_users, phi_codec) -> None:
    owner, intruder = await seed_users(2)
    repo = _service(phi_codec)._postgres_repo
    with acting_as_user(str(intruder)):
        with pytest.raises(Exception) as exc_info:
            await repo.store_memory_record(MemoryRecord(user_id=owner, content="synthetic"))
    assert "row-level security" in str(exc_info.value)


async def test_mvp_060_a_session_is_stored_from_first_message_to_consolidation(
        cpm_default, seed_users, phi_codec, superuser_conn) -> None:
    """Every write of the service, the decay included, runs on the migrated schema."""
    (user_id,) = await seed_users(1)
    service = _service(phi_codec)
    with acting_as_user(user_id):
        session_id = (await service.start_session(user_id, "therapeutic", {})).session_id
        for text in ("i work as a synthetic gardener", "synthetic two", "synthetic three", "synthetic four"):
            await service.add_message(user_id=user_id, session_id=session_id, role="user", content=text,
                                      emotion_detected=None, importance_override=None, metadata={})
        service._active_sessions[session_id].started_at -= timedelta(minutes=45, seconds=30)
        ended = await service.end_session(user_id, session_id, trigger_consolidation=True, include_summary=False)
    assert ended.consolidation_triggered is True
    summary = await superuser_conn.fetchrow("SELECT * FROM session_summaries WHERE session_id = $1", session_id)
    assert (summary["user_id"], summary["message_count"], summary["key_topics"]) == (user_id, 4, [])
    assert summary["duration_minutes"] == ended.duration_minutes == 45
    assert phi_codec.decrypt(summary["summary_text"], field="session_summaries.summary_text",
                             owner_id=user_id).startswith("Session with 4 exchanges.")
    rows = await superuser_conn.fetch("SELECT * FROM memory_records WHERE user_id = $1", user_id)
    kinds = [(row["tier"], row["content_type"]) for row in rows]
    assert kinds.count(("tier_3_session", "message")) == 4
    assert kinds.count(("tier_5_semantic", "fact")) >= 1
    cached = {r.record_id: r for r in service._tier_5_semantic[user_id]}
    stored = {row["id"]: row for row in rows if row["content_type"] == "fact"}
    assert cached.keys() == stored.keys()
    for fact_id, fact in cached.items():
        row = stored[fact_id]
        assert phi_codec.decrypt(row["content"], field="memory_records.content", owner_id=user_id) == fact.content
        assert (row["importance_score"], row["retention_category"]) == (
            float(fact.importance_score), fact.retention_category)
        # The pool's JSONB codec is not on the superuser connection: the envelope is quoted there or not.
        envelope = row["record_metadata"].strip('"')
        meta = json.loads(phi_codec.decrypt(envelope, field="memory_records.record_metadata", owner_id=user_id))
        assert meta["source_session_id"] == str(session_id)
        assert fact.metadata.items() <= meta.items()
    assert "gardener" not in repr([dict(row) for row in rows]) + repr(dict(summary))
    # The decay ran over the messages: medium_term, a moment old.
    assert all(0.99 < row["retention_strength"] < 1.0 for row in rows if row["content_type"] == "message")


async def test_mvp_060_a_second_summary_replaces_the_text_of_the_first(
        cpm_default, seed_users, phi_codec, superuser_conn) -> None:
    (user_id,) = await seed_users(1)
    repo = _service(phi_codec)._postgres_repo
    summary = {"session_id": uuid4(), "user_id": user_id, "session_number": 1, "message_count": 4,
               "duration_minutes": 10, "session_date": datetime(2026, 1, 1, tzinfo=UTC),
               "summary_text": "synthetic first"}
    later = {"session_number": 2, "message_count": 9, "duration_minutes": 45,
             "session_date": datetime(2026, 1, 2, tzinfo=UTC)}
    query = "SELECT * FROM session_summaries WHERE user_id = $1"
    with acting_as_user(user_id):
        await repo.store_session_summary(summary)
        [first] = await superuser_conn.fetch(query, user_id)
        await superuser_conn.execute(
            "UPDATE session_summaries SET retention_strength = 0.5 WHERE user_id = $1", user_id)
        await repo.store_session_summary({**summary, **later, "summary_text": "synthetic second"})
    [second] = await superuser_conn.fetch(query, user_id)
    assert (second["id"], second["created_at"]) == (first["id"], first["created_at"])
    assert second["updated_at"] > first["updated_at"]
    assert {name: first[name] for name in later} == {name: summary[name] for name in later}
    assert {name: second[name] for name in later} == later
    assert second["retention_strength"] == 1.0
    assert phi_codec.decrypt(second["summary_text"], field="session_summaries.summary_text",
                             owner_id=user_id) == "synthetic second"


async def test_mvp_060_a_summary_never_replaces_another_users_session(
        cpm_default, seed_users, phi_codec, superuser_conn) -> None:
    owner, intruder = await seed_users(2)
    repo = _service(phi_codec)._postgres_repo
    summary = {"session_id": uuid4(), "session_number": 1, "summary_text": "synthetic", "message_count": 4}
    with acting_as_user(owner):
        await repo.store_session_summary({**summary, "user_id": owner})
    query = "SELECT * FROM session_summaries WHERE session_id = $1 AND user_id = $2"
    before = await superuser_conn.fetch(query, summary["session_id"], owner)
    with acting_as_user(intruder), pytest.raises(Exception, match="row-level security"):
        await repo.store_session_summary({**summary, "user_id": owner})
    # WS-17.F3: the same id as the intruder's own session is a row of its own, and replaces nothing
    with acting_as_user(intruder):
        await repo.store_session_summary({**summary, "user_id": intruder, "summary_text": "synthetic other"})
    assert await superuser_conn.fetch(query, summary["session_id"], owner) == before
    assert len(await superuser_conn.fetch(query, summary["session_id"], intruder)) == 1


@pytest.mark.parametrize("table", ["memory_records", "session_summaries"])
async def test_mvp_060_the_table_objects_match_the_migrated_columns(superuser_conn, table) -> None:
    """Every mapped column exists with that type, and no column without a default is left out."""
    migrated = {row["column_name"]: row for row in await superuser_conn.fetch(
        "SELECT column_name, data_type, character_maximum_length AS length, is_nullable, column_default "
        "FROM information_schema.columns WHERE table_schema = 'public' AND table_name = $1", table)}
    mapped = getattr(postgres_repo, table).c
    types = {"UUID": "uuid", "STRING": "character varying", "TEXT": "text", "FLOAT": "double precision",
             "INTEGER": "integer", "BOOLEAN": "boolean", "JSONB": "jsonb", "DATETIME": "timestamp with time zone"}
    for column in mapped:
        real = migrated[column.name]
        assert types[column.type.__visit_name__.upper()] == real["data_type"], column.name
        assert getattr(column.type, "length", None) == real["length"], column.name
        assert column.nullable == (real["is_nullable"] == "YES"), column.name
    required = {name for name, row in migrated.items()
                if row["is_nullable"] == "NO" and row["column_default"] is None}
    assert required <= set(mapped.keys())


async def test_mvp_060_erasure_removes_every_row_of_one_user_only(
        cpm_default, seed_users, phi_codec, superuser_conn, monkeypatch) -> None:
    target, other = await seed_users(2)
    service = _service(phi_codec)
    service._stores_not_started = ()  # Postgres is the subject, so let the erasure complete without Redis
    now = datetime.now(UTC)
    for user_id in (target, other):
        with acting_as_user(user_id):
            await service.store_memory(
                user_id=user_id, session_id=uuid4(), content="synthetic", content_type="message",
                tier="tier_3_session", retention_category="medium_term", importance_score=Decimal("0.5"),
                metadata={})
            await service._postgres_repo.store_session_summary({
                "session_id": uuid4(), "user_id": user_id, "session_number": 1, "summary_text": "synthetic"})
        # Nothing in the service writes these two tables yet.
        await superuser_conn.execute(
            "INSERT INTO memory_user_profiles (id, user_id, created_at, updated_at, encryption_key_id) "
            "VALUES ($1, $2, $3, $3, 'test-k1')", uuid4(), user_id, now)
        await superuser_conn.execute(
            "INSERT INTO therapeutic_events (id, user_id, created_at, updated_at, encryption_key_id, event_type, "
            "title, description, occurred_at, ingested_at) "
            "VALUES ($1, $2, $3, $3, 'test-k1', 'synthetic', 'enc:v1:synthetic', 'enc:v1:synthetic', $3, $3)",
            uuid4(), user_id, now)
    erase, counts = service._postgres_repo.delete_user_data, []

    async def _counted(user_id):
        counts.append(await erase(user_id))
        return counts[-1]

    monkeypatch.setattr(service._postgres_repo, "delete_user_data", _counted)
    with acting_as_user(other):  # the erasure acts as the target, whoever asked for it
        await service.delete_user_data(target)
    assert counts == [(1, 1, 1, 1)]
    assert [await _rows(superuser_conn, table, target) for table in TABLES] == [0, 0, 0, 0]
    assert [await _rows(superuser_conn, table, other) for table in TABLES] == [1, 1, 1, 1]
