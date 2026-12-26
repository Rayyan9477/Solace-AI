"""MVP-082 / MVP-150 (IF-09, IF-03): slot 015 stores episodes, one-time tokens, risk windows and body-less records for solace_app."""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import asyncpg
import pytest

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

EPISODE_COLUMNS = {"alert_id", "user_id", "first_detected_at", "opened_at", "last_event_at", "max_level", "status",
                   "correlation_ids", "sources", "categories", "pages_requested", "page_count", "repage_count", "last_paged_at",
                   "ack_token_hash", "acknowledged_by", "acknowledged_at", "resolved_by", "resolved_at",
                   "last_update_sent_at", "pseudonymized_at"}
INSERT_EPISODE = ("INSERT INTO crisis_alerts (alert_id, user_id, max_level, correlation_ids, sources, categories) "
                  "VALUES ($1, $2, 'CRITICAL', $3, $4, $5)")


async def _columns(pg, table: str) -> dict[str, tuple[str, str]]:
    rows = await pg.superuser_fetch(
        "SELECT column_name, data_type, is_nullable FROM information_schema.columns "
        "WHERE table_schema = 'public' AND table_name = $1", table)
    return {r["column_name"]: (r["data_type"], r["is_nullable"]) for r in rows}


async def test_mvp_082_crisis_alerts_has_the_if09_columns(pg_migrated) -> None:
    cols = await _columns(pg_migrated, "crisis_alerts")
    assert EPISODE_COLUMNS <= cols.keys()
    assert cols["correlation_ids"][0] == "ARRAY" and cols["sources"][0] == "ARRAY"
    assert cols["acknowledged_by"][1] == "YES" and cols["user_id"][1] == "NO"


async def test_mvp_082_app_role_writes_episodes_without_rls_context(pg_migrated) -> None:
    alert, user, turn = uuid4(), uuid4(), uuid4()
    async with pg_migrated.app_pool.acquire() as conn:
        await conn.execute(INSERT_EPISODE, alert, user, [turn], ["safety-service"], ["suicidal_ideation"])
        row = await conn.fetchrow("SELECT status, page_count, pages_requested, repage_count, correlation_ids "
                                  "FROM crisis_alerts WHERE alert_id = $1", alert)
    assert (row["status"], row["page_count"], row["pages_requested"], row["repage_count"]) == ("open", 0, 0, 0)
    assert row["correlation_ids"] == [turn]


@pytest.mark.parametrize("column,value", [("status", "closed"), ("max_level", "ELEVATED")])
async def test_mvp_082_status_and_level_are_constrained(pg_migrated, column: str, value: str) -> None:
    async with pg_migrated.app_pool.acquire() as conn:
        await conn.execute(INSERT_EPISODE, alert := uuid4(), uuid4(), [], [], [])
        with pytest.raises(asyncpg.exceptions.CheckViolationError):
            await conn.execute(f"UPDATE crisis_alerts SET {column} = $1 WHERE alert_id = $2", value, alert)  # noqa: S608


async def test_mvp_082_ack_tokens_are_unique_and_cascade_with_the_episode(pg_migrated) -> None:
    alert, token = uuid4(), "a" * 64
    async with pg_migrated.app_pool.acquire() as conn:
        await conn.execute(INSERT_EPISODE, alert, uuid4(), [], [], [])
        insert = ("INSERT INTO crisis_alert_ack_tokens (token_hash, alert_id, recipient_hash, expires_at) "
                  "VALUES ($1, $2, $3, now() + interval '24 hours')")
        await conn.execute(insert, token, alert, "b" * 64)
        with pytest.raises(asyncpg.exceptions.UniqueViolationError):
            await conn.execute(insert, token, alert, "c" * 64)
        await conn.execute("DELETE FROM crisis_alerts WHERE alert_id = $1", alert)
        assert await conn.fetchval("SELECT count(*) FROM crisis_alert_ack_tokens WHERE alert_id = $1", alert) == 0


async def test_mvp_150_bodyless_alert_records_are_unique_per_recipient_and_page(pg_migrated) -> None:
    alert, user = uuid4(), uuid4()
    insert = ("INSERT INTO notifications (id, created_at, updated_at, category, channel, status, template_id, alert_id, "
              "page_seq, recipient_hash, recipient_role, subject_user_id, kind) VALUES "
              "($1, now(), now(), 'safety', 'email', 'PENDING', 'crisis_alert', $2, 1, $3, 'on_call', $4, 'crisis_page')")
    async with pg_migrated.app_pool.acquire() as conn:
        await conn.execute(INSERT_EPISODE, alert, user, [], [], [])
        first = uuid4()
        await conn.execute(insert, first, alert, "d" * 64, user)
        with pytest.raises(asyncpg.exceptions.UniqueViolationError):
            await conn.execute(insert, uuid4(), alert, "d" * 64, user)
        await conn.execute("INSERT INTO delivery_attempts (id, created_at, updated_at, notification_id, channel, "
                           "attempt_number, status, attempted_at) VALUES ($1, now(), now(), $2, 'email', 1, 'DELIVERED', now())",
                           uuid4(), first)
        row = await conn.fetchrow("SELECT title, body, user_id FROM notifications WHERE id = $1", first)
    assert (row["title"], row["body"], row["user_id"]) == (None, None, None)


async def test_mvp_156_risk_alert_windows_hold_one_row_per_user(pg_migrated) -> None:
    user = uuid4()
    insert = ("INSERT INTO risk_alert_windows (user_id, window_started_at, last_event_at, max_level) "
              "VALUES ($1, now(), now(), 'ELEVATED')")
    async with pg_migrated.app_pool.acquire() as conn:
        await conn.execute(insert, user)
        with pytest.raises(asyncpg.exceptions.UniqueViolationError):
            await conn.execute(insert, user)
        with pytest.raises(asyncpg.exceptions.CheckViolationError):
            await conn.execute("UPDATE risk_alert_windows SET status = 'queued' WHERE user_id = $1", user)


# Beyond the brief: the exact contract the WS-13.4 repositories write against, and a downgrade over live rows.
TZ, NOW, NO_ITEMS = "timestamp with time zone", "now()", "'{}'::text[]"
LEVEL, HASH = "character varying(16)", "character(64)"
INSERT_RECORD = ("INSERT INTO notifications (id, created_at, updated_at, category, channel, status, template_id, "
                 "alert_id, page_seq, recipient_hash, recipient_role, subject_user_id, kind) VALUES "
                 "($1, now(), now(), 'safety', 'email', 'PENDING', 'crisis_alert', $2, $3, $4, 'on_call', $5, $6)")
EXPECTED_COLUMNS = {  # name: (type, NOT NULL, default)
    "crisis_alerts": {
        "alert_id": ("uuid", True, None), "user_id": ("uuid", True, None),
        "first_detected_at": (TZ, False, None), "opened_at": (TZ, True, NOW), "last_event_at": (TZ, True, NOW),
        "max_level": (LEVEL, True, None), "status": (LEVEL, True, "'open'::character varying"),
        "correlation_ids": ("uuid[]", True, "'{}'::uuid[]"), "sources": ("text[]", True, NO_ITEMS),
        "categories": ("text[]", True, NO_ITEMS), "pages_requested": ("integer", True, "0"),
        "page_count": ("integer", True, "0"), "repage_count": ("integer", True, "0"),
        "last_paged_at": (TZ, False, None), "ack_token_hash": (HASH, False, None),
        "acknowledged_by": ("uuid", False, None), "acknowledged_at": (TZ, False, None),
        "resolved_by": ("uuid", False, None), "resolved_at": (TZ, False, None),
        "last_update_sent_at": (TZ, False, None), "pseudonymized_at": (TZ, False, None)},
    "crisis_alert_ack_tokens": {
        "token_hash": (HASH, True, None), "alert_id": ("uuid", True, None), "recipient_hash": (HASH, True, None),
        "issued_at": (TZ, True, NOW), "expires_at": (TZ, True, None), "used_at": (TZ, False, None)},
    "risk_alert_windows": {
        "user_id": ("uuid", True, None), "window_started_at": (TZ, True, None), "last_event_at": (TZ, True, None),
        "max_level": (LEVEL, True, None), "assessment_count": ("integer", True, "1"),
        "categories": ("text[]", True, NO_ITEMS), "status": (LEVEL, True, "'pending'::character varying"),
        "attempts": ("integer", True, "0"), "sent_at": (TZ, False, None),
        "turn_ids": ("uuid[]", True, "'{}'::uuid[]")},
}
NOTIFICATION_COLUMNS = {
    "user_id": ("uuid", False, None), "title": ("character varying(200)", False, None), "body": ("text", False, None),
    "alert_id": ("uuid", False, None), "page_seq": ("integer", False, None), "recipient_hash": (HASH, False, None),
    "recipient_role": (LEVEL, False, None), "subject_user_id": ("uuid", False, None),
    "kind": ("character varying(32)", False, None)}
EXPECTED_INDEXES = {
    "ix_crisis_alerts_user_last_event": "ON public.crisis_alerts USING btree (user_id, last_event_at DESC)",
    "ix_crisis_alerts_open": "ON public.crisis_alerts USING btree (status) WHERE ((status)::text = 'open'::text)",
    "ix_crisis_alerts_correlation_ids": "ON public.crisis_alerts USING gin (correlation_ids)",
    "ix_crisis_alert_ack_tokens_alert_id": "ON public.crisis_alert_ack_tokens USING btree (alert_id)",
    "ux_notifications_alert_page_recipient": "ON public.notifications USING btree (alert_id, page_seq, "
                                             "recipient_hash, channel) WHERE (alert_id IS NOT NULL)",
    "ix_notifications_subject_user_id": "ON public.notifications USING btree (subject_user_id)"}


async def _exact_columns(pg, table: str) -> dict[str, tuple[str, bool, str | None]]:
    rows = await pg.superuser_fetch(
        "SELECT a.attname, format_type(a.atttypid, a.atttypmod) AS type, a.attnotnull, "
        "pg_get_expr(d.adbin, d.adrelid) AS default FROM pg_attribute a "
        "LEFT JOIN pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum "
        "WHERE a.attrelid = to_regclass($1) AND a.attnum > 0 AND NOT a.attisdropped", f"public.{table}")
    return {r["attname"]: (r["type"], r["attnotnull"], r["default"]) for r in rows}


async def test_mvp_082_slot_015_has_exactly_the_specified_columns_and_indexes(pg_migrated) -> None:
    assert {table: await _exact_columns(pg_migrated, table) for table in EXPECTED_COLUMNS} == EXPECTED_COLUMNS
    notifications = await _exact_columns(pg_migrated, "notifications")
    assert {name: notifications.get(name) for name in NOTIFICATION_COLUMNS} == NOTIFICATION_COLUMNS
    indexes = {r["indexname"]: r["indexdef"] for r in await pg_migrated.superuser_fetch(
        "SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = 'public'")}
    for name, definition in EXPECTED_INDEXES.items():
        unique = "UNIQUE " if name.startswith("ux_") else ""
        assert indexes.get(name) == f"CREATE {unique}INDEX {name} {definition}"


async def test_mvp_082_no_foreign_key_can_refuse_a_crisis_page(pg_migrated) -> None:
    """A pseudonym (D-24) or a missing users row must never stop an episode, a page record or a risk window."""
    rows = await pg_migrated.superuser_fetch(
        "SELECT conrelid::regclass::text || ': ' || pg_get_constraintdef(oid) AS fk FROM pg_constraint "
        "WHERE contype = 'f' AND conrelid::regclass::text = ANY($1)", [*EXPECTED_COLUMNS, "notifications"])
    assert {r["fk"] for r in rows} == {
        "crisis_alert_ack_tokens: FOREIGN KEY (alert_id) REFERENCES crisis_alerts(alert_id) ON DELETE CASCADE",
        "notifications: FOREIGN KEY (alert_id) REFERENCES crisis_alerts(alert_id) ON DELETE SET NULL",
        "notifications: FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE"}


async def test_mvp_082_detection_time_is_stored_apart_from_the_opening_time(pg_migrated) -> None:
    """After an outage the clinician must read when the crisis was detected, not when notification processed it."""
    alert, detected = uuid4(), datetime.now(UTC) - timedelta(hours=3)
    async with pg_migrated.app_pool.acquire() as conn:
        await conn.execute("INSERT INTO crisis_alerts (alert_id, user_id, max_level, first_detected_at) "
                           "VALUES ($1, $2, 'HIGH', $3)", alert, uuid4(), detected)
        row = await conn.fetchrow("SELECT first_detected_at, opened_at FROM crisis_alerts WHERE alert_id = $1", alert)
        assert row["first_detected_at"] == detected and row["opened_at"] - detected > timedelta(hours=2)
        await conn.execute(INSERT_EPISODE, unknown := uuid4(), uuid4(), [], [], [])
        assert await conn.fetchval("SELECT first_detected_at FROM crisis_alerts WHERE alert_id = $1", unknown) is None


async def test_mvp_150_page_key_blocks_only_the_same_page(pg_migrated) -> None:
    """A re-page and every crisis update (page_seq NULL, WS-13.6) are new records; a repeated page is not."""
    alert, user, recipient = uuid4(), uuid4(), "e" * 64
    claim = INSERT_RECORD + " ON CONFLICT DO NOTHING RETURNING id"
    async with pg_migrated.app_pool.acquire() as conn:
        await conn.execute(INSERT_EPISODE, alert, user, [], [], [])
        for page_seq, kind, stored in ((1, "crisis_page", True), (1, "crisis_page", False), (2, "crisis_page", True),
                                       (None, "crisis_update", True), (None, "crisis_update", True)):
            claimed = await conn.fetchval(claim, uuid4(), alert, page_seq, recipient, user, kind)
            assert (claimed is not None) is stored, (page_seq, kind)
        await conn.execute("DELETE FROM crisis_alerts WHERE alert_id = $1", alert)
        rows = await conn.fetch("SELECT alert_id FROM notifications WHERE subject_user_id = $1", user)
    assert [r["alert_id"] for r in rows] == [None] * 4  # the delivery records outlive the episode


async def test_mvp_150_downgrade_with_live_rows_restores_the_old_table_and_can_be_upgraded_again(pg_migrated) -> None:
    from scripts.db.migrate import run_migrations

    pg = await pg_migrated.create_database("solace_slot015_down", migrate_to="014_safety")
    before = await _exact_columns(pg, "notifications")
    assert not before.keys() & {"alert_id", "kind"}
    await asyncio.to_thread(run_migrations, pg.dsn_migrator, "upgrade", "015_notification")
    alert, subject, bodyless, complete = uuid4(), uuid4(), uuid4(), uuid4()
    async with pg.app_pool.acquire() as conn:
        user = await conn.fetchval(
            "INSERT INTO users (id, created_at, updated_at, encryption_key_id, email, password_hash, display_name) VALUES "
            "($1, now(), now(), 'synthetic', $2, 'synthetic', 'synthetic') RETURNING id", uuid4(), f"{uuid4()}@test.invalid")
        await conn.execute(INSERT_EPISODE, alert, subject, [], [], [])
        for record in (bodyless, complete):
            await conn.execute(INSERT_RECORD, record, alert, 1, uuid4().hex * 2, subject, "crisis_page")
            await conn.execute("INSERT INTO delivery_attempts (id, created_at, updated_at, notification_id, channel, "
                               "attempt_number, status, attempted_at) "
                               "VALUES ($1, now(), now(), $2, 'email', 1, 'DELIVERED', now())", uuid4(), record)
        await conn.execute("UPDATE notifications SET user_id = $1, title = 't', body = 'b' WHERE id = $2", user, complete)
    await asyncio.to_thread(run_migrations, pg.dsn_migrator, "downgrade", "014_safety")
    assert await _exact_columns(pg, "notifications") == before
    assert [r["id"] for r in await pg.superuser_fetch("SELECT id FROM notifications")] == [complete]
    assert [r["n"] for r in await pg.superuser_fetch("SELECT notification_id AS n FROM delivery_attempts")] == [complete]
    await asyncio.to_thread(run_migrations, pg.dsn_migrator, "upgrade", "015_notification")
    assert await _exact_columns(pg, "crisis_alerts") == EXPECTED_COLUMNS["crisis_alerts"]
