"""Slot 015: notification and alert delivery (crisis episodes, one-time tokens, risk windows, body-less records).

Revision ID: 015_notification
Revises: 014_safety
Create Date: 2026-11-02

Owner: WS-13

Fixed slot created by WS-02.3 (IF-03, MVP-041). The owner edits only ``upgrade()`` and
``downgrade()`` (D-01); the file name, revision id and ``down_revision`` stay as they are, and
``downgrade()`` must undo ``upgrade()`` cleanly.

Conventions for every slot: Postgres-only DDL sits behind ``_is_postgres()`` so SQLite-based
unit runs stay a no-op; new tables are owned by ``solace_migrator`` and get DML for
``solace_app`` through 009's default privileges (revoke what a table must not allow); a
per-user RLS policy uses 009's ``NULLIF_PREDICATE`` for USING and WITH CHECK. A table with a
``user_id`` column must ENABLE and FORCE row level security with such a policy, or be added to
``RLS_DEFERRED`` in ``tests/migrations/test_chain_real_pg.py`` with a reason, and every view
is created ``WITH (security_invoker = true)``.
"""
from __future__ import annotations

from alembic import context, op

# Alembic identifiers
revision = "015_notification"
down_revision = "014_safety"
branch_labels = None
depends_on = None


def _is_postgres() -> bool:
    bind = context.get_bind()
    return bind is not None and bind.dialect.name == "postgresql"


def upgrade() -> None:
    if not _is_postgres():
        return
    # The three new tables and notifications are non-RLS (IF-03): Kafka consumers, sweeps and anonymous link clicks have
    # no user context. The new tables and columns hold ids, codes, hashes and times only, never message text. None of
    # them has a foreign key to users: a pseudonym (D-24) must fit, and a missing users row must never stop a crisis
    # page. DML for solace_app comes from 009.

    # MVP-082: one row per crisis episode. first_detected_at is the detection time from the event, and NULL when the
    # writer does not know it; opened_at is when notification-service processed that event, so it can be hours later.
    op.execute("""
        CREATE TABLE crisis_alerts (
            alert_id            uuid PRIMARY KEY,
            user_id             uuid NOT NULL,
            first_detected_at   timestamptz,
            opened_at           timestamptz NOT NULL DEFAULT now(),
            last_event_at       timestamptz NOT NULL DEFAULT now(),
            max_level           varchar(16) NOT NULL,
            status              varchar(16) NOT NULL DEFAULT 'open',
            correlation_ids     uuid[] NOT NULL DEFAULT '{}',
            sources             text[] NOT NULL DEFAULT '{}',
            categories          text[] NOT NULL DEFAULT '{}',
            pages_requested     int NOT NULL DEFAULT 0,
            page_count          int NOT NULL DEFAULT 0,
            repage_count        int NOT NULL DEFAULT 0,
            last_paged_at       timestamptz,
            ack_token_hash      char(64),
            acknowledged_by     uuid,
            acknowledged_at     timestamptz,
            resolved_by         uuid,
            resolved_at         timestamptz,
            last_update_sent_at timestamptz,
            pseudonymized_at    timestamptz,
            CONSTRAINT ck_crisis_alerts_max_level CHECK (max_level IN ('HIGH','CRITICAL')),
            CONSTRAINT ck_crisis_alerts_status CHECK (status IN ('open','acknowledged','resolved'))
        )
    """)
    op.execute("CREATE INDEX ix_crisis_alerts_user_last_event ON crisis_alerts (user_id, last_event_at DESC)")
    op.execute("CREATE INDEX ix_crisis_alerts_open ON crisis_alerts (status) WHERE status = 'open'")
    op.execute("CREATE INDEX ix_crisis_alerts_correlation_ids ON crisis_alerts USING gin (correlation_ids)")

    # MVP-082: one-time acknowledgement links. Only the hash of a token is stored, and every token expires.
    op.execute("""
        CREATE TABLE crisis_alert_ack_tokens (
            token_hash     char(64) PRIMARY KEY,
            alert_id       uuid NOT NULL REFERENCES crisis_alerts (alert_id) ON DELETE CASCADE,
            recipient_hash char(64) NOT NULL,
            issued_at      timestamptz NOT NULL DEFAULT now(),
            expires_at     timestamptz NOT NULL,
            used_at        timestamptz
        )
    """)
    op.execute("CREATE INDEX ix_crisis_alert_ack_tokens_alert_id ON crisis_alert_ack_tokens (alert_id)")

    # MVP-156: ELEVATED monitoring is coalesced into one window per user. turn_ids: the last turns that were counted, so
    # that the second event of a turn does not count again (WS-13.F8).
    op.execute("""
        CREATE TABLE risk_alert_windows (
            user_id           uuid PRIMARY KEY,
            window_started_at timestamptz NOT NULL,
            last_event_at     timestamptz NOT NULL,
            max_level         varchar(16) NOT NULL,
            assessment_count  int NOT NULL DEFAULT 1,
            categories        text[] NOT NULL DEFAULT '{}',
            status            varchar(16) NOT NULL DEFAULT 'pending',
            attempts          int NOT NULL DEFAULT 0,
            sent_at           timestamptz,
            turn_ids          uuid[] NOT NULL DEFAULT '{}',
            CONSTRAINT ck_risk_alert_windows_status CHECK (status IN ('pending','sent','failed'))
        )
    """)

    # MVP-150: a crisis page is recorded without title, body or account; the recipient is a hash.
    op.execute("""
        ALTER TABLE notifications
            ALTER COLUMN user_id DROP NOT NULL,
            ALTER COLUMN title DROP NOT NULL,
            ALTER COLUMN body DROP NOT NULL,
            ADD COLUMN alert_id uuid REFERENCES crisis_alerts (alert_id) ON DELETE SET NULL,
            ADD COLUMN page_seq int,
            ADD COLUMN recipient_hash char(64),
            ADD COLUMN recipient_role varchar(16),
            ADD COLUMN subject_user_id uuid,
            ADD COLUMN kind varchar(32)
    """)
    # One record per recipient, page and channel. NULLs stay distinct on purpose: a crisis update has no page_seq
    # and must never be taken for a duplicate of the update before it.
    op.execute("CREATE UNIQUE INDEX ux_notifications_alert_page_recipient ON notifications "
               "(alert_id, page_seq, recipient_hash, channel) WHERE alert_id IS NOT NULL")
    op.execute("CREATE INDEX ix_notifications_subject_user_id ON notifications (subject_user_id)")


def downgrade() -> None:
    if not _is_postgres():
        return
    op.execute("DROP INDEX ix_notifications_subject_user_id")
    op.execute("DROP INDEX ux_notifications_alert_page_recipient")
    # The old table cannot hold a body-less record; its delivery_attempts go with it (ON DELETE CASCADE).
    op.execute("DELETE FROM notifications WHERE user_id IS NULL OR title IS NULL OR body IS NULL")
    op.execute("""
        ALTER TABLE notifications
            DROP COLUMN kind,
            DROP COLUMN subject_user_id,
            DROP COLUMN recipient_role,
            DROP COLUMN recipient_hash,
            DROP COLUMN page_seq,
            DROP COLUMN alert_id,
            ALTER COLUMN body SET NOT NULL,
            ALTER COLUMN title SET NOT NULL,
            ALTER COLUMN user_id SET NOT NULL
    """)
    for table in ("risk_alert_windows", "crisis_alert_ack_tokens", "crisis_alerts"):  # each takes its own indexes
        op.execute(f"DROP TABLE {table}")
