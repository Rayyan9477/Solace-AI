"""Slot 016: orchestrator threads (which user owns a chat thread).

Revision ID: 016_orchestrator_threads
Revises: 015_notification
Create Date: 2026-11-02

Owner: WS-11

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
revision = "016_orchestrator_threads"
down_revision = "015_notification"
branch_labels = None
depends_on = None

_NULLIF_PREDICATE = "user_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid"  # as in 009


def _is_postgres() -> bool:
    bind = context.get_bind()
    return bind is not None and bind.dialect.name == "postgresql"


def upgrade() -> None:
    if not _is_postgres():
        return
    # MVP-070: one row per chat thread, bound to its user on first use. The table holds ids, counters and times only,
    # never message text. It has no foreign key to users: a missing users row must never stop a chat turn, so erasure
    # deletes these rows itself (WS-11.7).
    op.execute("""
        CREATE TABLE orchestrator_threads (
            thread_id            varchar(200) PRIMARY KEY,
            user_id              uuid NOT NULL,
            session_id           varchar(200) NOT NULL,
            channel              text NOT NULL,
            therapy_session_id   uuid,
            diagnosis_session_id uuid,
            diagnosis_turns      integer NOT NULL DEFAULT 0,
            last_turn_id         uuid,
            created_at           timestamptz NOT NULL DEFAULT now(),
            last_turn_at         timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT ck_orchestrator_threads_channel CHECK (channel IN ('rest','ws'))
        )
    """)
    op.execute("CREATE INDEX ix_orchestrator_threads_user_id ON orchestrator_threads (user_id)")
    # Only the thread's owner. Without a user a read finds nothing and a write is refused. A claim on another user's
    # thread (ON CONFLICT DO NOTHING) returns no row.
    op.execute("ALTER TABLE orchestrator_threads ENABLE ROW LEVEL SECURITY")
    op.execute("ALTER TABLE orchestrator_threads FORCE ROW LEVEL SECURITY")
    op.execute("CREATE POLICY orchestrator_threads_by_user ON orchestrator_threads "
               f"USING ({_NULLIF_PREDICATE}) WITH CHECK ({_NULLIF_PREDICATE})")


def downgrade() -> None:
    if not _is_postgres():
        return
    op.execute("DROP POLICY orchestrator_threads_by_user ON orchestrator_threads")
    op.execute("DROP TABLE orchestrator_threads")  # takes its index and check with it
