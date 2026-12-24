"""Slot 021: personality and analytics (one profile per user, erasure tombstones). The chain head.

Revision ID: 021_personality_analytics
Revises: 020_diagnosis
Create Date: 2026-11-02

Owner: WS-18

Fixed slot created by WS-02.3 (IF-03, MVP-041). The owner edits only ``upgrade()`` and
``downgrade()`` (D-01); the file name, revision id and ``down_revision`` stay as they are, and
``downgrade()`` must undo ``upgrade()`` cleanly. This is the head the services check at
startup (``SCHEMA_HEAD`` in ``solace_infrastructure.database.schema_check``); a revision after
this one must move ``SCHEMA_HEAD`` with it.

Conventions for every slot: Postgres-only DDL sits behind ``_is_postgres()`` so SQLite-based
unit runs stay a no-op; new tables are owned by ``solace_migrator`` and get DML for
``solace_app`` through 009's default privileges (revoke what a table must not allow); a
per-user RLS policy uses 009's ``NULLIF_PREDICATE`` for USING and WITH CHECK. A table with a
``user_id`` column must ENABLE and FORCE row level security with such a policy, or be added to
``RLS_DEFERRED`` in ``tests/migrations/test_chain_real_pg.py`` with a reason, and every view
is created ``WITH (security_invoker = true)``.
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import context, op
from sqlalchemy.dialects import postgresql

# Alembic identifiers
revision = "021_personality_analytics"
down_revision = "020_diagnosis"
branch_labels = None
depends_on = None

_NULLIF_PREDICATE = "user_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid"  # as in 009


def _is_postgres() -> bool:
    bind = context.get_bind()
    return bind is not None and bind.dialect.name == "postgresql"


def upgrade() -> None:
    if not _is_postgres():
        return
    # MVP-080: one profile per user. ON CONFLICT (user_id) infers this index. 001's plain ix_..._user_id stays, so
    # that downgrade() restores the earlier schema exactly.
    op.create_index("uq_personality_profiles_user_id", "personality_profiles", ["user_id"], unique=True)
    # MVP-172: an erased user's profile must not come back. Only who and when are kept (D-24), and only the user
    # themself can write or read the row. DML for solace_app comes from 009.
    op.create_table(
        "personality_erasure_tombstones",
        sa.Column("user_id", postgresql.UUID(as_uuid=True),
                  sa.ForeignKey("users.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("erased_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
    )
    op.execute("ALTER TABLE personality_erasure_tombstones ENABLE ROW LEVEL SECURITY")
    op.execute("ALTER TABLE personality_erasure_tombstones FORCE ROW LEVEL SECURITY")
    op.execute("DROP POLICY IF EXISTS personality_erasure_tombstones_by_user ON personality_erasure_tombstones")
    op.execute("CREATE POLICY personality_erasure_tombstones_by_user ON personality_erasure_tombstones "
               f"USING ({_NULLIF_PREDICATE}) WITH CHECK ({_NULLIF_PREDICATE})")


def downgrade() -> None:
    if not _is_postgres():
        return
    op.execute("DROP POLICY IF EXISTS personality_erasure_tombstones_by_user ON personality_erasure_tombstones")
    op.drop_table("personality_erasure_tombstones")
    op.drop_index("uq_personality_profiles_user_id", table_name="personality_profiles")
