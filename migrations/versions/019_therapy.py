"""Slot 019: therapy service (outcome_measures under per-user RLS).

Revision ID: 019_therapy
Revises: 018_memory
Create Date: 2026-11-02

Owner: WS-15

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

import sqlalchemy as sa
from alembic import context, op
from sqlalchemy.dialects import postgresql

# Alembic identifiers
revision = "019_therapy"
down_revision = "018_memory"
branch_labels = None
depends_on = None

_NULLIF_PREDICATE = "user_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid"  # as in 009


def _is_postgres() -> bool:
    bind = context.get_bind()
    return bind is not None and bind.dialect.name == "postgresql"


def upgrade() -> None:
    if not _is_postgres():
        return
    # MVP-097: the store that therapy's erasure already registers. encryption_key_id has no default on purpose: a
    # writer that does not say which key encrypted the row is refused. DML for solace_app comes from 009.
    op.create_table(
        "outcome_measures",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("user_id", postgresql.UUID(as_uuid=True),
                  sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("session_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("instrument", sa.String(20), nullable=False),
        sa.Column("raw_score", sa.Integer(), nullable=False),
        sa.Column("subscale_scores", postgresql.JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("recorded_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column("encryption_key_id", sa.String(64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
    )
    op.create_index("ix_outcome_measures_user_instrument_recorded", "outcome_measures",
                    ["user_id", "instrument", "recorded_at"])
    op.execute("ALTER TABLE outcome_measures ENABLE ROW LEVEL SECURITY")
    op.execute("ALTER TABLE outcome_measures FORCE ROW LEVEL SECURITY")
    op.execute("CREATE POLICY outcome_measures_by_user ON outcome_measures "
               f"USING ({_NULLIF_PREDICATE}) WITH CHECK ({_NULLIF_PREDICATE})")


def downgrade() -> None:
    if not _is_postgres():
        return
    op.execute("DROP POLICY outcome_measures_by_user ON outcome_measures")
    op.drop_index("ix_outcome_measures_user_instrument_recorded", table_name="outcome_measures")
    op.drop_table("outcome_measures")
