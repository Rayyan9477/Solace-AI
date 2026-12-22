"""Slot 014: safety (escalation decision columns).

Revision ID: 014_safety
Revises: 013_identity_mfa
Create Date: 2026-11-02

Owner: WS-12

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
revision = "014_safety"
down_revision = "013_identity_mfa"
branch_labels = None
depends_on = None


def _is_postgres() -> bool:
    bind = context.get_bind()
    return bind is not None and bind.dialect.name == "postgresql"


def upgrade() -> None:
    if not _is_postgres():
        return
    # MVP-088: what decided an escalation, and for which turn. A writer that names none of these columns still
    # saves its row: a refused crisis row would be lost. escalations stays non-RLS (IF-03).
    op.add_column("escalations", sa.Column("correlation_id", postgresql.UUID(as_uuid=True), nullable=True))
    op.add_column("escalations", sa.Column("source", sa.String(16), nullable=False, server_default=sa.text("'auto'")))
    op.add_column("escalations", sa.Column("categories", postgresql.ARRAY(sa.Text()), nullable=False,
                                           server_default=sa.text("'{}'")))
    op.add_column("escalations", sa.Column("detection_layer", sa.SmallInteger(), nullable=True))
    op.add_column("escalations", sa.Column("encryption_key_id", sa.String(64), nullable=True))
    op.add_column("escalations", sa.Column("pseudonymized_at", sa.DateTime(timezone=True), nullable=True))
    op.create_check_constraint("ck_escalations_source", "escalations", "source IN ('auto','manual')")
    op.create_index("ix_escalations_correlation_id", "escalations", ["correlation_id"])
    # MVP-177: one auto decision per turn. ON CONFLICT infers this index, so its column and predicate are a contract.
    op.create_index("ux_escalations_auto_correlation", "escalations", ["correlation_id"], unique=True,
                    postgresql_where=sa.text("source = 'auto' AND correlation_id IS NOT NULL"))


def downgrade() -> None:
    if not _is_postgres():
        return
    op.drop_index("ux_escalations_auto_correlation", table_name="escalations")
    op.drop_index("ix_escalations_correlation_id", table_name="escalations")
    op.drop_constraint("ck_escalations_source", "escalations", type_="check")
    for column in ("pseudonymized_at", "encryption_key_id", "detection_layer", "categories", "source",
                   "correlation_id"):
        op.drop_column("escalations", column)
