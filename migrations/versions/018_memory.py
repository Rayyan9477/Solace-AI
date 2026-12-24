"""Slot 018: memory service (per-user RLS on the three memory PHI tables 009 does not cover).

Revision ID: 018_memory
Revises: 017_orchestrator_checkpoints
Create Date: 2026-11-02

Owner: WS-17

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

There is no ``user_facts`` table, by decision (D-01): a fact is a ``memory_records`` row with tier
``tier_5_semantic`` and content_type ``fact``. That table has been under RLS since 002.
"""
from __future__ import annotations

from alembic import context, op

# Alembic identifiers
revision = "018_memory"
down_revision = "017_orchestrator_checkpoints"
branch_labels = None
depends_on = None

# 001's memory tables that no earlier revision put under RLS (006 deferred them).
_RLS_TABLES: tuple[str, ...] = (
    "session_summaries",
    "therapeutic_events",
    "memory_user_profiles",
)
_NULLIF_PREDICATE = "user_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid"  # as in 009


def _is_postgres() -> bool:
    bind = context.get_bind()
    return bind is not None and bind.dialect.name == "postgresql"


def upgrade() -> None:
    if not _is_postgres():
        return
    # Only the row's owner. Without a user a read finds nothing and a write is refused, so every reader, writer and
    # background consolidation of these tables must run inside acting_as_user(user_id).
    for table in _RLS_TABLES:
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
        op.execute(f"DROP POLICY IF EXISTS {table}_by_user ON {table}")
        op.execute(f"CREATE POLICY {table}_by_user ON {table} "
                   f"USING ({_NULLIF_PREDICATE}) WITH CHECK ({_NULLIF_PREDICATE})")


def downgrade() -> None:
    if not _is_postgres():
        return
    for table in reversed(_RLS_TABLES):
        op.execute(f"DROP POLICY IF EXISTS {table}_by_user ON {table}")
        op.execute(f"ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY")
