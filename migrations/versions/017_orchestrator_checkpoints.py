"""Slot 017: orchestrator LangGraph checkpoints (the four tables of langgraph-checkpoint-postgres 3.1.1).

Revision ID: 017_orchestrator_checkpoints
Revises: 016_orchestrator_threads
Create Date: 2026-11-02

Owner: WS-10

Fixed slot created by WS-02.3 (IF-03, MVP-041). The owner edits only ``upgrade()`` and
``downgrade()`` (D-01); the file name, revision id and ``down_revision`` stay as they are, and
``downgrade()`` must undo ``upgrade()`` cleanly. This slot applies the checkpoint DDL of the
pinned langgraph-checkpoint-postgres version (statements with CONCURRENTLY inside
``op.get_context().autocommit_block()``) and records it in ``checkpoint_migrations``, so
``AsyncPostgresSaver.setup()`` is never needed at runtime.

Conventions for every slot: Postgres-only DDL sits behind ``_is_postgres()`` so SQLite-based
unit runs stay a no-op; new tables are owned by ``solace_migrator`` and get DML for
``solace_app`` through 009's default privileges (revoke what a table must not allow); a
per-user RLS policy uses 009's ``NULLIF_PREDICATE`` for USING and WITH CHECK. A table with a
``user_id`` column must ENABLE and FORCE row level security with such a policy, or be added to
``RLS_DEFERRED`` in ``tests/migrations/test_chain_real_pg.py`` with a reason, and every view
is created ``WITH (security_invoker = true)``.

No RLS here: the library's tables have no ``user_id`` column, so ``solace_app`` can read the
checkpoints of every thread. Isolation comes from ``orchestrator_threads`` ownership (WS-11.7) and
owner-bound encryption (WS-10.10). Until both are in place, no service may write real checkpoints.

The upgrade is not atomic: CREATE INDEX CONCURRENTLY cannot run in a transaction, so the
tables are committed before the indexes. If it stops there, ``alembic_version`` stays at 016;
run the upgrade again, every statement can be repeated. A concurrent build that was interrupted
leaves an invalid index (``pg_index.indisvalid`` is false) that ``IF NOT EXISTS`` would skip, so
the upgrade drops such an index first and builds it again. A valid index is kept.

A langgraph bump that adds a migration turns the drift test red
(``services/orchestrator_service/tests/test_mvp_066_slot017_ddl.py``). Once a database is
deployed, the new statements go into a new revision, never into this one.
"""
from __future__ import annotations

from alembic import context, op

# Alembic identifiers
revision = "017_orchestrator_checkpoints"
down_revision = "016_orchestrator_threads"
branch_labels = None
depends_on = None

# ``BasePostgresSaver.MIGRATIONS`` of langgraph-checkpoint-postgres 3.1.1, copied exactly; the index in the list is the
# version in checkpoint_migrations. Copied and not imported: the migrate job does not depend on langgraph.
CHECKPOINT_MIGRATIONS: list[str] = [
    ("CREATE TABLE IF NOT EXISTS checkpoint_migrations (\n"
     "    v INTEGER PRIMARY KEY\n"
     ");"),
    ("CREATE TABLE IF NOT EXISTS checkpoints (\n"
     "    thread_id TEXT NOT NULL,\n"
     "    checkpoint_ns TEXT NOT NULL DEFAULT '',\n"
     "    checkpoint_id TEXT NOT NULL,\n"
     "    parent_checkpoint_id TEXT,\n"
     "    type TEXT,\n"
     "    checkpoint JSONB NOT NULL,\n"
     "    metadata JSONB NOT NULL DEFAULT '{}',\n"
     "    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)\n"
     ");"),
    ("CREATE TABLE IF NOT EXISTS checkpoint_blobs (\n"
     "    thread_id TEXT NOT NULL,\n"
     "    checkpoint_ns TEXT NOT NULL DEFAULT '',\n"
     "    channel TEXT NOT NULL,\n"
     "    version TEXT NOT NULL,\n"
     "    type TEXT NOT NULL,\n"
     "    blob BYTEA,\n"
     "    PRIMARY KEY (thread_id, checkpoint_ns, channel, version)\n"
     ");"),
    ("CREATE TABLE IF NOT EXISTS checkpoint_writes (\n"
     "    thread_id TEXT NOT NULL,\n"
     "    checkpoint_ns TEXT NOT NULL DEFAULT '',\n"
     "    checkpoint_id TEXT NOT NULL,\n"
     "    task_id TEXT NOT NULL,\n"
     "    idx INTEGER NOT NULL,\n"
     "    channel TEXT NOT NULL,\n"
     "    type TEXT,\n"
     "    blob BYTEA NOT NULL,\n"
     "    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)\n"
     ");"),
    "ALTER TABLE checkpoint_blobs ALTER COLUMN blob DROP not null;",
    "SELECT 1;",
    ("\n"
     "    CREATE INDEX CONCURRENTLY IF NOT EXISTS checkpoints_thread_id_idx ON checkpoints(thread_id);\n"
     "    "),
    ("\n"
     "    CREATE INDEX CONCURRENTLY IF NOT EXISTS checkpoint_blobs_thread_id_idx ON checkpoint_blobs(thread_id);\n"
     "    "),
    ("\n"
     "    CREATE INDEX CONCURRENTLY IF NOT EXISTS checkpoint_writes_thread_id_idx ON checkpoint_writes(thread_id);\n"
     "    "),
    "ALTER TABLE checkpoint_writes ADD COLUMN IF NOT EXISTS task_path TEXT NOT NULL DEFAULT '';",
]


def _is_postgres() -> bool:
    bind = context.get_bind()
    return bind is not None and bind.dialect.name == "postgresql"


def _is_invalid(index: str) -> bool:
    """True for what an interrupted concurrent build leaves: the name is taken, but no query uses the index."""
    invalid = op.get_bind().exec_driver_sql("SELECT indexrelid::regclass::text FROM pg_index WHERE NOT indisvalid")
    return index in invalid.scalars().all()


def upgrade() -> None:
    if not _is_postgres():
        return
    # MVP-066: the library's own statements, in its order. The last one follows the three concurrent index builds.
    for statement in CHECKPOINT_MIGRATIONS:
        if "CONCURRENTLY" in statement:
            index = statement.split("IF NOT EXISTS ")[1].split()[0]
            with op.get_context().autocommit_block():
                if _is_invalid(index):
                    op.execute(f"DROP INDEX CONCURRENTLY {index}")
                op.execute(statement)
        else:
            op.execute(statement)
    op.execute("INSERT INTO checkpoint_migrations (v) "
               f"SELECT generate_series(0, {len(CHECKPOINT_MIGRATIONS) - 1}) ON CONFLICT DO NOTHING")


def downgrade() -> None:
    if not _is_postgres():
        return
    for table in ("checkpoint_writes", "checkpoint_blobs", "checkpoints", "checkpoint_migrations"):
        op.execute(f"DROP TABLE {table}")  # each takes its own index
