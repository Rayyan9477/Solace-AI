"""WS-17.F3: a session summary is unique for the person and the session. The chain head.

Revision ID: 023_memory_session_summaries
Revises: 022_registration_admission
Create Date: 2026-12-28

Owner: WS-17

The session id that memory stores under is made from the client's own session_id, so two people can have
the same one. 001 made it unique over all users: under row level security the second person could then
never store a summary. No row is changed. The plain index on ``session_id`` stays for the lookups.

This is the head the services check at startup (``SCHEMA_HEAD`` in
``solace_infrastructure.database.schema_check``); a revision after this one must move
``SCHEMA_HEAD`` with it.

``downgrade()`` restores 001's index. It is refused, with everything kept, once two users share an id.

Conventions for every slot: a table with a ``user_id`` column must ENABLE and FORCE row level security with
009's ``NULLIF_PREDICATE`` policy, or be added to ``RLS_DEFERRED`` in ``tests/migrations/test_chain_real_pg.py``
with a reason, and every view is created ``WITH (security_invoker = true)``. ``session_summaries`` keeps the
policy of 018.
"""
from __future__ import annotations

from alembic import op

# Alembic identifiers
revision = "023_memory_session_summaries"
down_revision = "022_registration_admission"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_index("uq_session_summaries_user_session", "session_summaries", ["user_id", "session_id"],
                    unique=True)
    op.drop_index("ix_session_summaries_session_id", table_name="session_summaries")
    op.create_index("ix_session_summaries_session_id", "session_summaries", ["session_id"])


def downgrade() -> None:
    op.drop_index("ix_session_summaries_session_id", table_name="session_summaries")
    op.create_index("ix_session_summaries_session_id", "session_summaries", ["session_id"], unique=True)
    op.drop_index("uq_session_summaries_user_session", table_name="session_summaries")
