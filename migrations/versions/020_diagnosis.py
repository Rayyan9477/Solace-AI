"""Slot 020: diagnosis service (ciphertext-width record codes and the clinical review fields).

Revision ID: 020_diagnosis
Revises: 019_therapy
Create Date: 2026-11-02

Owner: WS-16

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

# Alembic identifiers
revision = "020_diagnosis"
down_revision = "019_therapy"
branch_labels = None
depends_on = None


def _is_postgres() -> bool:
    bind = context.get_bind()
    return bind is not None and bind.dialect.name == "postgresql"


def upgrade() -> None:
    if not _is_postgres():
        return
    # MVP-128: the codes name the diagnosis, so they are PHI and stored encrypted. A ciphertext does not fit VARCHAR(20).
    for column in ("dsm5_code", "icd11_code"):
        op.alter_column("diagnosis_records", column, type_=sa.Text(), existing_type=sa.String(20), existing_nullable=True)
    # MVP-130: the default is only for rows that exist already. A writer must never rely on it: it says whether a
    # clinician has to review the record, and writes true when it does not know.
    op.add_column("diagnosis_records",
                  sa.Column("requires_clinical_review", sa.Boolean(), nullable=False, server_default=sa.false()))
    op.add_column("diagnosis_records", sa.Column("confidence_level", sa.String(20), nullable=True))


def downgrade() -> None:
    if not _is_postgres():
        return
    # No USING cast on purpose: Postgres then refuses a code longer than 20 characters and the revision rolls back. A
    # cast would cut the ciphertext without an error, and it could never be decrypted again. Erase or migrate those
    # rows first.
    for column in ("dsm5_code", "icd11_code"):
        op.alter_column("diagnosis_records", column, type_=sa.String(20), existing_type=sa.Text(), existing_nullable=True)
    op.drop_column("diagnosis_records", "confidence_level")
    op.drop_column("diagnosis_records", "requires_clinical_review")
