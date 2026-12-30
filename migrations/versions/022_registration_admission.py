"""Slot 022: the addresses that may register (WS-14.F7).

Revision ID: 022_registration_admission
Revises: 021_personality_analytics
Create Date: 2026-12-27

Owner: WS-14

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
revision = "022_registration_admission"
down_revision = "021_personality_analytics"
branch_labels = None
depends_on = None

_OPERATOR = "NULLIF(current_setting('app.admission_operator', true), '')"
# Who sees and deletes a row: a registration the one of its own address, an erasure the one of its own account, and the
# operator command all of them.
_USING = f"""
    email_hash = NULLIF(current_setting('app.admission_email_hash', true), '')
    OR {_OPERATOR} IS NOT NULL
    OR EXISTS (SELECT 1 FROM users u WHERE u.id = NULLIF(current_setting('app.current_user_id', true), '')::uuid
               AND u.email_hash = registration_admissions.email_hash)
"""
# Only the operator command adds one, under its operator's name and for no user: a request of a user never can.
_WITH_CHECK = f"admitted_by = {_OPERATOR} AND NULLIF(current_setting('app.current_user_id', true), '') IS NULL"


def _is_postgres() -> bool:
    bind = context.get_bind()
    return bind is not None and bind.dialect.name == "postgresql"


def upgrade() -> None:
    if not _is_postgres():
        return
    # With REGISTRATION_ADMISSION=list only these addresses get an account. No address is stored: email_hash is the blind
    # index of users.email_hash. An operator works with the number, which is never used twice. A withdrawal deletes the row,
    # and the audit trail keeps who did it and when.
    op.create_table(
        "registration_admissions",
        sa.Column("number", sa.BigInteger(), sa.Identity(always=True), primary_key=True),
        sa.Column("email_hash", sa.String(64), nullable=False, unique=True),
        sa.Column("admitted_by", sa.String(64), nullable=False),
        sa.Column("admitted_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
    )
    op.execute("REVOKE UPDATE ON registration_admissions FROM solace_app")
    op.execute("ALTER TABLE registration_admissions ENABLE ROW LEVEL SECURITY")
    op.execute("ALTER TABLE registration_admissions FORCE ROW LEVEL SECURITY")
    op.execute("CREATE POLICY registration_admissions_by_need ON registration_admissions "
               f"USING ({_USING}) WITH CHECK ({_WITH_CHECK})")


def downgrade() -> None:
    if not _is_postgres():
        return
    op.execute("DROP POLICY registration_admissions_by_need ON registration_admissions")
    op.drop_table("registration_admissions")
