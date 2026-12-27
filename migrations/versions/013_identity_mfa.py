"""Slot 013: identity and MFA (TOTP factor, recovery codes, password reset tokens).

Revision ID: 013_identity_mfa
Revises: 012_user_accounts
Create Date: 2026-11-02

Owner: WS-08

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
revision = "013_identity_mfa"
down_revision = "012_user_accounts"
branch_labels = None
depends_on = None

# Each user's second factor. Without a user a read finds nothing, so a lookup at sign-in runs as that user.
_RLS_TABLES: tuple[str, ...] = ("user_mfa_factors", "mfa_recovery_codes")
_NULLIF_PREDICATE = "user_id = NULLIF(current_setting('app.current_user_id', true), '')::uuid"  # as in 009


def _is_postgres() -> bool:
    bind = context.get_bind()
    return bind is not None and bind.dialect.name == "postgresql"


def upgrade() -> None:
    if not _is_postgres():
        return
    # MVP-344: one TOTP factor per user (D-08). The secret is PHI codec ciphertext; encryption_key_id has no default, so a
    # writer that does not say which key sealed it is refused. last_used_step stops a code from being used twice.
    op.create_table(
        "user_mfa_factors",
        sa.Column("user_id", postgresql.UUID(as_uuid=True),
                  sa.ForeignKey("users.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("factor_type", sa.String(16), nullable=False, server_default=sa.text("'totp'")),
        sa.Column("secret_ciphertext", sa.Text(), nullable=False),
        sa.Column("encryption_key_id", sa.String(32), nullable=False),
        sa.Column("confirmed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_used_step", sa.BigInteger(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.CheckConstraint("factor_type = 'totp'", name="ck_user_mfa_factors_factor_type"),
    )
    # Only a hash of a recovery code is stored, and each code works once.
    op.create_table(
        "mfa_recovery_codes",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("user_id", postgresql.UUID(as_uuid=True),
                  sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("code_hash", sa.CHAR(64), nullable=False),
        sa.Column("used_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.UniqueConstraint("user_id", "code_hash", name="uq_mfa_recovery_codes_user_code"),
    )
    op.create_index("ix_mfa_recovery_codes_user_id", "mfa_recovery_codes", ["user_id"])
    # MVP-099: one-time password reset tokens, stored as a hash. No RLS: a token is looked up before authentication, when
    # there is no user context. DML for solace_app comes from 009.
    op.create_table(
        "password_reset_tokens",
        sa.Column("token_hash", sa.CHAR(64), primary_key=True),
        sa.Column("user_id", postgresql.UUID(as_uuid=True),
                  sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("used_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_password_reset_tokens_user_id", "password_reset_tokens", ["user_id"])
    for table in _RLS_TABLES:
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
        op.execute(f"CREATE POLICY {table}_by_user ON {table} "
                   f"USING ({_NULLIF_PREDICATE}) WITH CHECK ({_NULLIF_PREDICATE})")


def downgrade() -> None:
    if not _is_postgres():
        return
    for table in reversed(_RLS_TABLES):
        op.execute(f"DROP POLICY {table}_by_user ON {table}")
    op.drop_index("ix_password_reset_tokens_user_id", table_name="password_reset_tokens")
    op.drop_table("password_reset_tokens")
    op.drop_index("ix_mfa_recovery_codes_user_id", table_name="mfa_recovery_codes")
    op.drop_table("mfa_recovery_codes")
    op.drop_table("user_mfa_factors")
