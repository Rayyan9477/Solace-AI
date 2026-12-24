"""Slot 012: user accounts (roster, consent, erasure).

Revision ID: 012_user_accounts
Revises: 011_audit_trail
Create Date: 2026-11-02

Owner: WS-14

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
revision = "012_user_accounts"
down_revision = "011_audit_trail"
branch_labels = None
depends_on = None


def _is_postgres() -> bool:
    bind = context.get_bind()
    return bind is not None and bind.dialect.name == "postgresql"


def upgrade() -> None:
    if not _is_postgres():
        return
    # MVP-105: the backup on-call flag. Nobody is a backup until someone says so.
    op.add_column("users", sa.Column("is_backup", sa.Boolean(), nullable=False, server_default=sa.text("false")))
    # MVP-230: one-time account tokens. Only a hash of a token is stored and every token expires. No RLS: a token
    # is looked up before authentication, when there is no user context. DML for solace_app comes from 009.
    op.create_table(
        "account_tokens",
        sa.Column("token_hash", sa.String(64), primary_key=True),
        sa.Column("user_id", postgresql.UUID(as_uuid=True),
                  sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("purpose", sa.String(32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("used_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("purpose IN ('email_verification','account_setup')", name="ck_account_tokens_purpose"),
    )
    op.create_index("ix_account_tokens_user_purpose", "account_tokens", ["user_id", "purpose"])
    # MVP-218: the PII columns hold codec ciphertext, which outgrows a fixed width and differs on every write. The
    # unique blind index finds an account by address; a row without a hash yet stays unique on the address itself.
    for column, width in (("email", 255), ("display_name", 100), ("phone_number", 20)):
        op.alter_column("users", column, type_=sa.Text(), existing_type=sa.String(width))
    op.drop_index("ix_users_email", table_name="users")
    op.add_column("users", sa.Column("email_hash", sa.String(64), nullable=True))
    op.create_index("uq_users_email_hash", "users", ["email_hash"], unique=True)
    op.create_index("uq_users_email_plaintext", "users", [sa.text("lower(email)")], unique=True,
                    postgresql_where=sa.text("email_hash IS NULL"))
    # MVP-220: the version of the document a consent was given to, and when that consent ends.
    op.add_column("consent_records",
                  sa.Column("document_version", sa.String(20), nullable=False, server_default="1.0"))
    op.add_column("consent_records", sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True))
    # MVP-029: which erasures were asked for and which services have finished. The rows outlive the user, so there is
    # no key to users; they hold ids, service names and counts only and are kept like audit rows (D-24). No RLS: they
    # are written after the user is gone and read by an admin.
    op.create_table(
        "erasure_requests",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("reason", sa.String(32), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("expected_services", postgresql.ARRAY(sa.String(64)), nullable=False),
        sa.Column("local_stores", postgresql.JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("requested_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        # How often the same request was published again, for events handled after the first erasure (WS-14.F3).
        sa.Column("repeat_count", sa.SmallInteger(), nullable=False, server_default=sa.text("0")),
        sa.CheckConstraint("status IN ('fanout','complete')", name="ck_erasure_requests_status"),
        sa.CheckConstraint("(status = 'complete') = (completed_at IS NOT NULL)",
                           name="ck_erasure_requests_completed_at"),
    )
    op.create_index("ix_erasure_requests_user_id", "erasure_requests", ["user_id"])
    op.create_index("uq_erasure_requests_open_user", "erasure_requests", ["user_id"], unique=True,
                    postgresql_where=sa.text("status = 'fanout'"))
    op.create_table(
        "erasure_service_completions",
        sa.Column("request_id", postgresql.UUID(as_uuid=True),
                  sa.ForeignKey("erasure_requests.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("service_name", sa.String(64), primary_key=True),
        sa.Column("stores", postgresql.JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.execute("REVOKE DELETE ON erasure_requests, erasure_service_completions FROM solace_app")


def downgrade() -> None:
    if not _is_postgres():
        return
    op.drop_table("erasure_service_completions")
    op.drop_table("erasure_requests")
    op.drop_column("consent_records", "expires_at")
    op.drop_column("consent_records", "document_version")
    op.drop_index("uq_users_email_plaintext", table_name="users")
    op.drop_index("uq_users_email_hash", table_name="users")
    op.drop_column("users", "email_hash")
    # No postgresql_using: Postgres then refuses a value that is too long, where an explicit cast would cut it.
    for column, width in (("phone_number", 20), ("display_name", 100), ("email", 255)):
        op.alter_column("users", column, type_=sa.String(width), existing_type=sa.Text())
    op.create_index("ix_users_email", "users", ["email"], unique=True)
    op.drop_index("ix_account_tokens_user_purpose", table_name="account_tokens")
    op.drop_table("account_tokens")
    op.drop_column("users", "is_backup")
