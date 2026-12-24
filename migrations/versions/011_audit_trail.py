"""Slot 011: the audit trail (the append-only ``audit_events`` table).

Revision ID: 011_audit_trail
Revises: 010_event_plane
Create Date: 2026-11-02

Owner: WS-09

Fixed slot created by WS-02.3 (IF-03, MVP-041). The owner edits only ``upgrade()`` and
``downgrade()`` (D-01); the file name, revision id and ``down_revision`` stay as they are, and
``downgrade()`` must undo ``upgrade()`` cleanly. ``audit_events`` is append-only for
``solace_app``: 009's default privileges grant it UPDATE and DELETE as well, so this slot
revokes UPDATE, DELETE and TRUNCATE (``tests/migrations/test_chain_real_pg.py`` checks that
INSERT and SELECT are all that remain once the table exists).

Conventions for every slot: Postgres-only DDL sits behind ``_is_postgres()`` so SQLite-based
unit runs stay a no-op; new tables are owned by ``solace_migrator`` and get DML for
``solace_app`` through 009's default privileges (revoke what a table must not allow); a
per-user RLS policy uses 009's ``NULLIF_PREDICATE`` for USING and WITH CHECK. A table with a
``user_id`` column must ENABLE and FORCE row level security with such a policy, or be added to
``RLS_DEFERRED`` in ``tests/migrations/test_chain_real_pg.py`` with a reason, and every view
is created ``WITH (security_invoker = true)``.
"""
from __future__ import annotations

from alembic import context, op

# Alembic identifiers
revision = "011_audit_trail"
down_revision = "010_event_plane"
branch_labels = None
depends_on = None


def _is_postgres() -> bool:
    bind = context.get_bind()
    return bind is not None and bind.dialect.name == "postgresql"


def upgrade() -> None:
    # MVP-091 / MVP-345 (WS-09.10): the one durable audit store (IF-14, D-10). Rows hold ids and action codes
    # only. subject_user_id has no foreign key, so deleting a user never touches the trail. request_id and
    # correlation_id are as wide as the longest X-Request-ID the runtime accepts, so no caller can keep its own
    # access out of the trail with a long one.
    if not _is_postgres():
        return
    op.execute(
        """
        CREATE TABLE audit_events (
            chain_seq BIGSERIAL PRIMARY KEY,
            event_id UUID NOT NULL UNIQUE,
            occurred_at TIMESTAMPTZ NOT NULL,
            writer_service VARCHAR(64) NOT NULL,
            event_type VARCHAR(64) NOT NULL,
            actor_id VARCHAR(128) NOT NULL,
            actor_type VARCHAR(16) NOT NULL CHECK (actor_type IN ('user', 'service', 'system')),
            action VARCHAR(128) NOT NULL,
            outcome VARCHAR(16) NOT NULL,
            resource_type VARCHAR(64) NOT NULL,
            resource_id VARCHAR(128),
            subject_user_id UUID,
            request_id VARCHAR(128),
            correlation_id VARCHAR(128),
            details JSONB NOT NULL DEFAULT '{}'::jsonb,
            details_sha256 CHAR(64) NOT NULL,
            hmac_key_id VARCHAR(32) NOT NULL,
            previous_hash CHAR(64),
            event_hash CHAR(64) NOT NULL
        )
        """
    )
    op.execute("CREATE INDEX ix_audit_events_subject ON audit_events (subject_user_id, occurred_at)")
    op.execute("CREATE INDEX ix_audit_events_type_time ON audit_events (event_type, occurred_at)")
    op.execute("CREATE INDEX ix_audit_events_writer ON audit_events (writer_service, chain_seq)")

    # Append-only for solace_app by privilege: 009's default privileges also granted UPDATE and DELETE.
    op.execute("REVOKE UPDATE, DELETE, TRUNCATE ON audit_events FROM solace_app")
    op.execute("GRANT SELECT, INSERT ON audit_events TO solace_app")
    op.execute("GRANT USAGE, SELECT ON SEQUENCE audit_events_chain_seq_seq TO solace_app")

    # And for the owner and a superuser, whom no privilege stops. A rewritten statement reports 0 rows without an
    # error, for solace_app too (the rewrite comes before the privilege check). INSERT ... ON CONFLICT is not
    # possible on a table with an UPDATE rule.
    op.execute("CREATE RULE audit_events_no_update AS ON UPDATE TO audit_events DO INSTEAD NOTHING")
    op.execute("CREATE RULE audit_events_no_delete AS ON DELETE TO audit_events DO INSTEAD NOTHING")
    op.execute(
        """
        CREATE FUNCTION audit_events_reject_truncate() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
            RAISE EXCEPTION 'audit_events is append-only';
        END
        $$
        """
    )
    op.execute(
        "CREATE TRIGGER audit_events_no_truncate BEFORE TRUNCATE ON audit_events "
        "FOR EACH STATEMENT EXECUTE FUNCTION audit_events_reject_truncate()"
    )
    op.execute(
        "COMMENT ON TABLE audit_events IS 'Append-only audit trail with one HMAC chain (IF-14, D-10). "
        "Ids and action codes only, no PHI. Keep for 6 years.'"
    )


def downgrade() -> None:
    # Destroys the trail. The table's indexes, rules, trigger and sequence go with it; the function does not.
    if not _is_postgres():
        return
    op.execute("DROP TABLE audit_events")
    op.execute("DROP FUNCTION audit_events_reject_truncate()")
