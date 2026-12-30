"""
Solace-AI User Service - PostgreSQL Repository Implementations.

PostgreSQL-backed repositories for user data persistence.
Uses asyncpg for async database operations with connection pooling.

Every repository acquires its connections from the service's one ``"default"`` pool
(``ConnectionPoolManager``, IF-03; R-02.8), which logs in as ``solace_app`` (NOBYPASSRLS) and sets
``app.current_user_id`` from the request context at acquire time. Writes to per-user tables
(``user_preferences``, ``consent_records``) therefore need that context: a request's token sets it, and
work without a request uses ``solace_common.request_context.acting_as_user`` (MVP-034).

``USER_PII_FIELDS`` of the users table are ciphertext at rest (MVP-218): the PHI codec (IF-13) binds each value
to its column and to the row's own ``id``, and ``email_hash`` is the blind index that finds an address. A value
that cannot be read raises ``PHIDecryptError``; nothing is ever stored in plaintext instead.

Architecture Layer: Infrastructure
Principles: Repository Pattern, Dependency Inversion
"""
from __future__ import annotations

import hashlib
import json
import secrets
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Collection,
    Iterable,
    Mapping,
    Sequence,
)
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from datetime import datetime, timedelta
from typing import Any, TypeVar
from uuid import UUID, uuid4

import asyncpg
import structlog

from solace_common.request_context import acting_as_user
from solace_events.postgres_stores import LAST_EVENT_SENT_SQL
from solace_infrastructure.database import ConnectionPoolManager
from solace_security.phi_codec import PHICodec, PHIDecryptError, get_phi_codec

from ..domain.entities import User, UserPreferences
from ..domain.erasure import ErasureRepeat, ErasureStatus, ServiceCompletion
from ..domain.value_objects import (
    AccountStatus,
    CareAssignment,
    ClinicianContact,
    ConsentRecord,
    ConsentType,
    UserRole,
)
from .mfa_repository import DELETE_FACTOR_SQL, MFARepository
from .oauth_account_repository import OAuthAccountRepository
from .repository import (
    AccountTokenPurpose,
    AccountTokenRepository,
    AddressNotAdmitted,
    ConsentRepository,
    DuplicateEntityError,
    EntityNotFoundError,
    ErasureRequestRepository,
    ExternalIdentity,
    RepositoryError,
    UserPreferencesRepository,
    UserRepository,
)

logger = structlog.get_logger(__name__)

_Clinician = TypeVar("_Clinician", User, ClinicianContact)

# The encrypted columns of ``users``. ``encryption_key_id`` names the one key that all of them are under.
USER_PII_FIELDS = ("email", "display_name", "phone_number", "bio")

# What a user can change in ``user_preferences``: the only names that ``update`` puts into its statement.
PREFERENCE_COLUMNS = frozenset(UserPreferences.model_fields) - {"user_id", "created_at", "updated_at"}


def email_search_hash(email: str, codec: PHICodec) -> str:
    """The blind index of an address, ``users.email_hash``: the same for every spelling of its case."""
    return codec.search_hash(email.strip().lower(), purpose="users.email")


def _encrypted(codec: PHICodec, user_id: UUID, values: Mapping[str, str | None]) -> dict[str, str | None]:
    """The columns to write for these plain ``USER_PII_FIELDS``; an email always brings its new ``email_hash``."""
    columns = {
        name: codec.encrypt(value, field=f"users.{name}", owner_id=user_id) for name, value in values.items()
    }
    if (email := values.get("email")) is not None:
        columns["email_hash"] = email_search_hash(email, codec)
    return columns


def _decrypted(row: Mapping[str, Any], names: Iterable[str]) -> dict[str, str | None]:
    """The plain values of these PII columns of a users row; an unreadable one is logged by name and raises."""
    codec, plain = get_phi_codec(), {}
    for name in names:
        field = f"users.{name}"
        try:
            plain[name] = codec.decrypt(row[name], field=field, owner_id=row["id"])
        except PHIDecryptError:
            logger.error("user_pii_unreadable", user_id=str(row["id"]), field=field)
            raise
    return plain


def _readable_clinicians(
    rows: Collection[Mapping[str, Any]], convert: Callable[[Mapping[str, Any]], _Clinician],
) -> list[_Clinician]:
    """The clinicians whose rows can be read: one bad row must not stop the others from being paged.

    Raises:
        PHIDecryptError: when there are rows and none can be read. An empty list means that there is nobody.
    """
    readable = []
    for row in rows:
        try:
            readable.append(convert(row))
        except PHIDecryptError:
            continue  # already logged, with the user and the field
    if rows and not readable:
        raise PHIDecryptError("none of the clinicians' rows can be read")
    return readable


# Signup writes both rows in one transaction; the single-row saves share the same SQL (MVP-106).
USER_INSERT_SQL = """
    INSERT INTO {schema}.users (
        id, email, password_hash, display_name, role, status,
        is_on_call, phone_number, timezone, locale, avatar_url, bio,
        email_verified, email_verification_token, login_attempts,
        locked_until, created_at, updated_at, last_login, deleted_at,
        encryption_key_id, email_hash
    ) VALUES (
        $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12,
        $13, $14, $15, $16, $17, $18, $19, $20, $21, $22
    )
    RETURNING *
"""

# The same for an address on the list only (WS-14.F7). One statement, so that a refusal takes as long as a known address and
# stores nothing. Row level security shows it the one row that ADMISSION_SCOPE_SQL names. That statement also locks the
# address until the commit, against ADMISSION_WITHDRAWAL_LOCK_SQL. The EXISTS alone would miss a withdrawal that is not
# committed yet, and the withdrawal would miss the new account. A lock on the row itself needs UPDATE, which is revoked.
ADMISSION_SCOPE_SQL = ("SELECT set_config('app.admission_email_hash', $1::text, true), "
                       "pg_advisory_xact_lock_shared(hashtextextended($1::text, 0))")
ADMISSION_WITHDRAWAL_LOCK_SQL = "SELECT pg_advisory_xact_lock(hashtextextended($1::text, 0))"
_USER_VALUES = USER_INSERT_SQL.split("VALUES (")[1].split(")")[0]
ADMITTED_USER_INSERT_SQL = USER_INSERT_SQL.replace(f"VALUES ({_USER_VALUES})", f"""
    SELECT {_USER_VALUES.replace("$22", "$22::varchar")}
    WHERE EXISTS (SELECT 1 FROM {{schema}}.registration_admissions WHERE email_hash = $22::varchar)
""")

# The CASE reads the stored status, so a suspension made since the caller's read stays.
MARK_EMAIL_VERIFIED_SQL = """
    UPDATE {schema}.users SET
        email_verified = true,
        email_verification_token = NULL,
        status = CASE WHEN status = $2 THEN $3 ELSE status END,
        updated_at = now()
    WHERE id = $1 AND deleted_at IS NULL
    RETURNING *
"""

# A login or a password change needs one of these; a status that is not listed is refused.
USABLE_STATUSES = [AccountStatus.ACTIVE.value, AccountStatus.PENDING_VERIFICATION.value]

# Every insert of a user's row below reads the live account in the same statement and share-locks it. The foreign key
# alone does not wait for an erasure (its KEY SHARE lock is compatible with the update that anonymises), and that row
# stays, so the insert would succeed and leave the erased user a row that nothing deletes. With the lock it is either
# finished before the erasure, which then finds the row, or it waits, sees the deletion and inserts nothing (MVP-029).
# A row that is there already stays as it is and is returned: the defaults of a first use must not replace a choice that
# another request stored a moment before (WS-14.F5).
PREFERENCES_INSERT_SQL = """
    INSERT INTO {schema}.user_preferences (
        id, user_id, notification_email, notification_sms, notification_push,
        notification_channels, session_reminders, progress_updates,
        marketing_emails, data_sharing_research, data_sharing_improvement,
        theme, language, accessibility_high_contrast, accessibility_large_text,
        accessibility_screen_reader, created_at, updated_at
    )
    SELECT $1, $2::uuid, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16, $17, $18
    FROM {schema}.users WHERE id = $2 AND deleted_at IS NULL
    FOR SHARE
    ON CONFLICT (user_id) DO UPDATE SET user_id = EXCLUDED.user_id
    RETURNING *
"""


def _user_insert_args(user: User) -> tuple[Any, ...]:
    """The bind values of ``USER_INSERT_SQL``, in order."""
    codec = get_phi_codec()
    pii = _encrypted(codec, user.user_id, {name: getattr(user, name) for name in USER_PII_FIELDS})
    return (
        user.user_id,
        pii["email"],
        user.password_hash,
        pii["display_name"],
        user.role.value,
        user.status.value,
        user.is_on_call,
        pii["phone_number"],
        user.timezone,
        user.locale,
        user.avatar_url,
        pii["bio"],
        user.email_verified,
        user.email_verification_token,
        user.login_attempts,
        user.locked_until,
        user.created_at,
        user.updated_at,
        user.last_login,
        user.deleted_at,
        codec.active_key_id,
        pii["email_hash"],
    )


def _preferences_insert_args(preferences: UserPreferences) -> tuple[Any, ...]:
    """The bind values of ``PREFERENCES_INSERT_SQL``, in order."""
    return (
        uuid4(),
        preferences.user_id,
        preferences.notification_email,
        preferences.notification_sms,
        preferences.notification_push,
        preferences.notification_channels,
        preferences.session_reminders,
        preferences.progress_updates,
        preferences.marketing_emails,
        preferences.data_sharing_research,
        preferences.data_sharing_improvement,
        preferences.theme,
        preferences.language,
        preferences.accessibility_high_contrast,
        preferences.accessibility_large_text,
        preferences.accessibility_screen_reader,
        preferences.created_at,
        preferences.updated_at,
    )


class PostgresUserRepository(UserRepository):
    """PostgreSQL implementation of user repository."""

    def __init__(self, schema: str = "public", *, pool_name: str = "default") -> None:
        self._schema = schema
        self._pool_name = pool_name
        self._table = f"{schema}.users"

    def _acquire(self):
        """A connection from the service's default pool (RLS user from the request context)."""
        return ConnectionPoolManager.acquire(self._pool_name)

    async def save(self, user: User) -> User:
        """Save a new user to PostgreSQL."""
        values = _user_insert_args(user)
        try:
            async with self._acquire() as conn:
                await conn.fetchrow(USER_INSERT_SQL.format(schema=self._schema), *values)
        except asyncpg.UniqueViolationError:
            # ``from None``: asyncpg's detail quotes the colliding value.
            raise DuplicateEntityError("User", user.email) from None
        logger.debug("user_saved_postgres", user_id=str(user.user_id))
        return user

    async def save_with_preferences(
        self,
        user: User,
        preferences: UserPreferences,
        *,
        preferences_repository: UserPreferencesRepository,
        external_identity: ExternalIdentity | None = None,
        oauth_account_repository: OAuthAccountRepository | None = None,
        admitted_only: bool = False,
    ) -> User:
        """Save a new user, their preferences and their link in one transaction; ``preferences_repository`` is not used."""
        values = _user_insert_args(user)
        try:
            async with ConnectionPoolManager.transaction(self._pool_name) as conn:
                if admitted_only:
                    await conn.execute(ADMISSION_SCOPE_SQL, values[-1])
                insert = ADMITTED_USER_INSERT_SQL if admitted_only else USER_INSERT_SQL
                if await conn.fetchrow(insert.format(schema=self._schema), *values) is None:
                    raise AddressNotAdmitted
                await conn.fetchrow(
                    PREFERENCES_INSERT_SQL.format(schema=self._schema),
                    *_preferences_insert_args(preferences),
                )
                if external_identity is not None:
                    await oauth_account_repository.link(
                        user.user_id, external_identity.provider, external_identity.subject, conn=conn)
        except asyncpg.UniqueViolationError:
            # ``from None``: asyncpg's detail quotes the colliding value.
            raise DuplicateEntityError("User", user.email) from None
        logger.debug("user_saved_postgres", user_id=str(user.user_id))
        logger.debug("preferences_saved_postgres", user_id=str(preferences.user_id))
        return user

    async def get_by_id(self, user_id: UUID) -> User | None:
        """Get user by ID from PostgreSQL."""
        query = f"""
            SELECT * FROM {self._table}
            WHERE id = $1 AND deleted_at IS NULL
        """
        async with self._acquire() as conn:
            row = await conn.fetchrow(query, user_id)
            if row is None:
                return None
            return self._row_to_entity(dict(row))

    async def get_by_email(self, email: str) -> User | None:
        """Get user by email from PostgreSQL, through the blind index."""
        query = f"""
            SELECT * FROM {self._table}
            WHERE email_hash = $1 AND deleted_at IS NULL
        """
        email_hash = email_search_hash(email, get_phi_codec())
        async with self._acquire() as conn:
            row = await conn.fetchrow(query, email_hash)
            if row is None:
                return None
            return self._row_to_entity(dict(row))

    async def _change(self, query: str, *args: Any) -> asyncpg.Record | None:
        """Run one UPDATE of a user; the changed row, or None if the user or the WHERE clause refused it."""
        async with self._changes(self._acquire()) as conn:
            return await conn.fetchrow(query, *args)

    @staticmethod
    @asynccontextmanager
    async def _changes(connection: AbstractAsyncContextManager[Any]) -> AsyncIterator[Any]:
        """The connection, for changing a user; a database error becomes a ``RepositoryError`` without its text."""
        try:
            async with connection as conn:
                yield conn
        except (asyncpg.PostgresError, asyncpg.InterfaceError) as e:
            logger.error("user_change_failed_postgres", error_type=type(e).__name__)
            # ``from None``: asyncpg's text can quote the whole row or a bind value.
            raise RepositoryError("The user could not be changed") from None

    async def update_profile(
        self,
        user_id: UUID,
        *,
        display_name: str | None = None,
        timezone: str | None = None,
        locale: str | None = None,
        avatar_url: str | None = None,
        bio: str | None = None,
        phone_number: str | None = None,
    ) -> User:
        """Write the given profile columns in PostgreSQL.

        A row that is not under the active key gets all its PII columns encrypted again in the same
        transaction: ``encryption_key_id`` must never name a key that some of them do not use.
        """
        codec = get_phi_codec()
        plain = {"timezone": timezone, "locale": locale, "avatar_url": avatar_url}
        pii = {"display_name": display_name, "bio": bio, "phone_number": phone_number}
        columns = {name: value for name, value in plain.items() if value is not None}
        pii = {name: value for name, value in pii.items() if value is not None}
        if phone_number == "":
            pii["phone_number"] = None
        read = f"""
            SELECT id, encryption_key_id, {", ".join(USER_PII_FIELDS)} FROM {self._table}
            WHERE id = $1 AND deleted_at IS NULL
            FOR UPDATE
        """
        async with self._changes(ConnectionPoolManager.transaction(self._pool_name)) as conn:
            stored = await conn.fetchrow(read, user_id)
            if stored is None:
                raise EntityNotFoundError("User", user_id)
            if stored["encryption_key_id"] != codec.active_key_id:
                pii = _decrypted(stored, USER_PII_FIELDS) | pii
                columns["encryption_key_id"] = codec.active_key_id
            columns |= _encrypted(codec, user_id, pii)
            assignments = "".join(f", {name} = ${n}" for n, name in enumerate(columns, start=2))
            row = await conn.fetchrow(
                f"UPDATE {self._table} SET updated_at = now(){assignments} WHERE id = $1 RETURNING *",
                user_id, *columns.values())
            return self._row_to_entity(dict(row))  # an unreadable row rolls the change back

    async def replace_password_hash(
        self, user_id: UUID, *, old_hash: str, new_hash: str, conn: asyncpg.Connection | None = None,
    ) -> bool:
        """Replace the password hash in PostgreSQL if it is still ``old_hash`` and the account is usable."""
        query = f"""
            UPDATE {self._table} SET password_hash = $3, updated_at = now()
            WHERE id = $1 AND password_hash = $2 AND status = ANY($4::text[]) AND deleted_at IS NULL
            RETURNING id
        """
        change = self._change if conn is None else conn.fetchrow
        return await change(query, user_id, old_hash, new_hash, USABLE_STATUSES) is not None

    async def change_password(
        self, user_id: UUID, *, old_hash: str, new_hash: str, oauth_account_repository: OAuthAccountRepository,
    ) -> int | None:
        """Replace the password hash and delete the links in one PostgreSQL transaction."""
        async with self._changes(ConnectionPoolManager.transaction(self._pool_name)) as conn:
            # First: the update waits for a link that holds the account, and the delete then sees its row. A link that comes
            # later waits for the commit, and the old password no longer proves it.
            if not await self.replace_password_hash(user_id, old_hash=old_hash, new_hash=new_hash, conn=conn):
                return None
            return await oauth_account_repository.delete_for_user(user_id, conn=conn)

    async def reset_password(self, user_id: UUID, new_hash: str, *, conn: asyncpg.Connection | None = None) -> bool:
        """Store the new password in PostgreSQL, unlock the account and mark the address verified."""
        # The CASE reads the stored status, so a suspension made since the caller's read stays.
        query = f"""
            UPDATE {self._table} SET
                password_hash = $2,
                login_attempts = 0,
                locked_until = NULL,
                email_verified = true,
                email_verification_token = NULL,
                status = CASE WHEN status = $3 THEN $4 ELSE status END,
                updated_at = now()
            WHERE id = $1 AND deleted_at IS NULL
            RETURNING id
        """
        change = self._change if conn is None else conn.fetchrow
        return await change(query, user_id, new_hash, AccountStatus.PENDING_VERIFICATION.value,
                            AccountStatus.ACTIVE.value) is not None

    async def close_credentials(
        self, user_id: UUID, unusable_hash: str | None, *, mfa_repository: MFARepository,
        oauth_account_repository: OAuthAccountRepository,
    ) -> dict[str, int] | None:
        """Replace the password and delete the second factor and the links in one PostgreSQL transaction."""
        query = f"""
            UPDATE {self._table} SET password_hash = COALESCE($2, password_hash), updated_at = now()
            WHERE id = $1 AND deleted_at IS NULL
            RETURNING id
        """
        # As the user: the second factor is under row level security.
        with acting_as_user(user_id):
            async with self._changes(ConnectionPoolManager.transaction(self._pool_name)) as conn:
                # First: the update waits for an enrollment or a link that holds the account, and the deletes then see its rows.
                if await conn.fetchrow(query, user_id, unusable_hash) is None:
                    return None
                return {"identity_mfa": await mfa_repository.delete_for_user(user_id, conn=conn),
                        "oauth_accounts": await oauth_account_repository.delete_for_user(user_id, conn=conn)}

    async def mark_email_verified(self, user_id: UUID) -> User:
        """Mark the email address verified in PostgreSQL."""
        row = await self._change(MARK_EMAIL_VERIFIED_SQL.format(schema=self._schema), user_id,
                                 AccountStatus.PENDING_VERIFICATION.value, AccountStatus.ACTIVE.value)
        if row is None:
            raise EntityNotFoundError("User", user_id)
        return self._row_to_entity(dict(row))

    async def record_login_failure(self, user_id: UUID, *, max_attempts: int, lockout: timedelta) -> int | None:
        """Count a failed login in PostgreSQL; the database adds, so overlapping failures all count."""
        # The database's clock decides whether a lock is active. An expired lock (set, not active) counts from 0.
        attempts = "CASE WHEN locked_until IS NULL THEN login_attempts ELSE 0 END + 1"
        query = f"""
            UPDATE {self._table} SET
                login_attempts = CASE WHEN locked_until > now() THEN login_attempts ELSE {attempts} END,
                locked_until = CASE WHEN locked_until > now() THEN locked_until
                                    WHEN {attempts} >= $2 THEN now() + $3::interval END,
                updated_at = now()
            WHERE id = $1 AND deleted_at IS NULL
            RETURNING login_attempts
        """
        row = await self._change(query, user_id, max_attempts, lockout)
        return None if row is None else row["login_attempts"]

    async def record_login_success(self, user_id: UUID) -> bool:
        """Reset the failed login counter in PostgreSQL, unless the account was locked or stopped."""
        query = f"""
            UPDATE {self._table} SET login_attempts = 0, locked_until = NULL, last_login = now(), updated_at = now()
            WHERE id = $1 AND status = ANY($2::text[]) AND deleted_at IS NULL
              AND (locked_until IS NULL OR locked_until <= now())
            RETURNING id
        """
        return await self._change(query, user_id, USABLE_STATUSES) is not None

    async def anonymize(self, user_id: UUID, *, conn: asyncpg.Connection | None = None) -> bool:
        """Scrub the user's personal data in PostgreSQL. The values are those of ``User.soft_delete``.

        The old ``email_hash`` goes too: it would keep the erased address linkable and stop it from registering. For the
        same reason the address leaves the list of those that may register (WS-14.F7), which only the user themself may do:
        a caller with ``conn`` acts as the user.
        """
        codec = get_phi_codec()
        scrubbed = _encrypted(codec, user_id, {
            "email": f"deleted_{user_id}@deleted.solace-ai.com", "display_name": "Deleted User"})
        query = f"""
            WITH admission AS (
                DELETE FROM {self._schema}.registration_admissions
                WHERE email_hash = (SELECT email_hash FROM {self._table} WHERE id = $1)
            )
            UPDATE {self._table} SET
                email = $3,
                email_hash = $4,
                display_name = $5,
                encryption_key_id = $6,
                password_hash = 'DELETED',
                phone_number = NULL,
                avatar_url = NULL,
                bio = NULL,
                email_verified = false,
                email_verification_token = NULL,
                is_on_call = false,
                is_backup = false,
                status = $2,
                deleted_at = COALESCE(deleted_at, now()),
                updated_at = CASE WHEN deleted_at IS NULL THEN now() ELSE updated_at END
            WHERE id = $1
            RETURNING id
        """
        change = self._change if conn is None else conn.fetchrow
        with acting_as_user(user_id):
            return await change(
                query, user_id, AccountStatus.INACTIVE.value, scrubbed["email"], scrubbed["email_hash"],
                scrubbed["display_name"], codec.active_key_id) is not None

    async def anonymize_with_links(
        self, user_id: UUID, *, oauth_account_repository: OAuthAccountRepository | None = None,
        mfa_repository: MFARepository | None = None,
    ) -> dict[str, int] | None:
        """Scrub the user and delete their links and second factor in one PostgreSQL transaction."""
        deleted = {}
        # As the user: the second factor is under row level security.
        with acting_as_user(user_id):
            async with self._changes(ConnectionPoolManager.transaction(self._pool_name)) as conn:
                # The update waits for an insert that holds the account's lock; the deletes after it see that row.
                if not await self.anonymize(user_id, conn=conn):
                    return None
                if oauth_account_repository is not None:
                    deleted["oauth_accounts"] = await oauth_account_repository.delete_for_user(user_id, conn=conn)
                if mfa_repository is not None:
                    deleted["identity_mfa"] = await mfa_repository.delete_for_user(user_id, conn=conn)
        return deleted

    async def delete(self, user_id: UUID) -> bool:
        """Delete a user by ID (hard delete) from PostgreSQL."""
        query = f"DELETE FROM {self._table} WHERE id = $1"
        async with self._acquire() as conn:
            result = await conn.execute(query, user_id)
            deleted = result.split()[-1] != "0"
            if deleted:
                logger.debug("user_deleted_postgres", user_id=str(user_id))
            return deleted

    async def list_users(
        self,
        limit: int = 100,
        offset: int = 0,
        include_deleted: bool = False,
    ) -> list[User]:
        """List users with pagination from PostgreSQL."""
        if include_deleted:
            query = f"""
                SELECT * FROM {self._table}
                ORDER BY created_at DESC
                LIMIT $1 OFFSET $2
            """
        else:
            query = f"""
                SELECT * FROM {self._table}
                WHERE deleted_at IS NULL
                ORDER BY created_at DESC
                LIMIT $1 OFFSET $2
            """
        async with self._acquire() as conn:
            rows = await conn.fetch(query, limit, offset)
            return [self._row_to_entity(dict(row)) for row in rows]

    async def count(self, include_deleted: bool = False) -> int:
        """Count total users in PostgreSQL."""
        if include_deleted:
            query = f"SELECT COUNT(*) FROM {self._table}"
        else:
            query = f"SELECT COUNT(*) FROM {self._table} WHERE deleted_at IS NULL"
        async with self._acquire() as conn:
            count = await conn.fetchval(query)
            return count or 0

    async def find_on_call_clinicians(self) -> list[User]:
        """Find all clinicians currently on-call for crisis notifications."""
        query = f"""
            SELECT * FROM {self._table}
            WHERE deleted_at IS NULL
              AND status = $1
              AND role = $2
              AND is_on_call = true
        """
        async with self._acquire() as conn:
            rows = await conn.fetch(
                query,
                AccountStatus.ACTIVE.value,
                UserRole.CLINICIAN.value,
            )
            return _readable_clinicians(rows, self._row_to_entity)

    async def find_by_role(self, role: str, active_only: bool = True) -> list[User]:
        """Find users by role from PostgreSQL."""
        if active_only:
            query = f"""
                SELECT * FROM {self._table}
                WHERE role = $1 AND deleted_at IS NULL AND status = $2
            """
            async with self._acquire() as conn:
                rows = await conn.fetch(query, role, AccountStatus.ACTIVE.value)
        else:
            query = f"""
                SELECT * FROM {self._table}
                WHERE role = $1 AND deleted_at IS NULL
            """
            async with self._acquire() as conn:
                rows = await conn.fetch(query, role)
        return [self._row_to_entity(dict(row)) for row in rows]

    async def assign_patient_to_clinician(
        self, clinician_id: UUID, patient_id: UUID,
    ) -> bool:
        """Assign a patient to a clinician in PostgreSQL."""
        query = f"""
            WITH live AS (
                SELECT c.id AS clinician_id, p.id AS patient_id FROM {self._table} c, {self._table} p
                WHERE c.id = $2 AND c.deleted_at IS NULL AND p.id = $3 AND p.deleted_at IS NULL
                FOR SHARE
            ), assigned AS (
                INSERT INTO {self._schema}.clinician_patient_assignments
                    (id, clinician_id, patient_id, assigned_at)
                SELECT $1, clinician_id, patient_id, NOW() FROM live
                ON CONFLICT (clinician_id, patient_id) DO NOTHING
            )
            SELECT EXISTS (SELECT 1 FROM live)
        """
        async with self._acquire() as conn:
            return await conn.fetchval(query, uuid4(), clinician_id, patient_id)

    async def unassign_patient_from_clinician(
        self, clinician_id: UUID, patient_id: UUID,
    ) -> bool:
        """Remove a patient assignment from a clinician."""
        query = f"""
            DELETE FROM {self._schema}.clinician_patient_assignments
            WHERE clinician_id = $1 AND patient_id = $2
        """
        async with self._acquire() as conn:
            result = await conn.execute(query, clinician_id, patient_id)
            return result == "DELETE 1"

    async def list_assignments(
        self, *, clinician_id: UUID | None = None, patient_id: UUID | None = None, limit: int, offset: int = 0,
    ) -> list[CareAssignment]:
        """The assignments of a clinician or of a patient from PostgreSQL, the oldest first."""
        column, person = ("clinician_id", clinician_id) if clinician_id is not None else ("patient_id", patient_id)
        query = f"""
            SELECT clinician_id, patient_id, assigned_at FROM {self._schema}.clinician_patient_assignments
            WHERE {column} = $1
            ORDER BY assigned_at, id
            LIMIT $2 OFFSET $3
        """
        async with self._acquire() as conn:
            return [CareAssignment(**dict(row)) for row in await conn.fetch(query, person, limit, offset)]

    async def delete_assignments_for_user(self, user_id: UUID) -> int:
        """Delete ALL assignment rows referencing a user (GDPR / REV-17).

        The soft-delete of the users row disables the ON DELETE CASCADE, so
        erasure must remove ``clinician_patient_assignments`` rows explicitly.
        Keyed on ``patient_id`` OR ``clinician_id`` so the relationship is erased
        whichever side the user was on. Accepts the ``str`` the orchestrator passes.
        """
        uid = user_id if isinstance(user_id, UUID) else UUID(str(user_id))
        query = f"""
            DELETE FROM {self._schema}.clinician_patient_assignments
            WHERE patient_id = $1 OR clinician_id = $1
        """
        async with self._acquire() as conn:
            result = await conn.execute(query, uid)
        return int(result.split()[-1])

    async def is_patient_assigned_to_clinician(
        self, clinician_id: UUID, patient_id: UUID,
    ) -> bool:
        """Check if a specific patient is assigned to a specific clinician."""
        query = f"""
            SELECT 1 FROM {self._schema}.clinician_patient_assignments
            WHERE clinician_id = $1 AND patient_id = $2
        """
        async with self._acquire() as conn:
            row = await conn.fetchrow(query, clinician_id, patient_id)
            return row is not None

    async def get_assigned_patients(self, clinician_id: UUID) -> list[UUID]:
        """Get all patient IDs assigned to a clinician."""
        query = f"""
            SELECT patient_id FROM {self._schema}.clinician_patient_assignments
            WHERE clinician_id = $1
        """
        async with self._acquire() as conn:
            rows = await conn.fetch(query, clinician_id)
            return [row["patient_id"] for row in rows]

    async def get_assigned_clinician(self, patient_id: UUID) -> UUID | None:
        """Get the clinician assigned to a patient, if any."""
        query = f"""
            SELECT clinician_id FROM {self._schema}.clinician_patient_assignments
            WHERE patient_id = $1
            LIMIT 1
        """
        async with self._acquire() as conn:
            row = await conn.fetchrow(query, patient_id)
            return row["clinician_id"] if row else None

    async def list_on_call_roster(self) -> list[ClinicianContact]:
        """The on-call roster from PostgreSQL, primaries first."""
        query = f"""
            SELECT id, display_name, email, phone_number, role, is_backup FROM {self._table}
            WHERE deleted_at IS NULL
              AND status = $1
              AND role = $2
              AND is_on_call = true
            ORDER BY is_backup, created_at, id
        """
        async with self._acquire() as conn:
            rows = await conn.fetch(query, AccountStatus.ACTIVE.value, UserRole.CLINICIAN.value)
            return _readable_clinicians(rows, self._row_to_contact)

    async def list_care_team(self, patient_id: UUID) -> list[ClinicianContact]:
        """The clinicians assigned to a patient from PostgreSQL, primaries first."""
        query = f"""
            SELECT u.id, u.display_name, u.email, u.phone_number, u.role, u.is_backup
            FROM {self._schema}.clinician_patient_assignments a
            JOIN {self._table} u ON u.id = a.clinician_id
            WHERE a.patient_id = $1
              AND u.deleted_at IS NULL
              AND u.status = $2
              AND u.role = $3
            ORDER BY u.is_backup, a.assigned_at, u.id
        """
        async with self._acquire() as conn:
            rows = await conn.fetch(query, patient_id, AccountStatus.ACTIVE.value, UserRole.CLINICIAN.value)
            return _readable_clinicians(rows, self._row_to_contact)

    async def set_on_call_flags(self, user_id: UUID, *, on_call: bool, backup: bool) -> bool:
        """Write both on-call flags in one statement; leaving on-call clears the backup flag."""
        query = f"""
            UPDATE {self._table} SET is_on_call = $2, is_backup = $3, updated_at = NOW()
            WHERE id = $1 AND deleted_at IS NULL
        """
        async with self._acquire() as conn:
            result = await conn.execute(query, user_id, on_call, on_call and backup)
            return result == "UPDATE 1"

    @staticmethod
    def _row_to_contact(row: Mapping[str, Any]) -> ClinicianContact:
        """Convert a roster or care-team row to a ClinicianContact."""
        pii = _decrypted(row, ("email", "display_name", "phone_number"))
        return ClinicianContact(
            user_id=row["id"],
            display_name=pii["display_name"],
            email=pii["email"],
            phone_e164=pii["phone_number"],
            role=row["role"],
            is_backup=row["is_backup"],
        )

    def _row_to_entity(self, row: Mapping[str, Any]) -> User:
        """Convert a database row to a User entity."""
        pii = _decrypted(row, USER_PII_FIELDS)
        return User(
            user_id=row["id"],
            email=pii["email"],
            password_hash=row["password_hash"],
            display_name=pii["display_name"],
            role=UserRole(row["role"]),
            status=AccountStatus(row["status"]),
            is_on_call=row["is_on_call"],
            phone_number=pii["phone_number"],
            timezone=row["timezone"],
            locale=row["locale"],
            avatar_url=row.get("avatar_url"),
            bio=pii["bio"],
            email_verified=row["email_verified"],
            email_verification_token=row.get("email_verification_token"),
            login_attempts=row["login_attempts"],
            locked_until=row.get("locked_until"),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            last_login=row.get("last_login"),
            deleted_at=row.get("deleted_at"),
        )


class PostgresUserPreferencesRepository(UserPreferencesRepository):
    """PostgreSQL implementation of user preferences repository.

    ``user_preferences`` is under FORCE row level security keyed on ``app.current_user_id``: every call must
    run as the preferences' owner (a request's user, or ``acting_as_user``). ``notification_channels`` is
    JSONB and is bound as a Python list, which the pool's JSONB codec encodes (IF-03).
    """

    def __init__(self, schema: str = "public", *, pool_name: str = "default") -> None:
        self._schema = schema
        self._pool_name = pool_name
        self._table = f"{schema}.user_preferences"

    def _acquire(self):
        """A connection from the service's default pool (RLS user from the request context)."""
        return ConnectionPoolManager.acquire(self._pool_name)

    async def save(self, preferences: UserPreferences) -> UserPreferences:
        """Store the first preferences of a user in PostgreSQL; existing ones stay."""
        async with self._acquire() as conn:
            row = await conn.fetchrow(
                PREFERENCES_INSERT_SQL.format(schema=self._schema),
                *_preferences_insert_args(preferences),
            )
            if row is None:
                raise EntityNotFoundError("User", preferences.user_id)
            logger.debug("preferences_saved_postgres", user_id=str(preferences.user_id))
            return self._row_to_entity(dict(row))

    async def get_by_user_id(self, user_id: UUID) -> UserPreferences | None:
        """Get preferences for a user from PostgreSQL."""
        query = f"SELECT * FROM {self._table} WHERE user_id = $1"
        async with self._acquire() as conn:
            row = await conn.fetchrow(query, user_id)
            if row is None:
                return None
            return self._row_to_entity(dict(row))

    async def update(self, user_id: UUID, changes: Mapping[str, Any]) -> UserPreferences:
        """Write the given preference columns in PostgreSQL."""
        if not PREFERENCE_COLUMNS >= changes.keys():
            raise ValueError("Not a preference that can change")
        assignments = "".join(f", {name} = ${n}" for n, name in enumerate(changes, start=2))
        query = f"UPDATE {self._table} SET updated_at = now(){assignments} WHERE user_id = $1 RETURNING *"
        async with self._acquire() as conn:
            row = await conn.fetchrow(query, user_id, *changes.values())
            if row is None:
                raise EntityNotFoundError("UserPreferences", user_id)
            logger.debug("preferences_updated_postgres", user_id=str(user_id))
            return self._row_to_entity(dict(row))

    async def delete(self, user_id: UUID) -> bool:
        """Delete preferences for a user from PostgreSQL."""
        query = f"DELETE FROM {self._table} WHERE user_id = $1"
        async with self._acquire() as conn:
            result = await conn.execute(query, user_id)
            deleted = result.split()[-1] != "0"
            if deleted:
                logger.debug("preferences_deleted_postgres", user_id=str(user_id))
            return deleted

    def _row_to_entity(self, row: dict[str, Any]) -> UserPreferences:
        """Convert a database row to a UserPreferences entity."""
        channels = row.get("notification_channels", [])
        if isinstance(channels, str):
            channels = json.loads(channels)

        return UserPreferences(
            user_id=row["user_id"],
            notification_email=row["notification_email"],
            notification_sms=row["notification_sms"],
            notification_push=row["notification_push"],
            notification_channels=channels,
            session_reminders=row["session_reminders"],
            progress_updates=row["progress_updates"],
            marketing_emails=row["marketing_emails"],
            data_sharing_research=row["data_sharing_research"],
            data_sharing_improvement=row["data_sharing_improvement"],
            theme=row["theme"],
            language=row["language"],
            accessibility_high_contrast=row["accessibility_high_contrast"],
            accessibility_large_text=row["accessibility_large_text"],
            accessibility_screen_reader=row["accessibility_screen_reader"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )


class PostgresConsentRepository(ConsentRepository):
    """PostgreSQL implementation of consent repository.

    ``consent_records`` is under FORCE row level security keyed on ``app.current_user_id``: every call must
    run as the record's owner. ``ConsentRecord.version``, the version of the consented document, is stored in
    ``document_version`` (MVP-220). The integer ``version`` column is the optimistic-lock counter and is never
    bound to it.
    """

    def __init__(self, schema: str = "public", *, pool_name: str = "default") -> None:
        import re as _re
        self._schema = schema
        self._pool_name = pool_name
        # Table name from config, not user input — safe for f-string interpolation.
        self._table = f"{schema}.consent_records"
        assert _re.match(r'^[a-zA-Z_][a-zA-Z0-9_.]*$', self._table), \
            f"Invalid table name: {self._table}"

    def _acquire(self):
        """A connection from the service's default pool (RLS user from the request context)."""
        return ConnectionPoolManager.acquire(self._pool_name)

    async def save(self, consent: ConsentRecord) -> ConsentRecord:
        """Save a consent record to PostgreSQL.

        The database sets the time, and never one that a stored record of this user and type has reached already: with a
        clock that was ahead or set back, a withdrawal would else count as older than the grant it ends (WS-14.F5).
        """
        query = f"""
            INSERT INTO {self._table} (
                id, user_id, consent_type, granted, granted_at,
                ip_address, user_agent, created_at, updated_at, document_version, expires_at
            )
            SELECT $1, $2::uuid, $3::varchar, $4,
                GREATEST(clock_timestamp(), (
                    SELECT max(granted_at) + interval '1 microsecond' FROM {self._table}
                    WHERE user_id = $2 AND consent_type = $3)),
                $5, $6, now(), now(), $7, $8
            FROM {self._schema}.users WHERE id = $2 AND deleted_at IS NULL
            FOR SHARE
            RETURNING *
        """
        async with self._acquire() as conn:
            row = await conn.fetchrow(
                query,
                consent.consent_id,
                consent.user_id,
                consent.consent_type.value,
                consent.granted,
                consent.ip_address,
                consent.user_agent,
                consent.version,
                consent.expires_at,
            )
            if row is None:
                raise EntityNotFoundError("User", consent.user_id)
            logger.debug(
                "consent_saved_postgres",
                user_id=str(consent.user_id),
                consent_type=consent.consent_type.value,
            )
            return self._row_to_entity(dict(row))

    async def get_by_user_id(self, user_id: UUID) -> list[ConsentRecord]:
        """Get all consent records for a user from PostgreSQL."""
        query = f"""
            SELECT * FROM {self._table}
            WHERE user_id = $1
            ORDER BY granted_at ASC, granted DESC
        """
        async with self._acquire() as conn:
            rows = await conn.fetch(query, user_id)
            return [self._row_to_entity(dict(row)) for row in rows]

    async def get_by_id(self, consent_id: UUID) -> ConsentRecord | None:
        """Get consent record by ID from PostgreSQL."""
        query = f"SELECT * FROM {self._table} WHERE id = $1"
        async with self._acquire() as conn:
            row = await conn.fetchrow(query, consent_id)
            if row is None:
                return None
            return self._row_to_entity(dict(row))

    async def has_active_consent(self, user_id: UUID, consent_type: ConsentType) -> bool:
        """Whether the user's latest record of this type grants consent (a tie counts as revoked).

        A grant past its ``expires_at``, on the database clock, is not consent; an older one does not come back.
        """
        query = f"""
            SELECT granted AND (expires_at IS NULL OR expires_at > now()) FROM {self._table}
            WHERE user_id = $1 AND consent_type = $2
            ORDER BY granted_at DESC, granted ASC
            LIMIT 1
        """
        async with self._acquire() as conn:
            return await conn.fetchval(query, user_id, consent_type.value) is True

    def _row_to_entity(self, row: dict[str, Any]) -> ConsentRecord:
        """Convert a database row to a ConsentRecord entity."""
        return ConsentRecord(
            consent_id=row["id"],
            user_id=row["user_id"],
            consent_type=ConsentType(row["consent_type"]),
            granted=row["granted"],
            version=row["document_version"],
            granted_at=row["granted_at"],
            ip_address=row.get("ip_address"),
            user_agent=row.get("user_agent"),
            expires_at=row["expires_at"],
        )


class PostgresAccountTokenRepository(AccountTokenRepository):
    """PostgreSQL implementation of the one-time account token repository.

    ``account_tokens`` has no row level security: a token is looked up before anyone is authenticated
    (slot 012). Issue and expiry both use the database clock.
    """

    def __init__(self, *, pool_name: str = "default") -> None:
        self._pool_name = pool_name

    def _acquire(self):
        """A connection from the service's default pool."""
        return ConnectionPoolManager.acquire(self._pool_name)

    @staticmethod
    def _hash(token: str) -> str:
        return hashlib.sha256(token.encode()).hexdigest()

    async def issue(self, user_id: UUID, purpose: AccountTokenPurpose, ttl: timedelta) -> str:
        """Store the hash of a new token and return the raw token."""
        token = secrets.token_urlsafe(32)
        query = """
            INSERT INTO public.account_tokens (token_hash, user_id, purpose, created_at, expires_at)
            SELECT $1, $2::uuid, $3, now(), now() + $4::interval
            FROM public.users WHERE id = $2 AND deleted_at IS NULL
            FOR SHARE
        """
        async with self._acquire() as conn:
            if await conn.execute(query, self._hash(token), user_id, purpose, ttl) == "INSERT 0 0":
                raise EntityNotFoundError("User", user_id)
        logger.debug("account_token_issued_postgres", user_id=str(user_id), purpose=purpose)
        return token

    _CONSUME_SQL = """
        UPDATE public.account_tokens SET used_at = now()
        WHERE token_hash = $1 AND purpose = $2 AND used_at IS NULL AND expires_at > now()
          AND ($3::uuid IS NULL OR user_id = $3::uuid)
        RETURNING user_id
    """

    async def consume(self, token: str, purpose: str, *, user_id: UUID | None = None) -> UUID | None:
        """Mark a live token used and return its user id; one UPDATE, so only one caller can win."""
        async with self._acquire() as conn:
            return await conn.fetchval(self._CONSUME_SQL, self._hash(token), purpose, user_id)

    async def complete_account_setup(
        self,
        token: str,
        password_hash: str,
        *,
        roles: Collection[UserRole],
        user_repository: UserRepository,
    ) -> UUID | None:
        """Use the token up and store the password in one transaction; ``user_repository`` is not used."""
        # Locks the account first, so that its role, status and deletion cannot change before the commit. A call
        # that waited here sees the changed account, but still the unused token: only the UPDATE decides who wins.
        account_sql = """
            SELECT u.id, u.role = ANY($2::text[]) AND u.status = $3 AND u.deleted_at IS NULL AS allowed
            FROM public.account_tokens t JOIN public.users u ON u.id = t.user_id
            WHERE t.token_hash = $1 AND t.purpose = 'account_setup' AND t.used_at IS NULL AND t.expires_at > now()
            FOR NO KEY UPDATE OF u
        """
        consume_sql = """
            UPDATE public.account_tokens SET used_at = now()
            WHERE token_hash = $1 AND purpose = 'account_setup' AND used_at IS NULL AND expires_at > now()
            RETURNING user_id
        """
        store_sql = "UPDATE public.users SET password_hash = $2, updated_at = now() WHERE id = $1"
        token_hash = self._hash(token)
        try:
            async with ConnectionPoolManager.transaction(self._pool_name) as conn:
                account = await conn.fetchrow(
                    account_sql, token_hash, [role.value for role in roles], AccountStatus.ACTIVE.value)
                if account is None:
                    return None
                if not account["allowed"]:
                    logger.warning("account_setup_refused", user_id=str(account["id"]))
                    return None
                if await conn.fetchval(consume_sql, token_hash) is None:
                    return None
                if await conn.execute(store_sql, account["id"], password_hash) != "UPDATE 1":
                    raise EntityNotFoundError("User", account["id"])  # rolls the used token back
        except (asyncpg.PostgresError, asyncpg.InterfaceError) as e:
            logger.error("account_setup_write_failed_postgres", error_type=type(e).__name__)
            # ``from None``: asyncpg's text can quote the whole row or the bind value, and so the hash.
            raise RepositoryError("Account setup could not be stored") from None
        return account["id"]

    async def complete_email_verification(
        self,
        token: str,
        *,
        user_id: UUID | None = None,
        user_repository: UserRepository,
    ) -> tuple[UUID, bool] | None:
        """Use the token up and mark the address verified in one transaction; ``user_repository`` is not used."""
        # Locks the account before the token, in the same order as ``complete_account_setup``.
        account_sql = """
            SELECT u.id, u.email_verified, u.deleted_at IS NULL AS exists
            FROM public.account_tokens t JOIN public.users u ON u.id = t.user_id
            WHERE t.token_hash = $1 AND t.purpose = 'email_verification' AND t.used_at IS NULL AND t.expires_at > now()
              AND ($2::uuid IS NULL OR t.user_id = $2::uuid)
            FOR NO KEY UPDATE OF u
        """
        token_hash = self._hash(token)
        try:
            async with ConnectionPoolManager.transaction(self._pool_name) as conn:
                account = await conn.fetchrow(account_sql, token_hash, user_id)
                if account is None or not account["exists"]:
                    return None
                if account["email_verified"]:
                    return account["id"], False
                if await conn.fetchval(self._CONSUME_SQL, token_hash, "email_verification", account["id"]) is None:
                    return None
                verified = await conn.fetchrow(
                    MARK_EMAIL_VERIFIED_SQL.format(schema="public"), account["id"],
                    AccountStatus.PENDING_VERIFICATION.value, AccountStatus.ACTIVE.value)
                if verified is None:
                    raise EntityNotFoundError("User", account["id"])  # rolls the used token back
        except (asyncpg.PostgresError, asyncpg.InterfaceError) as e:
            logger.error("email_verification_write_failed_postgres", error_type=type(e).__name__)
            # ``from None``: asyncpg's text can quote the whole row.
            raise RepositoryError("The email verification could not be stored") from None
        return account["id"], True

    async def revoke(self, user_id: UUID, purpose: AccountTokenPurpose) -> int:
        """Mark the user's unused tokens of this purpose used."""
        query = """
            UPDATE public.account_tokens SET used_at = now()
            WHERE user_id = $1 AND purpose = $2 AND used_at IS NULL
        """
        async with self._acquire() as conn:
            result = await conn.execute(query, user_id, purpose)
        return int(result.split()[-1])

    async def delete_for_user(self, user_id: UUID) -> int:
        """Delete every token row of the user."""
        async with self._acquire() as conn:
            result = await conn.execute("DELETE FROM public.account_tokens WHERE user_id = $1", user_id)
        return int(result.split()[-1])


# What the transaction that ends an account deletes, by store name: the rows that a request still running can have stored
# since the store erase, and the links to external accounts and the second factor, which are no stores of
# ``UserDataErasure``: the only way in must stay for as long as the account does, and so must the factor that guards it. A new table of the user's rows that has an insert like the ones above belongs
# here too.
LATE_ROWS_SQL = {
    "user_preferences": "DELETE FROM public.user_preferences WHERE user_id = $1",
    "clinician_assignments": "DELETE FROM public.clinician_patient_assignments WHERE patient_id = $1 OR clinician_id = $1",
    "account_tokens": "DELETE FROM public.account_tokens WHERE user_id = $1",
    "identity_reset_tokens": "DELETE FROM public.password_reset_tokens WHERE user_id = $1",
    "oauth_accounts": "DELETE FROM public.oauth_accounts WHERE user_id = $1",
    "identity_mfa": DELETE_FACTOR_SQL,
}


class PostgresErasureRequestRepository(ErasureRequestRepository):
    """PostgreSQL implementation of the erasure request repository.

    ``erasure_requests`` and ``erasure_service_completions`` have no row level security (slot 012): they are written
    after the user is gone and read by an admin. ``solace_app`` cannot delete from them.
    """

    def __init__(self, *, pool_name: str = "default") -> None:
        self._pool_name = pool_name

    @asynccontextmanager
    async def _transaction(self) -> AsyncIterator[asyncpg.Connection]:
        """A transaction on the service's default pool; a database error becomes a ``RepositoryError``."""
        try:
            async with ConnectionPoolManager.transaction(self._pool_name) as conn:
                yield conn
        except (asyncpg.PostgresError, asyncpg.InterfaceError) as e:
            logger.error("erasure_request_failed_postgres", error_type=type(e).__name__)
            # ``from None``: asyncpg's text can quote the whole row.
            raise RepositoryError("The erasure request could not be stored or read") from None

    async def finalize(
        self,
        user_id: UUID,
        *,
        request_id: UUID,
        reason: str,
        local_stores: dict[str, int],
        expected_services: Sequence[str],
        publish: Callable[[Any], Awaitable[None]],
        user_repository: UserRepository,
        oauth_account_repository: OAuthAccountRepository | None = None,
        mfa_repository: MFARepository | None = None,
    ) -> bool:
        """Anonymise the user, delete ``LATE_ROWS_SQL``, store the request and publish, in one transaction."""
        lock_sql = "SELECT id FROM public.users WHERE id = $1 AND deleted_at IS NULL FOR NO KEY UPDATE"
        request_sql = """
            INSERT INTO public.erasure_requests
                (id, user_id, reason, expected_services, local_stores, status, completed_at)
            SELECT $1, $2, $3, $4, $5, CASE WHEN done THEN 'complete' ELSE 'fanout' END, CASE WHEN done THEN now() END
            FROM (SELECT cardinality($4::text[]) = 0 AS done) AS request
        """
        if oauth_account_repository is not None:
            local_stores.setdefault("oauth_accounts", 0)
        if mfa_repository is not None:
            local_stores.setdefault("identity_mfa", 0)
        # As the user: some of these tables are under row level security, and a delete as anyone else removes nothing.
        with acting_as_user(user_id):
            async with self._transaction() as conn:
                # First, so that the deletes below see every row whose insert held the account's lock.
                if await conn.fetchval(lock_sql, user_id) is None:
                    return False
                if not await user_repository.anonymize(user_id, conn=conn):
                    raise EntityNotFoundError("User", user_id)  # cannot happen under the lock; rolls back
                for store, delete_sql in LATE_ROWS_SQL.items():
                    if late := int((await conn.execute(delete_sql, user_id)).split()[-1]):
                        local_stores[store] = local_stores.get(store, 0) + late
                await conn.execute(request_sql, request_id, user_id, reason, list(expected_services), local_stores)
                await publish(conn)
        return True

    async def record_completion(
        self, request_id: UUID, service_name: str, stores: Mapping[str, int], completed_at: datetime,
    ) -> ErasureStatus | None:
        """Store a service's report; reports of one request run one after the other, so the last one closes it."""
        lock_sql = "SELECT expected_services FROM public.erasure_requests WHERE id = $1 FOR UPDATE"
        completion_sql = """
            INSERT INTO public.erasure_service_completions (request_id, service_name, stores, completed_at)
            VALUES ($1, $2, $3, $4)
            ON CONFLICT (request_id, service_name) DO NOTHING
        """
        close_sql = """
            UPDATE public.erasure_requests SET status = 'complete', completed_at = now()
            WHERE id = $1 AND status = 'fanout' AND expected_services <@ ARRAY(
                SELECT service_name FROM public.erasure_service_completions WHERE request_id = $1)
        """
        async with self._transaction() as conn:
            expected = await conn.fetchval(lock_sql, request_id)
            if expected is None:
                return None
            if service_name in expected:
                await conn.execute(completion_sql, request_id, service_name, dict(stores), completed_at)
                await conn.execute(close_sql, request_id)
            return await self._read(conn, request_id)

    async def get_status(self, request_id: UUID) -> ErasureStatus | None:
        """The status of a request, read in one statement."""
        async with self._transaction() as conn:
            return await self._read(conn, request_id)

    async def due_repeats(self, delays: Sequence[timedelta], *, finished_since: datetime) -> list[ErasureRepeat]:
        """The requests whose next repeat is due by the clock of the database, which set ``requested_at`` as well."""
        query = f"""
            SELECT id, user_id, reason, repeat_count FROM public.erasure_requests AS request
            WHERE requested_at <= now() - ($2::interval[])[repeat_count + 1]  -- NULL, so false, after the last delay
              AND (status = 'fanout' OR completed_at >= $3)
              AND {LAST_EVENT_SENT_SQL}
            ORDER BY requested_at
        """
        async with self._transaction() as conn:
            rows = await conn.fetch(query, delays[0], list(delays), finished_since)
        return [ErasureRepeat(row["id"], row["user_id"], row["reason"], row["repeat_count"]) for row in rows]

    async def unconfirmed(self, age: timedelta) -> list[UUID]:
        """The open requests older than ``age``, by the clock of the database."""
        query = """
            SELECT id FROM public.erasure_requests
            WHERE status = 'fanout' AND requested_at <= now() - $1::interval ORDER BY requested_at
        """
        async with self._transaction() as conn:
            return [row["id"] for row in await conn.fetch(query, age)]

    async def record_repeat(
        self, repeat: ErasureRepeat, *, gap: timedelta, publish: Callable[[Any], Awaitable[None]],
    ) -> bool:
        """Count the repeat and publish it on one connection, in one transaction."""
        # The update locks the row; a second worker then waits here and finds the new count, or the old one after a
        # rollback.
        count_sql = f"""
            UPDATE public.erasure_requests AS request SET repeat_count = repeat_count + 1
            WHERE id = $2 AND repeat_count = $3 AND {LAST_EVENT_SENT_SQL} RETURNING id
        """
        async with self._transaction() as conn:
            if await conn.fetchval(count_sql, gap, repeat.request_id, repeat.repeat_count) is None:
                return False
            await publish(conn)
        return True

    @staticmethod
    async def _read(conn: asyncpg.Connection, request_id: UUID) -> ErasureStatus | None:
        rows = await conn.fetch("""
            SELECT r.user_id, r.status, r.requested_at, r.completed_at, r.expected_services,
                   c.service_name, c.stores, c.completed_at AS service_completed_at
            FROM public.erasure_requests r
            LEFT JOIN public.erasure_service_completions c ON c.request_id = r.id
            WHERE r.id = $1
        """, request_id)
        if not rows:
            return None
        request = rows[0]
        reported = {
            row["service_name"]: ServiceCompletion(row["service_name"], row["service_completed_at"], row["stores"])
            for row in rows if row["service_name"] is not None
        }
        return ErasureStatus(
            request_id=request_id, user_id=request["user_id"], status=request["status"],
            requested_at=request["requested_at"], completed_at=request["completed_at"],
            services={name: reported.get(name) for name in request["expected_services"]},
        )
